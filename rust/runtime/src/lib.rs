mod experience;
mod policy_http;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};
use std::net::SocketAddr;
use std::sync::{Arc, mpsc::Receiver};
use experience::{Event, Schema};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Settings actually applied by the native trainer, independent of telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainerState {
    pub target: u64,
    pub lr: f64,
    pub gamma: f64,
    pub batch_size: u64,
    pub temporal_size: u64,
    pub optimizer: String,
    pub update_chunk: u64,
    pub replay_capacity: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Telemetry {
    pub submitted: u64,
    pub completed: u64,
    pub replay_size: u64,
    pub loss: Option<f64>,
}

// PyO3 initializes CPython with Py_InitializeEx(0), so install the
// normal Python SIGINT handler explicitly on the main interpreter thread.
fn install_interrupt_handler(py: Python<'_>) -> PyResult<()> {
    let signal = py.import("signal")?;
    signal.call_method1("signal", (signal.getattr("SIGINT")?, signal.getattr("default_int_handler")?))?;
    Ok(())
}

// Both entry points own the same Python Trainer and use the same device pipeline.
// The target can change at chunk boundaries; submitted work is never canceled.
pub fn run(
    py: Python<'_>,
    target: &AtomicU64,
    chunk: u64,
    persistent: bool,
    output: Option<&str>,
    listen: Option<SocketAddr>,
    policy_listen: Option<SocketAddr>,
    args: &[String],
    mut report: impl FnMut(&TrainerState, Telemetry),
) -> PyResult<()> {
    assert!(chunk > 0);
    install_interrupt_handler(py)?;
    let bootstrap = py.import("scripts.run_rust")?;
    let loaded = bootstrap
        .getattr("create_trainer_with_config")?
        .call1((PyList::new(py, args)?,))?;
    let trainer = loaded.get_item(0)?;
    let env_id = loaded.get_item(1)?;
    let config = loaded.get_item(2)?;
    py.check_signals()?;
    // Libraries imported by trainer initialization may install handlers.
    install_interrupt_handler(py)?;
    let block = py.import("jax")?.getattr("block_until_ready")?;
    let replay = trainer.getattr("replay")?;
    let receiver = if let Some(address) = listen {
        let spec = trainer.getattr("policy")?.getattr("spec")?;
        let schema = Schema::new(
            &env_id.extract::<String>()?,
            &spec.getattr("obs_shape")?.extract::<Vec<usize>>()?,
            spec.getattr("num_actions")?.extract()?,
        )?;
        let capacity = replay.getattr("capacity")?.extract::<usize>()?;
        Some(experience::listen(address, schema, capacity - 1)?)
    } else {
        None
    };
    let policy_requests = policy_listen.map(policy_http::listen).transpose()?;
    let mut cached_policy: Option<(u64, policy_http::Snapshot)> = None;
    let mut state = TrainerState {
        target: 0,
        lr: config.getattr("lr")?.extract()?,
        gamma: trainer.getattr("gamma")?.extract()?,
        batch_size: trainer.getattr("batch_size")?.extract()?,
        temporal_size: trainer.getattr("temporal_size")?.extract()?,
        optimizer: config.getattr("optimizer")?.extract()?,
        update_chunk: chunk,
        replay_capacity: replay.getattr("capacity")?.extract()?,
    };
    let mut status = Telemetry {
        replay_size: replay.getattr("size")?.extract()?,
        ..Telemetry::default()
    };
    if !persistent && status.replay_size == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("standalone training requires replay experience"));
    }
    let mut last_report = None;
    let mut last_state = None;
    let mut pending: Option<(u64, Bound<'_, PyAny>)> = None;

    loop {
        // Rust owns the loop even when Python is idle. Sleeping with the
        // GIL released does not itself run pending Python signal handlers.
        py.check_signals()?;
        if let Some(rx) = &policy_requests {
            let requests: Vec<_> = rx.try_iter().take(8).collect();
            if !requests.is_empty() {
                if cached_policy.as_ref().is_none_or(|(version, _)| *version != status.submitted) {
                    // The parameters correspond to the submitted boundary.
                    // Converting to bytes waits for those immutable arrays.
                    let result = bootstrap.getattr("policy_bytes")?
                        .call1((&trainer, &env_id, status.submitted));
                    match result {
                        Ok(data) => {
                            let bytes = data.cast::<PyBytes>()?;
                            cached_policy = Some((status.submitted, Arc::from(bytes.as_bytes())));
                        }
                        Err(err) => {
                            if err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) {
                                return Err(err);
                            }
                            err.print(py);
                            cached_policy = None;
                        }
                    }
                }
                for request in requests {
                    let _ = request.try_send(cached_policy.as_ref().map(|(_, bytes)| bytes.clone()));
                }
            }
        }
        let ingested = if let Some(rx) = &receiver {
            drain(py, rx, &replay, &bootstrap)?
        } else { false };
        if ingested {
            status.replay_size = replay.getattr("size")?.extract()?;
        }
        state.target = target.load(Ordering::Acquire);
        let next = if status.submitted < state.target && status.replay_size > 0 {
            let count = chunk.min(state.target - status.submitted);
            let result = trainer.call_method1("update", (count,))?;
            status.submitted += count;
            Some((count, result))
        } else {
            None
        };
        if let Some((count, result)) = pending.take() {
            block.call1((&result,))?;
            status.completed += count;
            let loss = result.get_item(1)?.get_item("loss")?.extract::<f64>()?;
            status.loss = loss.is_finite().then_some(loss);
        }
        pending = next;
        let idle = (status.submitted >= state.target || status.replay_size == 0) && pending.is_none();
        if last_report != Some(status) || last_state.as_ref() != Some(&state) {
            report(&state, status);
            last_report = Some(status);
            last_state = Some(state.clone());
        }
        if idle {
            if !persistent {
                break;
            }
            if ingested {
                replay.call_method0("synchronize")?;
            }
            // No Python objects or database operations cross this sleep.
            py.detach(|| std::thread::sleep(Duration::from_millis(25)));
        }
    }

    if let Some(output) = output {
        bootstrap.getattr("save_actor")?.call1((
            &trainer, &env_id, output, status.completed,
        ))?;
        println!("saved_actor={output}");
    }
    Ok(())
}


fn drain(
    py: Python<'_>,
    rx: &Receiver<Event>,
    replay: &Bound<'_, PyAny>,
    bootstrap: &Bound<'_, PyModule>,
) -> PyResult<bool> {
    let batch = PyList::empty(py);
    let mut bytes = 0usize;
    // Bound the work at each training boundary even with fast producers.
    for event in rx.try_iter().take(256) {
        match event {
            Event::Message(id, frame) => {
                bytes += frame.observation.len();
                batch.append((id, PyBytes::new(py, &frame.observation),
                              frame.edge, frame.action, frame.reward))?;
            }
            Event::Closed(id) => {
                // Preserve queue order, including closes before new heads.
                batch.append((id, py.None(), 0u8, 0i32, 0f32))?;
            }
        }
        if bytes >= 8 * 1024 * 1024 { break; }
    }
    let ingested = !batch.is_empty();
    if ingested {
        bootstrap.getattr("append_experience")?.call1((replay, batch))?;
    }
    Ok(ingested)
}
