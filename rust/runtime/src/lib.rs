use pyo3::prelude::*;
use pyo3::types::PyList;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default)]
pub struct Status {
    pub target: u64,
    pub submitted: u64,
    pub completed: u64,
    pub replay_size: u64,
    pub loss: Option<f64>,
}

// Both entry points own the same Python Trainer and use the same device pipeline.
// The target can change at chunk boundaries; submitted work is never canceled.
pub fn run(
    py: Python<'_>,
    target: &AtomicU64,
    chunk: u64,
    persistent: bool,
    output: Option<&str>,
    args: &[String],
    mut report: impl FnMut(Status),
) -> PyResult<()> {
    assert!(chunk > 0);
    let embedding = py.import("zoorkhaneh.embedding")?;
    let loaded = embedding
        .getattr("create_trainer")?
        .call1((PyList::new(py, args)?,))?;
    let trainer = loaded.get_item(0)?;
    let env_id = loaded.get_item(1)?;
    let block = py.import("jax")?.getattr("block_until_ready")?;
    let mut status = Status {
        replay_size: trainer.getattr("replay")?.getattr("size")?.extract()?,
        ..Status::default()
    };
    let mut last_report: Option<Instant> = None;
    let mut previous_target = None;
    let mut was_idle = false;
    let mut pending: Option<(u64, Bound<'_, PyAny>)> = None;

    loop {
        status.target = target.load(Ordering::Acquire);
        let next = if status.submitted < status.target {
            let count = chunk.min(status.target - status.submitted);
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
        let idle = status.submitted >= status.target && pending.is_none();
        if previous_target != Some(status.target)
            || idle != was_idle
            || last_report.is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
        {
            report(status);
            last_report = Some(Instant::now());
            previous_target = Some(status.target);
            was_idle = idle;
        }
        if idle {
            if !persistent {
                break;
            }
            // No Python objects or database operations cross this sleep.
            py.detach(|| std::thread::sleep(Duration::from_millis(25)));
        }
    }

    if let Some(output) = output {
        embedding.getattr("save_actor")?.call1((
            &trainer, &env_id, output, status.completed,
        ))?;
        println!("saved_actor={output}");
    }
    Ok(())
}
