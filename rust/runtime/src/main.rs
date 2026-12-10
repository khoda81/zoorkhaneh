use pyo3::prelude::*;
use pyo3::types::PyList;
use std::env;
use std::process::ExitCode;
use std::time::{Duration, Instant};

fn run(
    py: Python<'_>,
    target: usize,
    chunk: usize,
    output: &str,
    args: &[String],
) -> PyResult<()> {
    let embedding = py.import("zoorkhaneh.embedding")?;
    let loaded = embedding
        .getattr("create_trainer")?
        .call1((PyList::new(py, args)?,))?;
    let trainer = loaded.get_item(0)?;
    let env_id = loaded.get_item(1)?;
    let block = py.import("jax")?.getattr("block_until_ready")?;
    let start = Instant::now();
    let mut last_report = start;
    let mut submitted = 0;
    let mut completed = 0;
    let mut pending: Option<(usize, Bound<'_, PyAny>)> = None;

    // Keep at most two scans in flight, as in the Python runtime.
    // The only cross-language payloads are Python object handles.
    while submitted < target || pending.is_some() {
        let next = if submitted < target {
            let count = chunk.min(target - submitted);
            let result = trainer.call_method1("update", (count,))?;
            submitted += count;
            Some((count, result))
        } else {
            None
        };
        if let Some((count, result)) = pending.take() {
            block.call1((&result,))?;
            completed += count;
            let metrics = result.get_item(1)?;
            let loss = metrics.get_item("loss")?.extract::<f64>()?;
            if last_report.elapsed() >= Duration::from_secs(1) || completed == target {
                println!(
                    "updates={} target={} loss={:.6} updates_per_s={:.2}",
                    completed,
                    target,
                    loss,
                    completed as f64 / start.elapsed().as_secs_f64()
                );
                last_report = Instant::now();
            }
        }
        pending = next;
    }

    embedding.getattr("save_actor")?.call1((&trainer, &env_id, output, completed))?;
    println!("saved_actor={output}");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let usage = "usage: zoorkhaneh-runtime TARGET_UPDATES UPDATE_CHUNK OUTPUT_ACTOR \
                 --init-actor PATH --load-replay PATH --lane-capacity N \
                 --batch-size N --gamma G --lr LR --optimizer adam|sgd --seed N [options]";
    if args.len() < 3 {
        eprintln!("{usage}");
        return ExitCode::FAILURE;
    }
    let (Ok(target), Ok(chunk)) = (args[0].parse::<usize>(), args[1].parse::<usize>()) else {
        eprintln!("{usage}");
        return ExitCode::FAILURE;
    };
    if target == 0 || chunk == 0 {
        eprintln!("target and chunk must be positive");
        return ExitCode::FAILURE;
    }
    Python::attach(|py| match run(py, target, chunk, &args[2], &args[3..]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            err.print(py);
            ExitCode::FAILURE
        }
    })
}
