use pyo3::prelude::*;
use std::env;
use std::process::ExitCode;
use std::sync::atomic::AtomicU64;
use std::time::Instant;
use zoorkhaneh_runtime::run;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let usage = "usage: zoorkhaneh-runtime TARGET_UPDATES UPDATE_CHUNK OUTPUT_ACTOR \
                 --init-actor PATH --load-replay PATH --lane-capacity N \
                 --batch-size N --gamma G --lr LR --optimizer adam|sgd --seed N [options]";
    if args.len() < 3 {
        eprintln!("{usage}");
        return ExitCode::FAILURE;
    }
    let (Ok(target), Ok(chunk)) = (args[0].parse::<u64>(), args[1].parse::<u64>()) else {
        eprintln!("{usage}");
        return ExitCode::FAILURE;
    };
    if target == 0 || chunk == 0 {
        eprintln!("target and chunk must be positive");
        return ExitCode::FAILURE;
    }
    let target = AtomicU64::new(target);
    let start = Instant::now();
    Python::attach(|py| match run(py, &target, chunk, false, Some(&args[2]), None, None, &args[3..], |state, s| {
        println!(
            "updates={} target={} loss={:.6} updates_per_s={:.2}",
            s.completed, state.target, s.loss.unwrap_or(f64::NAN),
            s.completed as f64 / start.elapsed().as_secs_f64()
        );
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) if err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) => {
            eprintln!("interrupted");
            ExitCode::from(130)
        }
        Err(err) => {
            err.print(py);
            ExitCode::FAILURE
        }
    })
}
