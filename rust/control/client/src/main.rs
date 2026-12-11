mod module_bindings;

use module_bindings::*;
use pyo3::prelude::*;
use spacetimedb_sdk::{DbContext, Table};
use std::env;
use std::process::ExitCode;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::thread;
use std::time::Duration;
use zoorkhaneh_runtime::{Telemetry, TrainerState as AppliedState, run};

// The SDK is used only here. Network stalls cannot block the training loop.
fn control(
    uri: String,
    database: String,
    target: Arc<AtomicU64>,
    latest: Arc<Mutex<Option<(AppliedState, Telemetry)>>>,
) {
    loop {
        let subscribed = Arc::new(AtomicBool::new(false));
        let applied = subscribed.clone();
        let connection = DbConnection::builder()
            .with_uri(uri.as_str())
            .with_database_name(database.as_str())
            .with_token(env::var("ZOORKHANEH_STDB_TOKEN").ok())
            .on_connect(|_, _, _| eprintln!("connected to control database"))
            .on_connect_error(|_, err| eprintln!("connection error: {err:?}"))
            .on_disconnect(|_, err| eprintln!("disconnected: {err:?}"))
            .build();

        match connection {
        Ok(conn) => {
            let failed = Arc::new(AtomicBool::new(false));
            let subscription_failed = failed.clone();
            let _subscription = conn
                .subscription_builder()
                .on_applied(move |_| applied.store(true, Ordering::Release))
                .on_error(move |_, err| {
                    eprintln!("subscription error: {err:?}");
                    subscription_failed.store(true, Ordering::Release);
                })
                .subscribe("SELECT * FROM trainer_config");

            let mut last_state = None;
            let mut last_report = None;
            while conn.frame_tick().is_ok() && !failed.load(Ordering::Acquire) {
                if subscribed.load(Ordering::Acquire) {
                    if let Some(config) = conn.db.trainer_config().iter().next() {
                        target.store(config.target_updates, Ordering::Release);
                    }
                    // Snapshot the mailbox; do not hold its lock during network I/O.
                    let report = latest.lock().expect("report lock").clone();
                    if let Some((state, telemetry)) = report {
                        if last_state.as_ref() != Some(&state) {
                            if let Err(err) = conn.reducers.report_state(
                                state.target, state.lr, state.gamma, state.batch_size,
                                state.temporal_size, state.optimizer.clone(),
                                state.update_chunk, state.replay_capacity,
                            ) {
                                eprintln!("state update failed: {err:?}");
                                break;
                            }
                            last_state = Some(state);
                        }
                        if last_report != Some(telemetry) {
                            if let Err(err) = conn.reducers.report_telemetry(
                                telemetry.submitted, telemetry.completed, telemetry.replay_size,
                                telemetry.loss,
                            ) {
                                eprintln!("telemetry update failed: {err:?}");
                                break;
                            }
                            last_report = Some(telemetry);
                        }
                    }
                }
                thread::sleep(Duration::from_millis(25));
            }
            let _ = conn.disconnect();
        }
        Err(err) => eprintln!("connection failed: {err:?}"),
        }
        // Do not clear the locally cached target on disconnect.
        thread::sleep(Duration::from_secs(1));
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: zoorkhaneh-daemon URI DATABASE UPDATE_CHUNK [engine args]");
        return ExitCode::FAILURE;
    }
    let Ok(chunk) = args[2].parse::<u64>() else {
        return ExitCode::FAILURE;
    };
    if chunk == 0 {
        return ExitCode::FAILURE;
    }

    let listen = match env::var("ZOORKHANEH_EXPERIENCE_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8081".into()).parse()
    {
        Ok(address) => address,
        Err(err) => {
            eprintln!("invalid experience address: {err}");
            return ExitCode::FAILURE;
        }
    };
    let policy_listen = match env::var("ZOORKHANEH_POLICY_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8080".into()).parse()
    {
        Ok(address) => address,
        Err(err) => {
            eprintln!("invalid policy address: {err}");
            return ExitCode::FAILURE;
        }
    };
    let target = Arc::new(AtomicU64::new(0));
    let latest = Arc::new(Mutex::new(None));
    let (uri, database) = (args[0].clone(), args[1].clone());
    let (remote_target, remote_status) = (target.clone(), latest.clone());
    thread::spawn(move || control(uri, database, remote_target, remote_status));

    Python::attach(|py| match run(py, &target, chunk, true, None, Some(listen), Some(policy_listen), &args[3..], |state, telemetry| {
        *latest.lock().expect("report lock") = Some((state.clone(), telemetry));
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
