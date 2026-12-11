//! Python extension: native I/O only. Never calls back into Python.
mod module_bindings;

use module_bindings::*;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use spacetimedb_sdk::{DbContext, Table};
use std::env;
use std::io::{self, Read};
use std::net::SocketAddr;
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex, atomic::{AtomicBool, AtomicU64, Ordering}};
use std::thread;
use std::time::Duration;
use zoorkhaneh_runtime::{experience::{self, Event, Schema}, policy_http, Server, Wake};

#[derive(Clone, Debug, PartialEq)]
struct AppliedState {
    target: u64,
    lr: f64,
    gamma: f64,
    batch_size: u64,
    temporal_size: u64,
    optimizer: String,
    update_chunk: u64,
    replay_capacity: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Telemetry {
    submitted: u64,
    completed: u64,
    replay_size: u64,
    loss: Option<f64>,
    trainer_elapsed_micros: u64,
}

#[derive(Clone, Default)]
struct Reports {
    state: Option<AppliedState>,
    telemetry: Option<Telemetry>,
}

// The SDK is used only here. Network stalls cannot block the training loop.
fn control(
    uri: String,
    database: String,
    target: Arc<AtomicU64>,
    latest: Arc<Mutex<Reports>>,
    stopped: Arc<AtomicBool>,
    wake: Arc<Wake>,
) {
    while !stopped.load(Ordering::Acquire) {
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
            while !stopped.load(Ordering::Acquire) && conn.frame_tick().is_ok() && !failed.load(Ordering::Acquire) {
                if subscribed.load(Ordering::Acquire) {
                    if let Some(config) = conn.db.trainer_config().iter().next() {
                        if target.swap(config.target_updates, Ordering::AcqRel) != config.target_updates {
                            wake.notify();
                        }
                    }
                    // Snapshot the mailbox; do not hold its lock during network I/O.
                    let report = latest.lock().expect("report lock").clone();
                    if let Some(state) = report.state {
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
                    }
                    if let Some(telemetry) = report.telemetry {
                        if last_report != Some(telemetry) {
                            if let Err(err) = conn.reducers.report_telemetry(
                                telemetry.submitted, telemetry.completed, telemetry.replay_size,
                                telemetry.loss, telemetry.trainer_elapsed_micros,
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


fn address(value: &str) -> PyResult<SocketAddr> {
    value.parse().map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("invalid listener address {value:?}: {e}")))
}

#[pyclass]
struct PolicyBatch {
    requests: Vec<policy_http::Request>,
}

#[pyclass]
struct PolicyBytes {
    bytes: policy_http::Snapshot,
}

#[pymethods]
impl PolicyBytes {
    #[new]
    fn new(data: &[u8]) -> Self {
        Self { bytes: Arc::from(data) }
    }
}

#[pymethods]
impl PolicyBatch {
    fn reply(&self, snapshot: &PolicyBytes) {
        for request in &self.requests {
            let _ = request.try_send(Some(snapshot.bytes.clone()));
        }
    }
    fn fail(&self) {
        for request in &self.requests {
            let _ = request.try_send(None);
        }
    }
}

type ExperienceFrame = (u64, Option<Py<PyBytes>>, u8, i32, f32);

#[pyclass]
struct Io {
    target: Arc<AtomicU64>,
    reports: Arc<Mutex<Reports>>,
    stopped: Arc<AtomicBool>,
    wake_read: UnixStream,
    experience: Mutex<Option<Server<Event>>>,
    policy: Mutex<Option<Server<policy_http::Request>>>,
}

#[pymethods]
impl Io {
    #[new]
    fn new(uri: String, database: String, experience_addr: &str, policy_addr: &str,
           env_id: &str, shape: Vec<usize>, num_actions: u32, capacity: usize) -> PyResult<Self> {
        if capacity < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err("replay capacity must be at least two"));
        }
        let (wake_read, wake) = Wake::pair()?;
        let schema = Schema::new(env_id, &shape, num_actions)?;
        let experience = experience::listen(address(experience_addr)?, schema, capacity - 1, wake.clone())?;
        let policy = policy_http::listen(address(policy_addr)?)?;
        let target = Arc::new(AtomicU64::new(0));
        let reports = Arc::new(Mutex::new(Reports::default()));
        let stopped = Arc::new(AtomicBool::new(false));
        let (t, r, s) = (target.clone(), reports.clone(), stopped.clone());
        thread::spawn(move || control(uri, database, t, r, s, wake));
        Ok(Self { target, reports, stopped, wake_read,
                  experience: Mutex::new(Some(experience)), policy: Mutex::new(Some(policy)) })
    }

    fn target(&self) -> u64 {
        self.target.load(Ordering::Acquire)
    }

    fn fileno(&self) -> i32 {
        self.wake_read.as_raw_fd()
    }

    fn clear_wake(&self) -> PyResult<()> {
        // Clear before inspecting the queues/target; arrivals afterwards
        // leave another byte, so a subsequent select cannot miss work.
        let mut stream = &self.wake_read;
        let mut buf = [0; 4096];
        match stream.read(&mut buf) {
            Ok(_) => Ok(()),
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted) => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    fn drain_experience(&self, py: Python<'_>) -> Vec<ExperienceFrame> {
        let guard = self.experience.lock().expect("experience lock");
        let Some(server) = guard.as_ref() else { return vec![] };
        let mut frames = Vec::new();
        let mut bytes = 0usize;
        for event in server.receiver.try_iter().take(256) {
            match event {
                Event::Message(id, frame) => {
                    bytes += frame.observation.len();
                    frames.push((id, Some(PyBytes::new(py, &frame.observation).unbind()),
                                 frame.edge, frame.action, frame.reward));
                }
                Event::Closed(id) => frames.push((id, None, 0, 0, 0.0)),
            }
            if bytes >= 8 * 1024 * 1024 { break; }
        }
        frames
    }

    fn wait_policy(&self, py: Python<'_>) -> Option<PolicyBatch> {
        py.detach(|| {
            let guard = self.policy.lock().expect("policy lock");
            let server = guard.as_ref()?;
            let first = server.receiver.recv_timeout(Duration::from_millis(200)).ok()?;
            let mut requests = vec![first];
            requests.extend(server.receiver.try_iter().take(7));
            Some(PolicyBatch { requests })
        })
    }

    fn experience_address(&self) -> Option<String> {
        self.experience.lock().expect("experience lock").as_ref().map(|s| s.address().to_string())
    }

    fn policy_address(&self) -> Option<String> {
        self.policy.lock().expect("policy lock").as_ref().map(|s| s.address().to_string())
    }

    fn report_state(&self, target: u64, lr: f64, gamma: f64, batch_size: u64,
                    temporal_size: u64, optimizer: String, update_chunk: u64, replay_capacity: u64) {
        self.reports.lock().expect("reports lock").state = Some(AppliedState {
            target, lr, gamma, batch_size, temporal_size, optimizer, update_chunk, replay_capacity,
        });
    }

    #[pyo3(signature = (submitted, completed, replay_size, trainer_elapsed_micros, loss=None))]
    fn report_telemetry(&self, submitted: u64, completed: u64, replay_size: u64,
                        trainer_elapsed_micros: u64, loss: Option<f64>) {
        self.reports.lock().expect("reports lock").telemetry = Some(Telemetry {
            submitted, completed, replay_size, loss, trainer_elapsed_micros,
        });
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| self.stop());
    }
}

impl Io {
    fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.experience.lock().expect("experience lock").take();
        self.policy.lock().expect("policy lock").take();
    }
}

impl Drop for Io {
    fn drop(&mut self) {
        self.stop();
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Io>()?;
    m.add_class::<PolicyBytes>()?;
    m.add_class::<PolicyBatch>()?;
    Ok(())
}
