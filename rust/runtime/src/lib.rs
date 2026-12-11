//! Native transport primitives. No learner or Python interpreter ownership.
pub mod experience;
pub mod policy_http;

use std::collections::HashMap;
use std::io::{self, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}, mpsc::Receiver};
use std::time::Duration;

/// A nonblocking wakeup socket. A full socket already means work is pending.
pub struct Wake(UnixStream);

impl Wake {
    pub fn pair() -> io::Result<(UnixStream, Arc<Self>)> {
        let (reader, writer) = UnixStream::pair()?;
        reader.set_nonblocking(true)?;
        writer.set_nonblocking(true)?;
        Ok((reader, Arc::new(Self(writer))))
    }

    pub fn notify(&self) {
        loop {
            match (&self.0).write(&[1]) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                _ => break,
            }
        }
    }
}

/// Owns the listener lifetime and the receiver. Dropping it interrupts
/// blocked socket reads and disconnects producers waiting on backpressure.
pub struct Server<T> {
    pub receiver: Receiver<T>,
    pub(crate) state: Arc<ListenerState>,
}

impl<T> Server<T> {
    pub(crate) fn new(listener: &TcpListener, receiver: Receiver<T>) -> io::Result<Self> {
        Ok(Self {
            receiver,
            state: Arc::new(ListenerState {
                address: listener.local_addr()?,
                stopped: AtomicBool::new(false),
                connections: Mutex::new(HashMap::new()),
            }),
        })
    }

    pub fn address(&self) -> SocketAddr {
        self.state.address
    }
}

impl<T> Drop for Server<T> {
    fn drop(&mut self) {
        self.state.close();
    }
}

pub(crate) struct ListenerState {
    address: SocketAddr,
    stopped: AtomicBool,
    connections: Mutex<HashMap<u64, TcpStream>>,
}

impl ListenerState {
    pub(crate) fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    pub(crate) fn register(&self, id: u64, stream: &TcpStream, limit: usize) -> bool {
        let mut connections = self.connections.lock().expect("connections lock");
        if self.stopped() || connections.len() >= limit {
            return false;
        }
        match stream.try_clone() {
            Ok(socket) => { connections.insert(id, socket); true }
            Err(_) => false,
        }
    }

    pub(crate) fn release(&self, id: u64) {
        self.connections.lock().expect("connections lock").remove(&id);
    }

    fn close(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let connections = self.connections.lock().expect("connections lock");
            for socket in connections.values() {
                let _ = socket.shutdown(Shutdown::Both);
            }
        }
        // Wake a blocking accept, including when bound to all interfaces.
        let mut address = self.address;
        if address.ip().is_unspecified() {
            address.set_ip(if address.is_ipv4() {
                IpAddr::V4(Ipv4Addr::LOCALHOST)
            } else {
                IpAddr::V6(Ipv6Addr::LOCALHOST)
            });
        }
        let _ = TcpStream::connect_timeout(&address, Duration::from_millis(100));
    }
}
