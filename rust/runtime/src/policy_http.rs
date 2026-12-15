//! Small, read-only HTTP endpoint for the trusted local prototype.
use std::io::{self, BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{
    Arc,
    mpsc::{self, SyncSender, TrySendError},
};
use std::thread;
use std::time::Duration;
use crate::Server;

pub type Snapshot = Arc<[u8]>;
pub type Request = SyncSender<Option<Snapshot>>;
const TIMEOUT: Duration = Duration::from_secs(30);

fn reply(stream: &mut TcpStream, status: &str, body: &[u8]) -> io::Result<()> {
    let disposition = if status == "200 OK" { "Content-Disposition: attachment; filename=actor.npz\r\n" } else { "" };
    write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{disposition}Connection: close\r\n\r\n", body.len())?;
    stream.write_all(body)
}

fn serve(mut stream: TcpStream, requests: &SyncSender<Request>) -> io::Result<()> {
    stream.set_read_timeout(Some(TIMEOUT))?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    // Only a bounded header is accepted; no request body or keep-alive.
    let mut header = Vec::new();
    {
        let mut reader = BufReader::new(&stream);
        loop {
            let data = reader.fill_buf()?;
            if data.is_empty() { return Ok(()); }
            let mut used = 0;
            for &byte in data {
                header.push(byte);
                used += 1;
                if header.len() > 8192 {
                    drop(reader);
                    return reply(&mut stream, "431 Request Header Fields Too Large", b"");
                }
                if header.ends_with(b"\r\n\r\n") { break; }
            }
            reader.consume(used);
            if header.ends_with(b"\r\n\r\n") { break; }
        }
    }
    let Ok(header) = std::str::from_utf8(&header) else {
        return reply(&mut stream, "400 Bad Request", b"");
    };
    let mut parts = header.lines().next().unwrap_or("").split_ascii_whitespace();
    let (method, path, version) = (parts.next(), parts.next(), parts.next());
    if parts.next().is_some() || !matches!(version, Some("HTTP/1.0" | "HTTP/1.1")) {
        return reply(&mut stream, "400 Bad Request", b"");
    }
    if method != Some("GET") {
        return reply(&mut stream, "405 Method Not Allowed", b"");
    }
    if path != Some("/policy") {
        return reply(&mut stream, "404 Not Found", b"");
    }

    let (tx, rx) = mpsc::sync_channel(1);
    match requests.try_send(tx) {
        Ok(()) => {}
        Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
            return reply(&mut stream, "503 Service Unavailable", b"");
        }
    }
    match rx.recv_timeout(TIMEOUT) {
        Ok(Some(bytes)) => reply(&mut stream, "200 OK", &bytes),
        _ => reply(&mut stream, "503 Service Unavailable", b""),
    }
}

pub fn listen(address: SocketAddr) -> io::Result<Server<Request>> {
    let listener = TcpListener::bind(address)?;
    eprintln!("policy endpoint: http://{}/policy", listener.local_addr()?);
    if !address.ip().is_loopback() {
        eprintln!("warning: policy endpoint is unauthenticated");
    }
    let (tx, rx) = mpsc::sync_channel(8);
    let server = Server::new(&listener, rx)?;
    let state = server.state.clone();
    thread::spawn(move || {
        let mut id = 0u64;
        for stream in listener.incoming() {
            if state.stopped() { break; }
            let stream = match stream {
                Ok(stream) => stream,
                Err(error) => {
                    eprintln!("policy accept failed: {error}");
                    thread::sleep(Duration::from_millis(100));
                    continue;
                }
            };
            let Some(next) = id.checked_add(1) else { break };
            id = next;
            if !state.register(id, &stream, 8) { continue; }
            let (requests, state) = (tx.clone(), state.clone());
            thread::spawn(move || {
                if let Err(error) = serve(stream, &requests)
                    && !state.stopped()
                {
                    eprintln!("policy request {id} failed: {error}");
                }
                state.release(id);
            });
        }
    });
    Ok(server)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn download_and_invalid_path() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, rx) = mpsc::sync_channel(1);
        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (stream, _) = listener.accept().unwrap();
                serve(stream, &tx).unwrap();
            }
        });
        let owner = thread::spawn(move || {
            rx.recv().unwrap().send(Some(Arc::from(&b"snapshot"[..]))).unwrap();
        });
        for (path, status) in [("/policy", "200 OK"), ("/unknown", "404 Not Found")] {
            let mut client = TcpStream::connect(address).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            write!(client, "GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
            let mut bytes = String::new();
            client.read_to_string(&mut bytes).unwrap();
            assert!(bytes.starts_with(&format!("HTTP/1.1 {status}")));
            if path == "/policy" { assert!(bytes.ends_with("\r\n\r\nsnapshot")); }
        }
        owner.join().unwrap();
        server.join().unwrap();
    }
}
