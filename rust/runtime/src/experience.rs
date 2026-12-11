//! TCP experience transport v1. Only the trainer thread mutates replay.
use std::io::{self, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{
    Arc,
    mpsc::{self, SyncSender},
};
use std::thread;
use crate::{Server, Wake};

const MAGIC: &[u8] = b"ZKEX\x01";
const MAX_CONNECTIONS: usize = 32;
const MAX_OBSERVATION_BYTES: usize = 1024 * 1024;
const QUEUE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone)]
pub struct Schema {
    header: Vec<u8>,
    obs_bytes: usize,
    num_actions: u32,
}

impl Schema {
    pub fn new(env: &str, shape: &[usize], num_actions: u32) -> io::Result<Self> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "unsupported experience schema");
        let elements = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(invalid)?;
        let obs_bytes = elements.checked_mul(4).ok_or_else(invalid)?;
        if obs_bytes == 0 || obs_bytes > MAX_OBSERVATION_BYTES
            || shape.len() > u8::MAX as usize || env.len() > u16::MAX as usize
            || num_actions == 0 || num_actions > i32::MAX as u32
        {
            return Err(invalid());
        }
        let mut header = MAGIC.to_vec();
        header.extend_from_slice(&(env.len() as u16).to_le_bytes());
        header.extend_from_slice(env.as_bytes());
        header.push(shape.len() as u8);
        for &d in shape {
            header.extend_from_slice(&(d as u32).to_le_bytes());
        }
        header.extend_from_slice(&num_actions.to_le_bytes());
        Ok(Self { header, obs_bytes, num_actions })
    }

    fn read_frame(&self, input: &mut impl Read, first: bool) -> io::Result<Option<Frame>> {
        let mut observation = vec![0; self.obs_bytes];
        // EOF between messages is normal. EOF inside a message is not.
        loop {
            match input.read(&mut observation[..1]) {
                Ok(0) => return Ok(None),
                Ok(_) => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        input.read_exact(&mut observation[1..])?;
        if observation.chunks_exact(4).any(|x| !f32::from_le_bytes(x.try_into().unwrap()).is_finite()) {
            return Err(bad("nonfinite observation"));
        }
        let mut edge = [0];
        input.read_exact(&mut edge)?;
        let (action, reward) = match edge[0] {
            0 => (0, 0.0),
            2 | 3 if !first => {
                let mut payload = [0; 8];
                input.read_exact(&mut payload)?;
                let action = i32::from_le_bytes(payload[..4].try_into().unwrap());
                let reward = f32::from_le_bytes(payload[4..].try_into().unwrap());
                if action < 0 || action as u32 >= self.num_actions || !reward.is_finite() {
                    return Err(bad("invalid action or reward"));
                }
                (action, reward)
            }
            _ => return Err(bad("invalid edge or first message is not Unlink")),
        };
        Ok(Some(Frame { observation, edge: edge[0], action, reward }))
    }
}

fn bad(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub struct Frame {
    pub observation: Vec<u8>,
    pub edge: u8,
    pub action: i32,
    pub reward: f32,
}

pub enum Event {
    Message(u64, Frame),
    Closed(u64),
}

fn serve(mut stream: TcpStream, id: u64, schema: &Schema, tx: &SyncSender<Event>, wake: &Wake) -> io::Result<()> {
    stream.write_all(&schema.header)?;
    let mut input = BufReader::new(stream);
    // The client must confirm that it accepts this exact version/schema.
    let mut ack = [0];
    input.read_exact(&mut ack)?;
    if ack != [1] {
        return Err(bad("schema rejected"));
    }
    let mut first = true;
    while let Some(frame) = schema.read_frame(&mut input, first)? {
        tx.send(Event::Message(id, frame)).map_err(|_| bad("trainer stopped"))?;
        wake.notify();
        first = false;
    }
    Ok(())
}

pub fn listen(address: SocketAddr, schema: Schema, head_limit: usize, wake: Arc<Wake>) -> io::Result<Server<Event>> {
    let max_connections = MAX_CONNECTIONS.min(head_limit);
    assert!(max_connections > 0);
    let listener = TcpListener::bind(address)?;
    eprintln!("experience listener: {}", listener.local_addr()?);
    if !address.ip().is_loopback() {
        eprintln!("warning: experience transport is unauthenticated");
    }
    // Backpressure in messages, with a byte-derived bound. Per-connection
    // parsing buffers and active connections are bounded separately.
    let (tx, rx) = mpsc::sync_channel((QUEUE_BYTES / (schema.obs_bytes + 9)).clamp(1, 256));
    let server = Server::new(&listener, rx)?;
    let state = server.state.clone();
    thread::spawn(move || {
        let mut id = 0u64;
        for stream in listener.incoming() {
            if state.stopped() { break; }
            let Ok(stream) = stream else { continue };
            let Some(next) = id.checked_add(1) else { break };
            id = next;
            if !state.register(id, &stream, max_connections) { continue; }
            let (tx, schema, state, wake) = (tx.clone(), schema.clone(), state.clone(), wake.clone());
            thread::spawn(move || {
                if let Err(e) = serve(stream, id, &schema, &tx, &wake) {
                    if !state.stopped() { eprintln!("experience stream {id}: {e}"); }
                }
                // A close follows all accepted messages on this connection.
                let _ = tx.send(Event::Closed(id));
                wake.notify();
                state.release(id);
            });
        }
    });
    Ok(server)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn framing_and_validation() {
        let schema = Schema::new("env", &[2], 3).unwrap();
        let mut bytes = vec![];
        bytes.extend_from_slice(&1f32.to_le_bytes());
        bytes.extend_from_slice(&2f32.to_le_bytes());
        bytes.push(0);
        bytes.extend_from_slice(&3f32.to_le_bytes());
        bytes.extend_from_slice(&4f32.to_le_bytes());
        bytes.push(2);
        bytes.extend_from_slice(&2i32.to_le_bytes());
        bytes.extend_from_slice(&(-5f32).to_le_bytes());
        let mut input = Cursor::new(&bytes);
        assert_eq!(schema.read_frame(&mut input, true).unwrap().unwrap().edge, 0);
        let frame = schema.read_frame(&mut input, false).unwrap().unwrap();
        assert_eq!((frame.edge, frame.action, frame.reward), (2, 2, -5.0));
        assert!(schema.read_frame(&mut input, false).unwrap().is_none());
        assert!(schema.read_frame(&mut Cursor::new(&bytes[9..]), true).is_err());
        assert!(schema.read_frame(&mut Cursor::new(&bytes[9..bytes.len()-1]), false).is_err());
        let mut invalid = bytes[9..].to_vec();
        invalid[9..13].copy_from_slice(&3i32.to_le_bytes());
        assert!(schema.read_frame(&mut Cursor::new(invalid), false).is_err());
    }

    #[test]
    fn real_tcp_connection_and_close() {
        let schema = Schema::new("env", &[1], 2).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, rx) = mpsc::sync_channel(2);
        let expected = schema.header.clone();
        let (_reader, wake) = Wake::pair().unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            serve(stream, 1, &schema, &tx, &wake).unwrap();
            tx.send(Event::Closed(1)).unwrap();
        });
        let mut client = TcpStream::connect(address).unwrap();
        let mut header = vec![0; expected.len()];
        client.read_exact(&mut header).unwrap();
        assert_eq!(header, expected);
        client.write_all(&[1]).unwrap();
        client.write_all(&1f32.to_le_bytes()).unwrap();
        client.write_all(&[0]).unwrap();
        drop(client);
        assert!(matches!(rx.recv().unwrap(), Event::Message(1, _)));
        assert!(matches!(rx.recv().unwrap(), Event::Closed(1)));
        server.join().unwrap();
    }
}
