//! TCP experience transport v2. Only the trainer thread mutates replay.
use std::io::{self, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{
    Arc,
    mpsc::{self, SyncSender},
};
use std::thread;
use crate::{Server, Wake};

const MAGIC: &[u8] = b"ZKEX\x02";
const MAX_OBSERVATION_BYTES: usize = 1024 * 1024;
const QUEUE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone)]
struct Leaf {
    offset: usize,
    bytes: usize,
    dtype: u8,
}

#[derive(Clone)]
pub struct Schema {
    header: Vec<u8>,
    obs_bytes: usize,
    leaves: Vec<Leaf>,
    num_actions: u32,
}

// Schema grammar: Box = 0,dtype:u8,rank:u8,dimensions:u32[];
// Dict = 1,count:u16,(key_len:u16,key_utf8,child)*;
// Tuple = 2,count:u16,child*. All integers little-endian.
// Dtype codes match Python observation.DTYPES. No environment identifier.
fn parse_node(input: &mut &[u8], leaves: &mut Vec<Leaf>, total: &mut usize,
              depth: usize) -> io::Result<()> {
    fn take<'a>(input: &mut &'a [u8], n: usize) -> io::Result<&'a [u8]> {
        if input.len() < n { return Err(bad("truncated observation schema")); }
        let (head, tail) = input.split_at(n);
        *input = tail;
        Ok(head)
    }
    fn u16(input: &mut &[u8]) -> io::Result<usize> {
        Ok(u16::from_le_bytes(take(input, 2)?.try_into().unwrap()) as usize)
    }
    if depth > 64 { return Err(bad("observation tree too deep")); }
    match take(input, 1)?[0] {
        0 => {
            let dtype = take(input, 1)?[0];
            let width = match dtype {
                0..=2 => 1usize,
                3 | 4 | 7 => 2,
                5 | 6 | 8 => 4,
                9..=11 => 8,
                _ => return Err(bad("unsupported observation dtype")),
            };
            let rank = take(input, 1)?[0];
            let mut size = width;
            for _ in 0..rank {
                let d = u32::from_le_bytes(take(input, 4)?.try_into().unwrap()) as usize;
                size = size.checked_mul(d).ok_or_else(|| bad("observation size overflow"))?;
            }
            let end = total.checked_add(size).ok_or_else(|| bad("observation size overflow"))?;
            if size == 0 || end > MAX_OBSERVATION_BYTES {
                return Err(bad("invalid observation size"));
            }
            leaves.push(Leaf { offset: *total, bytes: size, dtype });
            *total = end;
        }
        kind @ (1 | 2) => {
            let count = u16(input)?;
            if count == 0 { return Err(bad("empty observation container")); }
            let mut previous: Option<&[u8]> = None;
            for _ in 0..count {
                if kind == 1 {
                    let len = u16(input)?;
                    let key = take(input, len)?;
                    if std::str::from_utf8(key).is_err() || previous.is_some_and(|p| p >= key) {
                        return Err(bad("invalid or unsorted observation keys"));
                    }
                    previous = Some(key);
                }
                parse_node(input, leaves, total, depth + 1)?;
            }
        }
        _ => return Err(bad("invalid observation schema tag")),
    }
    Ok(())
}

impl Schema {
    pub fn new(layout: &[u8], num_actions: u32) -> io::Result<Self> {
        if layout.is_empty() || layout.len() > MAX_OBSERVATION_BYTES
            || num_actions == 0 || num_actions > i32::MAX as u32 {
            return Err(bad("unsupported experience schema"));
        }
        let mut input = layout;
        let mut leaves = Vec::new();
        let mut obs_bytes = 0;
        parse_node(&mut input, &mut leaves, &mut obs_bytes, 0)?;
        if !input.is_empty() || obs_bytes == 0 {
            return Err(bad("invalid observation schema"));
        }
        let mut header = MAGIC.to_vec();
        header.extend_from_slice(&(layout.len() as u32).to_le_bytes());
        header.extend_from_slice(layout);
        header.extend_from_slice(&num_actions.to_le_bytes());
        Ok(Self { header, obs_bytes, leaves, num_actions })
    }

    fn valid_observation(&self, observation: &[u8]) -> bool {
        self.leaves.iter().all(|leaf| {
            let bytes = &observation[leaf.offset..leaf.offset + leaf.bytes];
            match leaf.dtype {
                0 => bytes.iter().all(|&b| b <= 1),
                7 => bytes.chunks_exact(2).all(|x|
                    u16::from_le_bytes(x.try_into().unwrap()) & 0x7c00 != 0x7c00),
                8 => bytes.chunks_exact(4).all(|x| f32::from_le_bytes(x.try_into().unwrap()).is_finite()),
                9 => bytes.chunks_exact(8).all(|x| f64::from_le_bytes(x.try_into().unwrap()).is_finite()),
                _ => true,
            }
        })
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
        if !self.valid_observation(&observation) {
            return Err(bad("invalid observation payload"));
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
    assert!(0 < head_limit);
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
            let stream = match stream {
                Ok(stream) => stream,
                Err(error) => {
                    eprintln!("experience accept failed: {error}");
                    thread::sleep(std::time::Duration::from_millis(100));
                    continue;
                }
            };
            let Some(next) = id.checked_add(1) else { break };
            id = next;
            if !state.register(id, &stream, head_limit) { continue; }
            let (tx, schema, wake) = (tx.clone(), schema.clone(), wake.clone());
            let worker_state = state.clone();
            if let Err(error) = thread::Builder::new().spawn(move || {
                if let Err(e) = serve(stream, id, &schema, &tx, &wake)
                    && !worker_state.stopped()
                {
                    eprintln!("experience stream {id}: {e}");
                }
                // A close follows all accepted messages on this connection.
                let _ = tx.send(Event::Closed(id));
                wake.notify();
                worker_state.release(id);
            }) {
                // No worker started, so this connection never created a replay head.
                state.release(id);
                eprintln!("cannot start experience stream {id}: {error}");
            }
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
        let schema = Schema::new(&[0, 8, 1, 2, 0, 0, 0], 3).unwrap();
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
    fn mixed_dtype_schema_and_validation() {
        // Tuple(uint8[3], float32 scalar), no padding or alignment bytes.
        let schema = Schema::new(&[2, 2, 0, 0, 1, 1, 3, 0, 0, 0, 0, 8, 0], 2).unwrap();
        assert_eq!(schema.obs_bytes, 7);
        let mut payload = vec![255, 0, 127];
        payload.extend_from_slice(&1f32.to_le_bytes());
        assert!(schema.valid_observation(&payload));
        payload[3..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(!schema.valid_observation(&payload));
        assert!(Schema::new(&[0, 99, 0], 2).is_err());
    }

    #[test]
    fn experience_connections_follow_the_replay_head_limit() {
        use std::time::Duration;

        let schema = Schema::new(&[0, 8, 1, 1, 0, 0, 0], 2).unwrap();
        let expected = schema.header.clone();
        let (_reader, wake) = Wake::pair().unwrap();
        let server = listen("127.0.0.1:0".parse().unwrap(), schema, 33, wake).unwrap();
        let timeout = Duration::from_secs(5);
        let connect = || {
            let client = TcpStream::connect(server.address()).unwrap();
            client.set_read_timeout(Some(timeout)).unwrap();
            client
        };

        // Keep 32 collector streams open while the player sends a transition.
        let mut clients = Vec::new();
        for _ in 0..33 {
            let mut client = connect();
            let mut header = vec![0; expected.len()];
            client.read_exact(&mut header).unwrap();
            assert_eq!(header, expected);
            client.write_all(&[1]).unwrap();
            clients.push(client);
        }
        assert_eq!(connect().read(&mut [0]).unwrap(), 0);

        let mut player = clients.pop().unwrap();
        player.write_all(&1f32.to_le_bytes()).unwrap();
        player.write_all(&[0]).unwrap();
        player.write_all(&2f32.to_le_bytes()).unwrap();
        player.write_all(&[3]).unwrap();
        player.write_all(&1i32.to_le_bytes()).unwrap();
        player.write_all(&(-1f32).to_le_bytes()).unwrap();
        drop(player);

        let next = || server.receiver.recv_timeout(timeout).unwrap();
        assert!(matches!(next(), Event::Message(33, Frame { edge: 0, .. })));
        assert!(matches!(next(), Event::Message(33, Frame { edge: 3, action: 1, .. })));
        assert!(matches!(next(), Event::Closed(33)));
    }
}
