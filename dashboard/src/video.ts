/** Negotiate a single receive-only media track over the existing control socket. */
export async function offer(peer: RTCPeerConnection, socket: WebSocket) {
  peer.addTransceiver("video", { direction: "recvonly" });
  const description = await peer.createOffer();
  if (socket.readyState !== WebSocket.OPEN) return;

  // Send the original offer before gathering. Firefox can expose only mDNS
  // names. If Python can't resolve them, it still needs to advertise its own
  // addresses so the browser can initiate connectivity checks.
  socket.send(JSON.stringify({ op: "offer", sdp: description.sdp }));
  peer.onicecandidate = ({ candidate }) => {
    // An empty string ends one generation. Null ends gathering for all tracks.
    if (socket.readyState !== WebSocket.OPEN || candidate?.candidate === "") return;
    socket.send(JSON.stringify({ op: "candidate", candidate: candidate?.candidate ?? null }));
  };
  await peer.setLocalDescription(description);
}
