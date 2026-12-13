/** Negotiate a single receive-only media track over the existing control socket. */
export async function offer(peer: RTCPeerConnection, socket: WebSocket) {
  peer.addTransceiver("video", { direction: "recvonly" });
  await peer.setLocalDescription(await peer.createOffer());
  if (peer.iceGatheringState !== "complete") {
    await new Promise<void>((resolve) => {
      peer.onicegatheringstatechange = () => {
        if (peer.iceGatheringState === "complete") resolve();
      };
    });
  }
  if (socket.readyState === WebSocket.OPEN)
    socket.send(JSON.stringify({ op: "offer", sdp: peer.localDescription!.sdp }));
}
