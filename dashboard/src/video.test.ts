import { expect, test } from "bun:test";
import { offer } from "./video";

test("the initial offer precedes Firefox's mDNS candidates and the end marker", async () => {
  const messages: unknown[] = [];
  const socket = {
    readyState: WebSocket.OPEN,
    send: (packet: string) => messages.push(JSON.parse(packet)),
  } as unknown as WebSocket;
  const host = "candidate:1 1 UDP 123 browser.local 12345 typ host";
  const peer = {
    addTransceiver() {},
    createOffer: async () => ({ type: "offer", sdp: "initial" }),
    iceGatheringState: "complete",
    localDescription: { type: "offer", sdp: "with gathered candidates" },
    setLocalDescription: async () => {
      const emit = (candidate: string | null) =>
        peer.onicecandidate!.call(peer, {
          candidate: candidate === null ? null : { candidate },
        } as RTCPeerConnectionIceEvent);
      emit(host);
      emit("");
      emit(null);
    },
  } as unknown as RTCPeerConnection;

  await offer(peer, socket);
  expect(messages).toEqual([
    { op: "offer", sdp: "initial" },
    { op: "candidate", candidate: host },
    { op: "candidate", candidate: null },
  ]);
});
