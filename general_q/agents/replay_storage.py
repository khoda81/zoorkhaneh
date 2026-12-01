"""Storage adapter for the existing Torch encoders.

The topology lives in ReplayIndex; a backend only needs write, gather and to.
"""

import torch

from general_q.encoders import DictEncoder, auto_encoder


class TorchReplayStorage:
    def __init__(self, space, capacity, device):
        self.encoder = DictEncoder(space, subencoder=auto_encoder, embed_dim=None).to(device)
        example = self.encoder.prepare(space.sample())
        # Allocate uninitialized payloads; the index prevents reading unwritten records.
        self.storage = example.transformed(
            lambda t: torch.empty((capacity, *t.shape), dtype=t.dtype, device=t.device)
        )
        self._staging = []

    @property
    def device(self):
        return self.encoder.device

    def write(self, indices, values):
        if not isinstance(indices, int):
            indices = self._indices(indices)
        self.storage[indices] = self.encoder.prepare(values)

    def _indices(self, indices):
        cpu = torch.from_numpy(indices)
        if self.device.type != "cuda":
            return cpu
        # Reuse pinned buffers only after the asynchronous copy completes.
        # If both buffers are busy, grow to a small bounded pool; otherwise
        # wait for the oldest transfer, never overwrite in-flight memory.
        stream = torch.cuda.current_stream(self.device)
        for i, (host, event) in enumerate(self._staging):
            if event.query():
                break
        else:
            if len(self._staging) < 3:
                i = len(self._staging)
                host = None
                event = torch.cuda.Event()
                self._staging.append((host, event))
            else:
                i = 0
                host, event = self._staging[i]
                event.synchronize()
        if host is None or host.shape != cpu.shape:
            host = torch.empty_like(cpu, pin_memory=True)
        host.copy_(cpu)
        result = host.to(self.device, non_blocking=True)
        event.record(stream)
        self._staging[i] = (host, event)
        return result

    def gather(self, indices):
        source, destination = self._indices(indices).unbind(0)
        sample = self.storage[destination]
        sample.map["observation"] = self.storage.map["new_observation"][source]
        return sample

    def to(self, device):
        for _, event in self._staging:
            event.synchronize()
        self._staging.clear()
        self.storage = self.storage.transformed(lambda tensor: tensor.to(device))
        self.encoder.to(device)

    def __getstate__(self):
        # CUDA events and staging buffers are transient, not replay data.
        state = self.__dict__.copy()
        state["_staging"] = []
        return state
