"""Send a portable replay archive into a running trainer over TCP."""

import numpy as np
from pydantic.dataclasses import dataclass

from zoorkhaneh import replay_io
from zoorkhaneh.collectors.stream import ExperienceStream, archive_messages
from zoorkhaneh.config import CONFIG, parse_config


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class SendConfig:
    archive: str
    address: str = "127.0.0.1:8081"


def main() -> None:
    args = parse_config(SendConfig)
    with np.load(args.archive, allow_pickle=False) as data:
        env = str(data["env_id"].item())
    batch = replay_io.load(args.archive, env)
    if batch.act.ndim != 1:
        raise ValueError("experience protocol v1 supports discrete actions only")
    host, port = args.address.rsplit(":", 1)
    with ExperienceStream((host.strip("[]"), int(port)), env, batch.obs.shape[1:]) as stream:
        for message in archive_messages(batch):
            stream.send(message)
    print(f"Sent {len(batch.reward)} transitions; inspect trainer_status for applied replay size.")


if __name__ == "__main__":
    main()
