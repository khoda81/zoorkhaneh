from zoorkhaneh.train import parser, train


def test_async_cpu_smoke():
    args = parser().parse_args(["--device", "cpu", "--envs", "2",
                                "--steps", "64", "--capacity", "128",
                                "--batch-size", "8", "--warmup", "8",
                                "--collect-chunk", "4", "--update-chunk", "2",
                                "--hidden", "8", "8", "--eval-episodes", "0"])
    records = []
    result = train(args, records.append)
    assert result["env_steps"] == 64
    assert result["updates"] > 0
    assert result["replay_size"] > 0
