from scripts import train as cli
from tests.settings import make_config


def test_cuda_defaults_preserve_user_flags(monkeypatch):
    monkeypatch.setattr(cli.Path, "exists", lambda _: True)
    monkeypatch.setattr(cli.sys, "argv", ["zoorkhaneh"])
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=0")
    cli.configure_xla()
    assert cli.os.environ["XLA_FLAGS"] == (
        "--xla_gpu_autotune_level=0 --xla_gpu_enable_command_buffer=+WHILE"
    )
    cli.configure_xla()
    assert cli.os.environ["XLA_FLAGS"].count("+WHILE") == 1
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_enable_command_buffer=-WHILE")
    cli.configure_xla()
    assert cli.os.environ["XLA_FLAGS"].endswith("=-WHILE")


def test_cpu_and_non_cuda_do_not_change_flags(monkeypatch):
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    monkeypatch.setattr(cli.Path, "exists", lambda _: True)
    monkeypatch.setattr(cli.sys, "argv", ["zoorkhaneh", "--device", "cpu"])
    cli.configure_xla()
    assert "XLA_FLAGS" not in cli.os.environ
    monkeypatch.setattr(cli.sys, "argv", ["zoorkhaneh"])
    monkeypatch.setattr(cli.Path, "exists", lambda _: False)
    cli.configure_xla()
    assert "XLA_FLAGS" not in cli.os.environ


def test_explicit_update_chunk():
    assert make_config(update_chunk=17).update_chunk == 17
