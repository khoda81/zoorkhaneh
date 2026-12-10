from scripts.dashboard import History, decode_status


def test_status_history_rate_duplicate_and_restart():
    def row(n, stamp, loss):
        return decode_status([{"rows": [[100, n, n, 20, loss, stamp]]}])
    history = History()
    history.add_status(row(10, "a", {"some": 0.1}), now=1)
    history.add_status(row(10, "a", {"some": 0.1}), now=2)
    history.add_status(row(30, "b", {"none": []}), now=3)
    state = history.read()
    assert len(state["status"]) == 2
    assert state["status"][-1]["updates_per_s"] == 10
    assert state["status"][-1]["elapsed"] == 2
    assert state["status"][-1]["loss"] is None
    history.add_status(row(0, "c", None), now=4)
    state = history.read()
    assert len(state["status"]) == 1
    assert state["generation"] == 1
    assert state["status"][0]["updates_per_s"] is None
    assert state["status"][0]["elapsed"] == 0
