import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from attach_lstm_states import has_trace, without_memory


def test_rows_with_a_recorded_trace_get_memory_whatever_their_start_type():
    area = {"battle": 0, "source_trace": "t", "episode": 1, "original_step": 9}
    wild = {"battle": 1, "source_dir": "t", "episode": 1, "original_step": 9}  # capture_battles
    failure = {"battle": 1, "source_file": "worker-7/failure.pkl.gz", "original_step": 9}
    assert has_trace(area) and has_trace(wild) and not has_trace(failure)


def test_memory_from_an_earlier_attach_is_dropped():
    row = {"file": "a.pkl.gz", "lstm_file": "lstm-x.npz", "lstm_sha256": "x", "lstm_model_sha256": "m"}
    assert without_memory(row) == {"file": "a.pkl.gz"}
    assert without_memory({"file": "b"}) == {"file": "b"}
