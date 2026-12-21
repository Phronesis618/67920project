import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "project_work/v2"))

from capture_heals import healed


def test_a_heal_fills_every_pokemon_and_raises_at_least_one():
    assert healed([(9, 28, 12)], [(28, 28, 12)])
    assert healed([(9, 28, 12), (20, 20, 5)], [(28, 28, 12), (20, 20, 5)])


def test_partial_hp_gain_is_not_a_heal():
    assert not healed([(9, 28, 12)], [(20, 28, 12)])  # a Potion
    assert not healed([(9, 28, 12), (5, 20, 5)], [(28, 28, 12), (10, 20, 5)])


def test_level_up_full_party_change_or_no_gain_is_not_a_heal():
    assert not healed([(27, 28, 12)], [(30, 30, 13)])  # level-up raises max HP
    assert not healed([(28, 28, 12)], [(28, 28, 12)])  # already full
    assert not healed([(9, 28, 12)], [(28, 28, 12), (20, 20, 5)])  # a catch
    assert not healed([], [(28, 28, 12)])


def test_merging_banks_keeps_each_rows_saved_memory(tmp_path):
    import json

    from merge_banks import merge

    for name, rows in (("a", [{"file": "s1", "sha256": "1", "battle": 0, "map": 2}]),
                       ("b", [{"file": "s2", "sha256": "2", "battle": 0, "map": 58,
                               "lstm_file": "lstm-x.npz", "lstm_sha256": "x"}])):  # fmt: skip
        d = tmp_path / name
        d.mkdir()
        for r in rows:
            (d / r["file"]).write_bytes(b"state")
            if "lstm_file" in r:
                (d / r["lstm_file"]).write_bytes(b"memory")
        (d / "bank.json").write_text(json.dumps(rows))
        (d / "bank_manifest.json").write_text(json.dumps({"config_sha256": "c"}))
    merge([tmp_path / "a", tmp_path / "b"], tmp_path / "out")
    assert (tmp_path / "out" / "lstm-x.npz").read_bytes() == b"memory"
    assert len(json.loads((tmp_path / "out" / "bank.json").read_text())) == 2
