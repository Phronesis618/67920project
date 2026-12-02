import json

from scripts import build_mixed_queue, merge_banks


def build(tmp_path, *extra):
    campaign = tmp_path / "campaign"
    build_mixed_queue.main(
        [
            "--root", str(tmp_path / "root"),
            "--source", str(tmp_path / "src"),
            "--campaign", str(campaign),
            "--bank", "bank", "--multi-bank", "multi", "--poison-bank", "poison",
            "--suite", "suite.json",
            "--parents", str(tmp_path / "memory-s0"), str(tmp_path / "memory-s1"),
            "--python", "py",
            *extra,
        ]
    )  # fmt: skip
    return campaign


def test_each_run_gets_its_own_queue_with_seeds_per_parent(tmp_path):
    campaign = build(tmp_path)
    names = sorted(p.name for p in campaign.iterdir())
    assert names == [
        "queue-mixed-memory-s0-t100",
        "queue-mixed-memory-s0-t200",
        "queue-mixed-memory-s1-t101",
        "queue-mixed-memory-s1-t201",
        "queue-parents",
    ]
    jobs = json.loads((campaign / "queue-mixed-memory-s1-t201/queue.json").read_text())["jobs"]
    train = jobs[0]["command"]
    value = {train[i]: train[i + 1] for i in range(2, len(train) - 1) if train[i].startswith("--")}
    assert value["--seed"] == "201" and value["--poison-share"] == "0.2"
    assert value["--antidote-cure"] == "5.0" and value["--overworld-loss"] == "10.0"
    assert value["--wild-win-hp-scale"] == "0.0" and value["--gamma"] == "0.9999"
    assert [j["needs"] for j in jobs[1:]] == [[jobs[0]["id"]]] * 2
    parents = json.loads((campaign / "queue-parents/queue.json").read_text())["jobs"]
    assert {j["id"] for j in parents} == {
        f"{kind}-parent-memory-s{s}" for kind in ("route", "cures") for s in (0, 1)
    }


def test_one_seed_per_parent_is_refused(tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        build(tmp_path, "--train-seeds", "100")


def test_merge_banks_dedupes_and_requires_one_config(tmp_path):
    for name, rows, sha in (("a", ["x", "y"], "c1"), ("b", ["y", "z"], "c1"), ("c", ["w"], "c2")):
        d = tmp_path / name
        d.mkdir()
        for r in rows:
            (d / f"{r}.pkl.gz").write_bytes(r.encode())
        bank = [{"file": f"{r}.pkl.gz", "sha256": r, "battle": 0, "map": 51} for r in rows]
        (d / "bank.json").write_text(json.dumps(bank))
        (d / "bank_manifest.json").write_text(json.dumps({"config_sha256": sha}))
    manifest = merge_banks.merge([tmp_path / "a", tmp_path / "b"], tmp_path / "ab")
    assert manifest["rows"] == 3 and manifest["config_sha256"] == "c1"
    assert (tmp_path / "ab/z.pkl.gz").read_bytes() == b"z"
    import pytest

    with pytest.raises(SystemExit):
        merge_banks.merge([tmp_path / "a", tmp_path / "c"], tmp_path / "ac")
