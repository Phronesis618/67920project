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


def test_runs_are_dealt_into_lanes_with_seeds_per_parent(tmp_path):
    campaign = build(tmp_path, "--train-seeds", "100", "200", "300", "--lanes", "4")
    names = sorted(p.name for p in campaign.iterdir())
    assert names == [f"queue-lane{k}" for k in range(4)] + ["queue-parents"]
    lanes = [
        json.loads((campaign / f"queue-lane{k}/queue.json").read_text())["jobs"] for k in range(4)
    ]
    trains = [[j["id"] for j in jobs if j["id"].startswith("train-")] for jobs in lanes]
    assert sorted(t for lane in trains for t in lane) == sorted(
        f"train-mixed-memory-s{p}-t{s + p}" for s in (100, 200, 300) for p in (0, 1)
    )
    assert [len(t) for t in trains] == [2, 2, 1, 1]
    assert trains[0] == ["train-mixed-memory-s0-t100", "train-mixed-memory-s0-t300"]
    jobs = lanes[1]
    train = jobs[0]["command"]
    value = {train[i]: train[i + 1] for i in range(2, len(train) - 1) if train[i].startswith("--")}
    assert value["--seed"] == "101" and value["--timesteps"] == "1048576"
    assert value["--antidote-cure"] == "5.0" and value["--overworld-loss"] == "10.0"
    assert value["--wild-win-hp-scale"] == "0.0" and value["--gamma"] == "0.9999"
    assert [j["needs"] for j in jobs[1:3]] == [[jobs[0]["id"]]] * 2
    parents = json.loads((campaign / "queue-parents/queue.json").read_text())["jobs"]
    assert {j["id"] for j in parents} == {
        f"{kind}-parent-memory-s{s}" for kind in ("route", "cures") for s in (0, 1)
    }


def test_hp_potential_is_passed_only_when_set(tmp_path):
    def train_args(campaign):
        jobs = json.loads((campaign / "queue-lane0/queue.json").read_text())["jobs"]
        return jobs[0]["command"]

    assert "--hp-potential" not in train_args(build(tmp_path / "a", "--lanes", "1"))
    command = train_args(build(tmp_path / "b", "--lanes", "1", "--hp-potential", "1"))
    assert command[command.index("--hp-potential") + 1] == "1.0"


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
