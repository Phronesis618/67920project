import json

import pytest

from scripts import build_battle_memory_queue, report_battle_memory


def test_queue_exports_then_trains_both_arms_in_dependency_order(tmp_path):
    root = tmp_path / "root"
    (root / "runs/campaign-route-replay-20261127/runs/ppo-tail-s0").mkdir(parents=True)
    queue = tmp_path / "campaign" / "queue.json"
    build_battle_memory_queue.main(
        [
            "--root", str(root),
            "--source", str(tmp_path / "src"),
            "--memory-source", str(tmp_path / "memsrc"),
            "--memory-campaign", str(tmp_path / "mem"),
            "--output", str(queue),
            "--python", "py",
            "--seeds", "0", "1",
        ]
    )  # fmt: skip
    jobs = json.loads(queue.read_text())["jobs"]
    seen = set()
    for job in jobs:  # the queue runner requires dependencies before dependants
        assert set(job.get("needs", [])) <= seen, job["id"]
        seen.add(job["id"])
    ids = [j["id"] for j in jobs]
    assert ids[0] == "build-bank" and ids[-1] == "report"
    for seed in (0, 1):
        export = next(j for j in jobs if j["id"] == f"export-s{seed}")
        assert export["command"][1] == str(tmp_path / "memsrc/scripts/export_memory_parent.py")
        frozen = next(j for j in jobs if j["id"] == f"train-frozen-s{seed}")["command"]
        unfrozen = next(j for j in jobs if j["id"] == f"train-unfrozen-s{seed}")["command"]
        assert "--freeze-memory" in frozen and "--freeze-memory" not in unfrozen
        assert "--aux-coef" not in frozen and "--aux-coef" not in unfrozen
        assert frozen[frozen.index("--parent") + 1].endswith(f"parents/memory-s{seed}")
    assert sum(i.startswith("route-") for i in ids) == 6
    bank = jobs[0]["command"]
    assert "--memory-consistent" in bank and "--screen-rom" in bank
    with pytest.raises(SystemExit):
        build_battle_memory_queue.main(
            ["--root", str(root), "--source", "s", "--memory-source", "m",
             "--memory-campaign", "c", "--output", str(queue), "--python", "py"]
        )  # fmt: skip


def episode(end, forest, wins, violations=()):
    return {
        "info": {
            "end_reason": end,
            "violation_reasons": list(violations),
            "milestones": {"reached_pewter": False, "beat_brock": False},
        },
        "forest_arrival": {"step": 1} if forest else None,
        "forest_trainers_beaten": wins,
        "battles": [{"type": 2}] * wins,
        "antidote_cures": [],
        "run_hooks": {"trainer_run_rejected_battle2": 2},
    }


def test_report_sums_arms_and_flags_missing_runs(tmp_path):
    for name, records in (
        ("frozen-s0", [episode("wipe", True, 1), episode("time_limit", False, 0)]),
        ("frozen-s1", [episode("rule_violation", True, 2, ["illegal_catch"])]),
    ):
        folder = tmp_path / "route" / name
        folder.mkdir(parents=True)
        summary = {"records": records, "finished_utc": "now"}
        (folder / "summary.json").write_text(json.dumps(summary))
    report_battle_memory.main([str(tmp_path)])
    frozen = json.loads((tmp_path / "report.json").read_text())["by_arm"]["frozen"]
    assert frozen["episodes"] == 3 and frozen["forest"] == 2 and frozen["trainer_wins"] == 3
    assert frozen["illegal_catches"] == 1 and frozen["trainer_run_rejected"] == 6
    (tmp_path / "route" / "unfrozen-s0").mkdir()
    with pytest.raises(SystemExit, match="unfrozen-s0"):
        report_battle_memory.main([str(tmp_path)])


def test_queue_reuses_parents_and_adds_entry_only_captures(tmp_path):
    root = tmp_path / "root"
    (root / "runs/campaign-route-replay-20261127/runs/ppo-tail-s0").mkdir(parents=True)
    queue = tmp_path / "campaign" / "queue.json"
    old = tmp_path / "old-campaign"
    build_battle_memory_queue.main(
        [
            "--root", str(root),
            "--source", str(tmp_path / "src"),
            "--reuse-parents", str(old),
            "--captures", str(tmp_path / "caps"),
            "--output", str(queue),
            "--python", "py",
            "--seeds", "0",
        ]
    )  # fmt: skip
    jobs = json.loads(queue.read_text())["jobs"]
    ids = [j["id"] for j in jobs]
    assert not any(i.startswith(("export-", "route-parent")) for i in ids)
    bank = jobs[0]["command"]
    assert bank[bank.index("--battle-captures") + 1] == str(tmp_path / "caps")
    assert "--entry-only" in bank and bank[bank.index("--capture-per-group") + 1] == "128"
    train = next(j for j in jobs if j["id"] == "train-frozen-s0")
    assert train["needs"] == ["build-bank"]
    assert train["command"][train["command"].index("--parent") + 1] == str(
        old / "parents/memory-s0"
    )


def test_queue_aux_arm_reuses_a_built_bank(tmp_path):
    root = tmp_path / "root"
    (root / "runs/campaign-route-replay-20261127/runs/ppo-tail-s0").mkdir(parents=True)
    queue = tmp_path / "campaign" / "queue.json"
    bank = tmp_path / "old/bank"
    build_battle_memory_queue.main(
        [
            "--root", str(root),
            "--source", str(tmp_path / "src"),
            "--reuse-parents", str(tmp_path / "old"),
            "--bank", str(bank),
            "--arms", "aux",
            "--output", str(queue),
            "--python", "py",
        ]
    )  # fmt: skip
    jobs = json.loads(queue.read_text())["jobs"]
    ids = [j["id"] for j in jobs]
    assert ids == [
        "train-aux-s0", "route-aux-s0", "train-aux-s1", "route-aux-s1",
        "train-aux-s2", "route-aux-s2", "report",
    ]  # fmt: skip
    train = jobs[0]
    assert train["needs"] == []
    command = train["command"]
    assert command[command.index("--bank") + 1] == str(bank)
    assert command[command.index("--aux-coef") + 1] == "0.1"
    assert "--freeze-memory" not in command


def test_wild_win_arms_set_the_wild_win_share(tmp_path):
    root = tmp_path / "root"
    (root / "runs/campaign-route-replay-20261127/runs/ppo-tail-s0").mkdir(parents=True)
    queue = tmp_path / "campaign" / "queue.json"
    build_battle_memory_queue.main(
        [
            "--root", str(root),
            "--source", str(tmp_path / "src"),
            "--reuse-parents", str(tmp_path / "old"),
            "--bank", str(tmp_path / "old/bank"),
            "--arms", "trainerwin", "wildlow",
            "--seeds", "0",
            "--output", str(queue),
            "--python", "py",
        ]
    )  # fmt: skip
    jobs = {j["id"]: j["command"] for j in json.loads(queue.read_text())["jobs"]}
    for arm, share in (("trainerwin", "0.0"), ("wildlow", "0.15")):
        command = jobs[f"train-{arm}-s0"]
        assert command[command.index("--wild-win-hp-scale") + 1] == share
        assert "--freeze-memory" not in command and "--aux-coef" not in command
    assert "--wild-win-hp-scale" not in jobs.get("train-unfrozen-s0", [])


def test_gamma_arms_lower_discounting_and_one_adds_the_auxiliary_loss(tmp_path):
    root = tmp_path / "root"
    (root / "runs/campaign-route-replay-20261127/runs/ppo-tail-s0").mkdir(parents=True)
    queue = tmp_path / "campaign" / "queue.json"
    build_battle_memory_queue.main(
        [
            "--root", str(root),
            "--source", str(tmp_path / "src"),
            "--reuse-parents", str(tmp_path / "old"),
            "--bank", str(tmp_path / "old/bank"),
            "--arms", "twgamma", "twauxgamma",
            "--seeds", "0",
            "--output", str(queue),
            "--python", "py",
        ]
    )  # fmt: skip
    jobs = {j["id"]: j["command"] for j in json.loads(queue.read_text())["jobs"]}
    for arm in ("twgamma", "twauxgamma"):
        command = jobs[f"train-{arm}-s0"]
        assert command[command.index("--gamma") + 1] == "0.9999"
        assert command[command.index("--wild-win-hp-scale") + 1] == "0.0"
    assert "--aux-coef" not in jobs["train-twgamma-s0"]
    assert jobs["train-twauxgamma-s0"][jobs["train-twauxgamma-s0"].index("--aux-coef") + 1] == "0.1"


def test_level_arm_is_twgamma_plus_the_level_reward(tmp_path):
    root = tmp_path / "root"
    (root / "runs/campaign-route-replay-20261127/runs/ppo-tail-s0").mkdir(parents=True)
    queue = tmp_path / "campaign" / "queue.json"
    build_battle_memory_queue.main(
        [
            "--root", str(root),
            "--source", str(tmp_path / "src"),
            "--reuse-parents", str(tmp_path / "old"),
            "--bank", str(tmp_path / "old/bank"),
            "--arms", "twgamma", "twlevel",
            "--seeds", "0",
            "--output", str(queue),
            "--python", "py",
        ]
    )  # fmt: skip
    jobs = {j["id"]: j["command"] for j in json.loads(queue.read_text())["jobs"]}
    twgamma, twlevel = jobs["train-twgamma-s0"], jobs["train-twlevel-s0"]
    assert twlevel[twlevel.index("--level") + 1] == "1.0"
    assert "--level" not in twgamma and "--aux-coef" not in twlevel
    strip = [a for a in twlevel if a not in ("--level", "1.0")]
    assert strip == [a.replace("twgamma-s0", "twlevel-s0") for a in twgamma]
