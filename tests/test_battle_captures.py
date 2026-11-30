import gzip
import hashlib
import json

import pytest
from battle_training import ENEMY_HP, ENEMY_MAX_HP, ENEMY_SPECIES, snapshot_config_sha
from failure_restart import restore
from red_gym_env_v2_nuzlocke import RedGymEnv
from test_battle_training import fake_blob, write_run

from scripts import build_battle_bank, capture_battles

BUTTONS = capture_battles.BUTTONS


def enter(p):
    p.memory[0xD057] = 2
    p.memory[ENEMY_SPECIES] = 3
    p.memory[ENEMY_HP : ENEMY_HP + 2] = (20).to_bytes(2, "big")
    p.memory[ENEMY_MAX_HP : ENEMY_MAX_HP + 2] = (20).to_bytes(2, "big")


def knock_out_and_leave(p):
    p.memory[ENEMY_HP : ENEMY_HP + 2] = bytes(2)
    p.memory[0xD057] = 0


# Action i applies its edit at its last frame: battle 1 spans actions 1-4 and is won;
# battle 2 starts at action 6 and is still running when the time limit (10) ends it.
EDITS = {1: enter, 5: knock_out_and_leave, 6: enter}


def scripted_env(cfg, edits=EDITS):
    env = RedGymEnv(cfg)
    env.pyboy.transitions = {24 * (i + 1): f for i, f in edits.items()}
    return env


def record(env, directory, actions):
    directory.mkdir()
    env.reset(seed=7)
    rows = []
    for step, action in enumerate(actions):
        _, reward, terminated, truncated, info = env.step(action)
        rows.append(
            {
                "step": step,
                "action": BUTTONS[action],
                "position": list(env.get_game_coords()),
                "battle": env.read_m(0xD057),
                "reward": reward,
            }
        )
        if terminated or truncated:
            break
    with gzip.open(directory / "episode-00-actions.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    summary = {"config": {}, "records": [{"evaluation_seed": 7, "end_reason": info["end_reason"]}]}
    (directory / "summary.json").write_text(json.dumps(summary))
    return rows


def test_captures_every_trainer_battle_with_its_outcome(snapshot_pyboy, config, tmp_path):
    cfg = dict(config, max_steps=10)
    source = scripted_env(cfg)
    try:
        trace = record(source, tmp_path / "diag", [4] * 10)
    finally:
        source.close()
    assert trace[-1]["step"] == 9
    out = tmp_path / "captures"
    out.mkdir()
    env = scripted_env(cfg)
    try:
        rows = capture_battles.capture_episodes(env, tmp_path / "diag", out, stride=2)
        by_battle = [[r for r in rows if r["battle_start_step"] == s] for s in (1, 6)]
        won, stalled = by_battle
        assert [(r["anchor"], r["original_step"]) for r in won] == [
            ("battle_entry", 1),
            ("mid_battle", 3),
        ]
        assert {r["outcome"] for r in won} == {"won"} and won[0]["battle_length"] == 4
        assert [r["original_step"] for r in stalled] == [6, 8]
        assert {r["outcome"] for r in stalled} == {"stalled"}
        assert all(
            r["mode"] == ("transition" if r["anchor"] == "battle_entry" else "tail") for r in rows
        )
        for r in rows:
            blob = (out / r["file"]).read_bytes()
            assert hashlib.sha256(blob).hexdigest() == r["sha256"]
            restore(env, blob)
            assert env.read_m(0xD057) == 2 and env.step_count == r["original_step"] + 1
    finally:
        env.close()


def wild(p):
    enter(p)
    p.memory[0xD057] = 1


def catch_and_leave(p):
    p.memory[0xD163] = 2
    p.set_mon(slot=1, identity=(9, 9))
    p.memory[0xD057] = 0


def leave(p):
    p.memory[0xD057] = 0


# A legal first encounter that is caught, then a second encounter on the same map
# (now illegal to catch) that the player runs from.
WILD_EDITS = {1: wild, 3: catch_and_leave, 5: wild, 7: leave}


def test_wild_captures_record_legality_and_catch_or_flee(snapshot_pyboy, config, tmp_path):
    cfg = dict(config, max_steps=10)
    source = scripted_env(cfg, WILD_EDITS)
    try:
        record(source, tmp_path / "diag", [4] * 10)
    finally:
        source.close()
    env = scripted_env(cfg, WILD_EDITS)
    try:
        rows = capture_battles.capture_episodes(env, tmp_path / "diag", tmp_path, stride=64)
    finally:
        env.close()
    assert [(r["battle"], r["original_step"], r["catchable"], r["outcome"]) for r in rows] == [
        (1, 1, True, "caught"),
        (1, 5, False, "fled"),
    ]
    assert all(r["file"].startswith("battle1-eval-") for r in rows)


def test_diverged_trace_is_rejected(snapshot_pyboy, config, tmp_path):
    cfg = dict(config, max_steps=10)
    source = scripted_env(cfg)
    try:
        record(source, tmp_path / "diag", [4] * 10)
    finally:
        source.close()
    path = tmp_path / "diag/episode-00-actions.jsonl.gz"
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    rows[3]["position"][0] += 1
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    env = scripted_env(cfg)
    try:
        with pytest.raises(ValueError, match="diverged at step 3"):
            capture_battles.capture_episodes(env, tmp_path / "diag", tmp_path, stride=2)
    finally:
        env.close()


def write_captures(directory, config, outcomes, sha=None, battle=2, catchable=False):
    directory.mkdir()
    rows = []
    for i, outcome in enumerate(outcomes):
        blob = fake_blob(f"capture-{i}-{battle}", catchable)
        name = f"c{i}.pkl.gz"
        (directory / name).write_bytes(blob)
        rows.append(
            {
                "file": name,
                "sha256": hashlib.sha256(blob).hexdigest(),
                "battle": battle,
                "map": 51 if battle == 2 else 13,
                "mode": "transition",
                "anchor": "battle_entry",
                "outcome": outcome,
                "original_step": i,
                "lead_actions": 50,
                "end_reason": "battle_over",
            }
        )
    (directory / "captures.json").write_text(json.dumps(rows))
    manifest = {"config_sha256": sha or snapshot_config_sha(config, "r", "s")}
    (directory / "captures_manifest.json").write_text(json.dumps(manifest))


def test_bank_builder_adds_won_and_lost_trainer_captures(config, tmp_path):
    run = write_run(tmp_path, "a", config, {0: [(2, 51, "failed-trainer"), (1, 13, "w", True)]})
    write_captures(tmp_path / "caps", config, ["won"] * 3 + ["lost", "stalled"])
    out = tmp_path / "bank"
    build_battle_bank.main(
        [str(run), "--output", str(out), "--battle-captures", str(tmp_path / "caps")]
    )
    bank = json.loads((out / "bank.json").read_text())
    counts = json.loads((out / "bank_manifest.json").read_text())["counts"]
    assert counts == {
        "battle1/map13/battle_entry/catchable": 1,
        "battle2/map51/battle_entry": 1,
        "battle2/map51/battle_entry/evaluation/lost": 1,
        "battle2/map51/battle_entry/evaluation/stalled": 1,
        "battle2/map51/battle_entry/evaluation/won": 3,
    }
    assert {r["origin"] for r in bank if r["battle"] == 2} == {"failure_bank", "evaluation"}

    write_captures(tmp_path / "legal", config, ["caught"], battle=1, catchable=True)
    write_captures(tmp_path / "illegal", config, ["fled", "fled"], battle=1)
    wild = tmp_path / "wild-bank"
    build_battle_bank.main(
        [
            str(run),
            "--output",
            str(wild),
            "--battle-captures",
            str(tmp_path / "legal"),
            str(tmp_path / "illegal"),
        ]
    )
    counts = json.loads((wild / "bank_manifest.json").read_text())["counts"]
    assert counts["battle1/map13/battle_entry/catchable/evaluation/caught"] == 1
    assert counts["battle1/map13/battle_entry/illegal/evaluation/fled"] == 2

    capped = tmp_path / "capped"
    build_battle_bank.main(
        [
            str(run),
            "--output",
            str(capped),
            "--battle-captures",
            str(tmp_path / "caps"),
            "--capture-per-group",
            "2",
        ]
    )
    counts = json.loads((capped / "bank_manifest.json").read_text())["counts"]
    assert counts["battle2/map51/battle_entry/evaluation/won"] == 2

    entry = tmp_path / "entry"
    write_captures(tmp_path / "mid", config, ["won"])
    rows = json.loads((tmp_path / "mid/captures.json").read_text())
    rows[0].update(mode="tail", anchor="mid_battle")
    (tmp_path / "mid/captures.json").write_text(json.dumps(rows))
    build_battle_bank.main(
        [
            str(run),
            "--output",
            str(entry),
            "--battle-captures",
            str(tmp_path / "caps"),
            str(tmp_path / "mid"),
            "--entry-only",
        ]
    )
    assert all(r["anchor"] == "battle_entry" for r in json.loads((entry / "bank.json").read_text()))

    write_captures(tmp_path / "other", config, ["won"], sha="different")
    with pytest.raises(ValueError, match="different environment config"):
        build_battle_bank.main(
            [
                str(run),
                "--output",
                str(tmp_path / "x"),
                "--battle-captures",
                str(tmp_path / "other"),
            ]
        )
