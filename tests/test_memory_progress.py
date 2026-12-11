import hashlib
import io
import json
from types import SimpleNamespace

import numpy as np
import torch
from battle_aux import HISTORY_COLUMNS, BattleMemoryLabels, N
from battle_training import BattleReplay
from context_aux import HEAD_WIDTH, TARGET_WIDTH, ContextCallback, ContextPPO
from context_experiment import convert_parent
from lstm_inject import with_loaded_lstm
from lstm_memory import GRID, PROGRESS_DIM, TARGET_NAMES, progress_loss, progress_target
from red_gym_env_v2_nuzlocke import RedGymEnv
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from test_battle_training import make_area_bank
from test_context_aux import TinyPixels


def test_progress_target_reads_trainer_flags_and_the_visited_tiles_around_the_player():
    env = SimpleNamespace(
        read_m=lambda a: 0b10100 if a == 0xD7F3 else 0,  # trainers 0 and 2 beaten
        get_game_coords=lambda: (5, 9, 51),
        seen_coords={"x:5 y:9 m:51": 1, "x:5 y:8 m:51": 1, "x:4 y:9 m:13": 1},
    )
    t = progress_target(env, True, False)
    assert list(t[:3]) == [1.0, 0.0, 1.0]
    cells = t[3:PROGRESS_DIM].reshape(GRID, GRID)
    c = GRID // 2
    assert cells[c, c] == 1 and cells[c - 1, c] == 1  # here and the tile north
    assert cells.sum() == 2  # the other map's tile does not count
    assert list(t[PROGRESS_DIM:]) == [1.0, 0.0]


def test_progress_loss_counts_each_flag_and_the_map_once_and_respects_masks():
    k = PROGRESS_DIM + 2
    target = torch.zeros(4, k)
    target[:2, 0] = 1
    target[:, 3] = 1  # one visited cell
    target[:, PROGRESS_DIM] = 1
    pred = torch.zeros(4, PROGRESS_DIM, requires_grad=True)
    loss, n = progress_loss(pred, target)
    assert n == 3  # map masked out
    loss.backward()
    assert pred.grad[:, 3:].abs().sum() == 0  # no map gradient while masked
    target[:, PROGRESS_DIM + 1] = 1
    assert progress_loss(pred, target)[1] == 4


def save_lstm_state(directory, value):
    s = np.full((1, 4), value, np.float32)
    buffer = io.BytesIO()
    np.savez(buffer, pi_h=s, pi_c=s, vf_h=s, vf_c=s)
    blob = buffer.getvalue()
    (directory / "lstm.npz").write_bytes(blob)
    rows = json.loads((directory / "bank.json").read_text())
    rows[0].update(lstm_file="lstm.npz", lstm_sha256=hashlib.sha256(blob).hexdigest())
    (directory / "bank.json").write_text(json.dumps(rows))


def test_area_start_with_saved_memory_hands_it_over_and_keeps_history_targets(
    snapshot_pyboy, config, tmp_path
):
    cfg = dict(config, max_steps=50)
    source = RedGymEnv(cfg)
    try:
        make_area_bank(source, tmp_path / "area", cfg)
    finally:
        source.close()
    save_lstm_state(tmp_path / "area", 0.25)
    env = BattleMemoryLabels(
        BattleReplay(RedGymEnv(cfg), tmp_path / "area", area_share=1.0), progress=True
    )
    try:
        info = env.reset(seed=0)[1]
        assert np.allclose(info["lstm_state"]["pi_h"], 0.25)
        target = env.step(4)[4]["context_target_before_action"]
        assert target.shape == (TARGET_WIDTH["memory_progress"],)
        assert all(target[N + c] > 0 for c in HISTORY_COLUMNS)  # nothing masked
        assert list(target[2 * N + PROGRESS_DIM :]) == [1.0, 1.0]
    finally:
        env.close()


def test_area_start_without_saved_memory_masks_the_progress_block(snapshot_pyboy, config, tmp_path):
    cfg = dict(config, max_steps=50)
    source = RedGymEnv(cfg)
    try:
        make_area_bank(source, tmp_path / "area", cfg)
    finally:
        source.close()
    env = BattleMemoryLabels(
        BattleReplay(RedGymEnv(cfg), tmp_path / "area", area_share=1.0), progress=True
    )
    try:
        env.reset(seed=0)
        target = env.step(4)[4]["context_target_before_action"]
        assert not any(target[N + c] > 0 for c in HISTORY_COLUMNS)
        assert list(target[2 * N + PROGRESS_DIM :]) == [0.0, 0.0]
    finally:
        env.close()


class ProgressPixels(TinyPixels):
    """TinyPixels with memory_progress labels, handing over a saved state at reset."""

    def reset(self, seed=None, options=None):
        obs, _ = super().reset(seed=seed)
        s = np.full((1, 256), 0.1, np.float32)
        return obs, {"lstm_state": {"pi_h": s, "pi_c": s, "vf_h": s, "vf_c": s}}

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        target = np.zeros(TARGET_WIDTH["memory_progress"], np.float32)
        target[TARGET_NAMES.index("party_hp")] = 0.5
        target[N + TARGET_NAMES.index("party_hp")] = 1
        target[2 * N] = self.step_count % 2  # trainer flag 0
        target[2 * N + 3 + self.step_count % 5] = 1  # a visited cell
        target[2 * N + PROGRESS_DIM :] = 1
        info["context_target_before_action"] = target
        return obs, reward, self.step_count >= 6, truncated, info


def test_memory_progress_training_with_loaded_memory_runs_end_to_end():
    torch.set_num_threads(1)
    parent = RecurrentPPO("MultiInputLstmPolicy", DummyVecEnv([TinyPixels]), n_steps=8, batch_size=8, seed=1)
    env = DummyVecEnv([ProgressPixels])
    model = convert_parent(
        parent, env, seed=1, backprop=True, device="cpu", n_steps=16, batch_size=16,
        targets="memory_progress", algorithm=with_loaded_lstm(ContextPPO),
    )  # fmt: skip
    assert model.policy.context_head.out_features == HEAD_WIDTH["memory_progress"]
    model.learn(32, callback=ContextCallback())
    assert model.loaded_lstm_starts > 0
    assert np.isfinite(model.logger.name_to_value.get("train/context_loss", 0.0))


def test_a_parent_already_trained_with_the_loss_continues_with_its_head_and_optimizer(tmp_path):
    torch.set_num_threads(1)
    base = RecurrentPPO("MultiInputLstmPolicy", DummyVecEnv([TinyPixels]), n_steps=8, batch_size=8, seed=1)
    algorithm = with_loaded_lstm(ContextPPO)
    first = convert_parent(
        base, DummyVecEnv([ProgressPixels]), seed=1, backprop=True, device="cpu", n_steps=16,
        batch_size=16, targets="memory_progress", algorithm=algorithm,
    )  # fmt: skip
    first.learn(32, callback=ContextCallback())  # trains the head and fills Adam moments
    first.save(tmp_path / "parent.zip")
    parent = RecurrentPPO.load(tmp_path / "parent.zip", device="cpu")  # as battle_experiment loads it
    second = convert_parent(
        parent, DummyVecEnv([ProgressPixels]), seed=2, backprop=True, device="cpu", n_steps=16,
        batch_size=16, targets="memory_progress", algorithm=algorithm,
    )  # fmt: skip
    for k, v in first.policy.state_dict().items():
        assert torch.equal(v, second.policy.state_dict()[k]), k
    old, new = first.policy.optimizer.state_dict(), second.policy.optimizer.state_dict()
    assert len(new["param_groups"]) == 2 and new["state"].keys() == old["state"].keys()
    for i in old["state"]:
        assert torch.equal(old["state"][i]["exp_avg"], new["state"][i]["exp_avg"])
    second.learn(16, callback=ContextCallback())
