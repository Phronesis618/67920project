import numpy as np
import pytest
import torch
from battle_aux import HISTORY_COLUMNS, LEVEL_COLUMN, OWNED_COLUMN, BattleMemoryLabels, N
from battle_experiment import attach_memory_head
from battle_training import BattleReplay
from context_experiment import convert_parent
from lstm_memory import TARGET_NAMES
from red_gym_env_v2_nuzlocke import RedGymEnv
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from test_battle_training import make_area_bank, make_bank
from test_context_aux import TinyPixels
from test_memory_context import MemoryPixels


def valid(target, column):
    return target[N + column] > 0


def test_route_starts_keep_every_memory_target(fake_pyboy, config):
    env = BattleMemoryLabels(RedGymEnv(dict(config, max_steps=8)))
    try:
        env.reset(seed=0)
        target = env.step(4)[4]["context_target_before_action"]
        assert all(valid(target, c) for c in (*HISTORY_COLUMNS, OWNED_COLUMN))
    finally:
        env.close()


def test_battle_starts_mask_history_but_keep_party_size(snapshot_pyboy, config, tmp_path):
    cfg = dict(config, max_steps=50)
    source = RedGymEnv(cfg)
    try:
        _, sha = make_bank(source, tmp_path / "bank", [2], cfg)
    finally:
        source.close()
    env = BattleMemoryLabels(
        BattleReplay(RedGymEnv(cfg), tmp_path / "bank", trainer_share=1.0, config_sha=sha)
    )
    try:
        env.reset(seed=0)
        target = env.step(4)[4]["context_target_before_action"]
        assert not any(valid(target, c) for c in HISTORY_COLUMNS)
        assert valid(target, OWNED_COLUMN)  # the battle intro shows the party
        assert valid(target, LEVEL_COLUMN)  # the player's box shows the level
        assert valid(target, TARGET_NAMES.index("party_hp"))
    finally:
        env.close()


def test_area_starts_learn_party_size_only_after_a_battle_or_catch(
    snapshot_pyboy, config, tmp_path
):
    cfg = dict(config, max_steps=50)
    source = RedGymEnv(cfg)
    try:
        make_area_bank(source, tmp_path / "area", cfg)
    finally:
        source.close()
    env = BattleMemoryLabels(BattleReplay(RedGymEnv(cfg), tmp_path / "area", area_share=1.0))
    try:
        env.reset(seed=0)
        first = env.step(4)[4]["context_target_before_action"]
        assert not valid(first, OWNED_COLUMN) and not valid(first, LEVEL_COLUMN)

        def catch(p):
            p.memory[0xD163] = 2
            p.set_mon(slot=1, identity=(7, 7))

        p = env.unwrapped.pyboy
        p.transitions = {p.frames + 24: catch}
        env.step(4)
        target = env.step(4)[4]["context_target_before_action"]
        assert valid(target, OWNED_COLUMN) and target[OWNED_COLUMN] == 1.0
        assert not any(valid(target, c) for c in HISTORY_COLUMNS)
    finally:
        env.close()


def test_exported_memory_head_is_reattached(tmp_path):
    torch.set_num_threads(1)
    base_env, env = DummyVecEnv([TinyPixels]), DummyVecEnv([MemoryPixels])
    try:
        parent = RecurrentPPO("MultiInputLstmPolicy", base_env, n_steps=8, batch_size=8, seed=1)
        model = convert_parent(parent, env, seed=1, backprop=True, device="cpu", targets="memory")
        head = model.policy.context_head
        weights = {"weight": torch.randn_like(head.weight), "bias": torch.randn_like(head.bias)}
        torch.save(
            {"state_dict": weights, "targets": list(TARGET_NAMES)}, tmp_path / "memory_head.pt"
        )
        attach_memory_head(model, tmp_path / "memory_head.pt")
        np.testing.assert_array_equal(head.weight.detach(), weights["weight"])
        torch.save({"state_dict": weights, "targets": ["other"]}, tmp_path / "bad.pt")
        with pytest.raises(ValueError, match="different target layout"):
            attach_memory_head(model, tmp_path / "bad.pt")
    finally:
        base_env.close()
        env.close()


def test_aux_worker_stack_logs_finished_episodes(fake_pyboy, config, tmp_path):
    from types import SimpleNamespace

    from battle_experiment import make_env
    from battle_training import BattleRewardWeights

    args = SimpleNamespace(aux_coef=0.1, gamma=0.9995, rom=None)
    env = make_env(dict(config, max_steps=3), tmp_path, 0, 1, args, BattleRewardWeights(), None)
    try:
        env.reset(seed=0)
        for _ in range(3):
            *_, terminated, truncated, info = env.step(4)
        assert truncated or terminated
        assert "context_target_before_action" in info
        assert (tmp_path / "episodes-0.jsonl").read_text().count("\n") == 1
    finally:
        env.close()


def test_head_exported_before_lead_level_keeps_its_rows(tmp_path):
    from lstm_memory import HEAD_SLICES

    torch.set_num_threads(1)
    base_env, env = DummyVecEnv([TinyPixels]), DummyVecEnv([MemoryPixels])
    try:
        parent = RecurrentPPO("MultiInputLstmPolicy", base_env, n_steps=8, batch_size=8, seed=1)
        model = convert_parent(parent, env, seed=1, backprop=True, device="cpu", targets="memory")
        head = model.policy.context_head
        new_rows = HEAD_SLICES["lead_level"]
        fresh = head.weight[new_rows].detach().clone()
        old = list(TARGET_NAMES[:-1])
        rows = HEAD_SLICES[old[-1]].stop
        weights = {"weight": torch.randn(rows, head.in_features), "bias": torch.randn(rows)}
        torch.save({"state_dict": weights, "targets": old}, tmp_path / "memory_head.pt")
        assert attach_memory_head(model, tmp_path / "memory_head.pt") == old
        np.testing.assert_array_equal(head.weight[:rows].detach(), weights["weight"])
        np.testing.assert_array_equal(head.weight[new_rows].detach(), fresh)
    finally:
        base_env.close()
        env.close()
