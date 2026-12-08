import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_work/v2"))
from lstm_inject import MemoryRecurrentPPO

HIDDEN = 8


class Toy(gym.Env):
    """Episodes of 5 steps; optionally hands over a constant LSTM state at reset."""

    observation_space = spaces.Box(-1, 1, (3,), np.float32)
    action_space = spaces.Discrete(2)

    def __init__(self, value=None):
        self.value, self.t = value, 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        info = {}
        if self.value is not None:
            s = np.full((1, HIDDEN), self.value, np.float32)
            info["lstm_state"] = {"pi_h": s, "pi_c": s, "vf_h": s, "vf_c": s}
        return np.full(3, 0.1, np.float32), info

    def step(self, action):
        self.t += 1
        return np.full(3, 0.1 * self.t, np.float32), float(action), self.t >= 5, False, {}


def model(cls, values, seed=0):
    env = DummyVecEnv([lambda v=v: Toy(v) for v in values])
    m = cls("MlpLstmPolicy", env, n_steps=16, batch_size=16, seed=seed, device="cpu",
            policy_kwargs={"lstm_hidden_size": HIDDEN, "n_lstm_layers": 1})  # fmt: skip
    return m


def collect(m):
    from stable_baselines3.common.callbacks import CallbackList

    m._setup_learn(16, None)
    cb = CallbackList([])
    cb.init_callback(m)
    m.collect_rollouts(m.env, cb, m.rollout_buffer, 16)
    return m.rollout_buffer


def test_without_saved_states_it_collects_exactly_what_recurrent_ppo_collects():
    a = collect(model(RecurrentPPO, [None, None]))
    b = collect(model(MemoryRecurrentPPO, [None, None]))
    for key in ("actions", "rewards", "values", "log_probs", "episode_starts", "hidden_states_pi"):
        assert np.allclose(getattr(a, key), getattr(b, key)), key
    assert not b.lstm_keep.any()


def test_saved_state_is_loaded_at_each_start_and_kept_through_the_update():
    m = model(MemoryRecurrentPPO, [0.5, None])
    buf = collect(m)
    starts = np.flatnonzero(buf.episode_starts[:, 0])
    assert len(starts) >= 3  # initial reset plus auto-resets every 5 steps
    for t in starts:
        assert buf.lstm_keep[t, 0] == 1.0
        assert np.allclose(buf.hidden_states_pi[t, :, 0], 0.5)  # stored state = loaded state
        assert np.allclose(buf.cell_states_vf[t, :, 0], 0.5)
    assert not buf.lstm_keep[:, 1].any()
    assert m.loaded_lstm_starts == len(starts)
    # The recorded value at a start comes from the loaded state, not from zeros.
    t = starts[1]
    obs = th.tensor(np.full((1, 3), 0.1, np.float32))
    s = th.full((1, 1, HIDDEN), 0.5)
    with th.no_grad():
        loaded = m.policy.predict_values(obs, (s, s), th.zeros(1)).item()
        zeros = m.policy.predict_values(obs, (s, s), th.ones(1)).item()
    assert np.isclose(buf.values[t, 0], loaded) and not np.isclose(loaded, zeros)
    # Update batches: sequences still split at the start; the reset mask drops it.
    buf.compute_returns_and_advantage(last_values=th.zeros(2), dones=np.zeros(2))
    sample = next(buf.get(batch_size=None))
    assert sample.episode_starts.sum() < buf.episode_starts.sum()
    # Before any update the update pass must reproduce the rollout's log-probs exactly,
    # including at loaded starts (PPO ratio 1); replaying them from zeros would not.
    with th.no_grad():
        _, log_prob, _ = m.policy.evaluate_actions(
            sample.observations, sample.actions.long().flatten(), sample.lstm_states, sample.episode_starts
        )
    keep = sample.mask > 1e-8
    assert th.allclose(log_prob[keep], sample.old_log_prob[keep], atol=1e-5)


def test_training_runs_with_saved_states():
    m = model(MemoryRecurrentPPO, [0.5, None])
    m.learn(64)
    assert m.loaded_lstm_starts > 0


class ToyScreens(Toy):
    """Toy with channels-last image observations, as the game's screens (72, 80, 3)."""

    observation_space = spaces.Box(0, 255, (36, 36, 3), np.uint8)

    def reset(self, seed=None, options=None):
        _, info = super().reset(seed=seed)
        return np.zeros((36, 36, 3), np.uint8), info

    def step(self, action):
        _, reward, terminated, truncated, info = super().step(action)
        return np.full((36, 36, 3), self.t, np.uint8), reward, terminated, truncated, info


def test_saved_states_reach_the_algorithm_through_sb3s_image_wrapper_and_subprocesses():
    # SB3 wraps channels-last image envs in VecTransposeImage, whose own reset_infos stay
    # empty; the real runs use SubprocVecEnv. Both must still hand the saved state over.
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecTransposeImage

    env = SubprocVecEnv([lambda: ToyScreens(0.5), lambda: ToyScreens(None)])
    m = MemoryRecurrentPPO("CnnLstmPolicy", env, n_steps=16, batch_size=16, seed=0, device="cpu",
                           policy_kwargs={"lstm_hidden_size": HIDDEN, "n_lstm_layers": 1,
                                          "features_extractor_kwargs": {"features_dim": 8}},
                           )  # fmt: skip
    try:
        assert isinstance(m.env, VecTransposeImage)
        buffer = collect(m)
        assert m.loaded_lstm_starts == 4  # worker 0: the initial reset and 3 auto-resets
        starts = buffer.episode_starts[:, 0] == 1
        assert np.allclose(buffer.hidden_states_pi[starts][:, :, 0], 0.5)
        assert not buffer.lstm_keep[:, 1].any()
    finally:
        env.close()
