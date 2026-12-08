"""RecurrentPPO that starts replay episodes from a saved LSTM state instead of zeros.

A replay start restores the emulator and rule/reward state from a snapshot; the policy's
memory of what happened before that point (fights, catches, poisonings) lives only in the
LSTM, which SB3 resets to zeros at every episode start. A worker can hand over the LSTM
state recorded with the snapshot in its reset info (``info["lstm_state"]``: arrays
``pi_h``, ``pi_c``, ``vf_h``, ``vf_c`` of shape (layers, hidden)). This algorithm then

- writes that state into the worker's slot after the auto-reset, and runs the first step
  without the episode-start reset for that worker only;
- keeps the episode boundary for advantages (GAE stops at it as before) and for sequence
  splitting, and stores a per-step ``lstm_keep`` flag so the update replays the sequence
  from the stored state rather than from zeros.

Workers whose reset info carries no state behave exactly as in RecurrentPPO. Rewards,
observations and actions are unchanged; only the starting memory differs.
"""

from copy import deepcopy

import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.buffers import RecurrentDictRolloutBuffer, RecurrentRolloutBuffer
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import VecEnvWrapper

KEYS = ("pi_h", "pi_c", "vf_h", "vf_c")


class _KeepMixin:
    """Buffer mixin: ``lstm_keep`` marks episode starts whose stored LSTM state is kept."""

    def reset(self):
        super().reset()
        self.lstm_keep = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, *args, lstm_keep=None, **kwargs):
        if lstm_keep is not None:
            self.lstm_keep[self.pos] = np.asarray(lstm_keep, dtype=np.float32)
        super().add(*args, **kwargs)

    def get(self, batch_size=None):
        if not self.generator_ready:
            self.lstm_keep = self.swap_and_flatten(self.lstm_keep)
        yield from super().get(batch_size)

    def _get_samples(self, batch_inds, env_change, env=None):
        samples = super()._get_samples(batch_inds, env_change, env)
        # Sequences still split at every episode start (create_sequencers above); the
        # LSTM reset mask drops kept starts so the stored (loaded) state is used.
        mask = self.pad_and_flatten(self.episode_starts[batch_inds] * (1.0 - self.lstm_keep[batch_inds]))
        if hasattr(samples, "_replace"):
            return samples._replace(episode_starts=mask)
        samples.episode_starts = mask  # e.g. context_aux.ContextBuffer's namespace
        return samples


_KEEP_CLASSES = {}


def keep_buffer_class(cls):
    if cls not in _KEEP_CLASSES:
        _KEEP_CLASSES[cls] = type(f"Keep{cls.__name__}", (_KeepMixin, cls), {})
    return _KEEP_CLASSES[cls]


KeepRolloutBuffer = keep_buffer_class(RecurrentRolloutBuffer)
KeepDictRolloutBuffer = keep_buffer_class(RecurrentDictRolloutBuffer)


def loaded_states(env, dones):
    """{worker index: state dict} for workers that just reset with a saved LSTM state."""
    # VecEnvWrappers (e.g. the VecTransposeImage SB3 adds for channels-last screens) keep
    # their own, never-updated reset_infos; the base VecEnv holds the real ones.
    while isinstance(env, VecEnvWrapper):
        env = env.venv
    infos = getattr(env, "reset_infos", None) or []
    out = {}
    for i, info in enumerate(infos):
        if (dones is None or dones[i]) and info and info.get("lstm_state") is not None:
            out[i] = info["lstm_state"]
    return out


def inject(lstm_states, states, device):
    """Copy of ``lstm_states`` with the given workers' slots replaced."""
    pi_h, pi_c = (t.clone() for t in lstm_states.pi)
    vf_h, vf_c = (t.clone() for t in lstm_states.vf)
    for i, s in states.items():
        for target, key in ((pi_h, "pi_h"), (pi_c, "pi_c"), (vf_h, "vf_h"), (vf_c, "vf_c")):
            value = th.as_tensor(np.asarray(s[key], dtype=np.float32), device=device)
            if value.shape != target[:, i].shape:
                raise ValueError(f"Saved LSTM {key} has shape {tuple(value.shape)}, "
                                 f"expected {tuple(target[:, i].shape)}")  # fmt: skip
            target[:, i] = value
    return RNNStates((pi_h, pi_c), (vf_h, vf_c))


class LoadLstmMixin:
    """Algorithm mixin (RecurrentPPO or a subclass such as context_aux.ContextPPO)."""

    def _setup_model(self):
        super()._setup_model()
        buffer = self.rollout_buffer
        if not isinstance(buffer, _KeepMixin):
            # Same buffer (constructor arguments differ by class), plus the keep flags.
            keep = object.__new__(keep_buffer_class(type(buffer)))
            keep.__dict__.update(buffer.__dict__)
            keep.reset()
            self.rollout_buffer = keep
        self._lstm_keep = np.zeros(self.n_envs, dtype=np.float32)
        self._first_rollout = True
        self.loaded_lstm_starts = 0

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        # Mirrors sb3_contrib 2.3.0 RecurrentPPO.collect_rollouts; changes marked "keep".
        assert isinstance(rollout_buffer, _KeepMixin)
        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)
        n_steps = 0
        rollout_buffer.reset()
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)
        callback.on_rollout_start()
        if self._first_rollout:  # keep: states handed over by the initial reset
            self._first_rollout = False
            first = loaded_states(env, None)
            if first:
                self._last_lstm_states = inject(self._last_lstm_states, first, self.device)
                self._lstm_keep[list(first)] = 1.0
                self.loaded_lstm_starts += len(first)
        lstm_states = deepcopy(self._last_lstm_states)

        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                # keep: no reset for workers that start from a loaded state
                mask = np.asarray(self._last_episode_starts, dtype=np.float32) * (1.0 - self._lstm_keep)
                episode_starts = th.tensor(mask, dtype=th.float32, device=self.device)
                actions, values, log_probs, lstm_states = self.policy.forward(obs_tensor, lstm_states, episode_starts)
            actions = actions.cpu().numpy()
            clipped_actions = actions
            if isinstance(self.action_space, spaces.Box):
                clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            n_steps += 1
            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)
            for idx, done_ in enumerate(dones):
                if (
                    done_
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_lstm_state = (
                            lstm_states.vf[0][:, idx : idx + 1, :].contiguous(),
                            lstm_states.vf[1][:, idx : idx + 1, :].contiguous(),
                        )
                        episode_starts = th.tensor([False], dtype=th.float32, device=self.device)
                        terminal_value = self.policy.predict_values(terminal_obs, terminal_lstm_state, episode_starts)[0]
                    rewards[idx] += self.gamma * terminal_value
            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
                lstm_states=self._last_lstm_states,
                lstm_keep=self._last_episode_starts * self._lstm_keep,  # keep
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones
            # keep: workers that just auto-reset with a saved state start from it
            loaded = loaded_states(env, dones)
            self._lstm_keep = np.zeros(env.num_envs, dtype=np.float32)
            if loaded:
                lstm_states = inject(lstm_states, loaded, self.device)
                self._lstm_keep[list(loaded)] = 1.0
                self.loaded_lstm_starts += len(loaded)
            self._last_lstm_states = lstm_states

        with th.no_grad():
            mask = np.asarray(dones, dtype=np.float32) * (1.0 - self._lstm_keep)  # keep
            episode_starts = th.tensor(mask, dtype=th.float32, device=self.device)
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device), lstm_states.vf, episode_starts)
        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        self.logger.record("rollout/loaded_lstm_starts", self.loaded_lstm_starts)
        callback.on_rollout_end()
        return True


class MemoryRecurrentPPO(LoadLstmMixin, RecurrentPPO):
    """RecurrentPPO whose replay workers may start episodes from a saved LSTM state."""


def with_loaded_lstm(cls):
    """``cls`` (a RecurrentPPO subclass) with saved-LSTM-state starts."""
    return type(f"Memory{cls.__name__}", (LoadLstmMixin, cls), {})
