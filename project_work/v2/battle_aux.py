"""Memory auxiliary labels for battle training, honest about snapshot starts.

Route workers play from the start save, so every memory target is knowable from what
the LSTM has seen (as in the memory campaign). Replay workers start at a snapshot with
a fresh LSTM: facts settled before the snapshot (areas used, item counts, event flags,
time since the last wild battle) were never observed, so they are masked out rather
than taught as guesses. "More than one Pokemon" stays a target there once it can be
known: after a battle starts in the episode (the battle intro draws the player's party
as Poke Ball icons) or after the owned count changes (a catch the LSTM watched). The
lead's level is likewise a target there only after a battle starts (its box shows it).

A replay start that hands over the LSTM state saved with its snapshot (``lstm_state`` in
the reset info; lstm_inject.MemoryRecurrentPPO loads it) starts with the memory of the
whole episode before the snapshot, so nothing is masked there. ``progress=True`` appends
lstm_memory.progress_target (forest trainer flags, explore map around the player); both
are history, masked at replay starts without a loaded state. ``place=True`` (with
``progress``) appends lstm_memory.place_target, the kind of place the player is in now
(town, route, Pokemon Center, ...); it describes the present, so it is never masked.
"""

import gymnasium as gym
import lstm_memory
import numpy as np
from memory_addresses import BATTLE_TYPE_ADDRESS, BOX_COUNT_ADDRESS, PARTY_SIZE_ADDRESS

HISTORY = (
    "used_route2",
    "used_forest",
    "used_route22",
    "balls",
    "antidotes",
    "has_antidote",
    "event_flags",
    "since_wild_battle",
)
N = len(lstm_memory.TARGETS)
HISTORY_COLUMNS = tuple(lstm_memory.TARGET_NAMES.index(n) for n in HISTORY)
OWNED_COLUMN = lstm_memory.TARGET_NAMES.index("owned_gt1")
LEVEL_COLUMN = lstm_memory.TARGET_NAMES.index("lead_level")


def owned(env):
    return env.read_m(PARTY_SIZE_ADDRESS) + env.read_m(BOX_COUNT_ADDRESS)


class BattleMemoryLabels(gym.Wrapper):
    """context_aux.MemoryLabels with snapshot-start masking (see module docstring)."""

    def __init__(self, env, progress=False, place=False):
        super().__init__(env)
        if place and not progress:
            raise ValueError("The place block follows the progress block")
        self.progress = progress
        self.place = place

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        base = self.env.unwrapped
        loaded = info.get("lstm_state") is not None
        self.replay = info.get("training_reset") in ("battle", "area") and not loaded
        self.last_wild = base.step_count
        self.start_owned = owned(base)
        self.saw_battle = base.read_m(BATTLE_TYPE_ADDRESS) in (1, 2)
        return obs, info

    def target(self):
        base = self.env.unwrapped
        target = lstm_memory.memory_target(base, self.last_wild)
        if self.replay:
            for column in HISTORY_COLUMNS:
                target[N + column] = 0.0
            if not (self.saw_battle or owned(base) != self.start_owned):
                target[N + OWNED_COLUMN] = 0.0
            if not self.saw_battle:  # the level is drawn only in battle
                target[N + LEVEL_COLUMN] = 0.0
        if self.progress:
            known = not self.replay
            target = np.concatenate([target, lstm_memory.progress_target(base, known, known)])
        if self.place:
            target = np.concatenate([target, lstm_memory.place_target(base)])
        return target

    def step(self, action):
        target = self.target()
        obs, reward, term, trunc, info = self.env.step(action)
        base = self.env.unwrapped
        battle = base.read_m(BATTLE_TYPE_ADDRESS)
        if battle == 1:
            self.last_wild = base.step_count
        self.saw_battle = self.saw_battle or battle in (1, 2)
        return obs, reward, term, trunc, dict(info, context_target_before_action=target)
