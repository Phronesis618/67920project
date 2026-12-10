"""Battle-focused training: dense battle rewards and battle-only replay starts.

The base route reward gives almost nothing for fighting well: no level reward, a
squared heal term, about +2 for a trainer event flag and nothing for wild battles,
while losing a battle ends the episode. Stalling or RUN spam is therefore the safe
choice. ``BattleReward`` adds battle terms on top of the unchanged base reward;
``BattleReplay`` starts training episodes at battle snapshots taken from earlier
failed episodes and ends them when that battle ends.

All terms read RAM after each action. RAM is privileged reward/reset information
only; actor inputs are unchanged. Snapshot blobs are private run artifacts written
by ``failure_restart.capture``, never accepted from external input.
"""

import gzip
import hashlib
import io
import json
import pickle
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from failure_restart import restore
from memory_addresses import BATTLE_TYPE_ADDRESS, BOX_COUNT_ADDRESS, PARTY_SIZE_ADDRESS

# wEnemyMon fields (pret/pokered ram/wram.asm). Checked on restored campaign
# snapshots: species/HP/max HP/level match the visible wild and trainer battles.
ENEMY_SPECIES, ENEMY_HP, ENEMY_LEVEL, ENEMY_MAX_HP = 0xCFE5, 0xCFE6, 0xCFF3, 0xCFF4
AREA, WILD, TRAINER = 0, 1, 2  # bank row "battle" values; AREA = overworld start
CENTER_MAPS = (41, 58)  # Viridian and Pewter Pokemon Centers

ROM_SHA1 = "ea9bcae617fdf159b045185467ae58b2e4a48b9a"
# Bank 0x0f; verify instruction bytes before installing PyBoy execution hooks.
# See pret/pokered ba9c0568 engine/battle/core.asm: TryRunningFromBattle.
RUN_HOOKS = {
    "run_attempt": (0x4ACF, "fa57d03d"),
    "wild_run_failed": (0x4B47, "21974b"),
    "trainer_run_rejected": (0x4B4C, "219c4b"),
    "run_succeeded": (0x4B89, "21a14b"),
}

# Config keys that do not change emulator dynamics or restored episode state.
# Snapshots stay valid when only these differ between producer and consumer.
_SNAPSHOT_NEUTRAL_KEYS = {
    "session_path",
    "gb_path",
    "init_state",
    "headless",
    "save_final_state",
    "print_rewards",
    "save_video",
    "fast_video",
    "death_penalty",
    "violation_penalty",
}


def snapshot_config_sha(config, rom_sha1, state_sha1):
    relevant = {k: v for k, v in config.items() if k not in _SNAPSHOT_NEUTRAL_KEYS}
    payload = json.dumps(
        {"config": relevant, "rom_sha1": rom_sha1, "state_sha1": state_sha1},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_rom(path):
    rom = Path(path).read_bytes()
    if hashlib.sha1(rom).hexdigest() != ROM_SHA1:
        raise ValueError("Battle RUN hooks only support the verified Red ROM")
    for kind, (address, expected) in RUN_HOOKS.items():
        offset = 0xF * 0x4000 + address - 0x4000
        if rom[offset : offset + len(bytes.fromhex(expected))] != bytes.fromhex(expected):
            raise ValueError(f"Unexpected opcode at {kind}")
    return rom


@dataclass(frozen=True)
class BattleRewardWeights:
    """Initial guesses, scaled against the route reward (event flag +2, wipe about -2..-4).

    Wild terms are small and switch off at the level cap so farming Route 1 cannot
    outweigh progress; trainer battles are the ones that block the route.
    """

    trainer_damage: float = 1.0  # per full enemy HP bar removed
    trainer_ko: float = 1.0
    trainer_win: float = 2.0
    wild_damage: float = 0.2
    wild_ko: float = 0.2
    wild_win: float = 0.2
    level: float = 1.0  # per party level gained, counted only up to the level cap
    hp_potential: float = 1.0  # potential-based: losing HP costs what healing returns
    trainer_run_rejected: float = 0.05  # per rejected RUN in a trainer battle
    overtime_after: int = 512  # actions within one battle before overtime applies
    overtime: float = 0.001  # per battle action beyond overtime_after
    win_hp_scaled: float = 0.0  # per win, times party HP fraction at battle exit
    wild_win_hp_scale: float = 1.0  # share of win_hp_scaled a wild win earns
    loss: float = 0.0  # when the party wipes during a battle
    legal_catch: float = 0.0  # per catch the rules allow (an illegal one is a violation)
    antidote_cure: float = 0.0  # per living Pokemon cured of poison by an antidote outside battle
    overworld_loss: float = 0.0  # when the party wipes outside battle (e.g. walking poison)

    def __post_init__(self):
        if any(v < 0 for v in asdict(self).values()):
            raise ValueError("Battle reward weights must be nonnegative")


# "outcome" rewards only how a battle ends: a win is worth up to 10, scaled by the
# HP left; fleeing or catching is 0; a wipe in battle is -10. No shaping terms.
_OFF = dict.fromkeys(
    (
        "trainer_damage",
        "trainer_ko",
        "trainer_win",
        "wild_damage",
        "wild_ko",
        "wild_win",
        "level",
        "hp_potential",
        "trainer_run_rejected",
        "overtime",
    ),
    0.0,
)
PRESETS = {
    "dense": BattleRewardWeights(),
    "outcome": BattleRewardWeights(**_OFF, win_hp_scaled=10.0, loss=10.0, legal_catch=5.0),
}

# Dense keeps the earlier death/violation penalties. Outcome already charges a wipe in
# battle (so no death penalty), and treats both a rule violation (an illegal catch
# ends the episode inside the battle) and a replay battle stalled to the cap as a
# loss: trainer battles cannot be fled, so a zero-cost stall would beat a risky fight.
PRESET_PENALTIES = {
    "dense": {"battle_timeout_penalty": 1.0, "death_penalty": 2.0, "violation_penalty": 2.0},
    "outcome": {"battle_timeout_penalty": 10.0, "death_penalty": 0.0, "violation_penalty": 10.0},
}


def antidotes_held(base):
    """Antidotes in the bag (item 0x0B); the bag list holds (item, count) pairs."""
    memory = base.pyboy.memory
    return sum(
        memory[0xD31F + 2 * i]
        for i in range(min(memory[0xD31D], 20))
        if memory[0xD31E + 2 * i] == 0x0B
    )


def wram_sha(base):
    """Hash of work RAM (0xC000-0xDFFF): checks that a replayed prefix reached its state."""
    return hashlib.sha256(bytes(base.pyboy.memory[0xC000:0xE000])).hexdigest()


def poisoned_alive(base):
    return {m.identity for m in base.read_party_mons() if m.hp > 0 and m.status & 8}


class CureWatch:
    """Overworld antidote cures: an antidote spent while a living poisoned Pokemon is
    cleared with its HP unchanged, outside battle, within one action."""

    def __init__(self, base):
        self.base = base
        self.reset()

    def reset(self):
        base = self.base
        self.antidotes = antidotes_held(base)
        self.party = {m.identity: m for m in base.read_party_mons()}

    def step(self, in_battle):
        base = self.base
        antidotes = antidotes_held(base)
        party = {m.identity: m for m in base.read_party_mons()}
        cured = 0
        if not in_battle and antidotes < self.antidotes:
            cleared = [
                key
                for key, mon in party.items()
                if key in self.party
                and self.party[key].status & 8
                and not mon.status & 8
                and mon.hp == self.party[key].hp > 0
            ]
            cured = min(len(cleared), self.antidotes - antidotes)
        self.antidotes, self.party = antidotes, party
        return cured


class BattleReward(gym.Wrapper):
    """Add battle terms to the unchanged base reward.

    Damage counts only decreases while enemy species and max HP are unchanged, so a
    switch-in or the stale enemy slot at battle entry is never rewarded. A win is a
    battle exit whose last in-battle enemy HP was zero; running and catching are not
    wins. HP is potential shaping (gamma * phi' - phi, phi' = 0 on termination), so a
    damage/heal cycle cannot be farmed.
    """

    def __init__(self, env, weights=None, gamma=0.9995, rom=None):
        super().__init__(env)
        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        self.weights = weights or BattleRewardWeights()
        self.gamma = gamma
        self.totals = Counter()
        self.lifetime = Counter()
        self.pending_rejected = 0
        self.battle = 0
        if rom is not None:
            verify_rom(rom)
            for kind, (address, _) in RUN_HOOKS.items():
                self.env.unwrapped.pyboy.hook_register(0xF, address, self._hook, kind)

    def _hook(self, kind):
        self.lifetime[f"hook_{kind}"] += 1
        # The hook runs mid-action, so read the battle type now, not last step's.
        if kind == "trainer_run_rejected" and self._battle_type() == TRAINER:
            self.pending_rejected += 1

    def _read_enemy(self):
        base = self.env.unwrapped
        return (
            base.read_m(ENEMY_SPECIES),
            base.read_hp(ENEMY_HP),
            base.read_hp(ENEMY_MAX_HP),
        )

    def _battle_type(self):
        value = self.env.unwrapped.read_m(BATTLE_TYPE_ADDRESS)
        return value if value in (WILD, TRAINER) else 0

    def _start(self):
        base = self.env.unwrapped
        self.battle = self._battle_type()
        self.enemy = self._read_enemy() if self.battle else None
        self.battle_actions = 0
        self.levels = {m.identity: m.level for m in base.read_party_mons()}
        self.owned = self._owned()
        self.phi = self.weights.hp_potential * base.read_hp_fraction()
        self.pending_rejected = 0
        self.lost = False
        self.cures = CureWatch(base)
        self.last_hp = base.read_hp_fraction()
        self.totals = Counter()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._start()
        return obs, self._info(info, {})

    def _info(self, info, terms):
        return dict(
            info,
            training_reset=info.get("training_reset", "original"),
            battle_reward=dict(terms),
            battle_reward_totals=dict(self.totals),
        )

    def _owned(self):
        base = self.env.unwrapped
        return base.read_m(PARTY_SIZE_ADDRESS) + base.read_m(BOX_COUNT_ADDRESS)

    def _wild_open(self):
        cap = self.env.unwrapped.level_cap
        levels = [m.level for m in self.env.unwrapped.read_party_mons()]
        return cap is None or not levels or max(levels) < cap

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if info.get("forced_action"):
            # A replayed prefix: track state, pay and count nothing.
            totals, added = self.totals.copy(), self.lifetime["reward_added"]
            obs, _, terminated, truncated, info = self._score(
                obs, reward, terminated, truncated, info
            )
            self.totals, self.lifetime["reward_added"] = totals, added
            return obs, 0.0, terminated, truncated, self._info(info, {})
        return self._score(obs, reward, terminated, truncated, info)

    def _score(self, obs, reward, terminated, truncated, info):
        base, w = self.env.unwrapped, self.weights
        terms = Counter()
        previous, now = self.battle, self._battle_type()
        kind = "trainer" if TRAINER in (previous, now) else "wild"
        scale = 1.0 if kind == "trainer" or self._wild_open() else 0.0

        if now:
            if now != previous:
                self.battle_actions, self.enemy = 0, self._read_enemy()
            else:
                self.battle_actions += 1
                enemy = self._read_enemy()
                old_species, old_hp, old_max = self.enemy
                species, hp, max_hp = enemy
                if species == old_species and max_hp == old_max and max_hp > 0:
                    if hp < old_hp:
                        terms[f"{kind}_damage"] += (
                            scale * getattr(w, f"{kind}_damage") * (old_hp - hp) / max_hp
                        )
                    if old_hp > 0 and hp == 0:
                        terms[f"{kind}_ko"] += scale * getattr(w, f"{kind}_ko")
                        self.totals[f"{kind}_kos"] += 1
                self.enemy = enemy
            if self.battle_actions > w.overtime_after:
                terms["overtime"] -= w.overtime
        elif previous:
            won = self.enemy is not None and self.enemy[1] == 0 and not base.tracker.wiped
            self.totals[f"{kind}_battles"] += 1
            if won:
                terms[f"{kind}_win"] += scale * getattr(w, f"{kind}_win")
                share = 1.0 if kind == "trainer" else w.wild_win_hp_scale
                terms["win_hp"] += scale * share * w.win_hp_scaled * base.read_hp_fraction()
                self.totals[f"{kind}_wins"] += 1
            self.enemy = None
        if (previous or now) and base.tracker.wiped and not self.lost:
            # A wipe ends the episode, often while the battle flag is still set.
            terms["loss"] -= w.loss
            self.totals[f"{kind}_losses"] += 1
            self.lost = True
        elif base.tracker.wiped and not self.lost:
            terms["overworld_loss"] -= w.overworld_loss
            self.totals["overworld_losses"] += 1
            self.lost = True

        cured = self.cures.step(bool(previous or now))
        if cured:
            terms["antidote_cure"] += w.antidote_cure * cured
            self.totals["antidote_cures"] += cured

        owned = self._owned()
        if owned > self.owned and WILD in (previous, now):
            # The tracker records an illegal catch as a violation in this same action.
            if "illegal_catch" in base.tracker.violations:
                self.totals["illegal_catches"] += 1
            else:
                terms["legal_catch"] += w.legal_catch
                self.totals["legal_catches"] += 1
        self.owned = owned

        # Logged only (no reward): the party restored to full HP inside a Pokemon Center.
        hp = base.read_hp_fraction()
        if not now and base.get_game_coords()[2] in CENTER_MAPS and self.last_hp < 1.0 <= hp:
            self.totals["center_heals"] += 1
        self.last_hp = hp

        cap = base.level_cap if base.level_cap is not None else 100
        for mon in base.read_party_mons():
            old = self.levels.get(mon.identity)
            if old is not None and mon.level > old:
                terms["level"] += w.level * max(0, min(mon.level, cap) - min(old, cap))
            self.levels[mon.identity] = mon.level

        phi = 0.0 if terminated else w.hp_potential * base.read_hp_fraction()
        terms["hp"] += self.gamma * phi - self.phi
        self.phi = phi

        if self.pending_rejected:
            terms["trainer_run_rejected"] -= w.trainer_run_rejected * self.pending_rejected
            self.totals["trainer_run_rejected"] += self.pending_rejected
            self.pending_rejected = 0

        self.battle = now
        terms = {k: float(v) for k, v in terms.items() if v}
        for key, value in terms.items():
            self.totals[f"reward_{key}"] += value
        added = sum(terms.values())
        self.lifetime["reward_added"] += added
        return obs, reward + added, terminated, truncated, self._info(info, terms)

    def battle_stats(self):
        stats = {"lifetime": dict(self.lifetime), "weights": asdict(self.weights)}
        if isinstance(self.env, BattleReplay):
            stats["replay"] = self.env.replay_stats()
        return stats


def _tracker(blob):
    return pickle.loads(gzip.decompress(blob))["attributes"]["tracker"]


def snapshot_catchable(blob):
    """Whether a catch in this snapshot's wild battle would be legal (rule tracker)."""
    return bool(_tracker(blob).encounter_catchable)


def snapshot_area_fresh(blob, map_id):
    """Whether no encounter has happened yet in this overworld snapshot's region."""
    tracker = _tracker(blob)
    return tracker.region_map.get(map_id, map_id) not in tracker.used_regions


def catch_in_progress(env, blob, actions=60, b_button=5):
    """True when a catch completes while only B is pressed: a ball is already thrown.

    Such snapshots end in a catch whatever the policy does, so they teach nothing.
    """
    restore(env, blob)
    owned = env.read_m(PARTY_SIZE_ADDRESS) + env.read_m(BOX_COUNT_ADDRESS)
    for _ in range(actions):
        _, _, terminated, truncated, _ = env.step(b_button)
        if env.read_m(PARTY_SIZE_ADDRESS) + env.read_m(BOX_COUNT_ADDRESS) > owned:
            return True
        if terminated or truncated or env.read_m(BATTLE_TYPE_ADDRESS) != WILD:
            return False
    return False


def load_bank(directory):
    directory = Path(directory)
    rows = json.loads((directory / "bank.json").read_text())
    manifest = json.loads((directory / "bank_manifest.json").read_text())
    for row in rows:
        if row["battle"] not in (AREA, WILD, TRAINER):
            raise ValueError("Unknown bank row type")
        if not (directory / row["file"]).is_file():
            raise ValueError(f"Missing battle snapshot {row['file']}")
    if not rows:
        raise ValueError("Battle bank is empty")
    return rows, manifest


class BattleReplay(gym.Wrapper):
    """Start every episode at a stored snapshot: a battle, or entry into a fresh area.

    Battle starts end when that battle ends. Area starts (overworld, no encounter yet
    in the area) end when the player leaves the area's map or after
    ``max_area_actions``; the LSTM therefore sees every encounter that decides whether
    a later catch is legal. An area row may widen both: ``area_maps`` lists the maps the
    episode may move between (e.g. a town and its buildings) and ``max_actions`` replaces
    ``max_area_actions`` for that row. Ends are time-limit-style truncations (the game continues),
    so SB3 bootstraps. Any single battle lasting ``max_battle_actions`` instead
    terminates with ``timeout_penalty``, like a loss: bootstrapping it would make a
    stall to the cap worth more than losing. LSTM hidden state resets as at any
    episode. The bank is fixed for the whole run.

    Optional extra pools, each its own bank directory: ``multi_bank`` holds battle
    snapshots with two or more Pokemon in the party (episodes end like other battle
    starts); ``poison_bank`` holds overworld snapshots with a living poisoned Pokemon and
    an antidote in the bag. A poison start ends (truncation) on an overworld antidote
    cure or after ``max_poison_actions``; battles met on the way are played out.
    Poison rows with a ``prefix`` (capture_poison_prefixes.py) start in the battle where
    the poisoning happened: the recorded prefix actions are forced in place of the
    policy's (``forced_action`` in info; BattleReward pays nothing for them) so the LSTM
    sees the poisoning and the menus opening; the WRAM hash at the prefix end must match
    the recorded one, and the row's ``max_actions`` caps the actions after it. Only
    poisoned ``train``-split rows are used; healthy controls and held-out rows are for
    evaluation.
    ``poison_share`` and ``multi_share`` are fractions of all replay starts, like
    ``area_share``; with both at 0 the start sequence is unchanged.

    Cure workers use ``poison_stages`` (keep only rows of those stages, e.g. ``("bag",)``),
    ``prefix_tail`` (play all but the last ``prefix_tail`` prefix actions inside reset,
    unseen and unsampled, and force only the rest), ``poison_cap`` (actions allowed after
    the prefix, overriding each row's ``max_actions``) and ``label`` (``training_reset``
    reported in place of "poison").

    ``area_weighting="depth"`` draws an area start's group first (rows grouped by their
    ``checkpoint``, e.g. forest depth; rows without one form one group), uniformly, then a
    row within it; ``None`` keeps uniform draws over all area rows.
    """

    def __init__(
        self,
        env,
        bank,
        seed=0,
        trainer_share=0.5,
        max_battle_actions=4096,
        timeout_penalty=1.0,
        config_sha=None,
        area_share=0.0,
        max_area_actions=2048,
        multi_bank=None,
        multi_share=0.0,
        poison_bank=None,
        poison_share=0.0,
        max_poison_actions=512,
        poison_stages=None,
        prefix_tail=None,
        poison_cap=None,
        label=None,
        area_weighting=None,
    ):
        super().__init__(env)
        if (
            not 0 <= trainer_share <= 1
            or min(area_share, multi_share, poison_share) < 0
            or area_share + multi_share + poison_share > 1
            or min(max_battle_actions, max_area_actions, max_poison_actions) < 1
            or timeout_penalty < 0
            or (multi_share > 0 and multi_bank is None)
            or (poison_share > 0 and poison_bank is None)
        ):
            raise ValueError("Invalid battle replay parameters")
        self.directory = Path(bank)
        self.rows, manifest = load_bank(self.directory)
        if config_sha is not None and manifest["config_sha256"] != config_sha:
            raise ValueError("Battle bank was captured under a different environment config")
        self.extra = {}
        for name, path, share, types in (
            ("multi", multi_bank, multi_share, (WILD, TRAINER)),
            ("poison", poison_bank, poison_share, (AREA,)),
        ):
            if share <= 0:
                continue
            rows, extra_manifest = load_bank(path)
            if name == "poison":
                rows = [
                    r
                    for r in rows
                    if r.get("poisoned", True)
                    and r.get("split") != "heldout"
                    and (poison_stages is None or r.get("stage") in poison_stages)
                ]
                if not rows:
                    raise ValueError("poison bank has no poisoned training rows")
            if config_sha is not None and extra_manifest["config_sha256"] != config_sha:
                raise ValueError(f"{name} bank was captured under a different environment config")
            if any(
                r["battle"] not in (types if "prefix" not in r else (WILD, TRAINER)) for r in rows
            ):
                raise ValueError(f"{name} bank holds the wrong start type")
            self.extra[name] = (Path(path), rows, share)
        self.max_poison_actions = max_poison_actions
        if (prefix_tail is not None and prefix_tail < 1) or (
            poison_cap is not None and poison_cap < 1
        ):
            raise ValueError("Invalid battle replay parameters")
        self.prefix_tail, self.poison_cap, self.label = prefix_tail, poison_cap, label
        self.prefix, self.prefix_at = (), 0
        self.cures = None
        self.pool = None
        self.by_type = {
            t: [r for r in self.rows if r["battle"] == t] for t in (AREA, WILD, TRAINER)
        }
        self.trainer_share, self.area_share = trainer_share, area_share
        if area_weighting not in (None, "depth"):
            raise ValueError("area_weighting must be None or 'depth'")
        # "depth": draw an area start's group (forest-depth rows by their "checkpoint"; all
        # other area rows together) uniformly, then a row in it uniformly.
        self.area_groups = None
        if area_weighting == "depth":
            groups = {}
            for r in self.by_type[AREA]:
                groups.setdefault(r.get("checkpoint", "other"), []).append(r)
            self.area_groups = [groups[k] for k in sorted(groups, key=str)]
        battle_starts = area_share + multi_share + poison_share < 1
        if (
            (area_share > 0 and not self.by_type[AREA])
            or (battle_starts and trainer_share > 0 and not self.by_type[TRAINER])
            or (battle_starts and trainer_share < 1 and not self.by_type[WILD])
        ):
            raise ValueError("Battle bank lacks a start type these shares require")
        self.rng = np.random.default_rng(seed)
        self.max_battle_actions = max_battle_actions
        self.max_area_actions = max_area_actions
        self.timeout_penalty = timeout_penalty
        self.active = None
        self.actions = 0
        self.battle_actions = 0
        self.original_step = 0
        self.stats = Counter()

    def _choose(self):
        """(pool name, directory, rows) for the next start."""
        if self.rng.random() < self.area_share:
            return "area", self.directory, self.by_type[AREA]
        if self.extra:
            # Conditional on not being an area start; drawn only when extras exist, so
            # runs without them keep their original start sequence.
            u, rest = self.rng.random(), 1.0 - self.area_share
            for name in ("poison", "multi"):
                if name not in self.extra:
                    continue
                directory, rows, share = self.extra[name]
                if u < share / rest:
                    if name == "multi" and len({r["battle"] for r in rows}) == 2:
                        kind = TRAINER if self.rng.random() < self.trainer_share else WILD
                        rows = [r for r in rows if r["battle"] == kind]
                    return name, directory, rows
                u -= share / rest
        kind = TRAINER if self.rng.random() < self.trainer_share else WILD
        return "battle", self.directory, self.by_type[kind]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.pool, directory, pool = self._choose()
        if self.pool == "area" and self.area_groups:
            pool = self.area_groups[int(self.rng.integers(len(self.area_groups)))]
        row = pool[int(self.rng.integers(len(pool)))]
        kind = row["battle"]
        blob = (directory / row["file"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != row["sha256"]:
            raise ValueError("Battle snapshot hash mismatch")
        obs = restore(self.env.unwrapped, blob)
        restored = self.env.unwrapped.read_m(BATTLE_TYPE_ADDRESS)
        if (restored if restored in (WILD, TRAINER) else AREA) != row["battle"]:
            raise ValueError("Restored snapshot is not in the recorded context")
        prefix = tuple(row.get("prefix", ()))
        if not prefix and hasattr(self.env.unwrapped, "apply_start_items"):
            # Snapshots predate start items; prefix rows keep their recorded bag, since the
            # replayed actions and the WRAM check depend on it.
            self.env.unwrapped.apply_start_items()
        if self.prefix_tail is not None and len(prefix) > self.prefix_tail:
            # Unseen head: emulated here, so it costs no samples; bookkeeping restarts below.
            for a in prefix[: -self.prefix_tail]:
                obs, _, terminated, truncated, _ = self.env.step(a)
                if terminated or truncated:
                    raise ValueError("Prefix head ended the episode")
            self.stats["prefix_head_actions"] += len(prefix) - self.prefix_tail
            prefix = prefix[-self.prefix_tail :]
        # Report only this branch; restored reward accounting is retained. The
        # step counter only drives the time limit (no reward reads it); restart it so
        # a late-episode snapshot gets its whole branch, bounded by the caps here.
        base = self.env.unwrapped
        base.episode_return = 0.0
        base.path_reward_total = 0.0
        self.original_step, base.step_count = base.step_count, 0
        self.active, self.actions, self.battle_actions = row, 0, 0
        self.prefix, self.prefix_at = prefix, 0
        self.cap = self.poison_cap or row.get("max_actions", self.max_poison_actions)
        if self.pool == "poison" and not self.prefix:
            self._poison_start()
        label = "poison" if self.pool == "poison" else "area" if kind == AREA else f"battle{kind}"
        self.stats[f"starts_{'multi_' if self.pool == 'multi' else ''}{label}"] += 1
        extra = {}
        if row.get("lstm_file"):
            # The policy's memory at the snapshot (lstm_inject.MemoryRecurrentPPO loads it;
            # other algorithms ignore it). Not with prefix rows: forced actions come first.
            if prefix:
                raise ValueError("A row cannot carry both a prefix and a saved LSTM state")
            blob = (directory / row["lstm_file"]).read_bytes()
            if hashlib.sha256(blob).hexdigest() != row["lstm_sha256"]:
                raise ValueError("Saved LSTM state hash mismatch")
            with np.load(io.BytesIO(blob)) as z:
                extra["lstm_state"] = {k: z[k] for k in ("pi_h", "pi_c", "vf_h", "vf_c")}
            self.stats["starts_with_lstm_state"] += 1
        return obs, dict(info, **self._info(), **extra)

    def _poison_start(self):
        self.cures = CureWatch(self.env.unwrapped)
        if not poisoned_alive(self.env.unwrapped) or self.cures.antidotes < 1:
            raise ValueError("Poison start lacks a living poisoned Pokemon or an antidote")

    def _forced(self, action):
        """Play one prefix action in place of the policy's."""
        action = self.prefix[self.prefix_at]
        self.prefix_at += 1
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.stats["prefix_actions"] += 1
        info = dict(info, forced_action=True)
        end = None
        if terminated or truncated:
            end = info.get("end_reason")
        elif self.prefix_at == len(self.prefix):
            if wram_sha(self.env.unwrapped) != self.active.get("prefix_wram_sha256"):
                end = "prefix_mismatch"
            else:
                self._poison_start()
        if end is not None:
            # Never expected: the prefix was verified at capture. Stop without bootstrap
            # noise by truncating; the counter makes any occurrence visible.
            truncated = True
            info = dict(info, end_reason=end)
            self.stats[f"end_{end}"] += 1
            self.stats["prefix_failed"] += 1
        return obs, reward, terminated, truncated, dict(info, **self._info())

    def _info(self):
        reset = "area" if self.active["battle"] == AREA else "battle"
        return {
            "training_reset": (self.label or self.pool)
            if self.pool == "poison"
            else self.pool
            if self.pool == "multi"
            else reset,
            "battle_source": self.active,
            "battle_replay_actions": self.actions,
            "prefix_actions": self.prefix_at,
            "restart_original_step": self.original_step,
        }

    def step(self, action):
        if self.prefix_at < len(self.prefix):
            return self._forced(action)
        obs, reward, terminated, truncated, info = self.env.step(action)
        base = self.env.unwrapped
        self.actions += 1
        self.stats["actions"] += 1
        in_battle = base.read_m(BATTLE_TYPE_ADDRESS) in (WILD, TRAINER)
        self.battle_actions = self.battle_actions + 1 if in_battle else 0
        if not (terminated or truncated):
            end = None
            cured = self.cures.step(in_battle) if self.pool == "poison" else 0
            if self.battle_actions >= self.max_battle_actions:
                reward -= self.timeout_penalty
                end = "battle_timeout"
            elif self.pool == "poison":
                if cured:
                    end = "antidote_cure"
                elif not in_battle and self.actions >= self.cap:
                    end = "poison_timeout"
            elif self.active["battle"] != AREA:
                if not in_battle:
                    end = "battle_over"
            elif not in_battle and base.get_game_coords()[2] not in self.active.get(
                "area_maps", (self.active["map"],)
            ):
                end = "left_area"
            elif self.actions >= self.active.get("max_actions", self.max_area_actions):
                end = "area_timeout"
            if end == "battle_timeout":
                # Scored like a loss (which terminates): no bootstrap, so a stall to the
                # cap cannot be worth more than losing the fight.
                terminated = True
                info = dict(info, end_reason=end)
            elif end:
                truncated = True
                info = dict(info, end_reason=end)
        if terminated or truncated:
            self.stats[f"end_{info['end_reason']}"] += 1
        return obs, reward, terminated, truncated, dict(info, **self._info())

    def replay_stats(self):
        return dict(self.stats)
