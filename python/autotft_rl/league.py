"""AlphaStar-Style Population League, PFSP Matchmaking & High-Regret Counterfactual Buffer
(`PLAN_v3.0.md` §7.3, §9.1, §11 M5).

Prevents pure self-play ecosystem collapse by mixing four distinct lobby populations:
1. **Main Agent** — optimizes Top-10 Challenger Asymmetric LP + CVaR across the full mix
2. **Past Checkpoints** — frozen historical snapshots of earlier Main generations
3. **Main Exploiter** — cloned from BC/Main and trained specifically to punish Main's
   weaknesses (e.g. high-tempo pressure / reroll spikes)
4. **Reality-Calibrated Opponent Bots** — profiles extracted from live Auto-Scout
   trajectories by `autotft_flywheel.opponent_calibration` and passed directly to
   Rust `VecMacroEnv.set_opponent_mix(...)`

Also implements:
- Prioritized Fictitious Self-Play (PFSP) sampling weights
- Elo + Challenger LP rating updates per league participant
- `HighRegretTurn` & `HighRegretBuffer` extracting catastrophic HP swings / bottom-3
  turns (from both PPO rollouts and live GUI `HighRegretRecord` streams) for prioritized
  counterfactual resampling updates.
"""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Mapping, Optional, Sequence

from .bc_trainer import ExpertMacroPolicy, load_position_priors_json
from .model import (
    ACTION_MASK_LEN,
    OBS_FLAT_LEN,
    EntityTransformerPolicy,
    is_action_tuple_legal,
    utc_now_iso,
)
from .rewards import placement_to_challenger_lp

# Default Reality-Calibrated opponent profiles matching Rust `VecMacroEnv.set_opponent_mix` schema
DEFAULT_CALIBRATED_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "profile_id": "calibrated_tempo_kda",
        "style": "tempo_aggressive",
        "econ_target_gold": 30,
        "aggression": 0.78,
        "reroll_bias": 0.25,
        "slam_item_bias": 0.85,
        "board_focus": "KDA",
    },
    {
        "profile_id": "calibrated_econ_pentakill",
        "style": "standard_econ",
        "econ_target_gold": 50,
        "aggression": 0.45,
        "reroll_bias": 0.20,
        "slam_item_bias": 0.65,
        "board_focus": "Pentakill",
    },
    {
        "profile_id": "calibrated_reroll_punk",
        "style": "reroll",
        "econ_target_gold": 50,
        "aggression": 0.55,
        "reroll_bias": 0.85,
        "slam_item_bias": 0.75,
        "board_focus": "Country",
    },
    {
        "profile_id": "calibrated_meta_truedamage",
        "style": "calibrated_meta",
        "econ_target_gold": 40,
        "aggression": 0.65,
        "reroll_bias": 0.35,
        "slam_item_bias": 0.80,
        "board_focus": "TrueDamage",
    },
    {
        "profile_id": "calibrated_exploiter_rush",
        "style": "exploiter_rush",
        "econ_target_gold": 20,
        "aggression": 0.92,
        "reroll_bias": 0.40,
        "slam_item_bias": 0.95,
        "board_focus": "Heartsteel",
    },
    {
        "profile_id": "calibrated_econ_frontman",
        "style": "standard_econ",
        "econ_target_gold": 50,
        "aggression": 0.40,
        "reroll_bias": 0.15,
        "slam_item_bias": 0.60,
        "board_focus": "Frontman",
    },
    {
        "profile_id": "calibrated_meta_hitmaker",
        "style": "calibrated_meta",
        "econ_target_gold": 45,
        "aggression": 0.60,
        "reroll_bias": 0.30,
        "slam_item_bias": 0.78,
        "board_focus": "Hitmaker",
    },
)


def sanitize_opponent_profile(raw: Mapping[str, Any], default_style: str = "calibrated_meta") -> dict[str, Any]:
    """Normalizes any opponent profile dict into the exact Rust `set_opponent_mix` schema."""
    return {
        "style": str(raw.get("style", default_style)),
        "econ_target_gold": max(0, min(100, int(raw.get("econ_target_gold", 40)))),
        "aggression": max(0.0, min(1.0, float(raw.get("aggression", 0.5)))),
        "reroll_bias": max(0.0, min(1.0, float(raw.get("reroll_bias", 0.3)))),
        "slam_item_bias": max(0.0, min(1.0, float(raw.get("slam_item_bias", 0.7)))),
        "board_focus": str(raw.get("board_focus", "")),
    }


# ---------------------------------------------------------------------------
# League Opponent Entry
# ---------------------------------------------------------------------------


@dataclass
class OpponentEntry:
    entry_id: str
    role: str  # "main" | "past_checkpoint" | "main_exploiter" | "calibrated_bot"
    model_path: Optional[str] = None
    bot_profile: Optional[dict[str, Any]] = None
    elo: float = 1500.0
    challenger_lp: float = 1000.0
    games_played: int = 0
    main_score_ema: float = 0.5  # Main's EMA score [0..1] vs this opponent (drives PFSP)
    avg_placement: float = 4.5
    created_step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    policy: Optional[EntityTransformerPolicy] = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "role": self.role,
            "model_path": self.model_path,
            "bot_profile": dict(self.bot_profile) if self.bot_profile is not None else None,
            "elo": round(self.elo, 3),
            "challenger_lp": round(self.challenger_lp, 3),
            "games_played": self.games_played,
            "main_score_ema": round(self.main_score_ema, 6),
            "avg_placement": round(self.avg_placement, 4),
            "created_step": self.created_step,
            "has_live_policy": self.policy is not None,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OpponentEntry":
        return cls(
            entry_id=str(data["entry_id"]),
            role=str(data["role"]),
            model_path=data.get("model_path"),
            bot_profile=dict(data["bot_profile"]) if data.get("bot_profile") else None,
            elo=float(data.get("elo", 1500.0)),
            challenger_lp=float(data.get("challenger_lp", 1000.0)),
            games_played=int(data.get("games_played", 0)),
            main_score_ema=float(data.get("main_score_ema", 0.5)),
            avg_placement=float(data.get("avg_placement", 4.5)),
            created_step=int(data.get("created_step", 0)),
            metadata=dict(data.get("metadata", {})),
            policy=None,
        )


# ---------------------------------------------------------------------------
# High-Regret Turn Extraction & Counterfactual Priority Buffer
# ---------------------------------------------------------------------------


@dataclass
class HighRegretTurn:
    turn_id: str
    obs: list[float]  # len 2400
    mask: list[int]  # len 2040
    taken_action: tuple[int, int, int]
    counterfactual_action: Optional[tuple[int, int, int]]
    hp_delta: float
    placement: int
    regret_score: float
    stage: int = 1
    round_num: int = 1
    gold: int = 0
    level: int = 1
    hp: int = 100
    source: str = "ppo_rollout"  # "ppo_rollout" | "live_gui"
    reason: str = ""

    def to_dict(self, include_tensors: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "turn_id": self.turn_id,
            "taken_action": list(self.taken_action),
            "counterfactual_action": (
                list(self.counterfactual_action) if self.counterfactual_action is not None else None
            ),
            "hp_delta": round(float(self.hp_delta), 4),
            "placement": int(self.placement),
            "regret_score": round(float(self.regret_score), 6),
            "stage": int(self.stage),
            "round_num": int(self.round_num),
            "gold": int(self.gold),
            "level": int(self.level),
            "hp": int(self.hp),
            "source": self.source,
            "reason": self.reason,
        }
        if include_tensors:
            out["obs"] = [float(x) for x in self.obs]
            out["mask"] = [int(x) for x in self.mask]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HighRegretTurn":
        taken = data.get("taken_action") or data.get("last_action_tuple") or (9, 0, 0)
        cf = data.get("counterfactual_action")
        return cls(
            turn_id=str(data.get("turn_id", f"hr_{id(data)}")),
            obs=[float(x) for x in (data.get("obs") or data.get("obs_vec") or [])],
            mask=[int(x) for x in (data.get("mask") or data.get("mask_vec") or [])],
            taken_action=(int(taken[0]), int(taken[1]), int(taken[2])),
            counterfactual_action=(
                (int(cf[0]), int(cf[1]), int(cf[2])) if cf is not None and len(cf) == 3 else None
            ),
            hp_delta=float(data.get("hp_delta", 0.0)),
            placement=int(data.get("placement") or data.get("final_placement") or 8),
            regret_score=float(data.get("regret_score", 1.0)),
            stage=int(data.get("stage", 1)),
            round_num=int(data.get("round_num", 1)),
            gold=int(data.get("gold", 0)),
            level=int(data.get("level", 1)),
            hp=int(data.get("hp", data.get("hp_after", 50))),
            source=str(data.get("source", "live_gui")),
            reason=str(data.get("reason", "")),
        )


class HighRegretBuffer:
    """Bounded priority buffer storing High-Regret turns for counterfactual resampling."""

    def __init__(
        self,
        max_size: int = 4096,
        *,
        hp_loss_threshold: float = 10.0,
        bottom_placement_threshold: int = 6,
        seed: int = 2026,
        data_dir: Optional[str | Path] = None,
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    ) -> None:
        self.max_size = max(16, int(max_size))
        self.hp_loss_threshold = float(hp_loss_threshold)
        self.bottom_placement_threshold = int(bottom_placement_threshold)
        self._turns: list[HighRegretTurn] = []
        self._seq: int = 0
        self._seed: int = int(seed)
        self._data_dir: Optional[str | Path] = data_dir
        self._teacher_style: str = "exploiter_rush"
        self._position_priors, self._position_priors_path, self._position_priors_sha256 = (
            load_position_priors_json(position_priors)
        )
        self._expert = ExpertMacroPolicy(
            style=self._teacher_style,
            seed=seed,
            data_dir=data_dir,
            position_priors=self._position_priors,
        )

    def configure_teacher(
        self,
        data_dir: Optional[str | Path] = None,
        style: str = "exploiter_rush",
        *,
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    ) -> None:
        """Aligns the counterfactual teacher with the active datapack, positioning priors & BC/DAgger style."""
        if data_dir is not None:
            self._data_dir = data_dir
        self._teacher_style = str(style)
        if position_priors is not None:
            self._position_priors, self._position_priors_path, self._position_priors_sha256 = (
                load_position_priors_json(position_priors)
            )
        self._expert = ExpertMacroPolicy(
            style=self._teacher_style,
            seed=self._seed,
            data_dir=self._data_dir,
            position_priors=self._position_priors,
        )

    def set_context(
        self,
        *,
        data_dir: Optional[str | Path] = None,
        style: str = "exploiter_rush",
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    ) -> None:
        """Backwards-compatible alias for `configure_teacher`."""
        self.configure_teacher(
            data_dir=data_dir,
            style=style,
            position_priors=position_priors,
        )

    def __len__(self) -> int:
        return len(self._turns)

    @property
    def turns(self) -> list[HighRegretTurn]:
        return list(self._turns)

    def add(self, turn: HighRegretTurn) -> bool:
        """Inserts a valid High-Regret turn, evicting the lowest-regret item if full."""
        if len(turn.obs) != OBS_FLAT_LEN or len(turn.mask) != ACTION_MASK_LEN:
            return False
        if (
            turn.counterfactual_action is None
            or not is_action_tuple_legal(turn.mask, turn.counterfactual_action)
            or (turn.counterfactual_action[0] == 5 and turn.counterfactual_action[1] < 28)
        ):
            turn.counterfactual_action = self._expert.select_action(turn.obs, turn.mask)
        if not is_action_tuple_legal(turn.mask, turn.counterfactual_action):
            return False
        if turn.counterfactual_action[0] == 5 and turn.counterfactual_action[1] < 28:
            return False

        if len(self._turns) < self.max_size:
            self._turns.append(turn)
            return True

        # Evict lowest-regret turn if new turn has strictly higher regret
        min_idx = min(range(len(self._turns)), key=lambda i: self._turns[i].regret_score)
        if turn.regret_score > self._turns[min_idx].regret_score:
            self._turns[min_idx] = turn
            return True
        return False

    def extract_from_episode(
        self,
        steps: Sequence[Mapping[str, Any]],
        *,
        final_placement: int,
        source: str = "ppo_rollout",
        max_turns_per_episode: int = 8,
    ) -> int:
        """Scans an episode's step records and extracts turns with large negative HP swings
        or severe placement drops, annotating each with a counterfactual legal action.
        """
        pl = max(1, min(8, int(final_placement)))
        candidates: list[tuple[float, Mapping[str, Any], str]] = []
        placement_regret = max(0.0, float(pl - 4)) * 0.55

        for step_rec in steps:
            hp_delta = float(step_rec.get("hp_delta", 0.0))
            val_pred = float(step_rec.get("value", 0.0))
            lp_norm = placement_to_challenger_lp(pl) / 35.0
            val_overconf = max(0.0, val_pred - lp_norm)

            severe_hp_loss = hp_delta <= -self.hp_loss_threshold
            bad_finish = pl >= self.bottom_placement_threshold

            obs_raw = step_rec.get("obs")
            act = step_rec.get("action")
            # Detect tactical blunders directly from Player-View state:
            # (a) selling own board unit (action_type=5, arg0 < 28)
            # (b) skipping bench->board deploy while under team cap with units on bench
            sold_board = (
                act is not None and int(act[0]) == 5 and int(act[1]) < 28
            )
            missed_deploy = (
                obs_raw is not None
                and len(obs_raw) >= 23
                and float(obs_raw[22]) > 0.5
                and float(obs_raw[15]) > 0.05
                and act is not None
                and int(act[0]) != 6
            )
            gold_hoard_late = (
                obs_raw is not None
                and len(obs_raw) >= 12
                and float(obs_raw[3]) * 8.0 >= 3.5
                and float(obs_raw[6]) * 100.0 >= 55.0
                and float(obs_raw[8]) * 10.0 < 8.0
                and act is not None
                and int(act[0]) not in (2, 0, 1)
            )

            if not (severe_hp_loss or bad_finish or sold_board or missed_deploy or gold_hoard_late):
                continue

            score = (
                abs(min(0.0, hp_delta)) * 0.12
                + placement_regret
                + val_overconf * 0.45
                + (2.5 if sold_board else 0.0)
                + (1.2 if missed_deploy else 0.0)
                + (1.8 if gold_hoard_late else 0.0)
            )
            if sold_board:
                reason = f"board_sell_blunder(place={pl})"
            elif gold_hoard_late:
                reason = f"late_gold_hoard(place={pl})"
            elif missed_deploy:
                reason = f"missed_deploy_under_cap(place={pl})"
            elif severe_hp_loss:
                reason = f"hp_swing({hp_delta:+.1f})_place({pl})"
            else:
                reason = f"bottom_finish(place={pl},val_err={val_overconf:.2f})"
            candidates.append((score, step_rec, reason))

        candidates.sort(key=lambda x: x[0], reverse=True)
        added = 0
        for score, rec, reason in candidates[: max(1, int(max_turns_per_episode))]:
            obs_raw = rec.get("obs")
            mask_raw = rec.get("mask")
            act = rec.get("action")
            if obs_raw is None or mask_raw is None or act is None:
                continue
            obs_list = list(obs_raw)
            mask_list = [int(x) for x in mask_raw]
            if len(obs_list) != OBS_FLAT_LEN or len(mask_list) != ACTION_MASK_LEN:
                continue
            cf_action = self._expert.select_action(obs_list, mask_list)
            self._seq += 1
            turn = HighRegretTurn(
                turn_id=f"{source}_{self._seq:06d}",
                obs=obs_list,
                mask=mask_list,
                taken_action=(int(act[0]), int(act[1]), int(act[2])),
                counterfactual_action=cf_action,
                hp_delta=float(rec.get("hp_delta", 0.0)),
                placement=pl,
                regret_score=max(0.05, float(score)),
                stage=int(rec.get("stage", 1)),
                round_num=int(rec.get("round_num", rec.get("round", 1))),
                gold=int(rec.get("gold", 0)),
                level=int(rec.get("level", 1)),
                hp=int(rec.get("hp", 50)),
                source=source,
                reason=reason,
            )
            if self.add(turn):
                added += 1
        return added

    def ingest_external_records(
        self,
        records_or_path: str | Path | Sequence[Mapping[str, Any] | HighRegretTurn],
    ) -> int:
        """Ingests `HighRegretTurn`s or live GUI `HighRegretRecord` dicts / `.jsonl` files."""
        items: list[Any] = []
        if isinstance(records_or_path, (str, Path)):
            p = Path(records_or_path)
            if not p.exists():
                return 0
            text = p.read_text(encoding="utf-8").strip()
            if not text:
                return 0
            if text.startswith("[") or text.startswith("{"):
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, list):
                        items.extend(parsed)
                    elif isinstance(parsed, dict):
                        items.extend(parsed.get("turns", [parsed]))
                except json.JSONDecodeError:
                    for line in text.splitlines():
                        line = line.strip()
                        if line:
                            items.append(json.loads(line))
            else:
                for line in text.splitlines():
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
        else:
            items = list(records_or_path)

        added = 0
        for item in items:
            if isinstance(item, HighRegretTurn):
                if self.add(item):
                    added += 1
            elif isinstance(item, Mapping):
                self._seq += 1
                raw = dict(item)
                raw.setdefault("turn_id", f"ext_{self._seq:06d}")
                raw.setdefault("source", "live_gui")
                turn = HighRegretTurn.from_dict(raw)
                if self.add(turn):
                    added += 1
        return added

    def sample_batch(
        self,
        batch_size: int,
        *,
        priority_exponent: float = 0.7,
        seed: int = 0,
    ) -> list[HighRegretTurn]:
        """Prioritized sampling proportional to `regret_score ** priority_exponent`."""
        n = len(self._turns)
        if n == 0 or batch_size <= 0:
            return []
        rng = random.Random(seed)
        alpha = max(0.0, float(priority_exponent))
        weights = [max(1e-4, float(t.regret_score)) ** alpha for t in self._turns]
        total_w = sum(weights)
        if total_w <= 0.0:
            weights = [1.0] * n
        k = min(int(batch_size), n)
        # Weighted sampling without replacement when k <= n for diverse minibatches
        chosen: list[HighRegretTurn] = []
        avail_idxs = list(range(n))
        avail_w = list(weights)
        for _ in range(k):
            tot = sum(avail_w)
            if tot <= 0.0:
                pick_pos = rng.randrange(len(avail_idxs))
            else:
                r = rng.random() * tot
                acc = 0.0
                pick_pos = len(avail_idxs) - 1
                for pos, w in enumerate(avail_w):
                    acc += w
                    if r <= acc:
                        pick_pos = pos
                        break
            chosen.append(self._turns[avail_idxs.pop(pick_pos)])
            avail_w.pop(pick_pos)
        return chosen

    @staticmethod
    def pack_counterfactual_batch(
        turns: Sequence[HighRegretTurn],
    ) -> tuple[array, bytearray, list[tuple[int, int, int]], list[float], list[float]]:
        """Packs sampled `HighRegretTurn`s into flat PEP 3118 buffers for counterfactual updates."""
        obs_buf = array("f")
        mask_buf = bytearray()
        actions: list[tuple[int, int, int]] = []
        weights: list[float] = []
        value_targets: list[float] = []

        for t in turns:
            target_act = t.counterfactual_action if t.counterfactual_action is not None else t.taken_action
            obs_buf.extend(t.obs)
            mask_buf.extend(int(x) & 0xFF for x in t.mask)
            actions.append(target_act)
            weights.append(max(0.40, min(1.25, 0.55 + 0.20 * float(t.regret_score))))
            # Encourage critic to accurately price tail risk on high-regret states
            value_targets.append(placement_to_challenger_lp(max(1, min(8, t.placement))) / 35.0)
        return obs_buf, mask_buf, actions, weights, value_targets

    def save_json(self, path: str | Path, *, include_tensors: bool = True) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "saved_at": utc_now_iso(),
            "count": len(self._turns),
            "summary": self.summary(),
            "turns": [t.to_dict(include_tensors=include_tensors) for t in self._turns],
        }
        out.write_text(json.dumps(payload), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path, *, max_size: int = 4096) -> "HighRegretBuffer":
        buf = cls(max_size=max_size)
        buf.ingest_external_records(path)
        return buf

    def summary(self) -> dict[str, Any]:
        n = len(self._turns)
        if n == 0:
            return {
                "count": 0,
                "max_size": self.max_size,
                "mean_regret": 0.0,
                "max_regret": 0.0,
                "mean_hp_delta": 0.0,
                "sources": {},
                "position_priors_used": self._position_priors is not None,
                "position_priors_sha256": self._position_priors_sha256,
            }
        src_counts: dict[str, int] = {}
        for t in self._turns:
            src_counts[t.source] = src_counts.get(t.source, 0) + 1
        return {
            "count": n,
            "max_size": self.max_size,
            "mean_regret": round(statistics.fmean(t.regret_score for t in self._turns), 4),
            "max_regret": round(max(t.regret_score for t in self._turns), 4),
            "mean_hp_delta": round(statistics.fmean(t.hp_delta for t in self._turns), 4),
            "sources": src_counts,
            "position_priors_used": self._position_priors is not None,
            "position_priors_sha256": self._position_priors_sha256,
        }


# ---------------------------------------------------------------------------
# AlphaStar Population League & PFSP Matchmaker
# ---------------------------------------------------------------------------


@dataclass
class LeagueConfig:
    pfsp_p: float = 2.0
    pfsp_mode: str = "hard"  # "hard" | "variance" | "hard_variance"
    calibrated_bot_fraction: float = 0.45
    past_checkpoint_fraction: float = 0.30
    exploiter_fraction: float = 0.25
    elo_k_factor: float = 24.0
    score_ema_alpha: float = 0.12
    max_past_checkpoints: int = 8
    max_exploiters: int = 3
    high_regret_max_size: int = 4096
    seed: int = 2026

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LobbyMixPlan:
    num_envs: int
    seat_profiles_per_env: list[list[dict[str, Any]]]
    neural_models: list[Any]
    seat_assignments: list[list[int]]
    seat_entry_ids: list[list[str]]
    role_counts: dict[str, int]


class PopulationLeague:
    """AlphaStar-style Population League with PFSP matchmaking, Elo/LP tracking & High-Regret buffer."""

    def __init__(
        self,
        config: Optional[LeagueConfig] = None,
        *,
        main_policy: Optional[EntityTransformerPolicy] = None,
        calibrated_profiles: Optional[Any] = None,
        data_dir: Optional[str | Path] = None,
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
        opponent_pool_provenance: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.config = config if config is not None else LeagueConfig()
        self._rng = random.Random(self.config.seed)

        self.main_entry = OpponentEntry(
            entry_id=main_policy.model_id if main_policy is not None else "TFT-A1",
            role="main",
            elo=1500.0,
            challenger_lp=1200.0,
            policy=main_policy,
        )
        self.past_checkpoints: list[OpponentEntry] = []
        self.exploiters: list[OpponentEntry] = []
        self.calibrated_bots: list[OpponentEntry] = []
        self.opponent_pool_provenance: dict[str, Any] = (
            dict(opponent_pool_provenance) if opponent_pool_provenance is not None else {}
        )
        self.high_regret_buffer = HighRegretBuffer(
            max_size=self.config.high_regret_max_size,
            seed=self.config.seed,
            data_dir=data_dir,
            position_priors=position_priors,
        )
        self.total_league_games: int = 0

        if calibrated_profiles is not None:
            self.update_calibrated_opponents(
                calibrated_profiles, provenance=opponent_pool_provenance
            )
        else:
            self.update_calibrated_opponents(
                DEFAULT_CALIBRATED_PROFILES,
                provenance=opponent_pool_provenance or {"source": "default_calibrated_profiles"},
            )

    def set_main_policy(self, policy: EntityTransformerPolicy) -> None:
        self.main_entry.policy = policy
        self.main_entry.entry_id = policy.model_id

    def update_calibrated_opponents(
        self,
        profiles_or_pool: Any,
        *,
        provenance: Optional[Mapping[str, Any]] = None,
    ) -> list[OpponentEntry]:
        """Updates Reality-Calibrated Opponent Bot profiles (from `opponent_calibration.py`
        or `reality_calibrated_rust_mix.json`) while preserving full provenance metadata."""
        pool_obj = profiles_or_pool
        extracted_prov: dict[str, Any] = {}
        if not isinstance(pool_obj, Mapping) and hasattr(pool_obj, "to_dict"):
            try:
                as_d = pool_obj.to_dict()
                if isinstance(as_d, Mapping):
                    pool_obj = as_d
            except Exception:
                pass

        if isinstance(pool_obj, Mapping):
            raw_list = (
                pool_obj.get("seat_profiles")
                or pool_obj.get("profiles")
                or pool_obj.get("opponents")
                or pool_obj.get("rust_opponent_mix")
                or pool_obj.get("seat_profiles_7")
                or []
            )
            if isinstance(raw_list, list) and raw_list and isinstance(raw_list[0], list):
                raw_list = list(raw_list[0])
            if isinstance(pool_obj.get("provenance"), Mapping):
                extracted_prov.update(dict(pool_obj["provenance"]))
            for k in (
                "source",
                "source_type",
                "source_name",
                "data_source",
                "calibration_source",
                "pool_id",
                "pool_path",
                "pool_sha256",
                "generated_at",
                "g5_calibrated_config_sha256",
                "metatft_matches",
                "live_metatft_matches",
                "rust_heuristic_ceiling_detected",
                "stage_4_2_calibration",
            ):
                if k in pool_obj and pool_obj[k] is not None:
                    extracted_prov[k] = pool_obj[k]
        else:
            raw_list = list(pool_obj)

        used_default = False
        if not raw_list:
            raw_list = list(DEFAULT_CALIBRATED_PROFILES)
            used_default = True

        existing_by_id = {e.entry_id: e for e in self.calibrated_bots}
        updated: list[OpponentEntry] = []
        for idx, raw in enumerate(raw_list):
            if not isinstance(raw, Mapping):
                continue
            eid = str(raw.get("profile_id") or raw.get("entry_id") or f"calibrated_bot_{idx}")
            clean = sanitize_opponent_profile(raw)
            prev = existing_by_id.get(eid)
            if prev is not None:
                prev.bot_profile = clean
                prev.metadata["updated_at"] = utc_now_iso()
                updated.append(prev)
            else:
                updated.append(
                    OpponentEntry(
                        entry_id=eid,
                        role="calibrated_bot",
                        bot_profile=clean,
                        elo=1480.0,
                        challenger_lp=1100.0,
                        metadata={"source": "reality_calibrated"},
                    )
                )
        if not updated:
            used_default = True
            for idx, raw in enumerate(DEFAULT_CALIBRATED_PROFILES):
                eid = str(raw.get("profile_id") or f"calibrated_bot_{idx}")
                updated.append(
                    OpponentEntry(
                        entry_id=eid,
                        role="calibrated_bot",
                        bot_profile=sanitize_opponent_profile(raw),
                        elo=1480.0,
                        challenger_lp=1100.0,
                        metadata={"source": "default_calibrated_profiles"},
                    )
                )

        self.calibrated_bots = updated
        if extracted_prov:
            self.opponent_pool_provenance.update(extracted_prov)
        if provenance is not None:
            self.opponent_pool_provenance.update(dict(provenance))
        if used_default and "source" not in self.opponent_pool_provenance:
            self.opponent_pool_provenance["source"] = "default_calibrated_profiles"
        self.opponent_pool_provenance["calibrated_bot_count"] = len(self.calibrated_bots)
        self.opponent_pool_provenance["calibrated_styles"] = sorted(
            {str((e.bot_profile or {}).get("style", "unknown")) for e in self.calibrated_bots}
        )
        return list(self.calibrated_bots)

    def register_past_checkpoint(
        self,
        policy: EntityTransformerPolicy,
        *,
        entry_id: Optional[str] = None,
        checkpoint_path: Optional[str | Path] = None,
        step: int = 0,
    ) -> OpponentEntry:
        """Snapshots a frozen copy of Main Agent into the Past Checkpoints pool."""
        eid = entry_id or f"past_{policy.model_id}_s{step}_{len(self.past_checkpoints)}"
        frozen = policy.clone(model_id=eid, seed_offset=len(self.past_checkpoints) + 1)
        entry = OpponentEntry(
            entry_id=eid,
            role="past_checkpoint",
            model_path=str(checkpoint_path) if checkpoint_path is not None else None,
            bot_profile=sanitize_opponent_profile({"style": "standard_econ"}),
            elo=self.main_entry.elo,
            challenger_lp=self.main_entry.challenger_lp,
            created_step=int(step),
            policy=frozen,
            metadata={"parent_id": policy.model_id},
        )
        self.past_checkpoints.append(entry)
        if len(self.past_checkpoints) > self.config.max_past_checkpoints:
            # Keep the earliest anchor (BC/gen0) + newest checkpoints
            self.past_checkpoints.pop(1 if len(self.past_checkpoints) > 2 else 0)
        return entry

    def register_exploiter(
        self,
        policy: EntityTransformerPolicy,
        *,
        entry_id: Optional[str] = None,
        checkpoint_path: Optional[str | Path] = None,
        step: int = 0,
    ) -> OpponentEntry:
        """Registers or refreshes a Main Exploiter neural opponent in the league."""
        eid = entry_id or f"exploiter_{len(self.exploiters)}_s{step}"
        for existing in self.exploiters:
            if existing.entry_id == eid:
                existing.policy = policy
                existing.model_path = str(checkpoint_path) if checkpoint_path is not None else existing.model_path
                existing.created_step = int(step)
                return existing

        entry = OpponentEntry(
            entry_id=eid,
            role="main_exploiter",
            model_path=str(checkpoint_path) if checkpoint_path is not None else None,
            bot_profile=sanitize_opponent_profile(
                {
                    "style": "exploiter_rush",
                    "econ_target_gold": 20,
                    "aggression": 0.90,
                    "reroll_bias": 0.45,
                    "slam_item_bias": 0.95,
                }
            ),
            elo=self.main_entry.elo,
            challenger_lp=self.main_entry.challenger_lp,
            main_score_ema=0.45,  # Slightly prioritized so Main immediately defends against new exploiters
            created_step=int(step),
            policy=policy,
            metadata={"target_main_id": self.main_entry.entry_id},
        )
        self.exploiters.append(entry)
        if len(self.exploiters) > self.config.max_exploiters:
            self.exploiters.pop(0)
        return entry

    def all_opponents(self) -> list[OpponentEntry]:
        return list(self.calibrated_bots) + list(self.past_checkpoints) + list(self.exploiters)

    def get_entry(self, entry_id: str) -> Optional[OpponentEntry]:
        if self.main_entry.entry_id == entry_id:
            return self.main_entry
        for pool in (self.calibrated_bots, self.past_checkpoints, self.exploiters):
            for e in pool:
                if e.entry_id == entry_id:
                    return e
        return None

    # -----------------------------------------------------------------------
    # PFSP Priority Sampling
    # -----------------------------------------------------------------------

    def pfsp_weights(self, candidates: Sequence[OpponentEntry]) -> list[float]:
        """Computes normalized Prioritized Fictitious Self-Play (PFSP) probabilities.

        - `"hard"`: `w_i = (1 - p_main_win_i)^p + 0.05` (focuses training on opponents that beat Main)
        - `"variance"`: `w_i = p_main_win_i * (1 - p_main_win_i) + 0.05`
        - `"hard_variance"`: `0.7 * hard + 0.3 * variance`
        """
        if not candidates:
            return []
        p_exp = max(0.25, float(self.config.pfsp_p))
        mode = self.config.pfsp_mode
        raw: list[float] = []
        for entry in candidates:
            x = max(0.0, min(1.0, float(entry.main_score_ema)))
            hard_w = ((1.0 - x) ** p_exp) + 0.05
            var_w = (x * (1.0 - x)) + 0.05
            if mode == "variance":
                raw.append(var_w)
            elif mode == "hard_variance":
                raw.append(0.7 * hard_w + 0.3 * var_w)
            else:
                raw.append(hard_w)
        total = sum(raw)
        if total <= 0.0:
            return [1.0 / len(candidates)] * len(candidates)
        return [w / total for w in raw]

    def _weighted_pick(
        self,
        candidates: Sequence[OpponentEntry],
        probs: Sequence[float],
        rng: random.Random,
    ) -> OpponentEntry:
        r = rng.random()
        acc = 0.0
        for entry, p in zip(candidates, probs):
            acc += p
            if r <= acc:
                return entry
        return candidates[-1]

    def sample_lobby_mix(
        self,
        num_envs: int,
        *,
        rng: Optional[random.Random] = None,
        for_exploiter: bool = False,
    ) -> LobbyMixPlan:
        """Samples a 7-opponent lobby mix per env for Rust `VecMacroEnv.set_opponent_mix` &
        `set_neural_opponents`.
        """
        r = rng if rng is not None else self._rng
        n_envs = max(1, int(num_envs))

        # Collect live neural models mapped to model_idx
        neural_models: list[Any] = []
        entry_to_model_idx: dict[str, int] = {}

        def _ensure_model_idx(entry: OpponentEntry) -> int:
            if entry.policy is None:
                return -1
            if entry.entry_id not in entry_to_model_idx:
                entry_to_model_idx[entry.entry_id] = len(neural_models)
                neural_models.append(entry.policy.backend)
            return entry_to_model_idx[entry.entry_id]

        cal_pool = list(self.calibrated_bots)
        past_pool = [e for e in self.past_checkpoints if e.policy is not None]
        exp_pool = [e for e in self.exploiters if e.policy is not None]

        cal_probs = self.pfsp_weights(cal_pool)
        past_probs = self.pfsp_weights(past_pool)
        exp_probs = self.pfsp_weights(exp_pool)

        seat_profiles_per_env: list[list[dict[str, Any]]] = []
        seat_assignments: list[list[int]] = []
        seat_entry_ids: list[list[str]] = []
        role_counts: dict[str, int] = {
            "main": 0,
            "calibrated_bot": 0,
            "past_checkpoint": 0,
            "main_exploiter": 0,
        }

        for _ in range(n_envs):
            env_profiles: list[dict[str, Any]] = []
            env_assign: list[int] = []
            env_ids: list[str] = []

            for seat_k in range(7):
                if for_exploiter and seat_k < 4 and self.main_entry.policy is not None:
                    chosen = self.main_entry
                else:
                    # Normalize role probabilities over currently available pools
                    avail_roles: list[tuple[str, float]] = []
                    if cal_pool:
                        avail_roles.append(("calibrated_bot", self.config.calibrated_bot_fraction))
                    if past_pool:
                        avail_roles.append(("past_checkpoint", self.config.past_checkpoint_fraction))
                    if exp_pool and not for_exploiter:
                        avail_roles.append(("main_exploiter", self.config.exploiter_fraction))

                    tot_f = sum(w for _, w in avail_roles) or 1.0
                    u = r.random() * tot_f
                    acc = 0.0
                    picked_role = avail_roles[-1][0]
                    for role_name, w in avail_roles:
                        acc += w
                        if u <= acc:
                            picked_role = role_name
                            break

                    if picked_role == "past_checkpoint":
                        chosen = self._weighted_pick(past_pool, past_probs, r)
                    elif picked_role == "main_exploiter":
                        chosen = self._weighted_pick(exp_pool, exp_probs, r)
                    else:
                        chosen = self._weighted_pick(cal_pool, cal_probs, r)

                role_counts[chosen.role] = role_counts.get(chosen.role, 0) + 1
                env_ids.append(chosen.entry_id)
                profile = (
                    sanitize_opponent_profile(chosen.bot_profile)
                    if chosen.bot_profile is not None
                    else sanitize_opponent_profile({"style": "calibrated_meta"})
                )
                env_profiles.append(profile)
                if chosen.role in ("main", "past_checkpoint", "main_exploiter") and chosen.policy is not None:
                    env_assign.append(_ensure_model_idx(chosen))
                else:
                    env_assign.append(-1)

            seat_profiles_per_env.append(env_profiles)
            seat_assignments.append(env_assign)
            seat_entry_ids.append(env_ids)

        return LobbyMixPlan(
            num_envs=n_envs,
            seat_profiles_per_env=seat_profiles_per_env,
            neural_models=neural_models,
            seat_assignments=seat_assignments,
            seat_entry_ids=seat_entry_ids,
            role_counts=role_counts,
        )

    # -----------------------------------------------------------------------
    # Elo, Challenger LP & PFSP EMA Rating Updates
    # -----------------------------------------------------------------------

    def record_match_results(
        self,
        placements: Sequence[int],
        lobby_plan: LobbyMixPlan,
        *,
        actor_entry: Optional[OpponentEntry] = None,
    ) -> dict[str, Any]:
        """Updates Elo, Challenger LP, and PFSP winrate EMAs from completed 8-player games."""
        subject = actor_entry if actor_entry is not None else self.main_entry
        k_elo = float(self.config.elo_k_factor)
        ema_a = float(self.config.score_ema_alpha)
        valid_places: list[int] = []

        for env_i, raw_place in enumerate(placements):
            pl = int(raw_place)
            if not (1 <= pl <= 8):
                continue
            valid_places.append(pl)
            self.total_league_games += 1

            # Normalized 8-player placement score in [0.0 (8th) .. 1.0 (1st)]
            s_actual = (8.0 - float(pl)) / 7.0
            lp_delta = float(placement_to_challenger_lp(pl))

            opp_ids = (
                lobby_plan.seat_entry_ids[env_i]
                if env_i < len(lobby_plan.seat_entry_ids)
                else []
            )
            opp_entries = [e for eid in opp_ids if (e := self.get_entry(eid)) is not None]
            avg_opp_elo = (
                statistics.fmean(e.elo for e in opp_entries) if opp_entries else 1500.0
            )
            expected = 1.0 / (1.0 + 10.0 ** ((avg_opp_elo - subject.elo) / 400.0))

            subject.games_played += 1
            subject.elo += k_elo * (s_actual - expected)
            subject.challenger_lp = max(0.0, subject.challenger_lp + lp_delta)
            n_g = subject.games_played
            subject.avg_placement = ((subject.avg_placement * (n_g - 1)) + pl) / n_g

            # Distribute reciprocal Elo & PFSP EMA updates to opponents in the lobby
            if opp_entries:
                per_opp_k = k_elo / float(len(opp_entries))
                for opp in opp_entries:
                    opp_exp = 1.0 / (1.0 + 10.0 ** ((subject.elo - opp.elo) / 400.0))
                    opp.games_played += 1
                    opp.elo += per_opp_k * ((1.0 - s_actual) - opp_exp)
                    if subject.role == "main":
                        opp.main_score_ema = (1.0 - ema_a) * opp.main_score_ema + ema_a * s_actual

        return {
            "games_recorded": len(valid_places),
            "subject_id": subject.entry_id,
            "subject_elo": round(subject.elo, 3),
            "subject_challenger_lp": round(subject.challenger_lp, 3),
            "batch_avg_placement": (
                round(statistics.fmean(float(p) for p in valid_places), 4) if valid_places else None
            ),
        }

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "timestamp": utc_now_iso(),
            "total_league_games": self.total_league_games,
            "config": self.config.to_dict(),
            "main": self.main_entry.to_dict(),
            "past_checkpoints": [e.to_dict() for e in self.past_checkpoints],
            "exploiters": [e.to_dict() for e in self.exploiters],
            "calibrated_bots": [e.to_dict() for e in self.calibrated_bots],
            "pfsp_weights": {
                "calibrated_bots": {
                    e.entry_id: round(w, 4)
                    for e, w in zip(self.calibrated_bots, self.pfsp_weights(self.calibrated_bots))
                },
                "past_checkpoints": {
                    e.entry_id: round(w, 4)
                    for e, w in zip(self.past_checkpoints, self.pfsp_weights(self.past_checkpoints))
                },
                "exploiters": {
                    e.entry_id: round(w, 4)
                    for e, w in zip(self.exploiters, self.pfsp_weights(self.exploiters))
                },
            },
            "high_regret_buffer": self.high_regret_buffer.summary(),
            "opponent_pool_provenance": dict(self.opponent_pool_provenance),
            "position_priors_sha256": self.high_regret_buffer._position_priors_sha256,
        }

    def save_state(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.snapshot_state(), indent=2), encoding="utf-8")
        return out


__all__ = [
    "DEFAULT_CALIBRATED_PROFILES",
    "HighRegretBuffer",
    "HighRegretTurn",
    "LeagueConfig",
    "LobbyMixPlan",
    "OpponentEntry",
    "PopulationLeague",
    "sanitize_opponent_profile",
]
