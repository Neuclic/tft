"""Challenger Asymmetric LP + CVaR Left-Tail Risk Reward Shaping & GAE
(`PLAN_v3.0.md` §7.3, §11 M5).

Implements:
- Official Top-10 Challenger Asymmetric LP table `(35, 25, 18, 10, -12, -25, -45, -80)`
  matching `PLAN_v3.0.md` §7.3 and `autotft_flywheel/gates_g1_g4.py`.
- `AsymmetricLpCvarRewardShaper`:
  1. Terminal Asymmetric Challenger LP reward
  2. Rolling empirical **CVaR left-tail risk penalty** (`cvar_alpha=0.25`, `cvar_weight`)
     penalizing 7th/8th tail collapses far more severely than symmetric rank deltas
  3. **Annealed dense shaping** (effective gold/interest utilization + combat net HP
     delta + board power delta), smoothly decaying via linear or cosine schedule over
     `anneal_steps` down to `0.0` so late-stage PPO optimizes pure Challenger LP + CVaR.
- Pure-Python Generalized Advantage Estimation (`compute_gae`) supporting both
  2D `[T][N]` vectorized rollouts and 1D `[T]` trajectories with advantage normalization.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import statistics
from typing import Any, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Challenger Asymmetric LP Table (PLAN_v3.0 §7.3)
# ---------------------------------------------------------------------------

CHALLENGER_LP_TABLE: tuple[int, ...] = (35, 25, 18, 10, -12, -25, -45, -80)


def placement_to_challenger_lp(placement: int) -> int:
    """Maps 8-player placement `1..=8` to Challenger Asymmetric LP."""
    p = int(placement)
    if not (1 <= p <= 8):
        raise ValueError(f"Placement must be in 1..=8, got {placement!r}")
    return CHALLENGER_LP_TABLE[p - 1]


def compute_empirical_cvar(
    values: Sequence[float],
    alpha: float = 0.25,
) -> tuple[float, float]:
    """Computes empirical left-tail `(var_threshold, cvar_mean)` at tail quantile `alpha`.

    For example, with `alpha=0.25`, returns the 25th-percentile Value-at-Risk (VaR)
    threshold and the Conditional Value-at-Risk (mean of the worst 25% outcomes).
    """
    if not values:
        return (0.0, 0.0)
    a = max(1e-6, min(1.0, float(alpha)))
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    tail_count = max(1, int(math.ceil(a * n)))
    var_idx = min(n - 1, max(0, tail_count - 1))
    var_threshold = ordered[var_idx]
    cvar_mean = statistics.fmean(ordered[:tail_count])
    return (var_threshold, cvar_mean)


# ---------------------------------------------------------------------------
# Reward Shaper Config & Implementation
# ---------------------------------------------------------------------------


@dataclass
class RewardShaperConfig:
    lp_scale: float = 1.0 / 35.0
    cvar_alpha: float = 0.25
    cvar_weight: float = 0.35
    cvar_window: int = 256
    cvar_min_samples: int = 8
    cold_start_var_threshold: float = -25.0
    dense_econ_weight: float = 0.04
    dense_hp_weight: float = 0.025
    dense_board_power_weight: float = 0.008
    anneal_steps: int = 50_000
    anneal_schedule: str = "cosine"  # "cosine" | "linear"
    min_dense_scale: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RewardShaperConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class AsymmetricLpCvarRewardShaper:
    """Computes Challenger Asymmetric LP + CVaR left-tail risk penalty + annealed dense shaping."""

    def __init__(self, config: Optional[RewardShaperConfig] = None) -> None:
        self.config = config if config is not None else RewardShaperConfig()
        if not (0.0 < self.config.cvar_alpha <= 1.0):
            raise ValueError(f"cvar_alpha must be in (0, 1], got {self.config.cvar_alpha}")
        if self.config.anneal_schedule not in ("cosine", "linear"):
            raise ValueError(
                f"anneal_schedule must be 'cosine' or 'linear', got {self.config.anneal_schedule!r}"
            )
        self._lp_buffer: deque[float] = deque(maxlen=max(8, int(self.config.cvar_window)))
        self._placement_buffer: deque[int] = deque(maxlen=max(8, int(self.config.cvar_window)))
        self.global_step: int = 0

    def advance_step(self, delta: int = 1) -> int:
        self.global_step += max(0, int(delta))
        return self.global_step

    def dense_anneal_factor(self, step: Optional[int] = None) -> float:
        """Returns dense reward multiplier in `[min_dense_scale, 1.0]`, decaying to 0 over `anneal_steps`."""
        s = self.global_step if step is None else max(0, int(step))
        total = max(0, int(self.config.anneal_steps))
        floor = max(0.0, min(1.0, float(self.config.min_dense_scale)))
        if total == 0:
            return floor
        progress = min(1.0, max(0.0, float(s) / float(total)))
        if self.config.anneal_schedule == "linear":
            raw = 1.0 - progress
        else:
            raw = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (1.0 - floor) * raw

    def current_var_and_cvar(self) -> tuple[float, float]:
        """Returns current rolling `(var_threshold, empirical_cvar)` LP values."""
        if len(self._lp_buffer) < self.config.cvar_min_samples:
            if not self._lp_buffer:
                return (self.config.cold_start_var_threshold, self.config.cold_start_var_threshold)
            var_emp, cvar_emp = compute_empirical_cvar(self._lp_buffer, self.config.cvar_alpha)
            blend = len(self._lp_buffer) / float(self.config.cvar_min_samples)
            var_t = (1.0 - blend) * self.config.cold_start_var_threshold + blend * var_emp
            return (var_t, cvar_emp)
        return compute_empirical_cvar(self._lp_buffer, self.config.cvar_alpha)

    def terminal_reward(
        self,
        placement: int,
        *,
        record: bool = True,
    ) -> dict[str, float]:
        """Computes terminal Asymmetric Challenger LP reward minus CVaR left-tail risk penalty.

        Uses the Rockafellar-Uryasev left-tail shortfall formulation:
            `tail_shortfall = max(0, var_threshold - raw_lp)`
            `cvar_penalty = cvar_weight * (tail_shortfall * lp_scale) / cvar_alpha`
        so tail outcomes (especially 7th = -45 LP and 8th = -80 LP) below the empirical
        `alpha`-quantile receive an additional risk-averse penalty.
        """
        raw_lp = float(placement_to_challenger_lp(placement))
        var_threshold, emp_cvar = self.current_var_and_cvar()

        # Anchor VaR threshold ceiling at -12 LP (5th) so Top-4 finishes NEVER get a left-tail penalty
        effective_var = min(var_threshold, -12.0)
        tail_shortfall_lp = max(0.0, effective_var - raw_lp)

        lp_scale = float(self.config.lp_scale)
        scaled_lp = raw_lp * lp_scale
        cvar_penalty = (
            float(self.config.cvar_weight)
            * (tail_shortfall_lp * lp_scale)
            / max(float(self.config.cvar_alpha), 1e-6)
        )
        total_terminal = scaled_lp - cvar_penalty

        if record:
            self._lp_buffer.append(raw_lp)
            self._placement_buffer.append(int(placement))

        return {
            "placement": float(placement),
            "raw_lp": raw_lp,
            "scaled_lp": scaled_lp,
            "cvar_penalty": cvar_penalty,
            "var_threshold": effective_var,
            "empirical_cvar": emp_cvar,
            "total_terminal_reward": total_terminal,
        }

    def dense_step_reward(
        self,
        prev_metrics: Optional[Mapping[str, Any]],
        curr_metrics: Mapping[str, Any],
        *,
        step: Optional[int] = None,
    ) -> dict[str, float]:
        """Computes annealed dense shaping for economy efficiency, combat HP delta, and board power."""
        anneal = self.dense_anneal_factor(step)
        if anneal <= 0.0:
            return {
                "anneal_factor": 0.0,
                "econ_shaping": 0.0,
                "hp_shaping": 0.0,
                "board_power_shaping": 0.0,
                "total_dense_reward": 0.0,
            }

        gold = max(0.0, float(curr_metrics.get("gold", 0.0)))
        hp = max(0.0, float(curr_metrics.get("hp", 100.0)))
        stage = int(curr_metrics.get("stage", 1))
        round_num = int(curr_metrics.get("round", curr_metrics.get("round_num", 1)))
        board_power = float(curr_metrics.get("board_power", 0.0))

        prev_stage = int(prev_metrics.get("stage", stage)) if prev_metrics else stage
        prev_round = (
            int(prev_metrics.get("round", prev_metrics.get("round_num", round_num)))
            if prev_metrics
            else round_num
        )
        prev_hp = float(prev_metrics.get("hp", hp)) if prev_metrics else hp
        prev_bp = float(prev_metrics.get("board_power", board_power)) if prev_metrics else board_power

        round_changed = (stage != prev_stage) or (round_num != prev_round)

        # 1. Effective gold / interest utilization (awarded once per round transition to avoid action-spam loops!)
        econ_raw = 0.0
        if round_changed:
            interest_tier = min(int(gold) // 10, 5) / 5.0
            if hp > 35.0:
                # Healthy HP: reward hitting clean interest tiers without over-hoarding > 60g
                overhoard_pen = max(0.0, (gold - 65.0) / 50.0)
                econ_raw = interest_tier - 0.5 * overhoard_pen
            else:
                # Low HP danger zone: reward spending gold into board strength rather than dying rich!
                hoard_pen = max(0.0, (gold - 20.0) / 40.0)
                econ_raw = 0.25 - hoard_pen

        # 2. Combat net HP delta (reward winning/minimizing HP loss across round transitions)
        hp_raw = 0.0
        if round_changed:
            explicit_delta = curr_metrics.get("last_combat_hp_delta")
            hp_delta = float(explicit_delta) if explicit_delta is not None else (hp - prev_hp)
            if hp_delta >= 0.0:
                # Won combat or PvE round cleanly (0 damage taken)
                hp_raw = 0.35
            else:
                # Penalize HP lost proportionally (heavier penalty when already low HP)
                low_hp_mult = 1.5 if hp <= 30.0 else 1.0
                hp_raw = max(-1.5, (hp_delta / 20.0) * low_hp_mult)

        # 3. Board power delta (clipped incremental upgrade signal)
        bp_delta = board_power - prev_bp
        bp_raw = max(-0.5, min(0.5, bp_delta / 10.0))

        econ_shaping = anneal * float(self.config.dense_econ_weight) * econ_raw
        hp_shaping = anneal * float(self.config.dense_hp_weight) * hp_raw
        bp_shaping = anneal * float(self.config.dense_board_power_weight) * bp_raw
        total_dense = econ_shaping + hp_shaping + bp_shaping

        return {
            "anneal_factor": anneal,
            "econ_shaping": econ_shaping,
            "hp_shaping": hp_shaping,
            "board_power_shaping": bp_shaping,
            "total_dense_reward": total_dense,
        }

    def compute_step_reward(
        self,
        prev_metrics: Optional[Mapping[str, Any]],
        curr_metrics: Mapping[str, Any],
        *,
        done: bool,
        placement: int = 0,
        step: Optional[int] = None,
    ) -> tuple[float, dict[str, float]]:
        """Computes combined `(total_reward, breakdown)` for a single environment transition."""
        dense = self.dense_step_reward(prev_metrics, curr_metrics, step=step)
        total = dense["total_dense_reward"]
        info = dict(dense)
        if done and 1 <= int(placement) <= 8:
            term = self.terminal_reward(int(placement), record=True)
            total += term["total_terminal_reward"]
            info.update(term)
        info["total_reward"] = total
        return total, info

    def cvar_summary(self) -> dict[str, Any]:
        """Returns rolling episode LP & CVaR risk statistics."""
        n = len(self._lp_buffer)
        if n == 0:
            return {
                "episodes": 0,
                "mean_lp": 0.0,
                "var_threshold_lp": self.config.cold_start_var_threshold,
                "cvar_lp": self.config.cold_start_var_threshold,
                "avg_placement": 0.0,
                "top4_rate": 0.0,
                "win_rate": 0.0,
                "eighth_rate": 0.0,
                "dense_anneal_factor": round(self.dense_anneal_factor(), 6),
                "global_step": self.global_step,
            }
        var_t, cvar_v = compute_empirical_cvar(self._lp_buffer, self.config.cvar_alpha)
        places = list(self._placement_buffer)
        return {
            "episodes": n,
            "mean_lp": round(statistics.fmean(self._lp_buffer), 4),
            "var_threshold_lp": round(var_t, 4),
            "cvar_lp": round(cvar_v, 4),
            "avg_placement": round(statistics.fmean(float(p) for p in places), 4),
            "top4_rate": round(sum(1 for p in places if p <= 4) / n, 6),
            "win_rate": round(sum(1 for p in places if p == 1) / n, 6),
            "eighth_rate": round(sum(1 for p in places if p == 8) / n, 6),
            "dense_anneal_factor": round(self.dense_anneal_factor(), 6),
            "global_step": self.global_step,
        }


# ---------------------------------------------------------------------------
# Pure-Python Generalized Advantage Estimation (GAE)
# ---------------------------------------------------------------------------


def compute_gae(
    rewards: Sequence[Any],
    values: Sequence[Any],
    dones: Sequence[Any],
    last_values: Any,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    normalize_advantages: bool = True,
    eps: float = 1e-8,
) -> tuple[list[Any], list[Any]]:
    """Computes Generalized Advantage Estimation `(advantages, returns)` in pure Python.

    Supports both:
    - Vectorized 2D rollouts: `rewards[t][env]`, `values[t][env]`, `dones[t][env]`,
      `last_values[env]` -> returns `([T][N] advantages, [T][N] returns)`
    - Single-env 1D trajectories: `rewards[t]`, `values[t]`, `dones[t]`, scalar `last_values`
      -> returns `([T] advantages, [T] returns)`
    """
    t_len = len(rewards)
    if t_len == 0:
        return ([], [])

    is_1d = not isinstance(rewards[0], (list, tuple))
    if is_1d:
        r_2d = [[float(r)] for r in rewards]
        v_2d = [[float(v)] for v in values]
        d_2d = [[1.0 if bool(d) else 0.0] for d in dones]
        lv = [float(last_values)] if not isinstance(last_values, (list, tuple)) else [float(last_values[0])]
    else:
        n_envs = len(rewards[0])
        r_2d = [[float(x) for x in row] for row in rewards]
        v_2d = [[float(x) for x in row] for row in values]
        d_2d = [[1.0 if bool(x) else 0.0 for x in row] for row in dones]
        lv = [float(x) for x in last_values]
        if len(lv) != n_envs:
            raise ValueError(f"last_values len {len(lv)} != num_envs {n_envs}")

    n_envs = len(r_2d[0])
    g = float(gamma)
    lam = float(gae_lambda)

    advantages: list[list[float]] = [[0.0] * n_envs for _ in range(t_len)]
    returns: list[list[float]] = [[0.0] * n_envs for _ in range(t_len)]
    gae_acc = [0.0] * n_envs

    for t in range(t_len - 1, -1, -1):
        r_t = r_2d[t]
        v_t = v_2d[t]
        d_t = d_2d[t]
        next_v = lv if t == t_len - 1 else v_2d[t + 1]
        adv_t = advantages[t]
        ret_t = returns[t]
        for e in range(n_envs):
            non_terminal = 1.0 - d_t[e]
            delta = r_t[e] + g * next_v[e] * non_terminal - v_t[e]
            gae_acc[e] = delta + g * lam * non_terminal * gae_acc[e]
            adv_t[e] = gae_acc[e]
            ret_t[e] = gae_acc[e] + v_t[e]

    if normalize_advantages:
        flat = [val for row in advantages for val in row]
        n_tot = len(flat)
        if n_tot > 1:
            mean_a = sum(flat) / n_tot
            var_a = sum((x - mean_a) ** 2 for x in flat) / n_tot
            std_a = math.sqrt(var_a) + float(eps)
            for t in range(t_len):
                row = advantages[t]
                for e in range(n_envs):
                    row[e] = (row[e] - mean_a) / std_a

    if is_1d:
        return ([row[0] for row in advantages], [row[0] for row in returns])
    return (advantages, returns)


__all__ = [
    "AsymmetricLpCvarRewardShaper",
    "CHALLENGER_LP_TABLE",
    "RewardShaperConfig",
    "compute_empirical_cvar",
    "compute_gae",
    "placement_to_challenger_lp",
]
