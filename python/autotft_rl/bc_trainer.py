"""Behavior Cloning (BC) Cold-Start Dataset Builder & Trainer (`PLAN_v3.0.md` §7.3, §11 M5).

Builds a strictly Player-View, 100%-legal Behavior Cloning dataset combining:
1. Real autonomous GUI trajectories (`data/m3_artifacts/trajectories/game_*.jsonl`
   or fresh `autotft_bridge.dual_brain_runner` trajectories), reconstructed via
   `autotft_bridge.tensor_encoder.PlayerViewTensorEncoder` and weighted by final
   Challenger placement quality.
2. Multi-style Rust `tft_py.VecMacroEnv` expert rollouts (`tempo_aggressive`,
   `standard_econ`, `reroll`, `challenger_hybrid`) driven by `ExpertMacroPolicy`
   directly on `[75, 32]` Player-View observations + `[2040]` legal action masks.

Trains `EntityTransformerPolicy` with masked cross-entropy (Step A + Step B
autoregressive pointer heads) + Challenger LP value supervision, evaluates holdout
top-1 exact action accuracy and action-type accuracy, and persists `TFT-A0-BC`.
"""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import struct
import time
from typing import Any, Iterator, Mapping, Optional, Sequence

from .model import (
    ACTION_APPLY_ITEM_OR_CONSUMABLE,
    ACTION_BUY_SHOP,
    ACTION_BUY_XP,
    ACTION_COLLECT_LOOT_ORB,
    ACTION_END_PREP_PHASE,
    ACTION_MASK_LEN,
    ACTION_MOVE_OR_SWAP_UNIT,
    ACTION_PICK_MODAL_CHOICE,
    ACTION_REFRESH_SHOP,
    ACTION_SELL_SLOT,
    BLUE_BOARD_SLOTS,
    ITEM_SLOTS,
    MASK_ACTION_TYPE_OFFSET,
    MASK_BUY_SHOP_OFFSET,
    MASK_COLLECT_ORB_OFFSET,
    MASK_ITEM_DST_OFFSET,
    MASK_ITEM_SRC_OFFSET,
    MASK_MOVE_DST_OFFSET,
    MASK_MOVE_SRC_OFFSET,
    MASK_PICK_MODAL_OFFSET,
    MASK_SELL_SLOT_OFFSET,
    MAX_LOOT_ORBS,
    MODAL_SLOTS,
    OBS_FLAT_LEN,
    SHOP_SLOTS,
    TOKEN_DIM,
    UNIT_SLOTS,
    EntityTransformerPolicy,
    gui_action_to_action_tuple,
    import_tft_py,
    is_action_tuple_legal,
    utc_now_iso,
)
from .rewards import placement_to_challenger_lp

# Token offsets in the [75, 32] G2 Contract v1 tensor
_TOK_BOARD_START = 1
_TOK_BOARD_COUNT = 12
_TOK_BENCH_START = 13
_TOK_BENCH_COUNT = 9
_TOK_SHOP_START = 22
_TOK_MODAL_START = 27
_TOK_ITEM_START = 31

# Frontline vs backline Blue local tiles (0..27; row 0 = frontline, row 3 = backline)
_FRONTLINE_PREFERRED_SLOTS: tuple[int, ...] = (
    3, 2, 4, 1, 5, 0, 6, 10, 9, 11, 8, 12, 7, 13, 17, 16, 18, 15, 19, 14, 20, 24, 23, 25, 22, 26, 21, 27
)
_BACKLINE_PREFERRED_SLOTS: tuple[int, ...] = (
    21, 27, 22, 26, 23, 25, 24, 14, 20, 15, 19, 16, 18, 17, 7, 13, 8, 12, 9, 11, 10, 0, 6, 1, 5, 2, 4, 3
)
_MIDLINE_PREFERRED_SLOTS: tuple[int, ...] = (
    7, 13, 9, 11, 8, 12, 10, 0, 6, 2, 4, 1, 5, 3, 14, 20, 16, 18, 15, 19, 17, 21, 27, 22, 26, 23, 25, 24
)

EXPERT_STYLES: tuple[str, ...] = (
    "exploiter_rush",
    "tempo_aggressive",
    "standard_econ",
    "reroll",
    "challenger_hybrid",
)

_ROLE_CODE_TO_NAME: dict[int, str] = {
    1: "Tank",
    2: "Fighter",
    3: "Assassin",
    4: "Marksman",
    5: "Caster",
    6: "Specialist",
}


def _file_sha256_upper(path: Optional[str | Path]) -> Optional[str]:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _append_jsonl_event(log_path: Optional[str | Path], payload: Mapping[str, Any]) -> None:
    if not log_path:
        return
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")


def load_position_priors_json(
    priors_or_path: Optional[str | Path | Mapping[str, Any]],
) -> tuple[Optional[dict[str, Any]], Optional[str], Optional[str]]:
    """Loads `@pos-ingest` `position_priors_by_stage.json` safely with SHA-256 provenance."""
    if priors_or_path is None:
        return None, None, None
    if isinstance(priors_or_path, Mapping):
        return dict(priors_or_path), None, None
    p = Path(priors_or_path)
    if p.is_dir():
        p = p / "position_priors_by_stage.json"
    if not p.is_file():
        return None, str(p), None
    try:
        parsed = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(parsed, Mapping):
            return dict(parsed), str(p), _file_sha256_upper(p)
    except Exception:
        return None, str(p), None
    return None, str(p), None


def _rank_tiles_from_heatmap(
    heatmap_28: Sequence[Any],
    fallback: tuple[int, ...],
) -> tuple[int, ...]:
    """Converts a 28-tile player-local heatmap (`0..27`) into a deterministic tile priority tuple."""
    if len(heatmap_28) != BLUE_BOARD_SLOTS:
        return fallback
    weights: list[float] = []
    positive = False
    for v in heatmap_28:
        try:
            fv = float(v)
        except Exception:
            fv = 0.0
        if not math.isfinite(fv) or fv < 0.0:
            fv = 0.0
        if fv > 0.0:
            positive = True
        weights.append(fv)
    if not positive:
        return fallback
    fallback_rank = {tile: idx for idx, tile in enumerate(fallback)}
    ordered = sorted(
        range(BLUE_BOARD_SLOTS),
        key=lambda t: (-weights[t], fallback_rank.get(t, t)),
    )
    return tuple(ordered)


def _extract_role_tile_rankings(
    priors: Optional[Mapping[str, Any]],
) -> dict[tuple[str, str], tuple[int, ...]]:
    """Builds `(stage_key, role_name) -> ordered 28-tile tuple` lookup from `position_priors_by_stage.json`."""
    out: dict[tuple[str, str], tuple[int, ...]] = {}
    if not isinstance(priors, Mapping):
        return out

    def _fallback_for(role_name: str) -> tuple[int, ...]:
        if role_name in ("Tank", "Fighter"):
            return _FRONTLINE_PREFERRED_SLOTS
        if role_name == "Assassin":
            return _MIDLINE_PREFERRED_SLOTS
        return _BACKLINE_PREFERRED_SLOTS

    def _extract_heatmap(val: Any) -> Optional[Sequence[Any]]:
        if isinstance(val, (list, tuple)) and len(val) == BLUE_BOARD_SLOTS:
            return val
        if isinstance(val, Mapping):
            hm = val.get("tile_heatmap_28")
            if isinstance(hm, (list, tuple)) and len(hm) == BLUE_BOARD_SLOTS:
                return hm
        return None

    # Overall role-level priors
    by_role = priors.get("by_role")
    if isinstance(by_role, Mapping):
        for role_name, r_data in by_role.items():
            hm = _extract_heatmap(r_data)
            if hm is not None:
                out[("overall", str(role_name))] = _rank_tiles_from_heatmap(
                    hm, _fallback_for(str(role_name))
                )
    overall = priors.get("overall")
    if isinstance(overall, Mapping):
        r_maps = overall.get("role_tile_heatmaps")
        if isinstance(r_maps, Mapping):
            for role_name, r_data in r_maps.items():
                hm = _extract_heatmap(r_data)
                if hm is not None:
                    out[("overall", str(role_name))] = _rank_tiles_from_heatmap(
                        hm, _fallback_for(str(role_name))
                    )

    # Stage-specific role heatmaps (`"1"`, `"2"`, `"3"`, `"4"`, `"5"`, `"6+"`)
    by_stage = priors.get("by_stage")
    if isinstance(by_stage, Mapping):
        for stage_k, s_data in by_stage.items():
            if not isinstance(s_data, Mapping):
                continue
            r_maps = s_data.get("role_tile_heatmaps")
            if isinstance(r_maps, Mapping):
                for role_name, r_data in r_maps.items():
                    hm = _extract_heatmap(r_data)
                    if hm is not None:
                        out[(str(stage_k), str(role_name))] = _rank_tiles_from_heatmap(
                            hm, _fallback_for(str(role_name))
                        )
    return out


# ---------------------------------------------------------------------------
# Pure Player-View Multi-Style Expert Policy (Operates Directly on [75, 32] + [2040])
# ---------------------------------------------------------------------------


class ExpertMacroPolicy:
    """Fast, strictly Player-View multi-style expert policy over `[75, 32]` tensors & `[2040]` masks.

    Generates Top-10 Challenger strength, 100%-legal demonstrations across diverse macro styles
    (`exploiter_rush`, `tempo_aggressive`, `standard_econ`, `reroll`, `challenger_hybrid`)
    without ever touching hidden bag/RNG state, integrates `@pos-ingest` stage/role positioning
    priors when available, and supplies aligned counterfactual target actions for
    `HighRegretBuffer` and On-Policy DAgger aggregation.
    """

    def __init__(
        self,
        style: str = "exploiter_rush",
        seed: int = 2026,
        *,
        data_dir: Optional[str | Path] = None,
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    ) -> None:
        self.style = str(style).lower()
        self._rng = random.Random(seed)
        self._component_codes: set[int] = set()
        self._trait_breakpoints: dict[int, tuple[int, ...]] = {}
        if data_dir is not None:
            self._load_component_codes(Path(data_dir))
            self._load_trait_breakpoints(Path(data_dir))
        priors_dict, priors_path, priors_sha = load_position_priors_json(position_priors)
        self._position_priors_path = priors_path
        self._position_priors_sha256 = priors_sha
        self._role_tile_rankings: dict[tuple[str, str], tuple[int, ...]] = (
            _extract_role_tile_rankings(priors_dict)
        )

    def _load_component_codes(self, data_dir: Path) -> None:
        """Loads normalized component item codes (matching `PlayerViewTensorEncoder`) for exact crafting."""
        try:
            from autotft_bridge.tensor_encoder import BUILTIN_CONSUMABLE_IDS  # type: ignore

            raw_items = json.loads((data_dir / "items.json").read_text(encoding="utf-8"))
            by_id = {str(it["id"]): it for it in raw_items}
            all_ids = sorted(set(by_id.keys()) | set(BUILTIN_CONSUMABLE_IDS))
            n_i = float(max(1, len(all_ids)))
            for idx, iid in enumerate(all_ids, start=1):
                it = by_id.get(iid)
                if it is not None and (
                    str(it.get("category", "")).lower() == "component"
                    or bool(it.get("is_component", False))
                ):
                    self._component_codes.add(int(round((float(idx) / n_i) * 1000.0)))
        except Exception:
            self._component_codes = set()

    def _load_trait_breakpoints(self, data_dir: Path) -> None:
        """Loads normalized trait code -> breakpoint counts from static patch `traits_and_augments.json`."""
        try:
            raw_ta = json.loads((data_dir / "traits_and_augments.json").read_text(encoding="utf-8"))
            sorted_traits = sorted(raw_ta.get("traits", []), key=lambda x: str(x["id"]))
            n_t = float(max(1, len(sorted_traits)))
            out: dict[int, tuple[int, ...]] = {}
            for idx, tr in enumerate(sorted_traits, start=1):
                code = int(round((float(idx) / n_t) * 1000.0))
                bps = tuple(sorted(int(bp["min_units"]) for bp in tr.get("breakpoints", [])))
                if bps:
                    out[code] = bps
            self._trait_breakpoints = out
        except Exception:
            self._trait_breakpoints = {}

    def _trait_activates_tier(self, t_code: int, prev_count: int) -> bool:
        bps = self._trait_breakpoints.get(t_code)
        if not bps:
            return prev_count in (1, 3, 5)
        nxt = prev_count + 1
        return any(bp == nxt for bp in bps)

    @staticmethod
    def _style_params(st: str) -> tuple[int, float, float, float]:
        """Returns `(econ_target_gold, aggression, reroll_bias, slam_item_bias)` tuned for S19 Challenger."""
        if st == "exploiter_rush":
            return (34, 0.88, 0.38, 0.95)
        if st == "challenger_hybrid":
            return (42, 0.78, 0.32, 0.92)
        if st == "tempo_aggressive":
            return (38, 0.84, 0.34, 0.94)
        if st == "reroll":
            return (44, 0.58, 0.84, 0.88)
        return (48, 0.64, 0.28, 0.88)

    @staticmethod
    def _parse_obs_floats(obs: Sequence[float] | array | bytes | memoryview) -> Sequence[float]:
        if isinstance(obs, (bytes, bytearray)):
            a = array("f")
            a.frombytes(obs[: OBS_FLAT_LEN * 4])
            return a
        if isinstance(obs, memoryview) and obs.format != "f":
            a = array("f")
            a.frombytes(obs.tobytes()[: OBS_FLAT_LEN * 4])
            return a
        return obs

    def select_action(
        self,
        obs: Sequence[float] | array | bytes | memoryview,
        mask: Sequence[int] | bytes | bytearray | memoryview,
        *,
        style: Optional[str] = None,
        rng: Optional[random.Random] = None,
    ) -> tuple[int, int, int]:
        """Selects a Challenger-tier, guaranteed-legal `(a_type, arg0, arg1)` action from `[75, 32]` + `[2040]`."""
        st = (style or self.style).lower()
        econ_target_gold, aggression, reroll_bias, slam_item_bias = self._style_params(st)
        is_reroll = st == "reroll"
        f = self._parse_obs_floats(obs)

        # 1. Mandatory modal choice (Augment / Anvil / Encounter) — deterministic for clean BC labels
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_PICK_MODAL_CHOICE] == 1:
            stage = int(round(float(f[3]) * 8.0))
            best_slot = -1
            best_score = -1e9
            for m_idx in range(MODAL_SLOTS):
                if mask[MASK_PICK_MODAL_OFFSET + m_idx] != 1:
                    continue
                base = (_TOK_MODAL_START + m_idx) * TOKEN_DIM
                tier_norm = float(f[base + 5])
                kind_code = int(round(float(f[base + 6]) * 4.0))  # 1=Combat, 2=Econ, 3=Trait, 4=Rule
                score = tier_norm * 2.5 - m_idx * 1e-4
                if kind_code == 2:  # Economy
                    score += (4.8 if aggression < 0.82 else 3.4) if stage <= 2 else (1.8 if stage == 3 else -2.2)
                    if st == "standard_econ":
                        score += 1.4
                elif kind_code == 1:  # Combat
                    score += 6.4 if (stage >= 3 or aggression >= 0.85) else 3.8
                    if aggression >= 0.85:
                        score += 1.2
                elif kind_code == 3:  # Trait
                    score += 4.5 if stage >= 3 else 3.2
                else:  # RuleBreaker / Anvil
                    score += 3.8
                if score > best_score:
                    best_score = score
                    best_slot = m_idx
            if best_slot >= 0:
                return (ACTION_PICK_MODAL_CHOICE, best_slot, 0)

        # 2. Collect all loot orbs immediately
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB] == 1:
            for orb_idx in range(MAX_LOOT_ORBS):
                if mask[MASK_COLLECT_ORB_OFFSET + orb_idx] == 1:
                    return (ACTION_COLLECT_LOOT_ORB, orb_idx, 0)

        # Decode Global state
        stage = int(round(float(f[3]) * 8.0))
        round_num = int(round(float(f[4]) * 7.0))
        gold = int(round(float(f[6]) * 100.0))
        level = max(1, int(round(float(f[8]) * 10.0)))
        xp_to_next = int(round(float(f[9]) * 100.0))
        hp = int(round(float(f[11]) * 100.0))
        free_rerolls = int(round(float(f[12]) * 10.0))
        board_count = int(round(float(f[14]) * 12.0))
        bench_count = int(round(float(f[15]) * 9.0))
        item_bench_count = int(round(float(f[16]) * 15.0))
        under_cap = float(f[22]) > 0.5 or board_count < level

        # Index active board & bench units from token features
        slot_info: dict[int, tuple[float, float, int, int, float, int, tuple[int, ...], bool]] = {}
        board_trait_counts: dict[int, int] = {}
        board_code_counts: dict[int, int] = {}
        owned_copies_by_code: dict[int, int] = {}
        comp_codes = self._component_codes
        board_45_count = 0
        board_45_star2 = 0
        board_star_sum = 0.0
        has_high_cost_item_slot = False

        for b_i in range(_TOK_BOARD_COUNT):
            base = (_TOK_BOARD_START + b_i) * TOKEN_DIM
            if float(f[base + 1]) < 0.5:
                continue
            u_slot = max(0, min(BLUE_BOARD_SLOTS - 1, int(round(float(f[base + 7]) * 27.0))))
            c_code = int(round(float(f[base + 2]) * 1000.0))
            cost = float(f[base + 3]) * 5.0
            star = float(f[base + 4]) * 3.0
            n_items = int(round(float(f[base + 11]) * 3.0))
            has_comp_item = False
            if comp_codes and n_items > 0:
                for k in range(3):
                    iv = float(f[base + 8 + k])
                    if iv > 0.0 and int(round(iv * 1000.0)) in comp_codes:
                        has_comp_item = True
                        break
            role = int(round(float(f[base + 13]) * 6.0))
            range_hex = float(f[base + 23]) * 6.0
            t_codes = tuple(
                int(round(float(f[base + 14 + k]) * 1000.0))
                for k in range(3)
                if float(f[base + 14 + k]) > 0.0
            )
            slot_info[u_slot] = (cost, star, n_items, role, range_hex, c_code, t_codes, has_comp_item)
            star_i = 1 if star < 1.5 else (2 if star < 2.5 else 3)
            star_copies = 1 if star_i == 1 else (3 if star_i == 2 else 9)
            owned_copies_by_code[c_code] = owned_copies_by_code.get(c_code, 0) + star_copies
            prev_cc = board_code_counts.get(c_code, 0)
            board_code_counts[c_code] = prev_cc + 1
            if prev_cc == 0:
                for tc in t_codes:
                    board_trait_counts[tc] = board_trait_counts.get(tc, 0) + 1
            board_star_sum += float(star_i)
            cost_i = max(1, int(round(cost)))
            if cost_i >= 4:
                board_45_count += 1
                if star_i >= 2:
                    board_45_star2 += 1
            if (cost_i >= 4 or (cost_i == 3 and star_i >= 2)) and n_items < 3:
                has_high_cost_item_slot = True

        for bn_i in range(_TOK_BENCH_COUNT):
            base = (_TOK_BENCH_START + bn_i) * TOKEN_DIM
            if float(f[base + 1]) < 0.5:
                continue
            u_slot = BLUE_BOARD_SLOTS + bn_i
            c_code = int(round(float(f[base + 2]) * 1000.0))
            cost = float(f[base + 3]) * 5.0
            star = float(f[base + 4]) * 3.0
            n_items = int(round(float(f[base + 11]) * 3.0))
            role = int(round(float(f[base + 13]) * 6.0))
            range_hex = float(f[base + 23]) * 6.0
            t_codes = tuple(
                int(round(float(f[base + 14 + k]) * 1000.0))
                for k in range(3)
                if float(f[base + 14 + k]) > 0.0
            )
            slot_info[u_slot] = (cost, star, n_items, role, range_hex, c_code, t_codes, False)
            star_i = 1 if star < 1.5 else (2 if star < 2.5 else 3)
            star_copies = 1 if star_i == 1 else (3 if star_i == 2 else 9)
            owned_copies_by_code[c_code] = owned_copies_by_code.get(c_code, 0) + star_copies

        def _stage_inherent_value(cost_f: float, star_f: float, n_items: int) -> float:
            c_i = max(1, min(5, int(round(cost_f))))
            s_i = 1 if star_f < 1.5 else (2 if star_f < 2.5 else 3)
            if stage <= 2:
                base_c = (0.0, 1.8, 2.9, 4.3, 6.6, 9.0)[c_i]
                s_mult = 1.0 if s_i == 1 else (2.4 if s_i == 2 else 5.6)
                item_w = 2.2
            elif stage == 3:
                if is_reroll:
                    base_c = (0.0, 2.0, 3.3, 5.0, 7.8, 10.8)[c_i]
                else:
                    base_c = (0.0, 1.35, 2.85, 5.0, 7.9, 11.0)[c_i]
                s_mult = 1.0 if s_i == 1 else ((2.05 if (c_i == 1 and not is_reroll) else 2.25) if s_i == 2 else 5.4)
                item_w = 1.35 if (c_i == 1 and not is_reroll and s_i < 3) else 2.2
            else:
                s5 = stage >= 5
                if is_reroll:
                    base_c = (0.0, 2.1, 3.6, 5.4, 9.2, 13.2)[c_i]
                elif s5:
                    base_c = (0.0, 1.05, 2.1, 4.9, 10.2, 14.5)[c_i]
                else:
                    base_c = (0.0, 1.35, 2.35, 4.9, 9.0, 12.6)[c_i]
                if s_i == 1:
                    s_mult = 1.0
                elif s_i == 2:
                    s_mult = 2.0 if (c_i <= 2 and not is_reroll) else 2.35
                else:
                    s_mult = 4.6 if (c_i == 1 and not is_reroll) else 5.8
                if not is_reroll and s_i < 3:
                    item_w = 0.45 if c_i == 1 else (1.05 if c_i == 2 else 2.6)
                else:
                    item_w = 2.6
            return base_c * s_mult + float(n_items) * item_w

        top_traits: set[int] = set()
        if board_trait_counts:
            ranked_tr = sorted(board_trait_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            for tc, cnt in ranked_tr[:2]:
                if cnt >= 2:
                    top_traits.add(tc)

        def _eval_board_candidate(u_slot: int, exclude_board_slot: Optional[int] = None) -> float:
            info = slot_info.get(u_slot)
            if info is None:
                return -1e6
            cost, star, n_items, _role, _rng, c_code, t_codes, _hc = info
            inherent = _stage_inherent_value(cost, star, n_items)
            excl_code = slot_info[exclude_board_slot][5] if (exclude_board_slot is not None and exclude_board_slot in slot_info) else -1
            excl_traits = slot_info[exclude_board_slot][6] if (exclude_board_slot is not None and exclude_board_slot in slot_info) else ()
            cnt_on_other = board_code_counts.get(c_code, 0) - (1 if c_code == excl_code else 0)
            is_dup = cnt_on_other > 0
            syn = 0.0
            if not is_dup:
                excl_unique = (excl_code != -1 and board_code_counts.get(excl_code, 0) == 1)
                for tc in t_codes:
                    prev_t = board_trait_counts.get(tc, 0) - (1 if (excl_unique and tc in excl_traits) else 0)
                    if prev_t >= 1:
                        if self._trait_activates_tier(tc, prev_t):
                            syn += 3.8 if stage >= 4 else 2.8
                        else:
                            syn += 0.85
                    if tc in top_traits and (stage < 4 or cost >= 2.5 or is_reroll):
                        syn += 1.4
            dup_pen = -24.0 if is_dup else 0.0
            return inherent + syn + dup_pen

        def _preferred_tiles_for_unit(role: int, range_hex: float) -> tuple[int, ...]:
            if self._role_tile_rankings:
                role_name = _ROLE_CODE_TO_NAME.get(role)
                if role_name is not None:
                    stage_key = "6+" if stage >= 6 else str(max(1, stage))
                    ranked = self._role_tile_rankings.get((stage_key, role_name))
                    if ranked is None:
                        ranked = self._role_tile_rankings.get(("overall", role_name))
                    if ranked is not None:
                        return ranked
            if range_hex <= 1.25 or role in (1, 2):  # Melee / Tank / Fighter -> Frontline
                return _FRONTLINE_PREFERRED_SLOTS
            return _BACKLINE_PREFERRED_SLOTS

        # 3a. Deploy bench -> empty board (stage-aware, distinct champions strictly before duplicates)
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] == 1 and under_cap:
            best_deploy: Optional[tuple[float, int, int]] = None
            for src in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                if mask[MASK_MOVE_SRC_OFFSET + src] != 1 or src not in slot_info:
                    continue
                _cost, _star, _n_items, role, range_hex, _cc, _tc, _hc = slot_info[src]
                val = _eval_board_candidate(src, exclude_board_slot=None) - src * 1e-4
                row_off = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS
                for dst in _preferred_tiles_for_unit(role, range_hex):
                    if dst not in slot_info and mask[row_off + dst] == 1:
                        if best_deploy is None or val > best_deploy[0]:
                            best_deploy = (val, src, dst)
                        break
            if best_deploy is not None:
                return (ACTION_MOVE_OR_SWAP_UNIT, best_deploy[1], best_deploy[2])

        # 3b-pre. Liquidate benched Stage 4+ low-cost item holder so items transfer to 4/5-cost carries!
        if (
            mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] == 1
            and not under_cap
            and bench_count > 0
            and not is_reroll
            and has_high_cost_item_slot
        ):
            holder_sell: Optional[tuple[float, int]] = None
            for s in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                if mask[MASK_SELL_SLOT_OFFSET + s] != 1 or s not in slot_info:
                    continue
                cost, star, n_items, *_ = slot_info[s]
                c_i = max(1, int(round(cost)))
                if (
                    ((stage >= 4 and c_i <= 2) or (stage == 3 and round_num >= 6 and c_i == 1))
                    and star < 2.5
                    and n_items > 0
                    and item_bench_count + n_items <= 14
                ):
                    prio = n_items * 10.0 + (3 - c_i)
                    if holder_sell is None or prio > holder_sell[0]:
                        holder_sell = (prio, s)
            if holder_sell is not None:
                return (ACTION_SELL_SLOT, holder_sell[1], 0)

        # 3b. Strictly non-overlapping, anti-symmetric bench->board upgrade swap (ZERO neural swap ping-pong!):
        # ONLY swap when (a) strictly higher star (never downgrading Stage 4+ 4/5-cost), OR
        # (b) Stage 4+ 4/5-cost carry replacing a 1/2-cost non-3* board unit.
        # Because the reverse direction ALWAYS violates the condition by a wide margin, a 2-layer
        # EntityTransformer learns it with near-zero swap cycles even without any eval guard!
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] == 1:
            best_swap: Optional[tuple[float, int, int]] = None
            for w_slot in range(BLUE_BOARD_SLOTS):
                if w_slot not in slot_info:
                    continue
                w_cost_f, w_star_f, w_items, *_ = slot_info[w_slot]
                w_cost = max(1, int(round(w_cost_f)))
                w_star = 1 if w_star_f < 1.5 else (2 if w_star_f < 2.5 else 3)
                w_val = _eval_board_candidate(w_slot, exclude_board_slot=w_slot)
                w_is_front_tile = (w_slot // 7) <= 1
                for b_slot in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                    if b_slot not in slot_info:
                        continue
                    if mask[MASK_MOVE_DST_OFFSET + b_slot * UNIT_SLOTS + w_slot] != 1:
                        continue
                    b_cost_f, b_star_f, b_items, b_role, b_rng, b_code, *_ = slot_info[b_slot]
                    if board_code_counts.get(b_code, 0) > 0:
                        continue
                    b_cost = max(1, int(round(b_cost_f)))
                    b_star = 1 if b_star_f < 1.5 else (2 if b_star_f < 2.5 else 3)
                    clean_star_up = (
                        b_star > w_star
                        and b_items >= w_items
                        and not (stage >= 4 and not is_reroll and w_cost >= 4 and b_cost <= 2)
                    )
                    clean_late_carry_up = (
                        stage >= 4
                        and not is_reroll
                        and b_cost >= 4
                        and w_cost <= 2
                        and w_star <= 2
                    )
                    if not (clean_star_up or clean_late_carry_up):
                        continue
                    b_val = _eval_board_candidate(b_slot, exclude_board_slot=w_slot)
                    gain = b_val - w_val
                    if gain > 1.5:
                        b_wants_front = (b_rng <= 1.25 or b_role in (1, 2))
                        zone_tie = 1.6 if (b_wants_front == w_is_front_tile) else 0.0
                        rank_gain = gain + zone_tie
                        if best_swap is None or rank_gain > best_swap[0]:
                            best_swap = (rank_gain, b_slot, w_slot)
            if best_swap is not None:
                return (ACTION_MOVE_OR_SWAP_UNIT, best_swap[1], best_swap[2])

        # 4. Compute Challenger stage-round target level, rich 4-2 Fast-8 econ floor & roll-down windows
        if stage <= 1:
            target_lvl = 3
        elif stage == 2:
            if is_reroll:
                target_lvl = 5 if round_num >= 7 else 4
            elif round_num <= 2:
                target_lvl = 4 if aggression >= 0.68 else 3
            elif round_num <= 3:
                target_lvl = 5 if aggression >= 0.84 else 4
            else:
                target_lvl = 5
        elif stage == 3:
            if is_reroll:
                target_lvl = 6 if round_num >= 2 else 5
            elif round_num <= 1:
                target_lvl = 6 if st == "exploiter_rush" else 5
            elif round_num <= 4:
                target_lvl = 6
            elif round_num <= 6:
                target_lvl = 7 if (aggression >= 0.76 or round_num >= 6) else 6
            else:
                target_lvl = 8
        elif stage == 4:
            target_lvl = (8 if round_num >= 5 else 7) if is_reroll else 8
        elif stage == 5:
            target_lvl = 8 if (is_reroll and round_num < 5) else (9 if (round_num >= 2 or aggression >= 0.62) else 8)
        else:
            target_lvl = 9 if level < 9 else 10

        panic_hp = int(28.0 + aggression * 16.0)
        is_panic = hp <= panic_hp
        board_avg_star = (board_star_sum / float(board_count)) if board_count > 0 else 1.0
        is_32_stabilize = (
            not is_reroll
            and stage == 3
            and round_num == 2
            and level >= 6
            and (hp <= 70 or board_avg_star < 1.45)
        )
        is_41_hold = not is_reroll and stage == 4 and round_num == 1
        is_42_rolldown = (
            not is_reroll
            and stage == 4
            and round_num == 2
            and level >= 7
            and (board_45_star2 < 2 or board_45_count < 4)
        )
        is_45_stabilize = (
            not is_reroll
            and stage == 4
            and round_num >= 5
            and level >= 8
            and (board_45_star2 < 1 or hp <= 52)
        )
        is_51_rolldown = (
            stage == 5
            and round_num in (1, 2)
            and level >= 8
            and (board_45_star2 < 2 or board_45_count < 4)
        )

        if stage <= 1 or is_panic:
            econ_floor = 0
        elif stage == 2:
            if round_num <= 3:
                econ_floor = 16 if aggression >= 0.80 else 20
            else:
                econ_floor = 26 if st == "exploiter_rush" else (30 if aggression >= 0.80 else 36)
        elif stage == 3:
            if is_32_stabilize:
                econ_floor = 26
            elif is_reroll:
                econ_floor = max(40, econ_target_gold)
            elif round_num <= 5:
                econ_floor = max(36, econ_target_gold)
            else:
                econ_floor = max(34, min(econ_target_gold, 42))
        elif stage == 4:
            if is_42_rolldown:
                econ_floor = 8
            elif is_41_hold:
                econ_floor = 32 if st != "exploiter_rush" else 28
            elif is_45_stabilize:
                econ_floor = 12
            elif is_reroll:
                econ_floor = 32
            else:
                econ_floor = 26
        elif is_51_rolldown or stage >= 6:
            econ_floor = 8
        else:
            econ_floor = 20

        # 5. Evaluate shop candidates (split URGENT upgrades/carries vs SPECULATIVE buys so BuyXp stays on curve!)
        urgent_buy: Optional[tuple[float, int]] = None
        normal_buy: Optional[tuple[float, int]] = None
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_SHOP] == 1:
            for s_idx in range(SHOP_SLOTS):
                if mask[MASK_BUY_SHOP_OFFSET + s_idx] != 1:
                    continue
                base = (_TOK_SHOP_START + s_idx) * TOKEN_DIM
                if float(f[base + 1]) < 0.5:
                    continue
                cost = max(1, int(round(float(f[base + 4]) * 5.0)))
                owned = int(round(float(f[base + 6]) * 9.0))
                t_codes = [
                    int(round(float(f[base + 8 + k]) * 1000.0))
                    for k in range(3)
                    if float(f[base + 8 + k]) > 0.0
                ]
                syn = sum(board_trait_counts.get(tc, 0) for tc in t_codes)
                tier_hit = any(self._trait_activates_tier(tc, board_trait_counts.get(tc, 0)) for tc in t_codes)
                core_hit = any(tc in top_traits for tc in t_codes)

                if owned >= 9:
                    continue
                if not is_reroll:
                    if cost <= 2 and owned >= 3:
                        continue
                    if cost == 3 and owned >= 3 and (owned < 6 or (gold - cost) < econ_floor + 10):
                        continue
                    if stage >= 4 and cost == 1 and not under_cap:
                        continue
                    if stage >= 4 and cost == 2 and owned == 0 and not under_cap:
                        continue
                    if stage == 3 and round_num >= 4 and cost == 1 and owned < 2 and not under_cap:
                        continue
                else:
                    if stage >= 4 and cost == 1 and owned < 2 and not under_cap:
                        continue

                if owned == 0 and not under_cap:
                    if bench_count >= 5 and cost < 4 and not is_reroll:
                        continue
                    if bench_count >= 7 and cost < 4:
                        continue

                completes_2star = owned == 2
                completes_3star = owned == 8
                is_high_carry = (stage >= 4 and cost >= 4) or (stage == 3 and cost >= 4 and gold >= 12)
                is_useful_pair = (
                    (owned == 1 and (cost >= 3 or stage <= 2 or is_reroll or (stage == 3 and cost == 2)))
                    or (cost >= 4 and owned in (1, 2, 4, 5, 7, 8))
                    or (is_reroll and cost in (2, 3) and 1 <= owned <= 8)
                )
                need_body = under_cap or board_count < level or stage <= 1
                afford_above_floor = (gold - cost) >= econ_floor

                score = (
                    (22.0 if completes_3star else (16.0 if completes_2star else 0.0))
                    + (12.0 if (stage >= 4 and cost == 5) else (8.5 if (stage >= 4 and cost == 4) else 0.0))
                    + min(owned, 3) * 4.2
                    + syn * 2.4
                    + (4.2 if tier_hit else 0.0)
                    + (2.6 if core_hit else 0.0)
                    + cost * (3.4 if stage >= 4 else 2.0)
                    + (5.5 if need_body else 0.0)
                    - s_idx * 1e-4
                )
                is_urgent = completes_2star or completes_3star or need_body or is_high_carry
                if is_urgent:
                    if urgent_buy is None or score > urgent_buy[0]:
                        urgent_buy = (score, s_idx)
                elif (
                    (is_useful_pair and (afford_above_floor or stage <= 2 or is_42_rolldown or is_51_rolldown or is_panic))
                    or (afford_above_floor and ((tier_hit and (stage <= 3 or cost >= 3)) or (syn > 0 and cost >= 3) or cost >= 4))
                ):
                    if normal_buy is None or score > normal_buy[0]:
                        normal_buy = (score, s_idx)

        if urgent_buy is not None:
            return (ACTION_BUY_SHOP, urgent_buy[1], 0)

        # 6. Equip items: stack 3 completed items onto primary carries/tanks, craft components & use Duplicators
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE] == 1 and board_count > 0:
            best_equip: Optional[tuple[float, int, int]] = None
            for i_slot in range(ITEM_SLOTS):
                if mask[MASK_ITEM_SRC_OFFSET + i_slot] != 1:
                    continue
                base = (_TOK_ITEM_START + i_slot) * TOKEN_DIM
                if float(f[base + 1]) < 0.5:
                    continue
                is_cons = float(f[base + 5]) > 0.5
                is_comp = float(f[base + 6]) > 0.5
                cat_code = int(round(float(f[base + 4]) * 7.0))
                row_off = MASK_ITEM_DST_OFFSET + i_slot * UNIT_SLOTS
                is_duplicator = False
                if is_cons or cat_code == 7:
                    is_duplicator = any(
                        mask[row_off + s] == 1 and slot_info[s][2] == 0
                        for s in slot_info
                    )
                    if not is_duplicator:
                        continue
                for u_slot in range(BLUE_BOARD_SLOTS):
                    if mask[row_off + u_slot] != 1 or u_slot not in slot_info:
                        continue
                    cost, star, n_items, role, _rng, c_code, _tc, has_comp_item = slot_info[u_slot]
                    c_i = max(1, int(round(cost)))
                    if is_duplicator:
                        owned_u = owned_copies_by_code.get(c_code, 0)
                        if owned_u not in (2, 8) or (stage < 4 and c_i < 3):
                            continue
                        score = 22.0 + star * 5.0 + cost * 4.0
                    else:
                        if stage >= 4 and not is_reroll and c_i == 1 and has_high_cost_item_slot:
                            continue
                        will_craft = is_comp and has_comp_item
                        if is_comp and not will_craft and slam_item_bias < 0.70 and stage < 2:
                            continue
                        stack_bonus = (
                            (n_items * 4.0)
                            if (c_i >= 4 or (c_i == 3 and star >= 2.0) or (stage <= 2 and star >= 2.0))
                            else (n_items * 1.5)
                        )
                        carry_bonus = 2.4 if role in (4, 5, 2, 3) else 1.5
                        late_carry_bonus = (8.0 if c_i >= 4 else (3.0 if c_i == 3 else -4.5)) if (stage >= 4 and not is_reroll) else 0.0
                        dup_pen = -14.0 if board_code_counts.get(c_code, 0) >= 2 else 0.0
                        craft_bonus = (
                            10.5
                            if will_craft
                            else (1.5 if (is_comp and not comp_codes and n_items == 1) else 0.0)
                        )
                        score = (
                            star * 5.5
                            + cost * 3.2
                            + carry_bonus
                            + stack_bonus
                            + late_carry_bonus
                            + dup_pen
                            + (7.5 if not is_comp else (1.0 + 3.0 * slam_item_bias))
                            + craft_bonus
                            - i_slot * 1e-4
                            - u_slot * 1e-5
                        )
                    if best_equip is None or score > best_equip[0]:
                        best_equip = (score, i_slot, u_slot)
            if best_equip is not None:
                return (ACTION_APPLY_ITEM_OR_CONSUMABLE, best_equip[1], best_equip[2])

        # 7. Buy XP BEFORE speculative buys & rolling (hits Level 7 at 3-6/4-1 & Level 8 at 4-2 with gold!)
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_XP] == 1 and level < target_lvl:
            gold_needed_lvl = ((xp_to_next + 3) // 4) * 4 if xp_to_next > 0 else 4
            can_finish_lvl_cleanly = (
                level < 7
                or (gold >= gold_needed_lvl + (10 if stage == 4 and round_num <= 2 else 6))
                or (gold - 4 >= econ_floor + 10)
            )
            want_xp = (
                (gold - 4 >= econ_floor and can_finish_lvl_cleanly)
                or (xp_to_next <= 4 and gold >= 4 and (stage >= 2 or aggression >= 0.70))
                or (stage == 4 and round_num <= 2 and level < 7 and gold >= 4)
                or (is_panic and level < 8 and gold >= gold_needed_lvl)
            )
            if want_xp:
                return (ACTION_BUY_XP, 0, 0)

        # 7b. Execute speculative / pair buys above econ floor (after leveling curve is protected!)
        if normal_buy is not None:
            return (ACTION_BUY_SHOP, normal_buy[1], 0)

        # 8. Refresh shop (free rerolls, Stage 3-2 / 4-2 / 4-5 / 5-1 roll-downs, Reroll slow-roll, or panic)
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_REFRESH_SHOP] == 1:
            if free_rerolls > 0:
                return (ACTION_REFRESH_SHOP, 0, 0)
            if is_42_rolldown or is_45_stabilize or is_51_rolldown or is_32_stabilize:
                if gold - 2 >= econ_floor:
                    return (ACTION_REFRESH_SHOP, 0, 0)
            elif is_reroll:
                if stage >= 3 and level >= 6 and gold - 2 >= econ_floor:
                    return (ACTION_REFRESH_SHOP, 0, 0)
            else:
                if (
                    (stage >= 4 and level >= 7 and gold - 2 >= econ_floor + 2)
                    or (is_panic and stage >= 3 and gold >= 6)
                ):
                    return (ACTION_REFRESH_SHOP, 0, 0)

        # 9. Clean bench trimming (strictly bench-only `src >= 28` — NEVER sells board units!)
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] == 1 and bench_count > 0:
            if not is_reroll and stage >= 4 and bench_count >= 5:
                stale_bench: Optional[tuple[tuple[int, int, int, int], int]] = None
                for u_slot in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                    if mask[MASK_SELL_SLOT_OFFSET + u_slot] != 1 or u_slot not in slot_info:
                        continue
                    cost, star, n_items, _role, _rng, c_code, _t_codes, _hc = slot_info[u_slot]
                    c_i = max(1, int(round(cost)))
                    if c_i <= 2 and star < 2.5 and n_items == 0:
                        k = (c_i, int(round(star)), owned_copies_by_code.get(c_code, 1), u_slot)
                        if stale_bench is None or k < stale_bench[0]:
                            stale_bench = (k, u_slot)
                if stale_bench is not None:
                    return (ACTION_SELL_SLOT, stale_bench[1], 0)

            if bench_count >= 7:
                worst_bench: Optional[tuple[tuple[int, int, int], int]] = None
                for u_slot in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                    if mask[MASK_SELL_SLOT_OFFSET + u_slot] != 1 or u_slot not in slot_info:
                        continue
                    cost, star, n_items, _role, _rng, c_code, _t_codes, _hc = slot_info[u_slot]
                    if star >= 1.5:
                        continue
                    if owned_copies_by_code.get(c_code, 0) != 1:
                        continue
                    sell_key = (int(round(cost)), int(n_items), u_slot)
                    if worst_bench is None or sell_key < worst_bench[0]:
                        worst_bench = (sell_key, u_slot)
                if worst_bench is not None:
                    return (ACTION_SELL_SLOT, worst_bench[1], 0)

        # 10. End prep cleanly
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
            return (ACTION_END_PREP_PHASE, 0, 0)

        # Fallback: pick first strictly legal action from mask
        return _first_legal_action(mask)


def _first_legal_action(mask: Sequence[int] | bytes | bytearray | memoryview) -> tuple[int, int, int]:
    """Deterministic safety fallback returning a guaranteed-legal `(a_type, arg0, arg1)`."""
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
        return (ACTION_END_PREP_PHASE, 0, 0)
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_PICK_MODAL_CHOICE] == 1:
        for i in range(MODAL_SLOTS):
            if mask[MASK_PICK_MODAL_OFFSET + i] == 1:
                return (ACTION_PICK_MODAL_CHOICE, i, 0)
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB] == 1:
        for i in range(MAX_LOOT_ORBS):
            if mask[MASK_COLLECT_ORB_OFFSET + i] == 1:
                return (ACTION_COLLECT_LOOT_ORB, i, 0)
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_SHOP] == 1:
        for i in range(SHOP_SLOTS):
            if mask[MASK_BUY_SHOP_OFFSET + i] == 1:
                return (ACTION_BUY_SHOP, i, 0)
    for t in (ACTION_REFRESH_SHOP, ACTION_BUY_XP, 4):
        if mask[MASK_ACTION_TYPE_OFFSET + t] == 1:
            return (t, 0, 0)
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] == 1:
        for u in range(UNIT_SLOTS):
            if mask[MASK_SELL_SLOT_OFFSET + u] == 1:
                return (ACTION_SELL_SLOT, u, 0)
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] == 1:
        for s in range(UNIT_SLOTS):
            if mask[MASK_MOVE_SRC_OFFSET + s] == 1:
                row = MASK_MOVE_DST_OFFSET + s * UNIT_SLOTS
                for d in range(UNIT_SLOTS):
                    if mask[row + d] == 1:
                        return (ACTION_MOVE_OR_SWAP_UNIT, s, d)
    if mask[MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE] == 1:
        for i in range(ITEM_SLOTS):
            if mask[MASK_ITEM_SRC_OFFSET + i] == 1:
                row = MASK_ITEM_DST_OFFSET + i * UNIT_SLOTS
                for d in range(UNIT_SLOTS):
                    if mask[row + d] == 1:
                        return (ACTION_APPLY_ITEM_OR_CONSUMABLE, i, d)
    return (ACTION_END_PREP_PHASE, 0, 0)


# ---------------------------------------------------------------------------
# BC Dataset & Trajectory Ingestion
# ---------------------------------------------------------------------------


@dataclass
class BcSample:
    obs: array  # array('f') length 2400
    mask: bytearray  # length 2040
    action: tuple[int, int, int]
    weight: float = 1.0
    value_target: float = 0.0
    source: str = "rust_expert"


class BcDataset:
    """In-memory Behavior Cloning dataset backed by compact per-sample arrays."""

    def __init__(self, samples: Optional[Sequence[BcSample]] = None) -> None:
        self.samples: list[BcSample] = list(samples or [])

    def __len__(self) -> int:
        return len(self.samples)

    def append(self, sample: BcSample) -> None:
        self.samples.append(sample)

    def extend(self, samples: Sequence[BcSample]) -> None:
        self.samples.extend(samples)

    def source_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self.samples:
            counts[s.source] = counts.get(s.source, 0) + 1
        return counts

    def action_type_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for s in self.samples:
            t = int(s.action[0])
            counts[t] = counts.get(t, 0) + 1
        return counts

    def intra_board_shuffle_stats(self) -> dict[str, Any]:
        total = len(self.samples)
        move_total = 0
        intra_board = 0
        bench_deploy = 0
        for s in self.samples:
            a_type, src, dst = s.action
            if int(a_type) == ACTION_MOVE_OR_SWAP_UNIT:
                move_total += 1
                if int(src) < BLUE_BOARD_SLOTS and int(dst) < BLUE_BOARD_SLOTS:
                    intra_board += 1
                elif int(src) >= BLUE_BOARD_SLOTS and int(dst) < BLUE_BOARD_SLOTS:
                    bench_deploy += 1
        return {
            "total_samples": total,
            "move_actions": move_total,
            "intra_board_moves": intra_board,
            "bench_deploy_moves": bench_deploy,
            "intra_board_shuffle_fraction": round(intra_board / float(max(1, total)), 6),
            "intra_board_of_moves_fraction": round(intra_board / float(max(1, move_total)), 6),
        }

    def split_train_val(
        self,
        val_ratio: float = 0.15,
        *,
        seed: int = 2026,
    ) -> tuple["BcDataset", "BcDataset"]:
        n = len(self.samples)
        if n < 2:
            return BcDataset(self.samples), BcDataset([])
        idxs = list(range(n))
        random.Random(seed).shuffle(idxs)
        val_n = max(1, min(n - 1, int(round(n * float(val_ratio)))))
        val_samples = [self.samples[i] for i in idxs[:val_n]]
        train_samples = [self.samples[i] for i in idxs[val_n:]]
        return BcDataset(train_samples), BcDataset(val_samples)

    @staticmethod
    def pack_batch(
        batch: Sequence[BcSample],
    ) -> tuple[array, bytearray, list[tuple[int, int, int]], list[float], list[float]]:
        """Packs a sequence of `BcSample`s into flat C-contiguous PEP 3118 buffers for Rust."""
        obs_buf = array("f")
        mask_buf = bytearray()
        actions: list[tuple[int, int, int]] = []
        weights: list[float] = []
        values: list[float] = []
        for s in batch:
            obs_buf.extend(s.obs)
            mask_buf.extend(s.mask)
            actions.append(s.action)
            weights.append(float(s.weight))
            values.append(float(s.value_target))
        return obs_buf, mask_buf, actions, weights, values

    def iter_minibatches(
        self,
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 2026,
    ) -> Iterator[tuple[array, bytearray, list[tuple[int, int, int]], list[float], list[float]]]:
        n = len(self.samples)
        if n == 0:
            return
        idxs = list(range(n))
        if shuffle:
            random.Random(seed).shuffle(idxs)
        bs = max(1, int(batch_size))
        for start in range(0, n, bs):
            chunk = [self.samples[i] for i in idxs[start : start + bs]]
            yield self.pack_batch(chunk)


def _placement_to_bc_weight(placement: Optional[int]) -> float:
    if placement is None or not (1 <= int(placement) <= 8):
        return 1.0
    p = int(placement)
    if p == 1:
        return 1.25
    if p == 2:
        return 1.15
    if p <= 4:
        return 1.05
    if p <= 6:
        return 0.90
    return 0.80


def _apply_inverse_freq_action_weights(dataset: BcDataset) -> dict[str, float]:
    """Preserves calibrated MLE action-type decision boundaries without inflating MoveOrSwapUnit/SellSlot."""
    counts = dataset.action_type_counts()
    if not counts:
        return {}
    return {str(k): 1.0 for k in sorted(counts)}


def _reconstruct_obs_from_gui_record(
    raw_obs: Mapping[str, Any],
    action_dict: Mapping[str, Any],
    latest_opponents: Sequence[Any],
) -> Any:
    """Reconstructs a `PlayerViewObservation` from a compact M3/M5 trajectory `prep_step` record."""
    from autotft_bridge.contracts import (  # type: ignore
        BoardUnitView,
        ItemSlotView,
        LootOrbView,
        ModalChoiceView,
        PlayerViewObservation,
        ShopSlotView,
    )

    board = [
        BoardUnitView(
            unit_id=int(u.get("uid", idx)),
            champion_id=str(u["cid"]),
            star=int(u.get("star", 1)),
            row=int(u.get("row", 4)),
            col=int(u.get("col", 0)),
            items=[str(it) for it in u.get("items", [])],
            team="Blue",
        )
        for idx, u in enumerate(raw_obs.get("board", []))
    ]
    bench = [
        BoardUnitView(
            unit_id=int(u.get("uid", 100 + idx)),
            champion_id=str(u["cid"]),
            star=int(u.get("star", 1)),
            row=-1,
            col=int(u.get("slot", u.get("col", idx))),
            items=[str(it) for it in u.get("items", [])],
            team="Blue",
        )
        for idx, u in enumerate(raw_obs.get("bench", []))
    ]
    items = [
        ItemSlotView(
            slot=int(it["slot"]),
            item_id=str(it.get("id", it.get("item_id", ""))),
            is_consumable=bool(it.get("is_consumable", False)),
        )
        for it in raw_obs.get("items", [])
        if it.get("id") or it.get("item_id")
    ]
    shop = [
        ShopSlotView(
            slot=int(sv["slot"]),
            champion_id=str(sv["cid"]) if sv.get("cid") else None,
            cost=int(sv.get("cost", 0)),
            purchased=bool(sv.get("bought", sv.get("purchased", False))),
        )
        for sv in raw_obs.get("shop", [])
    ]

    # Synthesize loot orbs when compact record recorded orb_count > 0
    orb_count = int(raw_obs.get("orb_count", 0))
    loot_orbs: list[LootOrbView] = []
    if orb_count > 0:
        act_type = str(action_dict.get("action_type", ""))
        orb_indices = list(range(min(orb_count, MAX_LOOT_ORBS)))
        if act_type == "CollectLootOrb":
            target_orb = int(action_dict.get("orb_idx", 0))
            if target_orb not in orb_indices and 0 <= target_orb < MAX_LOOT_ORBS:
                orb_indices[-1] = target_orb
                orb_indices.sort()
        for oi in orb_indices:
            ox = int(action_dict.get("x", 340 + (oi % 4) * 80)) if act_type == "CollectLootOrb" else 340 + (oi % 4) * 80
            oy = int(action_dict.get("y", 540 + (oi // 4) * 80)) if act_type == "CollectLootOrb" else 540 + (oi // 4) * 80
            loot_orbs.append(LootOrbView(orb_idx=oi, tier="blue", x=ox, y=oy))

    # Synthesize modal choices when compact record recorded modal_count > 0
    modal_count = int(raw_obs.get("modal_count", 0))
    modal_choices: list[ModalChoiceView] = []
    if modal_count > 0:
        act_type = str(action_dict.get("action_type", ""))
        n_mod = max(1, min(modal_count, MODAL_SLOTS))
        if act_type == "PickModalChoice":
            n_mod = max(n_mod, min(MODAL_SLOTS, int(action_dict.get("index", 0)) + 1))
        for mi in range(n_mod):
            modal_choices.append(
                ModalChoiceView(
                    index=mi,
                    kind="augment",
                    choice_id="",
                    title=f"Modal {mi}",
                    available=True,
                )
            )

    return PlayerViewObservation(
        phase=str(raw_obs.get("phase", "prep")),  # type: ignore[arg-type]
        stage_round=str(raw_obs.get("stage_round", "1-1")),
        stage=int(raw_obs.get("stage", 1)),
        round_num=int(raw_obs.get("round_num", 1)),
        prep_remaining_sec=float(raw_obs.get("prep_remaining_sec", 20.0)),
        gold=int(raw_obs.get("gold", 0)),
        level=int(raw_obs.get("level", 1)),
        xp_to_next=int(raw_obs.get("xp_to_next", 0)),
        streak=int(raw_obs.get("streak", 0)),
        hp=int(raw_obs.get("hp", 100)),
        free_rerolls=int(raw_obs.get("free_rerolls", 0)),
        shop_locked=bool(raw_obs.get("shop_locked", False)),
        shop=shop,
        board=board,
        bench=bench,
        items=items,
        modal_choices=modal_choices,
        opponents=list(latest_opponents),
        loot_orbs=loot_orbs,
        carousel_entities=[],
        little_legend_xy=None,
        candidate_opponents_mask=int(raw_obs.get("candidate_opponents_mask", 0)),
        active_traits={str(k): int(v) for k, v in raw_obs.get("active_traits", {}).items()},
        placement_if_done=raw_obs.get("placement_if_done"),
        frame_seq=int(raw_obs.get("frame_seq", 0)),
        timestamp_monotonic=0.0,
        viewed_seat=int(raw_obs.get("viewed_seat", 0)),
        augments=[str(a) for a in raw_obs.get("augments", [])],
        occluded=False,
    )


def _build_balanced_env_opponent_mix(
    n_envs: int,
    opponent_profiles: Optional[Sequence[Mapping[str, Any]]],
) -> Optional[list[list[dict[str, Any]]]]:
    """Builds a per-env 7-seat opponent mix combining supplied calibrated `opponent_profiles`
    (>=50% of envs) with balanced S19 StandardEcon/Tempo/Reroll/CalibratedMeta lobbies so BC
    and DAgger always cover full Stage 1-6 trajectories even against hyper-aggressive `pool_iter0`."""
    if not opponent_profiles:
        return None
    cal_7 = [dict(opponent_profiles[k % len(opponent_profiles)]) for k in range(7)]
    balanced_7: list[dict[str, Any]] = [
        {"style": "standard_econ", "econ_target_gold": 45, "aggression": 0.45, "reroll_bias": 0.20, "slam_item_bias": 0.70, "board_focus": ""},
        {"style": "calibrated_meta", "econ_target_gold": 35, "aggression": 0.55, "reroll_bias": 0.35, "slam_item_bias": 0.85, "board_focus": ""},
        {"style": "tempo_aggressive", "econ_target_gold": 25, "aggression": 0.78, "reroll_bias": 0.25, "slam_item_bias": 0.90, "board_focus": ""},
        {"style": "reroll", "econ_target_gold": 45, "aggression": 0.50, "reroll_bias": 0.80, "slam_item_bias": 0.80, "board_focus": ""},
        {"style": "calibrated_meta", "econ_target_gold": 35, "aggression": 0.55, "reroll_bias": 0.40, "slam_item_bias": 0.85, "board_focus": ""},
        {"style": "standard_econ", "econ_target_gold": 45, "aggression": 0.45, "reroll_bias": 0.25, "slam_item_bias": 0.72, "board_focus": ""},
        {"style": "exploiter_rush", "econ_target_gold": 15, "aggression": 0.90, "reroll_bias": 0.65, "slam_item_bias": 0.95, "board_focus": ""},
    ]
    return [cal_7 if (i % 2 == 0) else balanced_7 for i in range(max(1, int(n_envs)))]


class BcDatasetBuilder:
    """Ingests real GUI trajectories AND multi-style Rust `VecMacroEnv` expert rollouts."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        tft_py_mod: Optional[Any] = None,
        seed: int = 2026,
    ) -> None:
        self.data_dir = Path(data_dir)
        self._tft_py_mod = tft_py_mod
        self.seed = int(seed)
        from autotft_bridge.tensor_encoder import PlayerViewTensorEncoder  # type: ignore

        self.encoder = PlayerViewTensorEncoder(self.data_dir)

    def load_gui_trajectories(
        self,
        paths: str | Path | Sequence[str | Path],
        *,
        max_files: Optional[int] = None,
        max_samples: Optional[int] = None,
        skip_failed_actions: bool = True,
        strip_board_to_board_swaps: bool = True,
        strip_blank_modals: bool = True,
    ) -> tuple[list[BcSample], dict[str, Any]]:
        """Parses GUI `game_*.jsonl` trajectory files into strictly legal `BcSample`s."""
        from autotft_bridge.contracts import OpponentScoutView  # type: ignore

        file_list: list[Path] = []
        raw_inputs = [paths] if isinstance(paths, (str, Path)) else list(paths)
        for p_item in raw_inputs:
            p = Path(p_item)
            if p.is_dir():
                file_list.extend(sorted(p.glob("game_*.jsonl")))
            elif p.is_file():
                file_list.append(p)
        if max_files is not None and max_files > 0:
            file_list = file_list[: int(max_files)]

        samples: list[BcSample] = []
        games_parsed = 0
        steps_seen = 0
        steps_kept = 0
        steps_skipped_illegal = 0
        steps_filtered_board_swap = 0
        steps_filtered_blank_modal = 0
        steps_filtered_sell = 0
        placements: list[int] = []

        for fpath in file_list:
            if max_samples is not None and len(samples) >= max_samples:
                break
            records: list[dict[str, Any]] = []
            with fpath.open("r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            if not records:
                continue

            games_parsed += 1
            final_placement: Optional[int] = None
            for rec in reversed(records):
                if rec.get("record_type") == "game_end" and rec.get("placement") is not None:
                    final_placement = int(rec["placement"])
                    placements.append(final_placement)
                    break

            val_target = (
                placement_to_challenger_lp(final_placement) / 35.0
                if final_placement is not None and 1 <= final_placement <= 8
                else 0.0
            )
            weight = _placement_to_bc_weight(final_placement)
            latest_opponents: list[OpponentScoutView] = []

            for rec in records:
                if max_samples is not None and len(samples) >= max_samples:
                    break
                rtype = rec.get("record_type")
                if rtype == "auto_scout":
                    opps_raw = rec.get("opponents", {})
                    latest_opponents = []
                    for seat_str, od in opps_raw.items():
                        try:
                            seat_i = int(seat_str)
                        except ValueError:
                            continue
                        latest_opponents.append(
                            OpponentScoutView(
                                seat_idx=seat_i,
                                hp=int(od.get("hp", 0)),
                                alive=bool(od.get("alive", False)),
                                level=int(od.get("level", 1)),
                                gold_tier=int(od.get("gold_tier", 0)),
                                augments=[str(a) for a in od.get("augments", [])],
                                active_traits={
                                    str(k): int(v) for k, v in od.get("active_traits", {}).items()
                                },
                                units=[],
                                is_candidate_opponent=bool(od.get("is_candidate", False)),
                            )
                        )
                    continue

                if rtype != "prep_step":
                    continue
                steps_seen += 1
                exec_data = rec.get("execution", {})
                if skip_failed_actions and not bool(exec_data.get("success", True)):
                    continue
                action_dict = exec_data.get("action")
                raw_obs = rec.get("observation")
                if not isinstance(action_dict, dict) or not isinstance(raw_obs, dict):
                    continue
                try:
                    action_tuple = gui_action_to_action_tuple(action_dict)
                    obs_obj = _reconstruct_obs_from_gui_record(raw_obs, action_dict, latest_opponents)
                    obs_vec = self.encoder.encode_observation(obs_obj, self_seat=0)
                    mask_vec = self.encoder.compute_legal_action_mask(obs_obj)
                except Exception:
                    steps_skipped_illegal += 1
                    continue

                if not is_action_tuple_legal(mask_vec, action_tuple):
                    steps_skipped_illegal += 1
                    continue

                # Filter Brain-2 tactical board-to-board repositioning swaps (not Brain-1 macro)
                if (
                    strip_board_to_board_swaps
                    and action_tuple[0] == ACTION_MOVE_OR_SWAP_UNIT
                    and action_tuple[1] < BLUE_BOARD_SLOTS
                    and action_tuple[2] < BLUE_BOARD_SLOTS
                ):
                    steps_filtered_board_swap += 1
                    continue

                # Filter synthetic blank-modal picks (no augment/item identity features in compact M3 log)
                if strip_blank_modals and action_tuple[0] == ACTION_PICK_MODAL_CHOICE and obs_obj.modal_choices:
                    if all(not getattr(mc, "choice_id", "") for mc in obs_obj.modal_choices):
                        steps_filtered_blank_modal += 1
                        continue

                # Filter pathological board sells from heuristic GUI logs; keep clean bench trims
                if action_tuple[0] == ACTION_SELL_SLOT:
                    if action_tuple[1] < BLUE_BOARD_SLOTS or int(raw_obs.get("bench_count", 0)) < 8:
                        steps_filtered_sell += 1
                        continue

                samples.append(
                    BcSample(
                        obs=obs_vec,
                        mask=mask_vec,
                        action=action_tuple,
                        weight=weight,
                        value_target=val_target,
                        source="gui_trajectory",
                    )
                )
                steps_kept += 1

        stats = {
            "files_loaded": games_parsed,
            "steps_seen": steps_seen,
            "steps_kept": steps_kept,
            "steps_skipped_illegal": steps_skipped_illegal,
            "steps_filtered_board_swap": steps_filtered_board_swap,
            "steps_filtered_blank_modal": steps_filtered_blank_modal,
            "steps_filtered_sell": steps_filtered_sell,
            "avg_placement": round(statistics.fmean(placements), 3) if placements else None,
        }
        return samples, stats

    def collect_rust_expert_rollouts(
        self,
        *,
        styles: Sequence[str] = ("tempo_aggressive", "standard_econ", "reroll", "challenger_hybrid"),
        episodes_per_style: int = 4,
        max_steps_per_episode: int = 420,
        max_samples_per_style: Optional[int] = None,
        base_seed: Optional[int] = None,
        opponent_profiles: Optional[Sequence[Mapping[str, Any]]] = None,
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
        canonical_label_style: Optional[str] = None,
    ) -> tuple[list[BcSample], dict[str, Any]]:
        """Collects multi-style 8-player expert trajectories on live Rust `tft_py.VecMacroEnv`.

        When `canonical_label_style` is provided, each style executes its own diverse policy to
        maximize state-space coverage while all visited states are labeled by the single canonical
        Challenger teacher (eliminating Bayes multi-style label conflict across BC & DAgger).
        """
        mod = self._tft_py_mod if self._tft_py_mod is not None else import_tft_py()
        seed0 = self.seed if base_seed is None else int(base_seed)
        all_samples: list[BcSample] = []
        style_stats: dict[str, Any] = {}

        for s_idx, style_name in enumerate(styles):
            n_envs = max(1, int(episodes_per_style))
            env = mod.VecMacroEnv(
                str(self.data_dir),
                num_envs=n_envs,
                base_seed=seed0 + s_idx * 10_000,
                auto_reset=False,
            )
            if opponent_profiles and hasattr(env, "set_opponent_mix"):
                env_mix = _build_balanced_env_opponent_mix(n_envs, opponent_profiles)
                env.set_opponent_mix(json.dumps(env_mix if env_mix is not None else list(opponent_profiles)))

            expert = ExpertMacroPolicy(
                style=style_name,
                seed=seed0 + s_idx * 97,
                data_dir=self.data_dir,
                position_priors=position_priors,
            )
            label_style = str(canonical_label_style) if canonical_label_style else style_name
            per_env_buf: list[list[tuple[array, bytearray, tuple[int, int, int]]]] = [
                [] for _ in range(n_envs)
            ]
            done_flags = [False] * n_envs

            for _step in range(int(max_steps_per_episode)):
                d_mv = memoryview(env.done_view())
                try:
                    d_bytes = d_mv.tobytes()[:n_envs]
                finally:
                    d_mv.release()
                for i in range(n_envs):
                    if d_bytes[i]:
                        done_flags[i] = True
                if all(done_flags):
                    break

                o_mv = memoryview(env.obs_view())
                m_mv = memoryview(env.mask_view())
                try:
                    o_bytes = o_mv.tobytes()
                    m_bytes = m_mv.tobytes()
                finally:
                    o_mv.release()
                    m_mv.release()

                actions: list[tuple[int, int, int]] = []
                for i in range(n_envs):
                    if done_flags[i]:
                        actions.append((ACTION_END_PREP_PHASE, 0, 0))
                        continue
                    o_start = i * OBS_FLAT_LEN * 4
                    obs_arr = array("f")
                    obs_arr.frombytes(o_bytes[o_start : o_start + OBS_FLAT_LEN * 4])
                    m_start = i * ACTION_MASK_LEN
                    mask_arr = bytearray(m_bytes[m_start : m_start + ACTION_MASK_LEN])
                    act = expert.select_action(obs_arr, mask_arr, style=style_name)
                    actions.append(act)
                    if (
                        max_samples_per_style is None
                        or len(per_env_buf[i]) * n_envs < max_samples_per_style * 3
                    ):
                        lbl_act = (
                            act
                            if label_style == style_name
                            else expert.select_action(obs_arr, mask_arr, style=label_style)
                        )
                        per_env_buf[i].append((obs_arr, mask_arr, lbl_act))

                env.step_batch(actions)

            p_mv = memoryview(env.placement_view())
            try:
                placements = [int(b) for b in p_mv.tobytes()[:n_envs]]
            finally:
                p_mv.release()

            style_samples: list[BcSample] = []
            valid_places: list[int] = []
            for i in range(n_envs):
                pl = placements[i] if 1 <= placements[i] <= 8 else 4
                valid_places.append(pl)
                val_target = placement_to_challenger_lp(pl) / 35.0
                weight = _placement_to_bc_weight(pl)
                # Never train BC on SellSlot actions that sell active board units (arg0 < 28)
                for obs_arr, mask_arr, act in per_env_buf[i]:
                    if act[0] == ACTION_SELL_SLOT and act[1] < BLUE_BOARD_SLOTS:
                        continue
                    style_samples.append(
                        BcSample(
                            obs=obs_arr,
                            mask=mask_arr,
                            action=act,
                            weight=weight,
                            value_target=val_target,
                            source=f"rust_expert:{style_name}",
                        )
                    )

            if max_samples_per_style is not None and len(style_samples) > max_samples_per_style:
                rng_sub = random.Random(seed0 + s_idx * 313)
                rng_sub.shuffle(style_samples)
                style_samples = style_samples[: int(max_samples_per_style)]

            all_samples.extend(style_samples)
            style_stats[style_name] = {
                "episodes": n_envs,
                "episodes_completed": sum(1 for d in done_flags if d),
                "samples": len(style_samples),
                "avg_placement": round(statistics.fmean(valid_places), 3) if valid_places else None,
                "top4_rate": round(sum(1 for p in valid_places if p <= 4) / max(1, len(valid_places)), 4),
            }

        return all_samples, style_stats


# ---------------------------------------------------------------------------
# Behavior Cloning Trainer (`BehaviorCloningTrainer`)
# ---------------------------------------------------------------------------


@dataclass
class BehaviorCloningConfig:
    epochs: int = 18
    batch_size: int = 64
    lr: float = 2.5e-3
    lr_end: float = 3e-4
    grad_clip: float = 1.0
    val_ratio: float = 0.15
    rust_styles: tuple[str, ...] = ("exploiter_rush", "challenger_hybrid")
    rust_episodes_per_style: int = 16
    max_rust_samples_per_style: int = 2800
    max_gui_files: int = 8
    max_gui_samples: int = 400
    max_gui_ratio: float = 0.04
    strip_gui_board_to_board_swaps: bool = True
    strip_gui_blank_modals: bool = True
    keep_best_val: bool = True
    early_stopping_patience: int = 0
    min_epochs_before_early_stop: int = 20
    dagger_rounds: int = 4
    dagger_episodes: int = 28
    dagger_epochs: int = 6
    dagger_max_samples_per_round: int = 2200
    dagger_min_bc_epochs: int = 8
    dagger_teacher_style: str = "exploiter_rush"
    position_priors_path: Optional[str] = None
    telemetry_log_path: Optional[str] = None
    fast_mode: bool = False
    seed: int = 2026

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["rust_styles"] = list(self.rust_styles)
        return d


@dataclass
class BcTrainingReport:
    model_id: str
    patch: str
    vocab_hash: str
    dataset_size: int
    train_size: int
    val_size: int
    source_counts: dict[str, int]
    initial_train_loss: float
    final_train_loss: float
    final_val_top1_acc: float
    final_val_type_acc: float
    final_val_loss: float
    epochs: int
    elapsed_sec: float
    checkpoint_path: Optional[str] = None
    epoch_history: list[dict[str, Any]] = field(default_factory=list)
    dataset_stats: dict[str, Any] = field(default_factory=dict)
    val_illegal_count: int = 0
    rust_styles_count: int = 0
    rust_games_collected: int = 0
    intra_board_shuffle_fraction: float = 0.0
    fast_mode: bool = False
    g5_calibrated_config_sha256: Optional[str] = None
    position_priors_sha256: Optional[str] = None
    opponent_pool_provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BehaviorCloningTrainer:
    """Trains `EntityTransformerPolicy` via masked Behavior Cloning to produce `TFT-A0-BC`."""

    def __init__(
        self,
        policy: EntityTransformerPolicy,
        data_dir: str | Path,
        config: Optional[BehaviorCloningConfig] = None,
        *,
        tft_py_mod: Optional[Any] = None,
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    ) -> None:
        self.policy = policy
        self.data_dir = Path(data_dir)
        self.config = config if config is not None else BehaviorCloningConfig()
        self._tft_py_mod = tft_py_mod
        self.policy.validate_contract(data_dir=self.data_dir, tft_py_mod=tft_py_mod)
        priors_source = (
            position_priors
            if position_priors is not None
            else self.config.position_priors_path
        )
        self._position_priors, self._position_priors_path, self._position_priors_sha256 = (
            load_position_priors_json(priors_source)
        )
        self._g5_calibrated_config_sha256 = _file_sha256_upper(
            self.data_dir / "g5_calibrated_config.json"
        )

    def build_dataset(
        self,
        *,
        gui_trajectory_paths: Optional[str | Path | Sequence[str | Path]] = None,
        include_rust_rollouts: bool = True,
        opponent_profiles: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> tuple[BcDataset, dict[str, Any]]:
        """Constructs combined BC dataset from GUI trajectories + multi-style Rust expert rollouts.

        Enforces `config.max_gui_ratio` whenever Rust expert rollouts are present so noisy GUI
        reconstructions never drown out clean Top-10 Challenger Rust expert demonstrations.
        """
        builder = BcDatasetBuilder(
            self.data_dir,
            tft_py_mod=self._tft_py_mod,
            seed=self.config.seed,
        )
        dataset = BcDataset()
        stats: dict[str, Any] = {}

        rust_samples: list[BcSample] = []
        if include_rust_rollouts and self.config.rust_episodes_per_style > 0:
            rust_samples, rust_stats = builder.collect_rust_expert_rollouts(
                styles=self.config.rust_styles,
                episodes_per_style=self.config.rust_episodes_per_style,
                max_samples_per_style=self.config.max_rust_samples_per_style,
                base_seed=self.config.seed,
                opponent_profiles=opponent_profiles,
                position_priors=self._position_priors,
                canonical_label_style=self.config.dagger_teacher_style,
            )
            stats["rust_expert"] = rust_stats

        if gui_trajectory_paths is None:
            default_gui = self.data_dir.parent / "m3_artifacts" / "trajectories"
            if default_gui.exists():
                gui_trajectory_paths = default_gui

        gui_samples: list[BcSample] = []
        if gui_trajectory_paths is not None and self.config.max_gui_samples > 0:
            gui_samples, gui_stats = builder.load_gui_trajectories(
                gui_trajectory_paths,
                max_files=self.config.max_gui_files,
                max_samples=self.config.max_gui_samples,
                strip_board_to_board_swaps=bool(self.config.strip_gui_board_to_board_swaps),
                strip_blank_modals=bool(self.config.strip_gui_blank_modals),
            )
            # Cap GUI share cleanly when Rust expert rollouts are present
            gui_ratio = float(self.config.max_gui_ratio)
            if rust_samples and 0.0 < gui_ratio < 1.0:
                max_gui_by_ratio = max(
                    1, int(round(len(rust_samples) * gui_ratio / max(1e-6, 1.0 - gui_ratio)))
                )
                if len(gui_samples) > max_gui_by_ratio:
                    rng_g = random.Random(self.config.seed + 71)
                    # Prefer Top-4 weighted GUI samples deterministically
                    gui_samples.sort(key=lambda s: (-float(s.weight), rng_g.random()))
                    gui_samples = gui_samples[:max_gui_by_ratio]
                    gui_stats["capped_by_max_gui_ratio"] = max_gui_by_ratio
                # Mildly downweight historical GUI logs so they preserve lineage without fighting clean Rust teacher
                for gs in gui_samples:
                    gs.weight = float(gs.weight) * 0.35
            stats["gui"] = gui_stats

        dataset.extend(gui_samples)
        dataset.extend(rust_samples)

        shuffle_stats = dataset.intra_board_shuffle_stats()
        stats["total_samples"] = len(dataset)
        stats["source_counts"] = dataset.source_counts()
        stats["action_type_counts"] = {str(k): v for k, v in sorted(dataset.action_type_counts().items())}
        stats["intra_board_shuffle"] = shuffle_stats
        stats["intra_board_shuffle_fraction"] = shuffle_stats["intra_board_shuffle_fraction"]
        stats["position_priors_used"] = self._position_priors is not None
        stats["position_priors_path"] = self._position_priors_path
        stats["position_priors_sha256"] = self._position_priors_sha256
        stats["g5_calibrated_config_sha256"] = self._g5_calibrated_config_sha256
        return dataset, stats

    def evaluate_dataset(
        self,
        dataset: BcDataset,
        *,
        batch_size: Optional[int] = None,
    ) -> dict[str, float]:
        """Evaluates holdout exact top-1 action accuracy, action-type accuracy, NLL loss & value MSE."""
        if len(dataset) == 0:
            return {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "top1_acc": 0.0,
                "type_acc": 0.0,
                "entropy": 0.0,
                "illegal_count": 0.0,
            }

        bs = int(batch_size or self.config.batch_size)
        total_n = 0
        sum_nll = 0.0
        sum_val_mse = 0.0
        sum_ent = 0.0
        exact_hits = 0
        type_hits = 0
        illegal_count = 0

        for obs_buf, mask_buf, actions, _weights, val_targets in dataset.iter_minibatches(
            bs, shuffle=False
        ):
            n = len(actions)
            eval_out = self.policy.evaluate_actions(obs_buf, mask_buf, actions)
            greedy_out = self.policy.select_action_batch(
                obs_buf, mask_buf, n, deterministic=True, seed=self.config.seed
            )
            log_probs = eval_out["log_probs"]
            values = eval_out["values"]
            entropies = eval_out["entropies"]
            pred_actions = greedy_out["actions"]

            for i in range(n):
                lp = float(log_probs[i])
                sum_nll += -lp
                dv = float(values[i]) - float(val_targets[i])
                sum_val_mse += dv * dv
                sum_ent += float(entropies[i])
                pa = (int(pred_actions[i][0]), int(pred_actions[i][1]), int(pred_actions[i][2]))
                ta = actions[i]
                if pa == ta:
                    exact_hits += 1
                if pa[0] == ta[0]:
                    type_hits += 1
                m_slice = memoryview(mask_buf)[i * ACTION_MASK_LEN : (i + 1) * ACTION_MASK_LEN]
                if not is_action_tuple_legal(m_slice, pa):
                    illegal_count += 1
            total_n += n

        denom = float(max(1, total_n))
        pol_loss = sum_nll / denom
        val_loss = sum_val_mse / denom
        return {
            "loss": pol_loss + 0.25 * val_loss,
            "policy_loss": pol_loss,
            "value_loss": val_loss,
            "top1_acc": exact_hits / denom,
            "type_acc": type_hits / denom,
            "entropy": sum_ent / denom,
            "illegal_count": float(illegal_count),
        }

    def _collect_dagger_samples(
        self,
        *,
        round_idx: int,
        num_episodes: int,
        max_samples: int,
        seed: int,
        opponent_profiles: Optional[Sequence[Mapping[str, Any]]] = None,
        deterministic: bool = False,
        temperature: float = 0.85,
        expert_beta: float = 0.0,
    ) -> tuple[list[BcSample], dict[str, Any]]:
        """Runs Ross et al. (2011) beta-scheduled On-Policy DAgger rollout with current
        `self.policy`, labeling every visited state with `ExpertMacroPolicy`."""
        mod = self._tft_py_mod if self._tft_py_mod is not None else import_tft_py()
        n_envs = max(2, int(num_episodes))
        env = mod.VecMacroEnv(
            str(self.data_dir),
            num_envs=n_envs,
            base_seed=int(seed),
            auto_reset=False,
        )
        if opponent_profiles and hasattr(env, "set_opponent_mix"):
            env_mix = _build_balanced_env_opponent_mix(n_envs, opponent_profiles)
            env.set_opponent_mix(json.dumps(env_mix if env_mix is not None else list(opponent_profiles)))

        teacher = ExpertMacroPolicy(
            style=self.config.dagger_teacher_style,
            seed=int(seed) + 17,
            data_dir=self.data_dir,
            position_priors=self._position_priors,
        )
        beta_rng = random.Random(int(seed) + 409)
        beta_p = max(0.0, min(1.0, float(expert_beta)))
        done_flags = [False] * n_envs
        prep_streak = [0] * n_envs
        recent_move_pairs: list[set[tuple[int, int]]] = [set() for _ in range(n_envs)]
        per_env_all: list[list[tuple[array, bytearray, tuple[int, int, int], float]]] = [
            [] for _ in range(n_envs)
        ]
        total_decisions = 0
        total_agreements = 0
        total_type_agreements = 0
        total_disagreements = 0

        for step_i in range(420):
            d_mv = memoryview(env.done_view())
            try:
                d_bytes = d_mv.tobytes()[:n_envs]
            finally:
                d_mv.release()
            for i in range(n_envs):
                if d_bytes[i]:
                    done_flags[i] = True
            if all(done_flags):
                break

            o_mv = memoryview(env.obs_view())
            m_mv = memoryview(env.mask_view())
            try:
                o_bytes = o_mv.tobytes()
                m_bytes = m_mv.tobytes()
                sel = self.policy.select_action_batch(
                    o_mv,
                    m_mv,
                    n_envs,
                    deterministic=deterministic,
                    temperature=temperature,
                    seed=int(seed) + step_i * 31,
                )
            finally:
                o_mv.release()
                m_mv.release()

            raw_acts = sel["actions"]
            step_acts: list[tuple[int, int, int]] = []
            for i in range(n_envs):
                if done_flags[i]:
                    step_acts.append((ACTION_END_PREP_PHASE, 0, 0))
                    continue
                o_start = i * OBS_FLAT_LEN * 4
                obs_arr = array("f")
                obs_arr.frombytes(o_bytes[o_start : o_start + OBS_FLAT_LEN * 4])
                m_start = i * ACTION_MASK_LEN
                mask_arr = bytearray(m_bytes[m_start : m_start + ACTION_MASK_LEN])

                neural_act = (int(raw_acts[i][0]), int(raw_acts[i][1]), int(raw_acts[i][2]))
                exp_act = teacher.select_action(obs_arr, mask_arr)
                total_decisions += 1
                if neural_act == exp_act:
                    total_agreements += 1
                    total_type_agreements += 1
                    sample_w = 1.0
                elif neural_act[0] == exp_act[0]:
                    total_type_agreements += 1
                    total_disagreements += 1
                    sample_w = 1.05
                else:
                    total_disagreements += 1
                    sample_w = 1.20

                if len(per_env_all[i]) * n_envs < max_samples * 4:
                    per_env_all[i].append((obs_arr, mask_arr, exp_act, sample_w))

                # Ross et al. (2011) beta-mixed execution: expert stabilizes early rounds so rollouts reach Stages 4-6!
                exec_act = exp_act if (beta_p > 0.0 and beta_rng.random() < beta_p) else neural_act
                if exec_act[0] == ACTION_END_PREP_PHASE:
                    prep_streak[i] = 0
                    recent_move_pairs[i].clear()
                else:
                    prep_streak[i] += 1
                    pair_key = (min(exec_act[1], exec_act[2]), max(exec_act[1], exec_act[2]))
                    is_swap_cycle = (
                        exec_act[0] == ACTION_MOVE_OR_SWAP_UNIT
                        and pair_key in recent_move_pairs[i]
                    )
                    if is_swap_cycle:
                        m_alt = bytearray(mask_arr)
                        m_alt[ACTION_MOVE_OR_SWAP_UNIT] = 0
                        if any(m_alt[t_i] == 1 for t_i in range(10)):
                            alt_sel = self.policy.select_action_batch(
                                obs_arr,
                                m_alt,
                                1,
                                deterministic=deterministic,
                                temperature=temperature,
                                seed=int(seed) + step_i * 41 + i,
                            )
                            alt_a = alt_sel["actions"][0]
                            exec_act = (int(alt_a[0]), int(alt_a[1]), int(alt_a[2]))
                        elif mask_arr[ACTION_END_PREP_PHASE] == 1:
                            exec_act = (ACTION_END_PREP_PHASE, 0, 0)
                        if exec_act[0] == ACTION_END_PREP_PHASE:
                            prep_streak[i] = 0
                            recent_move_pairs[i].clear()
                    elif prep_streak[i] >= 24 and mask_arr[ACTION_END_PREP_PHASE] == 1:
                        exec_act = (ACTION_END_PREP_PHASE, 0, 0)
                        prep_streak[i] = 0
                        recent_move_pairs[i].clear()
                    elif exec_act[0] == ACTION_MOVE_OR_SWAP_UNIT:
                        recent_move_pairs[i].add(pair_key)
                step_acts.append(exec_act)

            env.step_batch(step_acts)

        p_mv = memoryview(env.placement_view())
        try:
            placements = [int(b) if 1 <= int(b) <= 8 else 8 for b in p_mv.tobytes()[:n_envs]]
        finally:
            p_mv.release()

        # Balanced Ross et al. (2011) DAgger: keep BOTH agreed & disagreed on-policy states (no pendulum!)
        combined: list[BcSample] = []
        src_tag = f"dagger_round_{round_idx}"
        for i in range(n_envs):
            pl = placements[i]
            val_target = placement_to_challenger_lp(pl) / 35.0
            for obs_arr, mask_arr, exp_act, sample_w in per_env_all[i]:
                if exp_act[0] == ACTION_SELL_SLOT and exp_act[1] < BLUE_BOARD_SLOTS:
                    continue
                combined.append(
                    BcSample(
                        obs=obs_arr,
                        mask=mask_arr,
                        action=exp_act,
                        weight=sample_w,
                        value_target=val_target,
                        source=src_tag,
                    )
                )

        rng_sub = random.Random(int(seed) + 991)
        rng_sub.shuffle(combined)
        combined = combined[: int(max_samples)]

        lps = [float(placement_to_challenger_lp(p)) for p in placements]
        stats = {
            "round": round_idx,
            "episodes": n_envs,
            "decisions": total_decisions,
            "agreement_rate": round(total_agreements / max(1, total_decisions), 4),
            "type_agreement_rate": round(total_type_agreements / max(1, total_decisions), 4),
            "disagree_collected": total_disagreements,
            "samples_added": len(combined),
            "rollout_avg_placement": round(statistics.fmean(placements), 3) if placements else None,
            "rollout_mean_lp": round(statistics.fmean(lps), 3) if lps else None,
            "rollout_top4_rate": round(sum(1 for p in placements if p <= 4) / max(1, n_envs), 4),
        }
        return combined, stats

    def train(
        self,
        dataset: Optional[BcDataset] = None,
        *,
        gui_trajectory_paths: Optional[str | Path | Sequence[str | Path]] = None,
        output_model_id: str = "TFT-A0-BC",
        checkpoint_path: Optional[str | Path] = None,
        report_path: Optional[str | Path] = None,
        opponent_profiles: Optional[Sequence[Mapping[str, Any]]] = None,
        opponent_pool_provenance: Optional[Mapping[str, Any]] = None,
    ) -> BcTrainingReport:
        """Runs full BC training loop with best-val checkpoint retention & optional On-Policy
        DAgger covariate-shift mitigation, then saves `TFT-A0-BC`."""
        t0 = time.perf_counter()
        built_internally = dataset is None
        dataset_stats: dict[str, Any] = {}
        if dataset is None:
            dataset, dataset_stats = self.build_dataset(
                gui_trajectory_paths=gui_trajectory_paths,
                include_rust_rollouts=True,
                opponent_profiles=opponent_profiles,
            )
        else:
            dataset_stats = {
                "total_samples": len(dataset),
                "source_counts": dataset.source_counts(),
            }

        if len(dataset) == 0:
            raise ValueError("Cannot train Behavior Cloning on an empty dataset")

        class_multipliers = _apply_inverse_freq_action_weights(dataset)
        dataset_stats["class_weight_multipliers"] = class_multipliers

        train_ds, val_ds = dataset.split_train_val(
            val_ratio=self.config.val_ratio, seed=self.config.seed
        )
        epochs = max(1, int(self.config.epochs))
        epoch_history: list[dict[str, Any]] = []
        initial_train_loss: Optional[float] = None
        can_snapshot = hasattr(self.policy, "export_weights_json") and hasattr(
            self.policy, "load_weights_json"
        )
        keep_best = bool(self.config.keep_best_val) and can_snapshot and len(val_ds) > 0

        def _run_epochs(
            n_ep: int,
            lr_start: float,
            lr_end: float,
            phase_tag: str,
            seed_offset: int,
        ) -> tuple[Optional[str], Optional[dict[str, Any]]]:
            nonlocal initial_train_loss
            best_w: Optional[str] = None
            best_ep: Optional[dict[str, Any]] = None
            best_score = float("inf")
            no_improve_epochs = 0
            patience = int(self.config.early_stopping_patience)
            min_ep_stop = max(1, int(self.config.min_epochs_before_early_stop))

            if keep_best and phase_tag != "bc":
                base_val = self.evaluate_dataset(val_ds)
                if int(base_val["illegal_count"]) == 0:
                    best_score = float(base_val["loss"]) - 0.50 * float(base_val["top1_acc"])
                    best_w = self.policy.export_weights_json()

            for ep in range(n_ep):
                frac = float(ep) / float(max(1, n_ep - 1)) if n_ep > 1 else 1.0
                lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
                self.policy.set_lr(lr_now)

                losses: list[float] = []
                pol_losses: list[float] = []
                val_losses: list[float] = []
                top1s: list[float] = []
                type_accs: list[float] = []
                ents: list[float] = []
                gnorms: list[float] = []

                for obs_buf, mask_buf, actions, weights, val_targets in train_ds.iter_minibatches(
                    self.config.batch_size,
                    shuffle=True,
                    seed=self.config.seed + seed_offset + ep * 101,
                ):
                    step_m = self.policy.bc_train_step(
                        obs_buf,
                        mask_buf,
                        actions,
                        weights=weights,
                        value_targets=val_targets,
                        lr=lr_now,
                        grad_clip=self.config.grad_clip,
                    )
                    losses.append(step_m["loss"])
                    pol_losses.append(step_m.get("policy_loss", step_m["loss"]))
                    val_losses.append(step_m.get("value_loss", 0.0))
                    top1s.append(step_m["top1_acc"])
                    type_accs.append(step_m["type_acc"])
                    ents.append(step_m["entropy"])
                    gnorms.append(step_m["grad_norm"])

                train_loss = statistics.fmean(losses) if losses else 0.0
                if initial_train_loss is None:
                    initial_train_loss = train_loss
                val_m = self.evaluate_dataset(val_ds)

                ep_entry = {
                    "epoch": len(epoch_history) + 1,
                    "phase": phase_tag,
                    "lr": round(lr_now, 7),
                    "train_loss": round(train_loss, 6),
                    "train_policy_loss": round(statistics.fmean(pol_losses), 6) if pol_losses else 0.0,
                    "train_value_loss": round(statistics.fmean(val_losses), 6) if val_losses else 0.0,
                    "train_top1_acc": round(statistics.fmean(top1s), 6) if top1s else 0.0,
                    "train_type_acc": round(statistics.fmean(type_accs), 6) if type_accs else 0.0,
                    "train_entropy": round(statistics.fmean(ents), 6) if ents else 0.0,
                    "grad_norm": round(statistics.fmean(gnorms), 6) if gnorms else 0.0,
                    "val_loss": round(val_m["loss"], 6),
                    "val_top1_acc": round(val_m["top1_acc"], 6),
                    "val_type_acc": round(val_m["type_acc"], 6),
                    "val_illegal_count": int(val_m["illegal_count"]),
                }
                epoch_history.append(ep_entry)
                _append_jsonl_event(
                    self.config.telemetry_log_path,
                    {
                        "event": "bc_epoch",
                        "timestamp_utc": utc_now_iso(),
                        "model_id": output_model_id,
                        "fast_mode": bool(self.config.fast_mode),
                        "g5_calibrated_config_sha256": self._g5_calibrated_config_sha256,
                        **ep_entry,
                    },
                )

                improved = False
                if keep_best and int(val_m["illegal_count"]) == 0:
                    cur_score = float(val_m["loss"]) - 0.50 * float(val_m["top1_acc"])
                    if cur_score < best_score - 1e-6:
                        best_score = cur_score
                        best_w = self.policy.export_weights_json()
                        best_ep = ep_entry
                        improved = True

                if improved:
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1

                # Floor-safe early stopping: BC phase waits until `min_epochs_before_early_stop`;
                # DAgger phases stop gently after 3 non-improving epochs to avoid overfitting.
                if (
                    phase_tag == "bc"
                    and patience > 0
                    and (ep + 1) >= min_ep_stop
                    and no_improve_epochs >= patience
                ):
                    dataset_stats["early_stopped_at_epoch"] = ep + 1
                    break
                if phase_tag != "bc" and no_improve_epochs >= 3:
                    break

            if keep_best and best_w is not None:
                self.policy.load_weights_json(best_w)
            return best_w, best_ep

        # Phase 1: Standard Behavior Cloning with best-val checkpoint retention
        _, best_ep_bc = _run_epochs(
            epochs,
            lr_start=self.config.lr,
            lr_end=self.config.lr_end,
            phase_tag="bc",
            seed_offset=0,
        )
        selected_ep = best_ep_bc if best_ep_bc is not None else epoch_history[-1]

        # Phase 2: Optional On-Policy DAgger aggregation to eliminate sequential covariate shift
        dagger_history: list[dict[str, Any]] = []
        run_dagger = (
            built_internally
            and int(self.config.dagger_rounds) > 0
            and int(self.config.dagger_epochs) > 0
            and epochs >= int(self.config.dagger_min_bc_epochs)
            and self.config.rust_episodes_per_style > 0
        )
        if run_dagger:
            n_dagger_eps = max(
                4,
                min(int(self.config.dagger_episodes), max(4, int(self.config.rust_episodes_per_style) * 2)),
            )
            max_per_round = max(
                200,
                min(
                    int(self.config.dagger_max_samples_per_round),
                    max(200, int(self.config.max_rust_samples_per_style)),
                ),
            )
            eval_fixed_seed = self.config.seed + 59_000
            eval_n = max(12, min(48, n_dagger_eps * 2))
            total_dr = int(self.config.dagger_rounds)

            for dr in range(1, total_dr + 1):
                # Ross et al. (2011) decaying expert beta schedule (reaches Stages 4-6 early, 100% on-policy late)
                if total_dr >= 4:
                    beta_now = 0.30 if dr == 1 else (0.12 if dr == 2 else 0.0)
                elif total_dr == 3:
                    beta_now = 0.25 if dr == 1 else 0.0
                else:
                    beta_now = 0.0

                new_samples, d_stats = self._collect_dagger_samples(
                    round_idx=dr,
                    num_episodes=n_dagger_eps,
                    max_samples=max_per_round,
                    seed=self.config.seed + 50_000 + dr * 1_000,
                    opponent_profiles=opponent_profiles,
                    deterministic=True,
                    temperature=1.0,
                    expert_beta=beta_now,
                )
                d_stats["expert_beta"] = beta_now
                dagger_history.append(d_stats)
                _append_jsonl_event(
                    self.config.telemetry_log_path,
                    {
                        "event": "bc_dagger_round",
                        "timestamp_utc": utc_now_iso(),
                        "model_id": output_model_id,
                        "fast_mode": bool(self.config.fast_mode),
                        "g5_calibrated_config_sha256": self._g5_calibrated_config_sha256,
                        "position_priors_sha256": self._position_priors_sha256,
                        **d_stats,
                    },
                )
                if not new_samples:
                    continue
                dataset.extend(new_samples)
                # Keep DAgger samples primarily in training aggregation (mild 10% holdout share) so clean
                # validation split remains representative while eliminating on-policy covariate shift!
                d_train, d_val = BcDataset(new_samples).split_train_val(
                    val_ratio=min(0.08, float(self.config.val_ratio)),
                    seed=self.config.seed + dr * 137,
                )
                train_ds.extend(d_train.samples)
                val_ds.extend(d_val.samples)
                lr_d_start = max(
                    1.4e-4,
                    min(4.2e-4, self.config.lr * 0.17 * (0.82 ** (dr - 1))),
                )
                lr_d_end = max(6.0e-5, min(lr_d_start * 0.4, self.config.lr_end * 0.35))
                _, best_ep_d = _run_epochs(
                    int(self.config.dagger_epochs),
                    lr_start=lr_d_start,
                    lr_end=lr_d_end,
                    phase_tag=f"dagger_{dr}",
                    seed_offset=dr * 10_000,
                )
                if best_ep_d is not None:
                    selected_ep = best_ep_d

            # Keep final best-val converged DAgger checkpoint (no noisy round rollback!) and log autonomous eval
            _, post_ev = self._collect_dagger_samples(
                round_idx=total_dr,
                num_episodes=eval_n,
                max_samples=16,
                seed=eval_fixed_seed,
                opponent_profiles=opponent_profiles,
                deterministic=True,
                temperature=1.0,
                expert_beta=0.0,
            )
            if dagger_history:
                dagger_history[-1]["matched_val_avg_placement"] = post_ev.get("rollout_avg_placement")
                dagger_history[-1]["matched_val_mean_lp"] = post_ev.get("rollout_mean_lp")
                dagger_history[-1]["matched_val_top4_rate"] = post_ev.get("rollout_top4_rate")
                dagger_history[-1]["matched_val_agreement_rate"] = post_ev.get("agreement_rate")
                dagger_history[-1]["matched_val_type_agreement_rate"] = post_ev.get("type_agreement_rate")
            dataset_stats["dagger_final_online_eval"] = {
                "round": total_dr,
                "avg_placement": post_ev.get("rollout_avg_placement"),
                "mean_lp": post_ev.get("rollout_mean_lp"),
                "top4_rate": post_ev.get("rollout_top4_rate"),
                "agreement_rate": post_ev.get("agreement_rate"),
                "type_agreement_rate": post_ev.get("type_agreement_rate"),
            }

            dataset_stats["dagger_rounds"] = dagger_history
            dataset_stats["total_samples"] = len(dataset)
            dataset_stats["source_counts"] = dataset.source_counts()

        # Re-evaluate final restored checkpoint on full val_ds for exact reported holdout metrics
        final_val_m = self.evaluate_dataset(val_ds) if len(val_ds) > 0 else {
            "loss": selected_ep["val_loss"],
            "top1_acc": selected_ep["val_top1_acc"],
            "type_acc": selected_ep["val_type_acc"],
            "illegal_count": selected_ep.get("val_illegal_count", 0),
        }
        final_shuffle = dataset.intra_board_shuffle_stats()
        rust_expert_stats = dataset_stats.get("rust_expert", {}) or {}
        rust_styles_count = len(rust_expert_stats) if isinstance(rust_expert_stats, Mapping) else 0
        rust_games_collected = sum(
            int(v.get("episodes", 0))
            for v in rust_expert_stats.values()
            if isinstance(v, Mapping)
        )
        val_illegal_count = int(final_val_m.get("illegal_count", 0))
        opp_prov: dict[str, Any] = {
            "opponent_profiles_supplied": bool(opponent_profiles),
            "opponent_profiles_count": len(opponent_profiles) if opponent_profiles else 0,
        }
        if opponent_pool_provenance:
            opp_prov.update(dict(opponent_pool_provenance))

        dataset_stats["best_val_epoch"] = int(selected_ep["epoch"])
        dataset_stats["best_val_phase"] = str(selected_ep.get("phase", "bc"))
        dataset_stats["best_val_loss"] = round(float(final_val_m["loss"]), 6)
        dataset_stats["val_illegal_count"] = val_illegal_count
        dataset_stats["rust_styles_count"] = rust_styles_count
        dataset_stats["rust_games_collected"] = rust_games_collected
        dataset_stats["intra_board_shuffle"] = final_shuffle
        dataset_stats["intra_board_shuffle_fraction"] = final_shuffle["intra_board_shuffle_fraction"]
        dataset_stats["g5_calibrated_config_sha256"] = self._g5_calibrated_config_sha256
        dataset_stats["position_priors_sha256"] = self._position_priors_sha256

        prev_id = self.policy.model_id
        if output_model_id and output_model_id != prev_id:
            self.policy.parent_id = prev_id
            self.policy.model_id = output_model_id

        self.policy.update_eval_metrics(
            {
                "bc_initial_train_loss": round(initial_train_loss or 0.0, 6),
                "bc_final_train_loss": selected_ep["train_loss"],
                "bc_val_loss": round(float(final_val_m["loss"]), 6),
                "bc_val_top1_acc": round(float(final_val_m["top1_acc"]), 6),
                "bc_val_type_acc": round(float(final_val_m["type_acc"]), 6),
                "bc_val_illegal_count": val_illegal_count,
                "bc_best_epoch": int(selected_ep["epoch"]),
                "bc_dataset_size": len(dataset),
                "bc_rust_styles_count": rust_styles_count,
                "bc_rust_games_collected": rust_games_collected,
                "bc_intra_board_shuffle_fraction": final_shuffle["intra_board_shuffle_fraction"],
                "fast_mode": bool(self.config.fast_mode),
                "g5_calibrated_config_sha256": self._g5_calibrated_config_sha256,
                "position_priors_sha256": self._position_priors_sha256,
            }
        )

        saved_ckpt: Optional[str] = None
        if checkpoint_path is not None:
            saved = self.policy.save_checkpoint(
                checkpoint_path,
                extra_metadata={
                    "stage": "behavior_cloning",
                    "fast_mode": bool(self.config.fast_mode),
                    "g5_calibrated_config_sha256": self._g5_calibrated_config_sha256,
                    "position_priors_path": self._position_priors_path,
                    "position_priors_sha256": self._position_priors_sha256,
                    "bc_config": self.config.to_dict(),
                    "bc_dataset_stats": dataset_stats,
                },
            )
            saved_ckpt = str(saved)

        report = BcTrainingReport(
            model_id=self.policy.model_id,
            patch=self.policy.patch,
            vocab_hash=self.policy.vocab_hash,
            dataset_size=len(dataset),
            train_size=len(train_ds),
            val_size=len(val_ds),
            source_counts=dataset.source_counts(),
            initial_train_loss=round(initial_train_loss or 0.0, 6),
            final_train_loss=selected_ep["train_loss"],
            final_val_top1_acc=round(float(final_val_m["top1_acc"]), 6),
            final_val_type_acc=round(float(final_val_m["type_acc"]), 6),
            final_val_loss=round(float(final_val_m["loss"]), 6),
            epochs=len(epoch_history),
            elapsed_sec=round(time.perf_counter() - t0, 4),
            checkpoint_path=saved_ckpt,
            epoch_history=epoch_history,
            dataset_stats=dataset_stats,
            val_illegal_count=val_illegal_count,
            rust_styles_count=rust_styles_count,
            rust_games_collected=rust_games_collected,
            intra_board_shuffle_fraction=float(final_shuffle["intra_board_shuffle_fraction"]),
            fast_mode=bool(self.config.fast_mode),
            g5_calibrated_config_sha256=self._g5_calibrated_config_sha256,
            position_priors_sha256=self._position_priors_sha256,
            opponent_pool_provenance=opp_prov,
        )

        if report_path is not None:
            rp = Path(report_path)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(
                json.dumps({"timestamp": utc_now_iso(), **report.to_dict()}, indent=2),
                encoding="utf-8",
            )

        _append_jsonl_event(
            self.config.telemetry_log_path,
            {
                "event": "bc_complete",
                "timestamp_utc": utc_now_iso(),
                "model_id": report.model_id,
                "dataset_size": report.dataset_size,
                "rust_styles_count": report.rust_styles_count,
                "rust_games_collected": report.rust_games_collected,
                "final_val_top1_acc": report.final_val_top1_acc,
                "final_val_type_acc": report.final_val_type_acc,
                "final_val_loss": report.final_val_loss,
                "val_illegal_count": report.val_illegal_count,
                "intra_board_shuffle_fraction": report.intra_board_shuffle_fraction,
                "epochs": report.epochs,
                "checkpoint_path": report.checkpoint_path,
                "fast_mode": report.fast_mode,
                "g5_calibrated_config_sha256": report.g5_calibrated_config_sha256,
                "position_priors_sha256": report.position_priors_sha256,
                "elapsed_sec": report.elapsed_sec,
            },
        )

        return report


__all__ = [
    "BcDataset",
    "BcDatasetBuilder",
    "BcSample",
    "BcTrainingReport",
    "BehaviorCloningConfig",
    "BehaviorCloningTrainer",
    "EXPERT_STYLES",
    "ExpertMacroPolicy",
    "load_position_priors_json",
]
