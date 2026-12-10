"""Full-Game Live AI Web Spectator Engine for AutoTFT (`tools/web-spectator`).

Drives an authentic full 8-player S19 (`19.1b`) match from Stage 1-1 Carousel to Game Over
through the real GUI bridge stack (`VirtualTftClient` + `AnchoredVisionParser` +
`HeuristicS19Bot` + `AutoScoutMacro` + `MatchmakingTracker` + `CarouselReflexController` +
`ClosedLoopGuiFsm` + strict Rust `OnlineSearchPositioningAdapter`), streaming structured
`SpectatorEvent` beats and canonical `tft-sim-core` `ReplayRecording` JSONs for every
PvP and PvE combat.

Zero external pip dependencies: pure Python 3.11 stdlib + `autotft_bridge` + `tft_py`.
"""

from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any
import uuid

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
TFT_PY_DIR = REPO_ROOT / "crates" / "tft-py" / "python"
DEFAULT_S19_DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "data" / "m5_artifacts"
DEFAULT_CHECKPOINTS_DIR = DEFAULT_ARTIFACTS_DIR / "checkpoints"
DEFAULT_GPU_RUNS_DIR = DEFAULT_ARTIFACTS_DIR / "gpu_train" / "runs"
PORTRAITS_DIR = REPO_ROOT / "tools" / "web-replay" / "assets" / "portraits"
WEB_REPLAY_DIR = REPO_ROOT / "tools" / "web-replay"

for _p in (str(PYTHON_DIR), str(TFT_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tft_py  # noqa: E402
from autotft_bridge.auto_scout import AutoScoutMacro, MatchmakingTracker  # noqa: E402
from autotft_bridge.carousel import CarouselReflexController  # noqa: E402
from autotft_bridge.contracts import (  # noqa: E402
    ApplyItemOrConsumableAction,
    BuyShopAction,
    BuyXpAction,
    CollectLootOrbAction,
    EndPrepPhaseAction,
    GuiAction,
    MoveOrSwapUnitAction,
    OpponentScoutView,
    PickModalChoiceAction,
    PlayerViewObservation,
    RefreshShopAction,
    SellSlotAction,
    ToggleShopLockAction,
    tile_id_to_blue_local,
)
from autotft_bridge.dual_brain import (  # noqa: E402
    DualBrainAgent,
    DualBrainConfig,
    DualBrainStepDecision,
    PREP_WINDOW_MACRO,
    PREP_WINDOW_ORBS_MODALS,
    _restrict_mask_to_orbs_only,
)
from autotft_bridge.dual_brain_runner import load_dual_brain_policy  # noqa: E402
from autotft_bridge.heuristic_bot import HeuristicS19Bot  # noqa: E402
from autotft_bridge.input_fsm import ClosedLoopGuiFsm  # noqa: E402
from autotft_bridge.layout_1080p import BUILTIN_CONSUMABLE_IDS  # noqa: E402
from autotft_bridge.runner import CHALLENGER_LP_TABLE  # noqa: E402
from autotft_bridge.search_integration import (  # noqa: E402
    OnlineSearchPositioningAdapter,
    SearchAdapterConfig,
)
from autotft_bridge.tensor_encoder import (  # noqa: E402
    ACTION_COLLECT_LOOT_ORB,
    MASK_ACTION_TYPE_OFFSET,
    PlayerViewTensorEncoder,
)
from autotft_bridge.virtual_client import S19GameData, VirtualTftClient, load_s19_game_data  # noqa: E402
from autotft_bridge.vision import AnchoredVisionParser  # noqa: E402


# ---------------------------------------------------------------------------
# Readable Chinese Metadata & Global Solver Cache
# ---------------------------------------------------------------------------

_CONSUMABLE_LABELS: dict[str, str] = {
    "TFT_Item_ChampionDuplicator": "英雄复制器",
    "DA_Consumable_ChampionDuplicator": "英雄复制器",
    "TFT_Consumable_ChampionDuplicator": "英雄复制器",
    "TFT_Item_LesserChampionDuplicator": "次级英雄复制器",
    "DA_Consumable_LesserChampionDuplicator": "次级英雄复制器",
    "TFT_Consumable_LesserChampionDuplicator": "次级英雄复制器",
    "TFT_Consumable_ChampionDuplicator_I": "微型英雄复制器",
    "TFT_Item_MagneticRemover": "装备拆卸器",
    "DA_Consumable_ItemRemover": "装备拆卸器",
    "TFT_Consumable_ItemRemover": "装备拆卸器",
    "DA_Consumable_GoldenItemRemover": "黄金拆卸器",
    "TFT_Item_Reforger": "重铸器",
    "DA_Reforger": "重铸器",
    "TFT_Consumable_ItemReforger": "重铸器",
}

_PVE_WAVE_NAMES: dict[str, str] = {
    "1-2": "野怪第1波 (小兵)",
    "1-3": "野怪第2波 (小兵)",
    "1-4": "野怪第3波 (小兵)",
    "2-7": "石甲虫",
    "3-7": "暗影狼",
    "4-7": "锋喙鸟",
    "5-7": "远古巨龙",
    "6-7": "峡谷先锋",
}

_ROLE_ZH: dict[str, str] = {
    "Tank": "坦克",
    "Fighter": "战士",
    "Assassin": "刺客",
    "Marksman": "射手",
    "Caster": "法师",
    "Specialist": "专家",
}

_METADATA_CACHE: dict[str, dict[str, Any]] = {}
_ADAPTER_CACHE: dict[str, OnlineSearchPositioningAdapter] = {}
_ENCODER_CACHE: dict[str, PlayerViewTensorEncoder] = {}
_POLICY_CACHE: dict[str, Any] = {}
_GPU_POLICY_LOCKS: dict[int, threading.Lock] = {}
_CACHE_LOCK = threading.Lock()


def _is_torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


class _ThreadSafeGpuPolicyProxy:
    """Lightweight per-session wrapper sharing one GPU model cleanly across spectator threads."""

    def __init__(self, base_policy: Any, lock: threading.Lock) -> None:
        self._base = base_policy
        self._lock = lock

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def select_action(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._base.select_action(*args, **kwargs)

    def select_action_for_observation(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._base.select_action_for_observation(*args, **kwargs)


# Canonical AutoTavern v3/v2 GPU + M5 + M4 spectator policy specs
_POLICY_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "tft_gpu_28m_a4",
        "label": "TFT-GPU-28M-A4 (v2 29M 联赛旗舰)",
        "short_label": "TFT-GPU-28M-A4",
        "kind": "neural",
        "model_id": "TFT-GPU-28M-A4",
        "filename": "TFT-GPU-28M-A4.pt",
        "alt_rel_path": "gpu_train/runs/s19_28m_v2/checkpoints/TFT-GPU-28M-A4.pt",
        "requires_torch": True,
        "description": "AutoTavern v2 29.05M GPU 综合旗舰：配方前瞻 + 侦察对位 + CRN 蒸馏 + 1+3+4 联赛（标尺A 2000局 2.74, 标尺B 512局 2.86, 远程前排 0.14%）",
    },
    {
        "id": "tft_gpu_28m_a4_dplus_r2c",
        "label": "TFT-GPU-28M-A4-DPLUS-r2c (v3 真人钻石+分支·最新)",
        "short_label": "A4-DPLUS-r2c",
        "kind": "neural",
        "model_id": "TFT-GPU-28M-A4-DPLUS-r2c",
        "filename": "TFT-GPU-28M-A4-DPLUS-r2c_RETAINED.pt",
        "alt_rel_path": "gpu_train/runs/s19_28m_v3/checkpoints/TFT-GPU-28M-A4-DPLUS-r2c_RETAINED.pt",
        "requires_torch": True,
        "description": "s19_28m_v3 最新留存分支（29.05M GPU）：27,721 局真实钻石+宏观热启动 + 真人同行池纯名次 PPO，盘内空转骤降至 5.7%、拉人口经济更干脆（4-2 均级 7.92）",
    },
    {
        "id": "tft_gpu_28m_exploiter_v2",
        "label": "TFT-GPU-28M-EXPLOITER-v2 (v2 29M 联赛破局者)",
        "short_label": "EXPLOITER-v2",
        "kind": "neural",
        "model_id": "TFT-GPU-28M-EXPLOITER-v2",
        "filename": "TFT-GPU-28M-EXPLOITER-v2.pt",
        "alt_rel_path": "gpu_train/runs/s19_28m_v2/checkpoints/TFT-GPU-28M-EXPLOITER-v2.pt",
        "requires_torch": True,
        "description": "1+3+4 联赛专用 GPU Main Exploiter（29.05M）：专门针对 3×主力模型弱点演进的对抗型打法",
    },
    {
        "id": "tft_gpu_28m_a3",
        "label": "TFT-GPU-28M-A3 (v2 29M 联赛一代)",
        "short_label": "TFT-GPU-28M-A3",
        "kind": "neural",
        "model_id": "TFT-GPU-28M-A3",
        "filename": "TFT-GPU-28M-A3.pt",
        "alt_rel_path": "gpu_train/runs/s19_28m_v2/checkpoints/TFT-GPU-28M-A3.pt",
        "requires_torch": True,
        "description": "s19_28m_v2 第一代 1+3+4 联赛检查点（29.05M），可与 BC-v2 / A4 / A4-DPLUS-r2c 对比演进轨迹",
    },
    {
        "id": "tft_gpu_28m_bc_v2",
        "label": "TFT-GPU-28M-BC-v2 (v2 29M 教师蒸馏底座)",
        "short_label": "TFT-GPU-28M-BC-v2",
        "kind": "neural",
        "model_id": "TFT-GPU-28M-BC-v2",
        "filename": "TFT-GPU-28M-BC-v2.pt",
        "alt_rel_path": "gpu_train/runs/s19_28m_v2/checkpoints/TFT-GPU-28M-BC-v2.pt",
        "requires_torch": True,
        "description": "s19_28m_v2 纯监督冷启动底座（BC-v2 + CRN 蒸馏，配装错配 1.43%，未经 RL 自博弈）",
    },
    {
        "id": "tft_gpu_28m_a2",
        "label": "TFT-GPU-28M-A2 (v1 28M 上代基线)",
        "short_label": "TFT-GPU-28M-A2",
        "kind": "neural",
        "model_id": "TFT-GPU-28M-A2",
        "filename": "TFT-GPU-28M-A2.pt",
        "alt_rel_path": "gpu_train/runs/s19_28m_v1/checkpoints/TFT-GPU-28M-A2.pt",
        "requires_torch": True,
        "description": "AutoTavern v1 28.45M GPU 上一代基线（用于同种子与 A4 / A4-DPLUS-r2c 直观对比配装与站位进化）",
    },
    {
        "id": "tft_a3_164k",
        "label": "TFT-A3 (164K Rust 轻量最新代)",
        "short_label": "TFT-A3-164K",
        "kind": "neural",
        "model_id": "TFT-A3",
        "filename": "TFT-A3.ckpt.json",
        "alt_rel_path": "real_train/checkpoints/real_train_v2/TFT-A3.ckpt.json",
        "description": "164K Rust 轻量 Entity Transformer real_train_v2 最新三代检查点（纯 CPU <2ms）",
    },
    {
        "id": "tft_a2",
        "label": "TFT-A2 (M5 164K 轻量双脑)",
        "short_label": "TFT-A2",
        "kind": "neural",
        "model_id": "TFT-A2",
        "filename": "TFT-A2.ckpt.json",
        "description": "M5 轻量双脑模型：Entity Transformer (164K参数, <2ms) + 高悔恨反事实联赛 PPO + Rust tft-search 在线对位",
    },
    {
        "id": "tft_a1",
        "label": "TFT-A1 (M5 联赛一代)",
        "short_label": "TFT-A1",
        "kind": "neural",
        "model_id": "TFT-A1",
        "filename": "TFT-A1.ckpt.json",
        "description": "M5 第一代 AlphaStar 种群联赛 PPO 神经网络（拟真对手池 + 非对称王者 LP / CVaR 奖励塑形）",
    },
    {
        "id": "tft_a0_bc",
        "label": "TFT-A0-BC (行为克隆冷启动)",
        "short_label": "TFT-A0-BC",
        "kind": "neural",
        "model_id": "TFT-A0-BC",
        "filename": "TFT-A0-BC.ckpt.json",
        "description": "M5 行为克隆 + 4 轮在线 DAgger 冷启动基线神经网络（100% G2 合法动作掩码对齐）",
    },
    {
        "id": "heuristic",
        "label": "HeuristicS19Bot (M4 规则启发式)",
        "short_label": "HeuristicS19Bot",
        "kind": "heuristic",
        "model_id": "HeuristicS19Bot",
        "filename": None,
        "description": "M4 S19 规则启发式基线运营 Bot（可与神经网络同种子对比运营与吃分表现）",
    },
)


def discover_spectator_policies(
    checkpoints_dir: str | Path = DEFAULT_CHECKPOINTS_DIR,
) -> tuple[list[dict[str, Any]], str]:
    """Inspect GPU v3/v2/v1 & M5 checkpoints on disk and return `(policies_list, default_policy_id)`."""
    ckpt_root = Path(checkpoints_dir).resolve()
    is_default_root = ckpt_root == DEFAULT_CHECKPOINTS_DIR.resolve()
    has_torch = _is_torch_available()
    policies: list[dict[str, Any]] = []
    avail_by_id: dict[str, bool] = {}

    for spec in _POLICY_SPECS:
        fname = spec["filename"]
        needs_torch = bool(spec.get("requires_torch", False))
        if spec["kind"] == "neural" and fname is not None:
            ckpt_path = ckpt_root / fname
            if not ckpt_path.is_file() and is_default_root and spec.get("alt_rel_path"):
                alt = (DEFAULT_ARTIFACTS_DIR / str(spec["alt_rel_path"])).resolve()
                if alt.is_file():
                    ckpt_path = alt
            avail = ckpt_path.is_file() and (has_torch or not needs_torch)
            path_str: str | None = str(ckpt_path) if avail else None
        else:
            avail = True
            path_str = None

        avail_by_id[str(spec["id"])] = bool(avail)
        policies.append(
            {
                "id": str(spec["id"]),
                "label": str(spec["label"]),
                "short_label": str(spec["short_label"]),
                "kind": str(spec["kind"]),
                "model_id": str(spec["model_id"]),
                "checkpoint_path": path_str,
                "available": bool(avail),
                "default": False,
                "description": str(spec["description"]),
            }
        )

    if avail_by_id.get("tft_gpu_28m_a4"):
        default_policy = "tft_gpu_28m_a4"
    elif avail_by_id.get("tft_a2"):
        default_policy = "tft_a2"
    else:
        default_policy = "heuristic"

    for p in policies:
        p["default"] = p["id"] == default_policy
    return policies, default_policy


def get_cached_encoder(
    data_dir: str | Path = DEFAULT_S19_DATA_DIR,
) -> PlayerViewTensorEncoder:
    """Return a globally cached locked G2 `PlayerViewTensorEncoder`."""
    resolved = str(Path(data_dir).resolve())
    with _CACHE_LOCK:
        enc = _ENCODER_CACHE.get(resolved)
        if enc is None:
            enc = PlayerViewTensorEncoder(resolved)
            _ENCODER_CACHE[resolved] = enc
        return enc


def get_cached_neural_policy(
    checkpoint_path: str | Path,
    data_dir: str | Path = DEFAULT_S19_DATA_DIR,
    *,
    clone_for_session: bool = True,
) -> Any:
    """Load & globally cache an M5 `EntityTransformerPolicy` checkpoint (thread-safe).

    When `clone_for_session=True`, returns a fast isolated clone (`<1ms`) so concurrent
    spectator sessions never share mutable latency trackers or state.
    """
    resolved_ckpt = str(Path(checkpoint_path).resolve())
    resolved_data = str(Path(data_dir).resolve())
    cache_key = f"{resolved_ckpt}|{resolved_data}"
    encoder = get_cached_encoder(resolved_data)

    with _CACHE_LOCK:
        cached = _POLICY_CACHE.get(cache_key)
        if cached is None:
            cached = load_dual_brain_policy(
                resolved_ckpt,
                data_dir=resolved_data,
                expected_vocab_hash=encoder.vocab_hash,
            )
            _POLICY_CACHE[cache_key] = cached

    if clone_for_session:
        # Large PyTorch GPU models share VRAM weights behind a per-model lock (avoids duplicating 29M weights)
        if resolved_ckpt.lower().endswith(".pt") or resolved_ckpt.lower().endswith(".meta.json"):
            with _CACHE_LOCK:
                lock = _GPU_POLICY_LOCKS.setdefault(id(cached), threading.Lock())
            return _ThreadSafeGpuPolicyProxy(cached, lock)
        if hasattr(cached, "clone") and callable(cached.clone):
            return cached.clone(model_id=getattr(cached, "model_id", None))
        if hasattr(cached, "clone_model") and callable(cached.clone_model):
            return cached.clone_model()
    return cached


def warm_default_neural_policy(
    data_dir: str | Path = DEFAULT_S19_DATA_DIR,
    checkpoints_dir: str | Path = DEFAULT_CHECKPOINTS_DIR,
) -> str | None:
    """Pre-load the default M5 neural checkpoint into `_POLICY_CACHE` if available."""
    policies, default_id = discover_spectator_policies(checkpoints_dir)
    for p in policies:
        if p["id"] == default_id and p["kind"] == "neural" and p["available"] and p["checkpoint_path"]:
            get_cached_neural_policy(p["checkpoint_path"], data_dir=data_dir, clone_for_session=False)
            return str(p["id"])
    return None


def resolve_policy_spec(
    policy: str | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoints_dir: str | Path = DEFAULT_CHECKPOINTS_DIR,
) -> dict[str, Any]:
    """Resolve and validate `(policy, checkpoint_path)` into a concrete policy descriptor."""
    policies, default_policy = discover_spectator_policies(checkpoints_dir)
    by_id = {p["id"]: p for p in policies}

    if checkpoint_path is not None and str(checkpoint_path).strip():
        ckpt = Path(checkpoint_path).resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"checkpoint_path not found: {ckpt}")
        req_id = str(policy).strip() if (policy is not None and str(policy).strip()) else "custom_neural"
        base = by_id.get(req_id)
        model_id = str(base["model_id"]) if base is not None else ckpt.stem.replace(".ckpt", "")
        return {
            "id": req_id,
            "label": str(base["label"]) if base is not None else f"{model_id} (自定义神经网络)",
            "short_label": str(base["short_label"]) if base is not None else model_id,
            "kind": "neural",
            "model_id": model_id,
            "checkpoint_path": str(ckpt),
            "available": True,
            "default": False,
            "description": str(base["description"]) if base is not None else f"自定义 M5 神经网络权重: {ckpt.name}",
        }

    eff_id = str(policy).strip() if (policy is not None and str(policy).strip()) else default_policy
    entry = by_id.get(eff_id)
    if entry is None:
        valid_ids = ", ".join(p["id"] for p in policies)
        raise ValueError(f"Unknown policy {eff_id!r}; expected one of: {valid_ids}")
    if entry["kind"] == "neural" and not entry["available"]:
        raise FileNotFoundError(
            f"Policy {eff_id!r} checkpoint is unavailable under {Path(checkpoints_dir).resolve()}"
        )
    return dict(entry)


def get_cached_search_adapter(
    data_dir: str | Path = DEFAULT_S19_DATA_DIR,
) -> OnlineSearchPositioningAdapter:
    """Return a globally cached strict-Rust `OnlineSearchPositioningAdapter`."""
    resolved = str(Path(data_dir).resolve())
    with _CACHE_LOCK:
        adapter = _ADAPTER_CACHE.get(resolved)
        if adapter is None:
            cfg = SearchAdapterConfig(
                seeds_per_opponent=24,
                max_candidates=64,
                time_budget_ms=200,
                risk_mode="Auto",
                low_hp_threshold=30,
                min_stage_to_search=2,
                min_score_gain=0.05,
                max_actions_to_execute=10,
                backend="rust",
                allow_python_fallback=False,
            )
            adapter = OnlineSearchPositioningAdapter(data_dir=resolved, config=cfg)
            # Warm the underlying Rust `tft_py.OnlinePositioningSolver` cache once
            if hasattr(tft_py, "OnlinePositioningSolver"):
                from autotft_bridge.search_integration import _RUST_SOLVER_CACHE

                if resolved not in _RUST_SOLVER_CACHE:
                    _RUST_SOLVER_CACHE[resolved] = tft_py.OnlinePositioningSolver(resolved)
            _ADAPTER_CACHE[resolved] = adapter
        return adapter


def load_spectator_metadata(
    data_dir: str | Path = DEFAULT_S19_DATA_DIR,
    portraits_dir: str | Path = PORTRAITS_DIR,
    checkpoints_dir: str | Path = DEFAULT_CHECKPOINTS_DIR,
) -> dict[str, Any]:
    """Load and cache `/api/metadata` payload from S19 JSON data pack + portraits + M5 policies."""
    resolved_data = Path(data_dir).resolve()
    resolved_portraits = Path(portraits_dir).resolve()
    resolved_ckpts = Path(checkpoints_dir).resolve()
    cache_key = f"{resolved_data}|{resolved_portraits}|{resolved_ckpts}"
    with _CACHE_LOCK:
        cached = _METADATA_CACHE.get(cache_key)
        if cached is not None:
            return cached

    game_data = load_s19_game_data(resolved_data)

    zh_names: dict[str, str] = {}
    manifest_path = resolved_portraits / "portraits_manifest.json"
    if manifest_path.is_file():
        try:
            pm = json.loads(manifest_path.read_text(encoding="utf-8"))
            raw_zh = pm.get("zh_names_from_cdragon", {})
            if isinstance(raw_zh, dict):
                zh_names = {str(k): str(v) for k, v in raw_zh.items()}
        except Exception:
            zh_names = {}

    available_portraits: set[str] = set()
    if resolved_portraits.is_dir():
        for p in resolved_portraits.glob("*.png"):
            available_portraits.add(p.name)

    champions_out: dict[str, dict[str, Any]] = {}
    for cid, ch in sorted(game_data.champions.items()):
        stats = ch.get("stats", {})
        png_name = f"{cid}.png"
        portrait_url = f"/portraits/{png_name}" if png_name in available_portraits else None
        en_name = str(ch.get("name", cid))
        champions_out[cid] = {
            "id": cid,
            "name": en_name,
            "zh_name": zh_names.get(cid, en_name),
            "cost": int(ch.get("cost", 1)),
            "role": str(ch.get("role", "Fighter")),
            "role_zh": _ROLE_ZH.get(str(ch.get("role", "Fighter")), str(ch.get("role", "Fighter"))),
            "traits": [str(t) for t in ch.get("traits", [])],
            "portrait_url": portrait_url,
            "hp": [float(x) for x in stats.get("hp", [600.0, 1080.0, 1944.0])],
            "ad": [float(x) for x in stats.get("ad", [45.0, 68.0, 101.0])],
            "max_mana": float(stats.get("max_mana", 80.0)),
            "range_hex": int(stats.get("range_hex", 1)),
        }

    items_out: dict[str, dict[str, Any]] = {}
    for iid, it in sorted(game_data.items.items()):
        rec = it.get("recipe")
        cat = str(it.get("category", "Component"))
        items_out[iid] = {
            "id": iid,
            "name": _CONSUMABLE_LABELS.get(iid, str(it.get("name", iid))),
            "category": cat,
            "recipe": [str(r) for r in rec] if rec else None,
            "is_consumable": cat == "Consumable" or iid in _CONSUMABLE_LABELS,
            "unique": bool(it.get("unique", False)),
            "grants_trait": str(it["grants_trait"]) if it.get("grants_trait") else None,
        }
    for cons_id in BUILTIN_CONSUMABLE_IDS:
        if cons_id not in items_out:
            items_out[cons_id] = {
                "id": cons_id,
                "name": _CONSUMABLE_LABELS.get(cons_id, cons_id),
                "category": "Consumable",
                "recipe": None,
                "is_consumable": True,
                "unique": False,
                "grants_trait": None,
            }

    traits_out: dict[str, dict[str, Any]] = {}
    for tid, tr in sorted(game_data.traits.items()):
        bps = sorted(int(bp["min_units"]) for bp in tr.get("breakpoints", []))
        traits_out[tid] = {
            "id": tid,
            "name": str(tr.get("name", tid)),
            "breakpoints": bps,
        }

    augments_out: dict[str, dict[str, Any]] = {}
    for aid, ag in sorted(game_data.augments.items()):
        augments_out[aid] = {
            "id": aid,
            "name": str(ag.get("name", aid)),
            "tier": str(ag.get("tier", "Gold")),
            "kind": str(ag.get("kind", "Combat")),
        }

    policies_out, default_policy = discover_spectator_policies(resolved_ckpts)
    payload = {
        "set_id": game_data.set_id,
        "patch": game_data.patch,
        "policies": policies_out,
        "default_policy": default_policy,
        "champions": champions_out,
        "items": items_out,
        "traits": traits_out,
        "augments": augments_out,
    }
    with _CACHE_LOCK:
        _METADATA_CACHE[cache_key] = payload
    return payload


# ---------------------------------------------------------------------------
# Helpers: Chinese Headlines, State Serialization, PvE Replay Synthesis
# ---------------------------------------------------------------------------


def _champ_display(meta: dict[str, Any], cid: str | None) -> str:
    if not cid:
        return "未知弈子"
    ch = meta["champions"].get(cid)
    if ch is None:
        return cid
    zh = ch.get("zh_name")
    en = ch.get("name", cid)
    return f"{en}({zh})" if (zh and zh != en) else en


def _item_display(meta: dict[str, Any], iid: str | None) -> str:
    if not iid:
        return "未知装备"
    it = meta["items"].get(iid)
    return str(it["name"]) if it else iid


def _augment_display(meta: dict[str, Any], aid: str | None) -> str:
    if not aid:
        return "未知海克斯"
    ag = meta["augments"].get(aid)
    return str(ag["name"]) if ag else aid


def _seat_name(seat_idx: int) -> str:
    if seat_idx == 0:
        return "我方 AI (1号位)"
    return f"{seat_idx + 1}号玩家"


def _star_str(star: int) -> str:
    return f"{max(1, min(3, int(star)))}星"


def _format_tile(tile_id: int) -> str:
    if 28 <= tile_id < 56:
        lr, lc = tile_id_to_blue_local(tile_id)
        return f"R{lr + 1}C{lc + 1}(格{tile_id})"
    return f"格{tile_id}"


def _serialize_spectator_state(
    obs: PlayerViewObservation,
    client: VirtualTftClient,
    scouted_opponents: dict[int, OpponentScoutView],
    candidate_mask_override: int | None = None,
) -> dict[str, Any]:
    """Build the locked `SpectatorEvent.state` JSON object for the browser console."""
    eff_mask = (
        int(candidate_mask_override)
        if candidate_mask_override is not None
        else int(obs.candidate_opponents_mask)
    )
    interest = min(5, max(0, int(obs.gold) // 10))
    if client.seats and client.seats[0].max_interest > 5:
        interest = min(client.seats[0].max_interest, max(0, int(obs.gold) // 10))

    board_out: list[dict[str, Any]] = []
    for u in sorted(
        (u for u in obs.board if u.row >= 0 and u.team != "Red"),
        key=lambda x: (x.tile_id, x.champion_id),
    ):
        lr = (u.row - 4) if u.row >= 4 else max(0, u.row)
        tid = (lr + 4) * 7 + u.col
        board_out.append(
            {
                "unit_id": int(u.unit_id),
                "champion_id": str(u.champion_id),
                "star": int(u.star),
                "row": int(lr + 4),
                "local_row": int(lr),
                "col": int(u.col),
                "tile_id": int(tid),
                "items": [str(iid) for iid in u.items],
                "team": "Blue",
                "permanent_stacks": int(u.permanent_stacks),
                "hp_ratio": float(u.hp_ratio),
                "mana_ratio": float(u.mana_ratio),
                "is_summon": bool(u.is_summon),
            }
        )

    bench_out: list[dict[str, Any]] = []
    for u in sorted(obs.bench, key=lambda x: x.col):
        bench_out.append(
            {
                "unit_id": int(u.unit_id),
                "champion_id": str(u.champion_id),
                "star": int(u.star),
                "row": -1,
                "col": int(u.col),
                "bench_slot": int(u.col),
                "items": [str(iid) for iid in u.items],
                "team": "Blue",
                "permanent_stacks": int(u.permanent_stacks),
            }
        )

    shop_out = [
        {
            "slot": int(sv.slot),
            "champion_id": str(sv.champion_id) if sv.champion_id else None,
            "cost": int(sv.cost),
            "purchased": bool(sv.purchased),
        }
        for sv in sorted(obs.shop, key=lambda s: s.slot)
    ]

    items_out = [
        {
            "slot": int(it.slot),
            "item_id": str(it.item_id),
            "is_consumable": bool(it.is_consumable),
        }
        for it in sorted(obs.items, key=lambda i: i.slot)
    ]

    modals_out = [
        {
            "index": int(mc.index),
            "kind": str(mc.kind),
            "choice_id": str(mc.choice_id),
            "title": str(mc.title),
            "available": bool(mc.available),
        }
        for mc in sorted(obs.modal_choices, key=lambda m: m.index)
    ]

    orbs_out = [
        {
            "orb_idx": int(o.orb_idx),
            "tier": str(o.tier),
            "x": int(o.x),
            "y": int(o.y),
        }
        for o in sorted(obs.loot_orbs, key=lambda x: x.orb_idx)
    ]

    carousel_out = [
        {
            "slot_idx": int(e.slot_idx),
            "champion_id": str(e.champion_id),
            "item_id": str(e.item_id),
            "x": round(float(e.x), 2),
            "y": round(float(e.y), 2),
            "angle_rad": round(float(e.angle_rad), 4),
            "available": bool(e.available),
        }
        for e in sorted(obs.carousel_entities, key=lambda x: x.slot_idx)
    ]

    # Build rich public spectator opponent views (seat 1..7)
    obs_opp_by_seat = {o.seat_idx: o for o in obs.opponents}
    opponents_out: list[dict[str, Any]] = []
    for seat_idx in range(1, 8):
        sc = scouted_opponents.get(seat_idx)
        rail = obs_opp_by_seat.get(seat_idx)
        live_seat = client.seats[seat_idx] if seat_idx < len(client.seats) else None

        alive = (
            rail.alive
            if rail is not None
            else (sc.alive if sc is not None else (live_seat.alive if live_seat else False))
        )
        hp = (
            rail.hp
            if rail is not None
            else (sc.hp if sc is not None else (max(0, live_seat.hp) if live_seat else 0))
        )
        level = (
            rail.level
            if rail is not None
            else (sc.level if sc is not None else (live_seat.level if live_seat else 1))
        )
        gold_tier = (
            rail.gold_tier
            if rail is not None
            else (sc.gold_tier if sc is not None else (min(5, max(0, live_seat.gold // 10)) if live_seat else 0))
        )
        augs = (
            list(sc.augments)
            if (sc is not None and sc.augments)
            else (
                list(rail.augments)
                if (rail is not None and rail.augments)
                else (list(live_seat.augments[:3]) if live_seat else [])
            )
        )

        # Public opponent board units for spectator portrait inspection (local_row 0..3, col 0..6)
        raw_units = (
            sc.units
            if (sc is not None and sc.units)
            else (
                rail.units
                if (rail is not None and rail.units)
                else (client._seat_board_views(live_seat) if (live_seat is not None and alive) else [])
            )
        )
        active_traits = (
            dict(sc.active_traits)
            if (sc is not None and sc.active_traits)
            else (
                dict(rail.active_traits)
                if (rail is not None and rail.active_traits)
                else (client._compute_active_traits(live_seat) if (live_seat is not None and alive) else {})
            )
        )

        opp_units_out: list[dict[str, Any]] = []
        if alive:
            for u in sorted((u for u in raw_units if u.row >= 0), key=lambda x: (x.row, x.col)):
                lr = (u.row - 4) if u.row >= 4 else (u.row % 4)
                col = max(0, min(6, int(u.col)))
                tid = (lr + 4) * 7 + col
                opp_units_out.append(
                    {
                        "unit_id": int(u.unit_id),
                        "champion_id": str(u.champion_id),
                        "star": int(u.star),
                        "local_row": int(lr),
                        "row": int(lr + 4),
                        "col": int(col),
                        "tile_id": int(tid),
                        "items": [str(iid) for iid in u.items],
                        "team": "Red",
                        "permanent_stacks": int(u.permanent_stacks),
                    }
                )

        is_cand = bool(
            alive
            and (
                ((eff_mask >> seat_idx) & 1) != 0
                or (sc is not None and sc.is_candidate_opponent)
                or (rail is not None and rail.is_candidate_opponent)
            )
        )
        opponents_out.append(
            {
                "seat_idx": seat_idx,
                "name": _seat_name(seat_idx),
                "hp": int(hp),
                "alive": bool(alive),
                "level": int(level),
                "gold_tier": int(gold_tier),
                "augments": augs,
                "active_traits": active_traits,
                "units": opp_units_out,
                "is_candidate_opponent": is_cand,
            }
        )

    ll_xy = (
        [round(float(obs.little_legend_xy[0]), 2), round(float(obs.little_legend_xy[1]), 2)]
        if obs.little_legend_xy is not None
        else None
    )

    return {
        "self_seat": 0,
        "phase": str(obs.phase),
        "stage_round": str(obs.stage_round),
        "stage": int(obs.stage),
        "round_num": int(obs.round_num),
        "prep_remaining_sec": round(float(obs.prep_remaining_sec), 2),
        "gold": int(obs.gold),
        "interest": int(interest),
        "level": int(obs.level),
        "xp_to_next": int(obs.xp_to_next),
        "streak": int(obs.streak),
        "hp": int(obs.hp),
        "free_rerolls": int(obs.free_rerolls),
        "shop_locked": bool(obs.shop_locked),
        "placement": int(obs.placement_if_done) if obs.placement_if_done is not None else None,
        "viewed_seat": int(obs.viewed_seat),
        "candidate_opponents_mask": int(eff_mask),
        "augments": [str(a) for a in obs.augments],
        "active_traits": {str(k): int(v) for k, v in obs.active_traits.items()},
        "shop": shop_out,
        "board": board_out,
        "bench": bench_out,
        "items": items_out,
        "modal_choices": modals_out,
        "loot_orbs": orbs_out,
        "carousel_entities": carousel_out,
        "little_legend_xy": ll_xy,
        "opponents": opponents_out,
    }


def _describe_action_zh(
    action: GuiAction,
    before_obs: PlayerViewObservation,
    after_obs: PlayerViewObservation,
    meta: dict[str, Any],
    game_data: S19GameData,
) -> tuple[str, dict[str, Any]]:
    """Build a crisp Chinese headline + UI highlight detail for any `GuiAction`."""
    detail: dict[str, Any] = {"action_type": action.action_type}

    if isinstance(action, BuyShopAction):
        sv = next((s for s in before_obs.shop if s.slot == action.slot), None)
        cid = sv.champion_id if sv else None
        cost = sv.cost if sv else 0
        # Detect if this purchase triggered a 2* or 3* combine!
        star_up = None
        if cid:
            before_max = max(
                (u.star for u in list(before_obs.board) + list(before_obs.bench) if u.champion_id == cid),
                default=0,
            )
            after_max = max(
                (u.star for u in list(after_obs.board) + list(after_obs.bench) if u.champion_id == cid),
                default=0,
            )
            if after_max > before_max and after_max >= 2:
                star_up = after_max
        cname = _champ_display(meta, cid)
        if star_up:
            headline = f"购买 {cname} 并合成 {_star_str(star_up)}! (-{cost}金币)"
        else:
            headline = f"购买 {cname} (-{cost}金币, 余额 {after_obs.gold})"
        detail.update({"slot": action.slot, "champion_id": cid, "cost": cost, "star_up": star_up})
        return headline, detail

    if isinstance(action, RefreshShopAction):
        used_free = before_obs.free_rerolls > after_obs.free_rerolls
        if used_free:
            headline = f"免费刷新商店 (剩余免费 {after_obs.free_rerolls} 次)"
        else:
            headline = f"刷新商店 (-2金币, 余额 {after_obs.gold})"
        detail.update({"used_free_reroll": used_free, "gold_after": after_obs.gold})
        return headline, detail

    if isinstance(action, BuyXpAction):
        leveled = after_obs.level > before_obs.level
        if leveled:
            headline = f"购买经验升至 {after_obs.level} 级! (余额 {after_obs.gold})"
        else:
            headline = f"购买经验 +4 XP (距 {after_obs.level + 1} 级还差 {after_obs.xp_to_next})"
        detail.update({"leveled_up": leveled, "level_after": after_obs.level})
        return headline, detail

    if isinstance(action, PickModalChoiceAction):
        mc = next((m for m in before_obs.modal_choices if m.index == action.index), None)
        cid = mc.choice_id if mc else ""
        if mc and mc.kind == "augment":
            label = _augment_display(meta, cid)
            headline = f"选择海克斯强化: {label}"
        elif mc and mc.kind == "anvil":
            label = _item_display(meta, cid)
            headline = f"锻造器选择装备: {label}"
        else:
            label = (mc.title or cid) if mc else f"选项 {action.index + 1}"
            headline = f"选择模态选项: {label}"
        detail.update(
            {
                "chosen_modal_index": action.index,
                "kind": mc.kind if mc else "other",
                "choice_id": cid,
            }
        )
        return headline, detail

    if isinstance(action, ToggleShopLockAction):
        headline = "锁定商店" if after_obs.shop_locked else "解锁商店"
        detail.update({"shop_locked": after_obs.shop_locked})
        return headline, detail

    if isinstance(action, SellSlotAction):
        u = (
            before_obs.get_board_unit(action.index)
            if action.source_kind == "board"
            else before_obs.get_bench_unit(action.index)
        )
        cname = _champ_display(meta, u.champion_id if u else None)
        s_txt = _star_str(u.star) if u else ""
        gain = max(0, after_obs.gold - before_obs.gold)
        headline = f"出售 {s_txt} {cname} (+{gain}金币)"
        detail.update(
            {
                "source_kind": action.source_kind,
                "index": action.index,
                "champion_id": u.champion_id if u else None,
                "gold_gain": gain,
            }
        )
        return headline, detail

    if isinstance(action, MoveOrSwapUnitAction):
        src_u = (
            before_obs.get_board_unit(action.src_idx)
            if action.src_kind == "board"
            else before_obs.get_bench_unit(action.src_idx)
        )
        dst_u = (
            before_obs.get_board_unit(action.dst_idx)
            if action.dst_kind == "board"
            else before_obs.get_bench_unit(action.dst_idx)
        )
        sname = _champ_display(meta, src_u.champion_id if src_u else None)
        if action.src_kind == "bench" and action.dst_kind == "board":
            if dst_u is not None:
                dname = _champ_display(meta, dst_u.champion_id)
                headline = f"替换上阵 {sname} ⇄ {dname} ({_format_tile(action.dst_idx)})"
            else:
                headline = f"上阵 {sname} → {_format_tile(action.dst_idx)}"
        elif action.src_kind == "board" and action.dst_kind == "board":
            if dst_u is not None:
                dname = _champ_display(meta, dst_u.champion_id)
                headline = f"调换站位 {sname} ⇄ {dname} ({_format_tile(action.src_idx)} ⇄ {_format_tile(action.dst_idx)})"
            else:
                headline = f"调整站位 {sname} → {_format_tile(action.dst_idx)}"
        else:
            headline = f"移动 {sname} 至备战席 {action.dst_idx + 1}"
        detail.update(
            {
                "src_kind": action.src_kind,
                "src_idx": action.src_idx,
                "dst_kind": action.dst_kind,
                "dst_idx": action.dst_idx,
                "champion_id": src_u.champion_id if src_u else None,
            }
        )
        return headline, detail

    if isinstance(action, ApplyItemOrConsumableAction):
        it = before_obs.get_item_slot(action.item_slot)
        u_before = (
            before_obs.get_board_unit(action.dst_idx)
            if action.dst_kind == "board"
            else before_obs.get_bench_unit(action.dst_idx)
        )
        u_after = (
            after_obs.get_board_unit(action.dst_idx)
            if action.dst_kind == "board"
            else after_obs.get_bench_unit(action.dst_idx)
        )
        iname = _item_display(meta, it.item_id if it else None)
        cname = _champ_display(meta, u_before.champion_id if u_before else None)
        crafted_id: str | None = None
        if it and u_before and u_after and game_data.is_component(it.item_id):
            before_set = list(u_before.items)
            for new_it in u_after.items:
                if new_it in before_set:
                    before_set.remove(new_it)
                elif not game_data.is_component(new_it):
                    crafted_id = new_it
                    break
        if crafted_id:
            headline = f"合成成装 {_item_display(meta, crafted_id)} → {cname}"
        else:
            headline = f"穿戴装备 {iname} → {cname}"
        detail.update(
            {
                "item_slot": action.item_slot,
                "item_id": it.item_id if it else None,
                "crafted_item_id": crafted_id,
                "dst_kind": action.dst_kind,
                "dst_idx": action.dst_idx,
                "champion_id": u_before.champion_id if u_before else None,
            }
        )
        return headline, detail

    if isinstance(action, CollectLootOrbAction):
        orb = next((o for o in before_obs.loot_orbs if o.orb_idx == action.orb_idx), None)
        tier_zh = {"gray": "灰色", "blue": "蓝色", "gold": "金色", "prismatic": "棱彩"}.get(
            orb.tier if orb else "gray", "战利品"
        )
        headline = f"拾取{tier_zh}战利品法球"
        detail.update({"orb_idx": action.orb_idx, "tier": orb.tier if orb else "gray"})
        return headline, detail

    return "结束备战进入战斗", detail


def _synthesize_pve_replay_json(
    client: VirtualTftClient,
    stage: int,
    stage_round: str,
    seed: int,
) -> tuple[str, dict[str, Any]]:
    """Build a real `tft_py` ReplayRecording JSON for PvE rounds so combat playback always works."""
    blue_team = client._build_team_setup_dict(client.seats[0], "Blue")
    if not blue_team["units"]:
        # Minimal fallback so compiler never rejects empty board
        blue_team["units"] = [
            {
                "champion_id": "TFT19_Kennen",
                "star": 1,
                "row": 0,
                "col": 3,
                "items": [],
                "permanent_stacks": 0,
                "is_player_local_coords": True,
            }
        ]

    # Pick lightweight S19 PvE stand-in squad scaled gently to stage
    if stage == 1:
        n_mobs = 1 if stage_round == "1-2" else (2 if stage_round == "1-3" else 3)
        mob_ids = ["TFT19_Kennen", "TFT19_Lillia", "TFT19_Ziggs"][:n_mobs]
        red_units = [
            {
                "champion_id": cid,
                "star": 1,
                "row": 0,
                "col": min(6, 2 + i),
                "items": [],
                "permanent_stacks": 0,
                "is_player_local_coords": True,
            }
            for i, cid in enumerate(mob_ids)
        ]
    elif stage == 2:
        red_units = [
            {"champion_id": "TFT19_Kennen", "star": 1, "row": 0, "col": 2, "items": [], "permanent_stacks": 0, "is_player_local_coords": True},
            {"champion_id": "TFT19_Olaf", "star": 1, "row": 0, "col": 3, "items": [], "permanent_stacks": 0, "is_player_local_coords": True},
            {"champion_id": "TFT19_Lillia", "star": 1, "row": 0, "col": 4, "items": [], "permanent_stacks": 0, "is_player_local_coords": True},
        ]
    elif stage == 3:
        red_units = [
            {"champion_id": "TFT19_Olaf", "star": 2, "row": 0, "col": 2, "items": [], "permanent_stacks": 0, "is_player_local_coords": True},
            {"champion_id": "TFT19_Katarina", "star": 1, "row": 0, "col": 4, "items": [], "permanent_stacks": 0, "is_player_local_coords": True},
            {"champion_id": "TFT19_Elise", "star": 1, "row": 1, "col": 3, "items": [], "permanent_stacks": 0, "is_player_local_coords": True},
        ]
    else:
        red_units = [
            {"champion_id": "TFT19_Braum", "star": 2, "row": 0, "col": 3, "items": ["TFT_Item_WarmogsArmor"], "permanent_stacks": 0, "is_player_local_coords": True},
            {"champion_id": "TFT19_Ekko", "star": 2, "row": 0, "col": 2, "items": [], "permanent_stacks": 0, "is_player_local_coords": True},
            {"champion_id": "TFT19_Viego", "star": 1, "row": 1, "col": 4, "items": [], "permanent_stacks": 0, "is_player_local_coords": True},
        ]

    pve_name = _PVE_WAVE_NAMES.get(stage_round, f"阶段 {stage_round} 野怪")
    matchup = {
        "schema_version": 1,
        "name": f"PvE_{stage_round}_{seed}",
        "patch": client.data.patch,
        "seed": int(seed) & 0x7FFF_FFFF,
        "stage": int(stage),
        "sim_config_overrides": None,
        "blue": blue_team,
        "red": {
            "player_name": pve_name,
            "augments": [],
            "units": red_units,
        },
    }
    compiled = tft_py.compile_matchup_json(str(client.data.data_dir), json.dumps(matchup))
    replay_str = compiled.replay_json(seed=int(seed) & 0x7FFF_FFFF)
    replay_dict = json.loads(replay_str)
    outcome = replay_dict.get("outcome", {})
    return replay_str, {
        "opponent_name": pve_name,
        "winner": str(outcome.get("winner", "Blue")),
        "surviving_non_summon_count": list(outcome.get("surviving_non_summon_count", [1, 0])),
        "duration_sec": float(outcome.get("duration_sec", 0.0)),
    }


def _build_empty_replay_json(stage: int, seed: int, winner: str, surv: tuple[int, int]) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "track_label": f"Spectator Stage {stage}",
            "patch": "19.1b",
            "seed": int(seed),
            "stage": int(stage),
            "dt": 1.0 / 30.0,
            "board": {"rows": 8, "cols": 7},
            "units_meta": [],
            "frames": [],
            "events": [],
            "outcome": {
                "winner": winner,
                "duration_sec": 0.0,
                "surviving_non_summon_count": [int(surv[0]), int(surv[1])],
                "outcome_hash": "0x0",
            },
        }
    )


def _build_neural_reason_zh(
    model_id: str,
    action: GuiAction,
    dec: DualBrainStepDecision,
) -> str:
    """Build a crisp Chinese tactical reason string for a neural `EntityTransformer` decision."""
    if isinstance(action, BuyShopAction):
        tag = "购买弈子/追星"
    elif isinstance(action, RefreshShopAction):
        tag = "D牌搜卡提质"
    elif isinstance(action, BuyXpAction):
        tag = "购买经验拉人口"
    elif isinstance(action, PickModalChoiceAction):
        tag = "选择强化/锻造"
    elif isinstance(action, ToggleShopLockAction):
        tag = "切换商店锁定"
    elif isinstance(action, SellSlotAction):
        tag = "出售弈子保息腾格"
    elif isinstance(action, MoveOrSwapUnitAction):
        tag = "上阵/调换弈子"
    elif isinstance(action, ApplyItemOrConsumableAction):
        tag = "合成/穿戴装备"
    elif isinstance(action, CollectLootOrbAction):
        tag = "拾取战利品法球"
    else:
        tag = "结束备战进入对位"
    wr_pct = int(round(max(0.0, min(1.0, float(dec.winrate_pred))) * 100.0))
    return (
        f"{model_id} 神经网络 · {tag} "
        f"({dec.inference_ms:.1f}ms · V(s) {dec.value:+.2f} · 胜率预测 {wr_pct}%)"
    )


def _neural_action_payload(model_id: str, dec: DualBrainStepDecision) -> dict[str, Any]:
    return {
        "model_id": str(model_id),
        "inference_ms": round(float(dec.inference_ms), 3),
        "value": round(float(dec.value), 4),
        "winrate_pred": round(float(dec.winrate_pred), 4),
        "entropy": round(float(dec.entropy), 4),
        "log_prob": round(float(dec.log_prob), 4),
    }


# ---------------------------------------------------------------------------
# SpectatorSession & SpectatorSessionManager
# ---------------------------------------------------------------------------


class SpectatorSession:
    """Thread-safe full-game live spectator session driven in a background thread."""

    def __init__(
        self,
        session_id: str,
        seed: int,
        use_online_search: bool = True,
        data_dir: str | Path = DEFAULT_S19_DATA_DIR,
        policy: str | None = None,
        checkpoint_path: str | Path | None = None,
        checkpoints_dir: str | Path = DEFAULT_CHECKPOINTS_DIR,
    ) -> None:
        self.session_id = session_id
        self.seed = int(seed)
        self.use_online_search = bool(use_online_search)
        self.data_dir = Path(data_dir).resolve()
        self.checkpoints_dir = Path(checkpoints_dir).resolve()
        self.created_at = time.monotonic()

        spec = resolve_policy_spec(
            policy=policy,
            checkpoint_path=checkpoint_path,
            checkpoints_dir=self.checkpoints_dir,
        )
        self.policy_id: str = str(spec["id"])
        self.policy_label: str = str(spec["label"])
        self.policy_short_label: str = str(spec["short_label"])
        self.policy_kind: str = str(spec["kind"])  # "neural" | "heuristic"
        self.model_id: str = str(spec["model_id"])
        self.checkpoint_path: str | None = spec["checkpoint_path"]

        self._encoder: PlayerViewTensorEncoder | None = None
        self._neural_policy: Any = None
        self._vocab_hash: str | None = None
        self._param_count: int | None = None
        if self.policy_kind == "neural":
            assert self.checkpoint_path is not None
            self._encoder = get_cached_encoder(self.data_dir)
            self._neural_policy = get_cached_neural_policy(
                self.checkpoint_path,
                data_dir=self.data_dir,
                clone_for_session=True,
            )
            loaded_mid = getattr(self._neural_policy, "model_id", None)
            if loaded_mid:
                self.model_id = str(loaded_mid)
            self._vocab_hash = str(getattr(self._neural_policy, "vocab_hash", self._encoder.vocab_hash))
            raw_pc = getattr(self._neural_policy, "param_count", None)
            self._param_count = int(raw_pc) if raw_pc is not None else None

        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._combats: dict[int, str] = {}
        self._combat_seq: int = 0

        self._running: bool = False
        self._finished: bool = False
        self._error: str | None = None
        self._placement: int | None = None
        self._seen_rounds: set[str] = set()
        self._search_calls: int = 0
        self._total_swaps: int = 0
        self._total_equips: int = 0
        self._pvp_wins: int = 0
        self._pvp_total: int = 0
        self._stage4_plus_wins: int = 0
        self._stage4_plus_total: int = 0
        self._desync_count: int = 0

        # Live neural Brain-1 telemetry (populated when policy_kind == "neural")
        self._neural_calls: int = 0
        self._neural_latencies_ms: list[float] = []
        self._last_value: float | None = None
        self._last_winrate_pred: float | None = None
        self._last_entropy: float | None = None
        self._last_log_prob: float | None = None

        self._started_at: float = 0.0
        self._finished_at: float | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._running or self._finished:
                return
            self._running = True
            self._started_at = time.monotonic()
        self._thread = threading.Thread(
            target=self._run_match_thread,
            name=f"spectator-{self.session_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)
            return not t.is_alive()
        return self._finished

    def _record_neural_decision(self, dec: DualBrainStepDecision) -> None:
        with self._lock:
            self._neural_calls += 1
            self._neural_latencies_ms.append(float(dec.inference_ms))
            self._last_value = float(dec.value)
            self._last_winrate_pred = float(dec.winrate_pred)
            self._last_entropy = float(dec.entropy)
            self._last_log_prob = float(dec.log_prob)

    def _neural_stats_locked(self) -> dict[str, Any] | None:
        if self.policy_kind != "neural":
            return None
        lats = self._neural_latencies_ms
        if lats:
            ordered = sorted(lats)
            mean_ms = sum(ordered) / float(len(ordered))
            p95_idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
            p95_ms = ordered[p95_idx]
            max_ms = ordered[-1]
        else:
            mean_ms = 0.0
            p95_ms = 0.0
            max_ms = 0.0
        return {
            "calls": self._neural_calls,
            "mean_ms": round(mean_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "max_ms": round(max_ms, 3),
            "last_value": round(self._last_value, 4) if self._last_value is not None else None,
            "last_winrate_pred": (
                round(self._last_winrate_pred, 4) if self._last_winrate_pred is not None else None
            ),
            "last_entropy": round(self._last_entropy, 4) if self._last_entropy is not None else None,
            "last_log_prob": round(self._last_log_prob, 4) if self._last_log_prob is not None else None,
            "param_count": self._param_count,
        }

    def _emit_event(
        self,
        kind: str,
        obs: PlayerViewObservation,
        headline: str,
        detail: dict[str, Any],
        client: VirtualTftClient,
        scouted_opponents: dict[int, OpponentScoutView],
        candidate_mask_override: int | None = None,
        stage_round_override: str | None = None,
        stage_override: int | None = None,
        round_num_override: int | None = None,
        phase_override: str | None = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state = _serialize_spectator_state(
            obs,
            client=client,
            scouted_opponents=scouted_opponents,
            candidate_mask_override=candidate_mask_override,
        )
        eff_sr = stage_round_override if stage_round_override is not None else str(obs.stage_round)
        eff_st = stage_override if stage_override is not None else int(obs.stage)
        eff_rn = round_num_override if round_num_override is not None else int(obs.round_num)
        eff_ph = phase_override if phase_override is not None else str(obs.phase)
        state["stage_round"] = eff_sr
        state["stage"] = eff_st
        state["round_num"] = eff_rn
        state["phase"] = eff_ph
        with self._lock:
            seq = len(self._events) + 1
            if eff_sr:
                self._seen_rounds.add(eff_sr)
            ev: dict[str, Any] = {
                "seq": seq,
                "kind": kind,
                "stage_round": eff_sr,
                "stage": eff_st,
                "round_num": eff_rn,
                "phase": eff_ph,
                "headline": headline,
                "detail": detail,
                "state": state,
            }
            if extra_fields:
                ev.update(extra_fields)
            self._events.append(ev)
            return ev

    def _store_combat_replay(self, replay_json_str: str) -> int:
        with self._lock:
            idx = self._combat_seq
            self._combat_seq += 1
            self._combats[idx] = replay_json_str
            return idx

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            elapsed = (
                (self._finished_at - self._started_at)
                if (self._finished_at is not None and self._started_at > 0.0)
                else ((time.monotonic() - self._started_at) if self._started_at > 0.0 else 0.0)
            )
            lp = (
                CHALLENGER_LP_TABLE[self._placement - 1]
                if (self._placement is not None and 1 <= self._placement <= 8)
                else None
            )
            return {
                "session_id": self.session_id,
                "seed": self.seed,
                "use_online_search": self.use_online_search,
                "policy": self.policy_id,
                "policy_label": self.policy_label,
                "policy_kind": self.policy_kind,
                "model_id": self.model_id,
                "vocab_hash": self._vocab_hash,
                "neural_stats": self._neural_stats_locked(),
                "status": "finished" if self._finished else ("running" if self._running else "pending"),
                "running": self._running,
                "finished": self._finished,
                "error": self._error,
                "placement": self._placement,
                "challenger_lp": lp,
                "total_rounds": len(self._seen_rounds),
                "total_events": len(self._events),
                "latest_seq": len(self._events),
                "search_calls": self._search_calls,
                "total_swaps": self._total_swaps,
                "total_equips": self._total_equips,
                "pvp_wins": self._pvp_wins,
                "pvp_total": self._pvp_total,
                "stage4_plus_wins": self._stage4_plus_wins,
                "stage4_plus_total": self._stage4_plus_total,
                "combats_stored": len(self._combats),
                "desync_count": self._desync_count,
                "elapsed_sec": round(max(0.0, elapsed), 3),
            }

    def get_events(self, since: int = 0, limit: int = 200) -> dict[str, Any]:
        eff_since = max(0, int(since))
        eff_limit = max(1, min(2000, int(limit)))
        with self._lock:
            # Events are 1-indexed sequentially (`events[i]["seq"] == i + 1`)
            slice_events = self._events[eff_since : eff_since + eff_limit]
            return {
                "session_id": self.session_id,
                "finished": self._finished,
                "total_events": len(self._events),
                "events": list(slice_events),
            }

    def get_combat_replay_json(self, combat_idx: int) -> str | None:
        with self._lock:
            return self._combats.get(int(combat_idx))

    # -----------------------------------------------------------------------
    # Background Full-Game Driver
    # -----------------------------------------------------------------------

    def _run_match_thread(self) -> None:
        meta = load_spectator_metadata(self.data_dir, checkpoints_dir=self.checkpoints_dir)
        client: VirtualTftClient | None = None
        try:
            client = VirtualTftClient(
                seed=self.seed,
                data_dir=self.data_dir,
                swallowed_click_rate=0.0,
                occlusion_frame_rate=0.0,
                carousel_snipe_enabled=True,
                combat_keyframe_stride=999,
                max_consecutive_swallows=1,
            )
            parser = AnchoredVisionParser(registry=client.registry)
            mm_tracker = MatchmakingTracker(self_seat=0)
            auto_scout = AutoScoutMacro(
                capture=client,
                input_backend=client,
                parser=parser,
                tracker=mm_tracker,
                mode="click",
                budget_sec=1.5,
                transition_timeout_sec=0.18,
                poll_interval_sec=0.0,
                max_retries_per_seat=2,
                max_polls_per_attempt=4,
            )
            fsm = ClosedLoopGuiFsm(
                capture=client,
                input_backend=client,
                parser=parser,
                readback_window_sec=0.0,
                poll_interval_sec=0.0,
                retry_backoff_sec=0.0,
                max_retries=2,
                max_polls_per_attempt=4,
                max_occlusion_polls=4,
                drag_duration_sec=0.0,
                use_hotkeys=True,
            )
            carousel_ctrl = CarouselReflexController(
                input_backend=client,
                registry=client.registry,
                little_legend_speed_px_per_sec=440.0,
                default_omega_rad_per_sec=0.52,
            )
            search_adapter = (
                get_cached_search_adapter(self.data_dir) if self.use_online_search else None
            )

            bot: HeuristicS19Bot | None = None
            dual_agent: DualBrainAgent | None = None
            dual_cfg: DualBrainConfig | None = None
            if self.policy_kind == "neural":
                assert self._neural_policy is not None and self._encoder is not None
                dual_cfg = DualBrainConfig(
                    data_dir=self.data_dir,
                    deterministic=True,
                    strict_vocab_lock=True,
                    enable_auto_scout=True,
                    enable_online_search=self.use_online_search,
                    suppress_board_to_board_in_macro=not self.policy_id.startswith("tft_gpu_28m_"),
                    prioritize_orbs_in_window1=True,
                    use_neural_carousel_scoring=True,
                )
                dual_agent = DualBrainAgent(
                    policy=self._neural_policy,
                    encoder=self._encoder,
                    search_adapter=search_adapter,
                    auto_scout=auto_scout,
                    carousel_ctrl=carousel_ctrl,
                    config=dual_cfg,
                )
                dual_agent.reset_game(game_id=0, seed=self.seed)
            else:
                bot = HeuristicS19Bot(data_dir=self.data_dir)

            policy_meta_fields = {
                "policy": self.policy_id,
                "policy_label": self.policy_label,
                "policy_kind": self.policy_kind,
                "model_id": self.model_id,
            }

            def _audit_obs(check_obs: PlayerViewObservation) -> None:
                if check_obs.occluded:
                    return
                mismatches = client.audit_observation_consistency(check_obs)
                if mismatches:
                    with self._lock:
                        self._desync_count += len(mismatches)

            last_prep_obs: PlayerViewObservation | None = None
            last_scouted_opponents: dict[int, OpponentScoutView] = {}
            announced_rounds: set[str] = set()
            search_call_counter = 0

            for _phase_iter in range(260):
                obs = fsm.refresh_observation()
                _audit_obs(obs)

                if obs.phase == "gameover":
                    final_place = int(obs.placement_if_done or 8)
                    with self._lock:
                        self._placement = final_place
                        self._desync_count += fsm.desync_count
                        final_neural_stats = self._neural_stats_locked()
                    lp = CHALLENGER_LP_TABLE[max(0, min(7, final_place - 1))]
                    go_detail = {
                        **policy_meta_fields,
                        "neural_stats": final_neural_stats,
                        "placement": final_place,
                        "challenger_lp": lp,
                        "rounds_played": len(self._seen_rounds),
                        "pvp_wins": self._pvp_wins,
                        "pvp_total": self._pvp_total,
                        "stage4_plus_wins": self._stage4_plus_wins,
                        "stage4_plus_total": self._stage4_plus_total,
                        "search_calls": self._search_calls,
                        "total_swaps": self._total_swaps,
                        "total_equips": self._total_equips,
                    }
                    self._emit_event(
                        kind="game_over",
                        obs=obs,
                        headline=(
                            f"对局结束! [{self.model_id}] 最终名次: 第 {final_place} 名 ({lp:+.0f} LP)"
                        ),
                        detail=go_detail,
                        client=client,
                        scouted_opponents=last_scouted_opponents,
                        extra_fields={**policy_meta_fields, "neural_stats": final_neural_stats},
                    )
                    break

                # Announce round start once per stage_round
                if obs.stage_round and obs.stage_round not in announced_rounds:
                    announced_rounds.add(obs.stage_round)
                    phase_zh = {
                        "carousel": "选秀回合",
                        "prep": "备战阶段",
                        "combat": "战斗阶段",
                    }.get(obs.phase, obs.phase)
                    spec_kind = client.current_round_spec.kind
                    extra = ""
                    if spec_kind == "Pve":
                        extra = f" · {_PVE_WAVE_NAMES.get(obs.stage_round, '野怪回合')}"
                    elif spec_kind == "AugmentPvp":
                        extra = " · 海克斯强化选择"
                    self._emit_event(
                        kind="round_start",
                        obs=obs,
                        headline=f"进入阶段 {obs.stage_round} ({phase_zh}{extra})",
                        detail={**policy_meta_fields, "round_kind": spec_kind, "phase": obs.phase},
                        client=client,
                        scouted_opponents=last_scouted_opponents,
                        extra_fields=policy_meta_fields,
                    )

                # -----------------------------------------------------------
                # Phase 1: Carousel
                # -----------------------------------------------------------
                if obs.phase == "carousel":
                    carousel_ctrl.reset()
                    if dual_agent is not None:
                        carousel_ctrl.scorer = dual_agent.make_carousel_scorer(last_prep_obs)
                    else:
                        assert bot is not None
                        carousel_ctrl.scorer = bot.make_carousel_scorer(last_prep_obs)
                    retarget_before = carousel_ctrl.retarget_count
                    c_steps = 0
                    last_dec = None
                    cur_obs = obs
                    carousel_sr = obs.stage_round
                    carousel_st = obs.stage
                    carousel_rn = obs.round_num
                    prev_target_slot: int | None = None

                    for _ in range(180):
                        if cur_obs.phase != "carousel":
                            break
                        dec = carousel_ctrl.step(cur_obs)
                        last_dec = dec
                        c_steps += 1
                        nxt = parser.parse(client.capture())
                        retargeted = bool(dec.retargeted) or (
                            prev_target_slot is not None
                            and dec.target_slot is not None
                            and dec.target_slot != prev_target_slot
                        )
                        prev_target_slot = dec.target_slot

                        if nxt.phase != "carousel":
                            picked_c = _champ_display(meta, dec.target_champion_id)
                            picked_i = _item_display(meta, dec.target_item_id)
                            self._emit_event(
                                kind="carousel_pick",
                                obs=nxt,
                                headline=f"选秀成功抢获: {picked_c} + {picked_i}",
                                detail={
                                    "steps": c_steps,
                                    "retarget_count": carousel_ctrl.retarget_count - retarget_before,
                                    "target_champion_id": dec.target_champion_id,
                                    "target_item_id": dec.target_item_id,
                                },
                                client=client,
                                scouted_opponents=last_scouted_opponents,
                                stage_round_override=carousel_sr,
                                stage_override=carousel_st,
                                round_num_override=carousel_rn,
                                phase_override="carousel",
                            )
                            cur_obs = nxt
                            break

                        # Subsample carousel ticks smoothly (every 2 ticks or on first/retarget)
                        if c_steps == 1 or retargeted or (c_steps % 2 == 0):
                            t_c = _champ_display(meta, dec.target_champion_id)
                            t_i = _item_display(meta, dec.target_item_id)
                            h_txt = (
                                f"选秀目标被抢! 毫秒切换目标 → {t_c} + {t_i}"
                                if retargeted
                                else f"选秀提前量拦截 → {t_c} + {t_i}"
                            )
                            self._emit_event(
                                kind="carousel_tick",
                                obs=nxt,
                                headline=h_txt,
                                detail={
                                    "step": c_steps,
                                    "target_slot": dec.target_slot,
                                    "target_champion_id": dec.target_champion_id,
                                    "target_item_id": dec.target_item_id,
                                    "aim_xy": (
                                        [round(float(dec.intercept_xy[0]), 1), round(float(dec.intercept_xy[1]), 1)]
                                        if dec.intercept_xy is not None
                                        else None
                                    ),
                                    "retargeted": retargeted,
                                },
                                client=client,
                                scouted_opponents=last_scouted_opponents,
                            )
                        cur_obs = nxt
                    continue

                # -----------------------------------------------------------
                # Phase 2: Prep (Modals, Macro Actions, AutoScout, tft-search)
                # -----------------------------------------------------------
                if obs.phase == "prep":
                    cur_obs = obs
                    scouted_this_round = False
                    prep_round_spec = client.current_round_spec
                    prep_stage_round = cur_obs.stage_round
                    prep_stage = cur_obs.stage
                    prep_round_num = cur_obs.round_num
                    hp_before_combat = int(cur_obs.hp)

                    if cur_obs.modal_choices:
                        offer_names = " / ".join(
                            _augment_display(meta, m.choice_id)
                            if m.kind == "augment"
                            else (_item_display(meta, m.choice_id) if m.kind == "anvil" else m.title)
                            for m in cur_obs.modal_choices
                            if m.available
                        )
                        self._emit_event(
                            kind="modal_offer",
                            obs=cur_obs,
                            headline=f"弹出三选一强化: {offer_names}",
                            detail={
                                "choices": [
                                    {
                                        "index": m.index,
                                        "kind": m.kind,
                                        "choice_id": m.choice_id,
                                        "title": m.title,
                                    }
                                    for m in cur_obs.modal_choices
                                    if m.available
                                ]
                            },
                            client=client,
                            scouted_opponents=last_scouted_opponents,
                        )

                    neural_w1_steps = 0
                    neural_macro_steps = 0
                    max_loop_steps = (
                        (dual_cfg.max_orbs_modal_steps_per_round + dual_cfg.max_macro_steps_per_round + 2)
                        if dual_cfg is not None
                        else 45
                    )

                    for _step_i in range(max_loop_steps):
                        if cur_obs.phase != "prep":
                            break

                        neural_dec: DualBrainStepDecision | None = None
                        if dual_agent is not None and dual_cfg is not None:
                            assert self._encoder is not None
                            avail_modals = [m for m in cur_obs.modal_choices if m.available]
                            if avail_modals:
                                neural_dec = dual_agent.select_macro_step(
                                    cur_obs, window=PREP_WINDOW_ORBS_MODALS
                                )
                                self._record_neural_decision(neural_dec)
                                action = neural_dec.action
                                neural_w1_steps += 1
                            elif (
                                dual_cfg.prioritize_orbs_in_window1
                                and cur_obs.loot_orbs
                                and neural_w1_steps < dual_cfg.max_orbs_modal_steps_per_round
                            ):
                                raw_m = self._encoder.compute_legal_action_mask(cur_obs)
                                orb_m = _restrict_mask_to_orbs_only(raw_m)
                                if orb_m[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB]:
                                    neural_dec = dual_agent.select_macro_step(
                                        cur_obs,
                                        window=PREP_WINDOW_ORBS_MODALS,
                                        mask_override=orb_m,
                                    )
                                    self._record_neural_decision(neural_dec)
                                    action = neural_dec.action
                                    neural_w1_steps += 1
                                else:
                                    neural_dec = dual_agent.select_macro_step(
                                        cur_obs, window=PREP_WINDOW_MACRO
                                    )
                                    self._record_neural_decision(neural_dec)
                                    action = neural_dec.action
                                    neural_macro_steps += 1
                            elif neural_macro_steps >= dual_cfg.max_macro_steps_per_round:
                                action = EndPrepPhaseAction()
                            else:
                                neural_dec = dual_agent.select_macro_step(
                                    cur_obs, window=PREP_WINDOW_MACRO
                                )
                                self._record_neural_decision(neural_dec)
                                action = neural_dec.action
                                neural_macro_steps += 1
                        else:
                            assert bot is not None
                            action = bot.next_prep_action(cur_obs)

                        if isinstance(action, EndPrepPhaseAction):
                            is_pvp_prep = cur_obs.stage >= 2 and prep_round_spec.kind != "Pve"
                            if is_pvp_prep and not scouted_this_round and not cur_obs.modal_choices:
                                scout_res = auto_scout.run(initial_obs=cur_obs)
                                scouted_this_round = True
                                last_scouted_opponents = dict(scout_res.opponents)
                                cur_obs = fsm.refresh_observation()
                                cur_obs = AutoScoutMacro.merge_into_observation(cur_obs, scout_res)
                                cand_seats = [
                                    s
                                    for s in range(1, 8)
                                    if (scout_res.candidate_opponents_mask >> s) & 1
                                ]
                                cand_labels = "、".join(_seat_name(s) for s in cand_seats)
                                self._emit_event(
                                    kind="auto_scout",
                                    obs=cur_obs,
                                    headline=(
                                        f"自动侦察 {scout_res.opponents_scouted} 家对手"
                                        f" (锁定 {len(cand_seats)} 家候选: {cand_labels or '无'})"
                                    ),
                                    detail={
                                        "opponents_scouted": scout_res.opponents_scouted,
                                        "candidate_seats": cand_seats,
                                        "candidate_opponents_mask": scout_res.candidate_opponents_mask,
                                        "elapsed_ms": round(scout_res.elapsed_ms, 2),
                                        "returned_home": scout_res.returned_home,
                                    },
                                    client=client,
                                    scouted_opponents=last_scouted_opponents,
                                    candidate_mask_override=scout_res.candidate_opponents_mask,
                                )

                                # Real Rust `tft-search` end-of-prep positioning & flexible equips!
                                if (
                                    search_adapter is not None
                                    and scout_res.returned_home
                                    and cur_obs.phase == "prep"
                                ):
                                    plan = search_adapter.plan(
                                        obs=cur_obs,
                                        scouted_opponents=last_scouted_opponents,
                                        candidate_opponents_mask=scout_res.candidate_opponents_mask,
                                        seed_offset=self.seed + search_call_counter * 31,
                                    )
                                    if plan.used_backend != "skipped":
                                        search_call_counter += 1
                                        with self._lock:
                                            self._search_calls += 1
                                        move_dicts = [
                                            {"src_tile_id": m.src_idx, "dst_tile_id": m.dst_idx}
                                            for m in plan.move_actions
                                        ]
                                        equip_dicts = [
                                            {
                                                "item_slot": e.item_slot,
                                                "item_id": (
                                                    cur_obs.get_item_slot(e.item_slot).item_id
                                                    if cur_obs.get_item_slot(e.item_slot) is not None
                                                    else ""
                                                ),
                                                "dst_tile_id": e.dst_idx,
                                            }
                                            for e in plan.equip_actions
                                        ]
                                        base_pct = int(round(plan.baseline_win_rate * 100.0))
                                        best_pct = int(round(plan.best_win_rate * 100.0))
                                        diff_pct = best_pct - base_pct
                                        risk_tag = (
                                            " [残血Minimax防满入]"
                                            if plan.active_risk_mode == "MinimaxRegret"
                                            else ""
                                        )
                                        if move_dicts or equip_dicts:
                                            s_headline = (
                                                f"tft-search 在线对位{risk_tag}: 胜率 {base_pct}% → {best_pct}%"
                                                f" ({diff_pct:+d}%, {len(move_dicts)}次换位, {plan.elapsed_ms:.0f}ms)"
                                            )
                                        else:
                                            s_headline = (
                                                f"tft-search 在线对位{risk_tag}: 当前阵型已最优"
                                                f" (胜率 {best_pct}%, {plan.elapsed_ms:.0f}ms)"
                                            )
                                        # Emit `search_plan` BEFORE executing swaps so UI draws swap vectors on pre-swap board!
                                        self._emit_event(
                                            kind="search_plan",
                                            obs=cur_obs,
                                            headline=s_headline,
                                            detail={
                                                "baseline_win_rate": round(plan.baseline_win_rate, 4),
                                                "best_win_rate": round(plan.best_win_rate, 4),
                                                "baseline_score": round(plan.baseline_score, 3),
                                                "best_score": round(plan.best_score, 3),
                                                "score_gain": round(plan.score_gain, 3),
                                                "elapsed_ms": round(plan.elapsed_ms, 2),
                                                "active_risk_mode": plan.active_risk_mode,
                                                "total_combats_run": plan.total_combats_run,
                                                "candidates_evaluated": plan.candidates_evaluated,
                                                "used_backend": plan.used_backend,
                                                "move_instructions": move_dicts,
                                                "equip_instructions": equip_dicts,
                                            },
                                            client=client,
                                            scouted_opponents=last_scouted_opponents,
                                            candidate_mask_override=scout_res.candidate_opponents_mask,
                                        )

                                        # Now execute each planned swap & equip strictly through ClosedLoopGuiFsm!
                                        moves_ok = True
                                        for mv in plan.move_actions:
                                            if cur_obs.phase != "prep" or cur_obs.get_board_unit(mv.src_idx) is None:
                                                moves_ok = False
                                                break
                                            before_m = cur_obs
                                            ex_m = fsm.execute(mv, before_obs=before_m)
                                            cur_obs = fsm.last_observation or fsm.refresh_observation()
                                            cur_obs = AutoScoutMacro.merge_into_observation(cur_obs, scout_res)
                                            if ex_m.success:
                                                with self._lock:
                                                    self._total_swaps += 1
                                                hl, dt = _describe_action_zh(mv, before_m, cur_obs, meta, client.data)
                                                dt["from_online_search"] = True
                                                self._emit_event(
                                                    kind="action",
                                                    obs=cur_obs,
                                                    headline=f"[对位] {hl}",
                                                    detail=dt,
                                                    client=client,
                                                    scouted_opponents=last_scouted_opponents,
                                                    candidate_mask_override=scout_res.candidate_opponents_mask,
                                                )
                                            else:
                                                moves_ok = False
                                                break

                                        if moves_ok:
                                            for eq in plan.equip_actions:
                                                if (
                                                    cur_obs.phase != "prep"
                                                    or cur_obs.get_item_slot(eq.item_slot) is None
                                                    or cur_obs.get_board_unit(eq.dst_idx) is None
                                                ):
                                                    continue
                                                before_e = cur_obs
                                                ex_e = fsm.execute(eq, before_obs=before_e)
                                                cur_obs = fsm.last_observation or fsm.refresh_observation()
                                                cur_obs = AutoScoutMacro.merge_into_observation(cur_obs, scout_res)
                                                if ex_e.success:
                                                    with self._lock:
                                                        self._total_equips += 1
                                                    hl, dt = _describe_action_zh(eq, before_e, cur_obs, meta, client.data)
                                                    dt["from_online_search"] = True
                                                    self._emit_event(
                                                        kind="action",
                                                        obs=cur_obs,
                                                        headline=f"[对位装备] {hl}",
                                                        detail=dt,
                                                        client=client,
                                                        scouted_opponents=last_scouted_opponents,
                                                        candidate_mask_override=scout_res.candidate_opponents_mask,
                                                    )

                            # Synthesize authentic `tft_py` PvE skirmish replay BEFORE EndPrep advances PvE round
                            pve_replay_pair: tuple[str, dict[str, Any]] | None = None
                            if prep_round_spec.kind == "Pve":
                                pve_seed = (self.seed * 131 + prep_stage * 1009 + cur_obs.round_num * 37) & 0x7FFF_FFFF
                                pve_replay_pair = _synthesize_pve_replay_json(
                                    client,
                                    stage=prep_stage,
                                    stage_round=prep_stage_round,
                                    seed=pve_seed,
                                )

                            last_prep_obs = cur_obs
                            hp_before_combat = int(cur_obs.hp)
                            exec_res = fsm.execute(action, before_obs=cur_obs)
                            after_obs = fsm.last_observation or fsm.refresh_observation()
                            if not exec_res.success:
                                if dual_agent is not None:
                                    dual_agent.notify_action_failed(action)
                                elif bot is not None:
                                    bot.notify_action_failed(action)
                                cur_obs = fsm.refresh_observation()
                                continue

                            # Emit PvE combat_start + combat_end so every PvE round plays live on canvas!
                            if pve_replay_pair is not None:
                                pve_json, pve_info = pve_replay_pair
                                c_idx = self._store_combat_replay(pve_json)
                                pve_surv = pve_info["surviving_non_summon_count"]
                                pve_detail = {
                                    "combat_idx": c_idx,
                                    "opponent_seat": None,
                                    "opponent_name": pve_info["opponent_name"],
                                    "is_pve": True,
                                    "is_ghost": False,
                                    "winner": pve_info["winner"],
                                    "hp_delta": 0,
                                    "blue_survivors": int(pve_surv[0]),
                                    "red_survivors": int(pve_surv[1]),
                                    "duration_sec": round(float(pve_info["duration_sec"]), 2),
                                }
                                self._emit_event(
                                    kind="combat_start",
                                    obs=last_prep_obs,
                                    headline=f"{prep_stage_round} 野怪战斗开始: 迎战 {pve_info['opponent_name']}",
                                    detail=pve_detail,
                                    client=client,
                                    scouted_opponents=last_scouted_opponents,
                                    stage_round_override=prep_stage_round,
                                    stage_override=prep_stage,
                                    round_num_override=prep_round_num,
                                    phase_override="combat",
                                )
                                self._emit_event(
                                    kind="combat_end",
                                    obs=after_obs,
                                    headline=f"{prep_stage_round} 击败 {pve_info['opponent_name']}! 战利品法球已掉落",
                                    detail=pve_detail,
                                    client=client,
                                    scouted_opponents=last_scouted_opponents,
                                    stage_round_override=prep_stage_round,
                                    stage_override=prep_stage,
                                    round_num_override=prep_round_num,
                                    phase_override="combat",
                                )
                                cur_obs = after_obs
                                break

                            cur_obs = after_obs
                            break

                        # Normal prep action (modal pick, orb collect, buy, xp, roll, move, item, sell)
                        before_act = cur_obs
                        exec_res = fsm.execute(action, before_obs=before_act)
                        after_obs = fsm.last_observation or fsm.refresh_observation()
                        _audit_obs(after_obs)
                        if exec_res.success:
                            hl, dt = _describe_action_zh(action, before_act, after_obs, meta, client.data)
                            dt["verified"] = exec_res.readback_verified
                            dt["attempts"] = exec_res.attempts
                            act_extra: dict[str, Any] | None = None
                            if neural_dec is not None:
                                n_payload = _neural_action_payload(self.model_id, neural_dec)
                                reason_zh = _build_neural_reason_zh(self.model_id, action, neural_dec)
                                dt["neural"] = n_payload
                                dt["reason"] = reason_zh
                                act_extra = {"neural": n_payload, "reason": reason_zh}
                            self._emit_event(
                                kind="action",
                                obs=after_obs,
                                headline=hl,
                                detail=dt,
                                client=client,
                                scouted_opponents=last_scouted_opponents,
                                extra_fields=act_extra,
                            )
                        else:
                            if dual_agent is not None:
                                dual_agent.notify_action_failed(action)
                            elif bot is not None:
                                bot.notify_action_failed(action)
                        cur_obs = after_obs

                    # -------------------------------------------------------
                    # Phase 3: PvP Combat (Authentic `tft-sim-core` Replay!)
                    # -------------------------------------------------------
                    if cur_obs.phase == "combat":
                        cs = client._combat_state
                        gt_meta = client.get_last_combat_ground_truth_meta() or {}
                        opp_seat = gt_meta.get("opponent_seat")
                        is_ghost = bool(gt_meta.get("is_ghost", False))
                        winner = str(gt_meta.get("winner", "Draw"))
                        surv = gt_meta.get("surviving_non_summon_count", [0, 0])
                        dur_sec = float(gt_meta.get("duration_sec", 0.0))
                        combat_seed = int(gt_meta.get("combat_seed", self.seed))

                        # Extract exact canonical `ReplayRecording` JSON produced by Rust `tft_py`!
                        if cs is not None and cs.replay_dict:
                            replay_str = json.dumps(cs.replay_dict, separators=(",", ":"))
                        elif cs is not None and cs.matchup_dict and cs.matchup_dict["blue"]["units"] and cs.matchup_dict["red"]["units"]:
                            compiled = tft_py.compile_matchup_json(
                                str(self.data_dir), json.dumps(cs.matchup_dict)
                            )
                            replay_str = compiled.replay_json(seed=combat_seed)
                        else:
                            replay_str = _build_empty_replay_json(
                                stage=prep_stage,
                                seed=combat_seed,
                                winner=winner,
                                surv=(int(surv[0]), int(surv[1])),
                            )

                        combat_idx = self._store_combat_replay(replay_str)
                        opp_label = (
                            f"{_seat_name(int(opp_seat))}{' (镜像)' if is_ghost else ''}"
                            if isinstance(opp_seat, int)
                            else "对手"
                        )

                        # Update MatchmakingTracker from real opponent faced
                        alive_now = [0] + [o.seat_idx for o in cur_obs.opponents if o.alive]
                        if isinstance(opp_seat, int):
                            mm_tracker.record_opponent_faced(opp_seat, alive_seats=alive_now)

                        # Advance VirtualTftClient combat cleanly to obtain exact post-combat HP delta
                        for _ in range(120):
                            cfr = parser.parse_combat_frame(client.capture())
                            if cfr.winner is not None and not cfr.active:
                                break
                        client.click(960, 540, button="left")
                        post_obs = fsm.refresh_observation()

                        hp_delta = int(post_obs.hp) - hp_before_combat
                        with self._lock:
                            self._pvp_total += 1
                            if winner == "Blue":
                                self._pvp_wins += 1
                            if prep_stage >= 4:
                                self._stage4_plus_total += 1
                                if winner == "Blue":
                                    self._stage4_plus_wins += 1

                        c_detail = {
                            "combat_idx": combat_idx,
                            "opponent_seat": int(opp_seat) if isinstance(opp_seat, int) else None,
                            "opponent_name": opp_label,
                            "is_pve": False,
                            "is_ghost": is_ghost,
                            "winner": winner,
                            "hp_delta": hp_delta,
                            "blue_survivors": int(surv[0]),
                            "red_survivors": int(surv[1]),
                            "duration_sec": round(dur_sec, 2),
                        }

                        self._emit_event(
                            kind="combat_start",
                            obs=cur_obs,
                            headline=f"{prep_stage_round} 战斗开始! 迎战 {opp_label}",
                            detail=c_detail,
                            client=client,
                            scouted_opponents=last_scouted_opponents,
                            stage_round_override=prep_stage_round,
                            stage_override=prep_stage,
                            round_num_override=prep_round_num,
                            phase_override="combat",
                        )

                        if winner == "Blue":
                            end_hl = f"{prep_stage_round} 战斗胜利! 击败 {opp_label} (存活 {int(surv[0])} 弈子, {dur_sec:.1f}s)"
                        elif winner == "Red":
                            end_hl = f"{prep_stage_round} 战斗惜败 {opp_label} ({hp_delta}血, 剩余 {post_obs.hp} HP)"
                        else:
                            end_hl = f"{prep_stage_round} 战斗平局 vs {opp_label} ({hp_delta}血)"

                        self._emit_event(
                            kind="combat_end",
                            obs=post_obs,
                            headline=end_hl,
                            detail=c_detail,
                            client=client,
                            scouted_opponents=last_scouted_opponents,
                            stage_round_override=prep_stage_round,
                            stage_override=prep_stage,
                            round_num_override=prep_round_num,
                            phase_override="combat",
                        )
                    continue

                # Safety fallback if directly in combat on outer iteration
                if obs.phase == "combat":
                    for _ in range(120):
                        cfr = parser.parse_combat_frame(client.capture())
                        if cfr.winner is not None and not cfr.active:
                            break
                    client.click(960, 540, button="left")

        except Exception as exc:
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
        finally:
            if client is not None:
                client.close()
            with self._lock:
                self._running = False
                self._finished = True
                self._finished_at = time.monotonic()


class SpectatorSessionManager:
    """Thread-safe LRU session manager (keeps up to `max_sessions` recent games in RAM)."""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_S19_DATA_DIR,
        max_sessions: int = 8,
        checkpoints_dir: str | Path = DEFAULT_CHECKPOINTS_DIR,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.checkpoints_dir = Path(checkpoints_dir).resolve()
        self.max_sessions = max(1, int(max_sessions))
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, SpectatorSession] = OrderedDict()

    def create_session(
        self,
        seed: int | None = None,
        use_online_search: bool = True,
        policy: str | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> SpectatorSession:
        eff_seed = int(seed) if seed is not None else random.randint(1, 999_999)
        sid = uuid.uuid4().hex[:12]
        sess = SpectatorSession(
            session_id=sid,
            seed=eff_seed,
            use_online_search=bool(use_online_search),
            data_dir=self.data_dir,
            policy=policy,
            checkpoint_path=checkpoint_path,
            checkpoints_dir=self.checkpoints_dir,
        )
        with self._lock:
            self._sessions[sid] = sess
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        sess.start()
        return sess

    def get_session(self, session_id: str) -> SpectatorSession | None:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is not None:
                self._sessions.move_to_end(session_id)
            return sess

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            sessions = list(self._sessions.values())
        return [s.status_dict() for s in sessions]


__all__ = [
    "DEFAULT_CHECKPOINTS_DIR",
    "DEFAULT_S19_DATA_DIR",
    "PORTRAITS_DIR",
    "SpectatorSession",
    "SpectatorSessionManager",
    "discover_spectator_policies",
    "get_cached_encoder",
    "get_cached_neural_policy",
    "get_cached_search_adapter",
    "load_spectator_metadata",
    "resolve_policy_spec",
    "warm_default_neural_policy",
]
