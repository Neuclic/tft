"""Full-Scale (>18M Parameter) PyTorch GPU Entity Transformer Policy for AutoTFT.

Implements a genuine ~29.05M-parameter (v2 default; ~28.45M legacy v1 compatible), season-agnostic,
G2 Contract v1 locked PyTorch GPU policy & multi-head critic (`GpuEntityTransformerNet` &
`GpuEntityTransformerPolicy`) designed for NVIDIA RTX 5080 (Blackwell `sm_120`, BF16 AMP + TF32 + SDPA):

Architecture Highlights (~29.05M trainable params at v2 default config, strictly > 18M):
1. **Per-Token-Group Input Encoders + Multi-Frequency Fourier IDs + In-Graph Relational Features**:
   - Strictly consumes locked G2 Contract v1 `[75, 32]` float32 tokens + `[2040]` binary mask
     with zero contract changes and 100% season-agnostic CardsFormer transferability.
   - Computes exact in-graph deterministic relational features directly from `[75, 32]`:
     board duplicate flags (`|c_i - c_j| < 0.004`), owned copy counts, 2-star/3-star upgrade
     readiness, and active-trait overlap / next-breakpoint activation flags.
   - Multi-frequency Fourier encoding (`sin/cos(2^k * pi * v)`, `k = 0..6`) over normalized
     champion/trait/item/augment IDs for sharp attention equality detection.
   - Dedicated vectorized 11-group input projections (`Global`, `Board`, `Bench`, `Shop`,
     `Modal`, `Item`, `Opponent`, `PoolBelief`, `Orb`, `Augment`, `Trait`) + input `LayerNorm`
     + CardsFormer stat-column `[11..27]` scaling support.
   - Learned 2D staggered hex spatial embeddings (`hex_2d_emb[28]`, `hex_row_emb[4]`,
     `hex_col_emb[7]`, `bench_pos_emb[9]`) + geometric 2D hex coordinate projection +
     occupied/empty unit-slot embeddings.
2. **Deep Pre-RMSNorm + QK-Norm Transformer Encoder with Key-Padding Mask**:
   - Masks empty padding tokens (`obs[:, :, 1] <= 0.5`, keeping Token `0` Global always active)
     inside Multi-Head Self-Attention (`F.scaled_dot_product_attention`), Spatial Unit
     Cross-Attention, and Global Attention Pooling.
   - Default: `d_model=512, n_heads=8, n_layers=8, ffn_dim=1280, ffn_type="swiglu"`
     (also supports `ffn_type="gelu"` e.g. `ffn_dim=2048`).
3. **Spatial 37-Slot Unit Cross-Attention Fusion & Module B Micro Representation Upgrades**:
   - Scatters occupied board units into their exact Blue hex slots (`0..27`) and bench units
     into (`28..36`), adds 2D hex spatial + occupied/empty embeddings, and cross-attends all
     37 unified unit slots against active contextual tokens.
   - **RecipeLookaheadModule** (`use_recipe_lookahead=True`): season-agnostic 1-step component
     craft lookahead & 2-step bench-pair role-fit lookahead over static datapack item/recipe
     tables (`MAX_ITEM_VOCAB=256`), enriching `item_tokens` and adding pairwise `[B, 15, 37]`
     item-destination logit bias.
   - **ScoutPositioningModule** (`use_scout_positioning=True`, `scout_attn_dim=256`): opponent
     scout geometric threat encoder (mirrored carry/tank columns), QK-norm masked scout cross-
     attention into `move_unit_slots`, and dynamic Role x Destination-Zone x Candidate-Scout-Side
     factored pairwise `[B, 37, 37]` move-destination logit bias.
4. **Full 2-Step Autoregressive Factored Pointer Action Heads & Exact Masking**:
   - Strictly enforces the locked `[2040]` G2 Contract v1 hierarchical legal action mask via
     conditional `-inf` masking in FP32, guaranteeing **0 illegal actions ever** across all
     10 action types and all `(arg0, arg1)` pairs.
   - Computes exact joint `log_prob(a_type, arg0, arg1)`, exact chain-rule conditional entropy
     `H(a_type) + E[H(arg0 | a_type)] + E[H(arg1 | a_type, arg0)]`, AND decoupled
     `type_entropy` + stop-grad `sub_entropy` + masked `type_logits`/`type_log_probs` for
     exact analytic BC-KL without `k3` variance spikes.
   - Includes a relative 2D hex spatial displacement MLP bias on `MoveOrSwapUnit` targets.
5. **Multi-Head Critic & Auxiliary Heads**:
   - `value` (expected LP / return, with distributional residual projection from placement probs),
   - `winrate_pred` (Top-4 / win probability in `[0, 1]`),
   - `placement_logits` (`[B, 8]` 8-way placement distribution logits).
6. **Drop-In API Parity & Fast Binary Checkpoints**:
   - Matches `autotft_rl.model.EntityTransformerPolicy` API (`select_action`,
     `select_action_batch`, `select_action_from_observation`, `evaluate_actions`,
     `bc_train_step`, `ppo_train_step`, `validate_contract`, `clone`, `hot_migrate_patch`,
     `save_checkpoint`, `load_checkpoint`, `latency_stats`, `param_count`, `summary`, etc.)
     plus GPU-native tensor entrypoints and `.pt` + `.meta.json` sidecar persistence.
"""

from __future__ import annotations

from array import array
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping, Optional, Sequence

from .model import (
    _BUILTIN_CONSUMABLE_IDS,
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
    ACTION_TOGGLE_SHOP_LOCK,
    BENCH_SLOTS,
    BLUE_BOARD_SLOTS,
    DEFAULT_LATENCY_BUDGET_MS,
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
    NUM_ACTION_TYPES,
    NUM_TOKENS,
    OBS_CONTRACT_VERSION,
    OBS_FLAT_LEN,
    SHOP_SLOTS,
    TOKEN_DIM,
    UNIT_SLOTS,
    ContractValidationError,
    LatencyTracker,
    action_tuple_to_gui_action,
    is_action_tuple_legal,
    resolve_contract_metadata,
    utc_now_iso,
)

try:
    import numpy as np  # type: ignore

    NUMPY_AVAILABLE: bool = True
except Exception:  # pragma: no cover
    np = None  # type: ignore
    NUMPY_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE: bool = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Locked G2 Token Layout & Scale Constants
# ---------------------------------------------------------------------------

MIN_FULL_SCALE_PARAMS: int = 18_000_001  # Strictly > AutoTavern's 18,000,000 params

TOK_GLOBAL: int = 0
TOK_BOARD_START: int = 1
TOK_BOARD_END: int = 13  # 12 board unit slots
TOK_BENCH_START: int = 13
TOK_BENCH_END: int = 22  # 9 bench unit slots
TOK_SHOP_START: int = 22
TOK_SHOP_END: int = 27  # 5 shop slots
TOK_MODAL_START: int = 27
TOK_MODAL_END: int = 31  # 4 modal slots
TOK_ITEM_START: int = 31
TOK_ITEM_END: int = 46  # 15 item inventory slots
TOK_OPP_START: int = 46
TOK_OPP_END: int = 53  # 7 opponent scouts
TOK_POOL_BELIEF: int = 53  # 1 pool belief token
TOK_ORB_START: int = 54
TOK_ORB_END: int = 62  # 8 loot orb slots
TOK_AUGMENT_START: int = 62
TOK_AUGMENT_END: int = 65  # 3 own augment slots
TOK_TRAIT_START: int = 65
TOK_TRAIT_END: int = 75  # 10 active trait slots

NUM_TOKEN_GROUPS: int = 11
BOARD_ROWS: int = 4
BOARD_COLS: int = 7
NUM_PLACEMENTS: int = 8
REL_FEAT_DIM: int = 8
FOURIER_ID_CHANNELS: int = 7
FOURIER_NUM_FREQS: int = 7
FOURIER_FEAT_DIM: int = FOURIER_ID_CHANNELS * FOURIER_NUM_FREQS * 2  # 98
ID_MATCH_EPS: float = 0.004

# Continuous stat feature columns [11..27] in unit/shop tokens (CardsFormer hot migration)
STAT_FEATURE_COL_START: int = 11
STAT_FEATURE_COL_END: int = 27

# Module B (Micro Representation Upgrade): Recipe Lookahead & Scout Positioning constants
MAX_ITEM_VOCAB: int = 256
ITEM_STAT_DIM: int = 16
NUM_ROLES: int = 6
RECIPE_PAIR_FEAT_DIM: int = 48
SCOUT_THREAT_DIM: int = 16

# Token index -> entity group id (0..10) matching Rust `public_view.rs::token_type_for_slot`
_TOKEN_GROUP_IDS: tuple[int, ...] = (
    (0,)  # 0: Global
    + (1,) * 12  # 1..13: Self Board
    + (2,) * 9  # 13..22: Self Bench
    + (3,) * 5  # 22..27: Shop
    + (4,) * 4  # 27..31: Modal Choices
    + (5,) * 15  # 31..46: Item Inventory
    + (6,) * 7  # 46..53: Opponent Scouts
    + (7,)  # 53: Shared Pool Beliefs
    + (8,) * 8  # 54..62: Loot Orbs
    + (9,) * 3  # 62..65: Own Augments
    + (10,) * 10  # 65..75: Active Traits
)
assert len(_TOKEN_GROUP_IDS) == NUM_TOKENS

_HAS_F_RMS_NORM: bool = bool(TORCH_AVAILABLE and hasattr(F, "rms_norm"))


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch (`torch`) is required for `GpuEntityTransformerPolicy`. "
            "Run inside `E:\\TFT\\.venv\\Scripts\\python.exe` with CUDA PyTorch installed."
        )


def validate_full_scale_param_count(
    param_count: int,
    min_param_count: int = MIN_FULL_SCALE_PARAMS,
) -> int:
    """Enforces the strict full-scale parameter floor (`> 18,000,000` trainable params)."""
    n = int(param_count)
    floor = int(min_param_count)
    if n < floor:
        raise ValueError(
            f"Trainable parameter count {n:,} is below required floor {floor:,} "
            f"(must strictly exceed AutoTavern's 18M baseline)."
        )
    return n


def meta_sidecar_path(checkpoint_path: str | Path) -> Path:
    """Returns the canonical compact `.meta.json` sidecar path for a `.pt` checkpoint."""
    p = Path(checkpoint_path)
    name = p.name
    if name.endswith(".meta.json"):
        return p
    if name.endswith(".pt"):
        return p.with_name(name[:-3] + ".meta.json")
    return p.with_name(name + ".meta.json")


def _resolve_device(device_spec: str) -> "torch.device":
    _require_torch()
    spec = str(device_spec).strip().lower()
    if spec in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {device_spec!r}, but torch.cuda.is_available() is False.")
    return dev


def _resolve_amp_dtype(dtype_name: str, device: "torch.device", use_amp: bool) -> tuple[bool, "torch.dtype"]:
    _require_torch()
    if not use_amp:
        return False, torch.float32
    name = str(dtype_name).strip().lower()
    if name in ("float32", "fp32", "none"):
        return False, torch.float32
    if device.type == "cuda":
        if name in ("bfloat16", "bf16"):
            if torch.cuda.is_bf16_supported():
                return True, torch.bfloat16
            return True, torch.float16
        if name in ("float16", "fp16"):
            return True, torch.float16
    return False, torch.float32


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class GpuEntityTransformerConfig:
    """Architecture, optimization, precision, and G2 contract config for `GpuEntityTransformerPolicy`.

    Default hyperparameters (`d_model=512, n_heads=8, n_layers=8, ffn_dim=1280,
    ffn_type="swiglu", ptr_dim=128, use_recipe_lookahead=True, use_scout_positioning=True,
    scout_attn_dim=256`) produce **~29.05M** active trainable parameters (legacy v1 without
    Module B produces **28,448,878** params; both strictly > AutoTavern's 18M), with all core
    linear projections aligned to multiples of 64/128 for RTX 5080 Blackwell Tensor Cores.
    """

    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 8
    ffn_dim: int = 1280
    ffn_type: str = "swiglu"  # "swiglu" | "gelu"
    ptr_dim: int = 128
    dropout: float = 0.0
    qk_norm: bool = True
    use_spatial_cross_attn: bool = True
    use_key_padding_mask: bool = True
    use_fourier_ids: bool = True
    use_relational_features: bool = True
    use_recipe_lookahead: bool = True
    use_scout_positioning: bool = True
    scout_attn_dim: int = 256
    seed: int = 2026
    lr: float = 3e-4
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-5
    device: str = "auto"
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    allow_tf32: bool = True
    use_cuda_graph: bool = True
    min_param_count: int = MIN_FULL_SCALE_PARAMS
    enforce_min_params: bool = True
    vocab_hash: str = ""
    patch: str = "19.1b"
    model_id: str = "TFT-GPU-28M"
    parent_id: Optional[str] = None
    latency_budget_ms: float = DEFAULT_LATENCY_BUDGET_MS

    def validate(self) -> None:
        if self.d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {self.d_model}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be > 0, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.ffn_dim <= 0:
            raise ValueError(f"ffn_dim must be > 0, got {self.ffn_dim}")
        if str(self.ffn_type).lower() not in ("swiglu", "gelu"):
            raise ValueError(f"ffn_type must be 'swiglu' or 'gelu', got {self.ffn_type!r}")
        if self.ptr_dim <= 0:
            raise ValueError(f"ptr_dim must be > 0, got {self.ptr_dim}")
        if self.scout_attn_dim <= 0:
            raise ValueError(f"scout_attn_dim must be > 0, got {self.scout_attn_dim}")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if not math.isfinite(self.lr) or self.lr < 0.0:
            raise ValueError(f"lr must be finite and >= 0, got {self.lr}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay}")
        if len(self.betas) != 2 or not (0.0 <= self.betas[0] < 1.0 and 0.0 <= self.betas[1] < 1.0):
            raise ValueError(f"betas must be a 2-tuple in [0, 1), got {self.betas!r}")
        if str(self.amp_dtype).lower() not in ("bfloat16", "bf16", "float16", "fp16", "float32", "fp32", "none"):
            raise ValueError(f"unsupported amp_dtype {self.amp_dtype!r}")
        if self.enforce_min_params and self.min_param_count < MIN_FULL_SCALE_PARAMS:
            raise ValueError(
                f"When enforce_min_params=True, min_param_count ({self.min_param_count:,}) "
                f"must be >= {MIN_FULL_SCALE_PARAMS:,}."
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["betas"] = [float(self.betas[0]), float(self.betas[1])]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GpuEntityTransformerConfig":
        raw_betas = data.get("betas", (0.9, 0.999))
        betas = (float(raw_betas[0]), float(raw_betas[1]))
        return cls(
            d_model=int(data.get("d_model", 512)),
            n_heads=int(data.get("n_heads", 8)),
            n_layers=int(data.get("n_layers", 8)),
            ffn_dim=int(data.get("ffn_dim", 1280)),
            ffn_type=str(data.get("ffn_type", "swiglu")).lower(),
            ptr_dim=int(data.get("ptr_dim", 128)),
            dropout=float(data.get("dropout", 0.0)),
            qk_norm=bool(data.get("qk_norm", True)),
            use_spatial_cross_attn=bool(data.get("use_spatial_cross_attn", True)),
            use_key_padding_mask=bool(data.get("use_key_padding_mask", True)),
            use_fourier_ids=bool(data.get("use_fourier_ids", True)),
            use_relational_features=bool(data.get("use_relational_features", True)),
            use_recipe_lookahead=bool(data.get("use_recipe_lookahead", True)),
            use_scout_positioning=bool(data.get("use_scout_positioning", True)),
            scout_attn_dim=int(data.get("scout_attn_dim", 256)),
            seed=int(data.get("seed", 2026)),
            lr=float(data.get("lr", 3e-4)),
            weight_decay=float(data.get("weight_decay", 1e-4)),
            betas=betas,
            adam_eps=float(data.get("adam_eps", 1e-5)),
            device=str(data.get("device", "auto")),
            use_amp=bool(data.get("use_amp", True)),
            amp_dtype=str(data.get("amp_dtype", "bfloat16")),
            allow_tf32=bool(data.get("allow_tf32", True)),
            use_cuda_graph=bool(data.get("use_cuda_graph", True)),
            min_param_count=int(data.get("min_param_count", MIN_FULL_SCALE_PARAMS)),
            enforce_min_params=bool(data.get("enforce_min_params", True)),
            vocab_hash=str(data.get("vocab_hash", "")),
            patch=str(data.get("patch", "19.1b")),
            model_id=str(data.get("model_id", "TFT-GPU-28M")),
            parent_id=data.get("parent_id"),
            latency_budget_ms=float(data.get("latency_budget_ms", DEFAULT_LATENCY_BUDGET_MS)),
        )


# ---------------------------------------------------------------------------
# Fast Buffer / Tensor Conversion Helpers
# ---------------------------------------------------------------------------


def _obs_to_tensor(obs: Any, batch_size: Optional[int], device: "torch.device") -> "torch.Tensor":
    """Converts `[75, 32]`, `[2400]`, `[B, 75, 32]`, `[B, 2400]`, or flat buffers into `[B, 75, 32]` float32."""
    _require_torch()
    if isinstance(obs, torch.Tensor):
        t = obs
        if t.dtype != torch.float32:
            t = t.to(dtype=torch.float32)
        if batch_size is None:
            if t.ndim == 2 and t.shape == (NUM_TOKENS, TOKEN_DIM):
                t = t.unsqueeze(0)
            elif t.ndim == 1 and t.numel() == OBS_FLAT_LEN:
                t = t.view(1, NUM_TOKENS, TOKEN_DIM)
            elif t.ndim == 3 and t.shape[1:] == (NUM_TOKENS, TOKEN_DIM):
                pass
            elif t.ndim == 2 and t.shape[1] == OBS_FLAT_LEN:
                t = t.view(t.shape[0], NUM_TOKENS, TOKEN_DIM)
            else:
                raise ValueError(f"Unsupported obs tensor shape: {tuple(t.shape)}")
        else:
            expected = int(batch_size) * OBS_FLAT_LEN
            if t.numel() != expected:
                raise ValueError(
                    f"obs numel {t.numel()} != batch_size ({batch_size}) * {OBS_FLAT_LEN}"
                )
            t = t.reshape(int(batch_size), NUM_TOKENS, TOKEN_DIM)
        if t.device != device:
            t = t.to(device=device, non_blocking=(device.type == "cuda"))
        return t.contiguous()

    if NUMPY_AVAILABLE:
        if isinstance(obs, np.ndarray):
            arr = np.ascontiguousarray(obs, dtype=np.float32)
        elif isinstance(obs, (bytes, bytearray, memoryview, array)):
            mv = memoryview(obs)
            arr = np.frombuffer(mv.cast("B"), dtype=np.float32)
            if not arr.flags.writeable:
                arr = arr.copy()
        else:
            arr = np.asarray(obs, dtype=np.float32)
        b = int(batch_size) if batch_size is not None else (
            1 if arr.size == OBS_FLAT_LEN else arr.size // OBS_FLAT_LEN
        )
        if arr.size != b * OBS_FLAT_LEN:
            raise ValueError(
                f"obs length {arr.size} != expected {b * OBS_FLAT_LEN} (batch_size={b})"
            )
        t = torch.from_numpy(arr.reshape(b, NUM_TOKENS, TOKEN_DIM))
        if device.type == "cuda":
            t = t.to(device=device, non_blocking=True)
        return t

    if isinstance(obs, (bytes, bytearray, memoryview)):
        fa = array("f")
        fa.frombytes(memoryview(obs).tobytes())
        flat = list(fa)
    elif isinstance(obs, array):
        flat = list(obs)
    else:
        flat = [float(x) for x in obs]
    b = int(batch_size) if batch_size is not None else max(1, len(flat) // OBS_FLAT_LEN)
    if len(flat) != b * OBS_FLAT_LEN:
        raise ValueError(f"obs length {len(flat)} != expected {b * OBS_FLAT_LEN}")
    return torch.tensor(flat, dtype=torch.float32, device=device).view(b, NUM_TOKENS, TOKEN_DIM)


def _mask_to_tensor(mask: Any, batch_size: Optional[int], device: "torch.device") -> "torch.Tensor":
    """Converts `[2040]`, `[B, 2040]`, or flat uint8/bool buffers into `[B, 2040]` bool on `device`."""
    _require_torch()
    if isinstance(mask, torch.Tensor):
        t = mask
        b = int(batch_size) if batch_size is not None else (
            1 if t.numel() == ACTION_MASK_LEN else t.numel() // ACTION_MASK_LEN
        )
        if t.numel() != b * ACTION_MASK_LEN:
            raise ValueError(
                f"mask numel {t.numel()} != batch_size ({b}) * {ACTION_MASK_LEN}"
            )
        t = (t != 0) if t.dtype != torch.bool else t
        t = t.reshape(b, ACTION_MASK_LEN)
        if t.device != device:
            t = t.to(device=device, non_blocking=(device.type == "cuda"))
        return t.contiguous()

    if NUMPY_AVAILABLE:
        if isinstance(mask, np.ndarray):
            arr = np.ascontiguousarray(mask != 0, dtype=np.bool_)
        elif isinstance(mask, (bytes, bytearray, memoryview)):
            mv = memoryview(mask)
            arr = np.frombuffer(mv.cast("B"), dtype=np.uint8) != 0
        else:
            arr = np.asarray(mask, dtype=np.uint8) != 0
        b = int(batch_size) if batch_size is not None else (
            1 if arr.size == ACTION_MASK_LEN else arr.size // ACTION_MASK_LEN
        )
        if arr.size != b * ACTION_MASK_LEN:
            raise ValueError(
                f"mask length {arr.size} != expected {b * ACTION_MASK_LEN} (batch_size={b})"
            )
        t = torch.from_numpy(np.ascontiguousarray(arr.reshape(b, ACTION_MASK_LEN)))
        if device.type == "cuda":
            t = t.to(device=device, non_blocking=True)
        return t

    if isinstance(mask, (bytes, bytearray, memoryview)):
        flat = [b != 0 for b in memoryview(mask).tobytes()]
    else:
        flat = [int(x) != 0 for x in mask]
    b = int(batch_size) if batch_size is not None else max(1, len(flat) // ACTION_MASK_LEN)
    if len(flat) != b * ACTION_MASK_LEN:
        raise ValueError(f"mask length {len(flat)} != expected {b * ACTION_MASK_LEN}")
    return torch.tensor(flat, dtype=torch.bool, device=device).view(b, ACTION_MASK_LEN)


def _actions_to_tensor(actions: Any, device: "torch.device") -> "torch.Tensor":
    """Converts `Sequence[tuple[int, int, int]]`, ndarray, or Tensor into `[B, 3]` int64 on `device`."""
    _require_torch()
    if isinstance(actions, torch.Tensor):
        if actions.ndim != 2 or actions.shape[1] != 3:
            raise ValueError(f"actions tensor must have shape [B, 3], got {tuple(actions.shape)}")
        return actions.to(device=device, dtype=torch.long, non_blocking=(device.type == "cuda"))
    if NUMPY_AVAILABLE and isinstance(actions, np.ndarray):
        arr = np.ascontiguousarray(actions, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"actions ndarray must have shape [B, 3], got {arr.shape}")
        return torch.from_numpy(arr).to(device=device, non_blocking=(device.type == "cuda"))
    rows = [(int(a[0]), int(a[1]), int(a[2])) for a in actions]
    if not rows:
        return torch.empty((0, 3), dtype=torch.long, device=device)
    return torch.tensor(rows, dtype=torch.long, device=device)


def _float_vec_to_tensor(
    values: Any,
    batch_size: int,
    name: str,
    device: "torch.device",
) -> "torch.Tensor":
    _require_torch()
    if isinstance(values, torch.Tensor):
        t = values.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda")).reshape(-1)
    elif NUMPY_AVAILABLE and isinstance(values, np.ndarray):
        arr = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
        t = torch.from_numpy(arr).to(device=device, non_blocking=(device.type == "cuda"))
    else:
        t = torch.tensor([float(x) for x in values], dtype=torch.float32, device=device)
    if t.numel() != batch_size:
        raise ValueError(f"{name} length {t.numel()} != batch_size {batch_size}")
    return t


def _long_vec_to_tensor(
    values: Any,
    batch_size: int,
    name: str,
    device: "torch.device",
) -> "torch.Tensor":
    _require_torch()
    if isinstance(values, torch.Tensor):
        t = values.to(device=device, dtype=torch.long, non_blocking=(device.type == "cuda")).reshape(-1)
    elif NUMPY_AVAILABLE and isinstance(values, np.ndarray):
        arr = np.ascontiguousarray(values, dtype=np.int64).reshape(-1)
        t = torch.from_numpy(arr).to(device=device, non_blocking=(device.type == "cuda"))
    else:
        t = torch.tensor([int(x) for x in values], dtype=torch.long, device=device)
    if t.numel() != batch_size:
        raise ValueError(f"{name} length {t.numel()} != batch_size {batch_size}")
    return t


# ---------------------------------------------------------------------------
# Hierarchical G2 Masking & Exact Distribution Math (FP32)
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    @dataclass
    class EffectiveMaskTensors:
        types: torch.Tensor  # [B, 10] bool
        buy_shop: torch.Tensor  # [B, 5] bool
        pick_modal: torch.Tensor  # [B, 4] bool
        sell_slot: torch.Tensor  # [B, 37] bool
        move_src: torch.Tensor  # [B, 37] bool
        move_dst: torch.Tensor  # [B, 37, 37] bool
        item_src: torch.Tensor  # [B, 15] bool
        item_dst: torch.Tensor  # [B, 15, 37] bool
        collect_orb: torch.Tensor  # [B, 8] bool

    def build_effective_mask_tensors(mask_bool: torch.Tensor) -> EffectiveMaskTensors:
        """Builds hierarchically consistent G2 Contract v1 legal masks matching Rust `build_effective_mask`.

        Ensures:
        - `move_src[s]` is True iff raw `move_src[s]` AND `move_dst[s, :].any()`
        - `item_src[i]` is True iff raw `item_src[i]` AND `item_dst[i, :].any()`
        - `types[t]` is True iff raw `types[t]` AND the required sub-mask has >= 1 legal choice.
        """
        b = mask_bool.shape[0]
        raw_types = mask_bool[:, MASK_ACTION_TYPE_OFFSET : MASK_ACTION_TYPE_OFFSET + NUM_ACTION_TYPES]
        buy_shop = mask_bool[:, MASK_BUY_SHOP_OFFSET : MASK_BUY_SHOP_OFFSET + SHOP_SLOTS]
        pick_modal = mask_bool[:, MASK_PICK_MODAL_OFFSET : MASK_PICK_MODAL_OFFSET + MODAL_SLOTS]
        sell_slot = mask_bool[:, MASK_SELL_SLOT_OFFSET : MASK_SELL_SLOT_OFFSET + UNIT_SLOTS]
        raw_move_src = mask_bool[:, MASK_MOVE_SRC_OFFSET : MASK_MOVE_SRC_OFFSET + UNIT_SLOTS]
        move_dst = mask_bool[
            :, MASK_MOVE_DST_OFFSET : MASK_MOVE_DST_OFFSET + UNIT_SLOTS * UNIT_SLOTS
        ].view(b, UNIT_SLOTS, UNIT_SLOTS)
        raw_item_src = mask_bool[:, MASK_ITEM_SRC_OFFSET : MASK_ITEM_SRC_OFFSET + ITEM_SLOTS]
        item_dst = mask_bool[
            :, MASK_ITEM_DST_OFFSET : MASK_ITEM_DST_OFFSET + ITEM_SLOTS * UNIT_SLOTS
        ].view(b, ITEM_SLOTS, UNIT_SLOTS)
        collect_orb = mask_bool[:, MASK_COLLECT_ORB_OFFSET : MASK_COLLECT_ORB_OFFSET + MAX_LOOT_ORBS]

        eff_move_src = raw_move_src & move_dst.any(dim=-1)
        eff_item_src = raw_item_src & item_dst.any(dim=-1)

        eff_types = torch.stack(
            [
                raw_types[:, ACTION_BUY_SHOP] & buy_shop.any(dim=-1),
                raw_types[:, ACTION_REFRESH_SHOP],
                raw_types[:, ACTION_BUY_XP],
                raw_types[:, ACTION_PICK_MODAL_CHOICE] & pick_modal.any(dim=-1),
                raw_types[:, ACTION_TOGGLE_SHOP_LOCK],
                raw_types[:, ACTION_SELL_SLOT] & sell_slot.any(dim=-1),
                raw_types[:, ACTION_MOVE_OR_SWAP_UNIT] & eff_move_src.any(dim=-1),
                raw_types[:, ACTION_APPLY_ITEM_OR_CONSUMABLE] & eff_item_src.any(dim=-1),
                raw_types[:, ACTION_COLLECT_LOOT_ORB] & collect_orb.any(dim=-1),
                raw_types[:, ACTION_END_PREP_PHASE],
            ],
            dim=-1,
        )
        return EffectiveMaskTensors(
            types=eff_types,
            buy_shop=buy_shop,
            pick_modal=pick_modal,
            sell_slot=sell_slot,
            move_src=eff_move_src,
            move_dst=move_dst,
            item_src=eff_item_src,
            item_dst=item_dst,
            collect_orb=collect_orb,
        )

    def _masked_dist_fp32(
        logits: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Exact FP32 conditional `-inf` masked distribution with NaN-free gradients.

        Returns `(probs, safe_log_probs, entropy, any_legal, eff_mask, masked_logits, log_probs_raw)`.
        """
        logits_f = logits.float()
        any_legal_keep = mask.any(dim=-1, keepdim=True)  # [..., 1]
        any_legal = any_legal_keep.squeeze(-1)  # [...]

        # Guarantee >= 1 unmasked entry per row for log_softmax stability (empty rows zeroed below)
        eff_mask = mask.clone()
        eff_mask[..., 0] = eff_mask[..., 0] | (~any_legal)

        masked_logits = logits_f.masked_fill(~eff_mask, float("-inf"))
        log_probs_raw = F.log_softmax(masked_logits, dim=-1)
        probs_raw = log_probs_raw.exp()

        valid_pos = eff_mask & any_legal_keep
        safe_log_probs = log_probs_raw.masked_fill(~valid_pos, 0.0)
        probs = probs_raw.masked_fill(~valid_pos, 0.0)
        entropy = (-(probs * safe_log_probs).sum(dim=-1)).clamp_min(0.0)
        return probs, safe_log_probs, entropy, any_legal, eff_mask, masked_logits, log_probs_raw

    def _sample_from_log_probs_cpu(
        lp_slice: Sequence[float],
        temperature: float,
        rng: random.Random,
    ) -> tuple[int, float]:
        """Exact temperature-scaled categorical sample from `-inf`-masked FP32 log-probs.

        Only finite entries (legally unmasked in `eff_mask`) can ever be selected.
        Returns `(chosen_idx, exact_unscaled_log_prob)`.
        """
        legal: list[tuple[int, float]] = [
            (idx, lp) for idx, lp in enumerate(lp_slice) if math.isfinite(lp)
        ]
        if not legal:
            return 0, 0.0
        if len(legal) == 1:
            return legal[0]
        temp = float(temperature) if (math.isfinite(temperature) and temperature > 1e-6) else 1.0
        inv_t = 1.0 / temp
        max_lp = max(lp for _, lp in legal)
        weights: list[float] = []
        total = 0.0
        for _, lp in legal:
            w = math.exp(max(-700.0, (lp - max_lp) * inv_t))
            weights.append(w)
            total += w
        if not math.isfinite(total) or total <= 0.0:
            return legal[rng.randrange(len(legal))]
        u = rng.random() * total
        acc = 0.0
        for (idx, lp), w in zip(legal, weights):
            acc += w
            if u <= acc:
                return idx, lp
        return legal[-1]

    def _sample_action_from_lpr2040_cpu(
        lpr2040: Sequence[float],
        any_type: bool,
        temperature: float,
        seed: int,
    ) -> tuple[tuple[int, int, int], float]:
        """Samples a 100%-legal `(a_type, arg0, arg1)` & exact joint log-prob from flat `[2040]` log_probs_raw."""
        if not any_type:
            return (ACTION_END_PREP_PHASE, 0, 0), 0.0
        rng = random.Random(int(seed))
        a_type, lp_t = _sample_from_log_probs_cpu(
            lpr2040[MASK_ACTION_TYPE_OFFSET : MASK_ACTION_TYPE_OFFSET + NUM_ACTION_TYPES],
            temperature,
            rng,
        )
        arg0 = 0
        arg1 = 0
        lp_0 = 0.0
        lp_1 = 0.0
        if a_type == ACTION_BUY_SHOP:
            arg0, lp_0 = _sample_from_log_probs_cpu(
                lpr2040[MASK_BUY_SHOP_OFFSET : MASK_BUY_SHOP_OFFSET + SHOP_SLOTS],
                temperature,
                rng,
            )
        elif a_type == ACTION_PICK_MODAL_CHOICE:
            arg0, lp_0 = _sample_from_log_probs_cpu(
                lpr2040[MASK_PICK_MODAL_OFFSET : MASK_PICK_MODAL_OFFSET + MODAL_SLOTS],
                temperature,
                rng,
            )
        elif a_type == ACTION_SELL_SLOT:
            arg0, lp_0 = _sample_from_log_probs_cpu(
                lpr2040[MASK_SELL_SLOT_OFFSET : MASK_SELL_SLOT_OFFSET + UNIT_SLOTS],
                temperature,
                rng,
            )
        elif a_type == ACTION_MOVE_OR_SWAP_UNIT:
            arg0, lp_0 = _sample_from_log_probs_cpu(
                lpr2040[MASK_MOVE_SRC_OFFSET : MASK_MOVE_SRC_OFFSET + UNIT_SLOTS],
                temperature,
                rng,
            )
            row_off = MASK_MOVE_DST_OFFSET + arg0 * UNIT_SLOTS
            arg1, lp_1 = _sample_from_log_probs_cpu(
                lpr2040[row_off : row_off + UNIT_SLOTS],
                temperature,
                rng,
            )
        elif a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE:
            arg0, lp_0 = _sample_from_log_probs_cpu(
                lpr2040[MASK_ITEM_SRC_OFFSET : MASK_ITEM_SRC_OFFSET + ITEM_SLOTS],
                temperature,
                rng,
            )
            row_off = MASK_ITEM_DST_OFFSET + arg0 * UNIT_SLOTS
            arg1, lp_1 = _sample_from_log_probs_cpu(
                lpr2040[row_off : row_off + UNIT_SLOTS],
                temperature,
                rng,
            )
        elif a_type == ACTION_COLLECT_LOOT_ORB:
            arg0, lp_0 = _sample_from_log_probs_cpu(
                lpr2040[MASK_COLLECT_ORB_OFFSET : MASK_COLLECT_ORB_OFFSET + MAX_LOOT_ORBS],
                temperature,
                rng,
            )
        return (int(a_type), int(arg0), int(arg1)), float(lp_t + lp_0 + lp_1)

    def _sample_from_masked_logits(
        masked_logits: torch.Tensor,
        eff_mask: torch.Tensor,
        *,
        deterministic: bool,
        temperature: float,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        """Selects an index guaranteed to satisfy `eff_mask[..., idx] == True`."""
        if deterministic:
            return masked_logits.argmax(dim=-1)

        temp = float(temperature) if (math.isfinite(temperature) and temperature > 1e-6) else 1.0
        scaled = masked_logits if abs(temp - 1.0) < 1e-6 else (masked_logits / temp)
        probs = F.softmax(scaled, dim=-1).masked_fill(~eff_mask, 0.0)

        row_sum = probs.sum(dim=-1, keepdim=True)
        bad_row = (~(row_sum > 0.0)) | (~torch.isfinite(probs).all(dim=-1, keepdim=True))
        uniform_legal = eff_mask.float()
        uniform_legal = uniform_legal / uniform_legal.sum(dim=-1, keepdim=True).clamp_min(1.0)
        probs_safe = torch.where(bad_row, uniform_legal, probs)
        return torch.multinomial(probs_safe, num_samples=1, generator=generator).squeeze(-1)

    # -----------------------------------------------------------------------
    # Core Neural Building Blocks
    # -----------------------------------------------------------------------

    class RMSNorm(nn.Module):
        """Root Mean Square Layer Normalization with FP32 variance accumulation."""

        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.dim = int(dim)
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(self.dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if _HAS_F_RMS_NORM:
                w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
                return F.rms_norm(x, (self.dim,), w, self.eps)
            x_f = x.float()
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x_f * inv_rms).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)

    def _build_hex_geometry_table() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precomputes 2D staggered hex coordinates `(hex_x, hex_y, is_frontline, is_corner)` for 28 Blue tiles."""
        coords: list[list[float]] = []
        rows: list[int] = []
        cols: list[int] = []
        for tid in range(BLUE_BOARD_SLOTS):
            r = tid // BOARD_COLS
            c = tid % BOARD_COLS
            hex_x = ((c + 0.5 * (r % 2)) / 6.5) * 2.0 - 1.0
            hex_y = (r / 3.0) * 2.0 - 1.0
            is_frontline = 1.0 if r == 0 else 0.0
            is_corner = 1.0 if (r in (0, 3) and c in (0, 6)) else 0.0
            coords.append([hex_x, hex_y, is_frontline, is_corner])
            rows.append(r)
            cols.append(c)
        return (
            torch.tensor(coords, dtype=torch.float32),
            torch.tensor(rows, dtype=torch.long),
            torch.tensor(cols, dtype=torch.long),
        )

    def _build_unit_pair_spatial_features() -> torch.Tensor:
        """Precomputes `[37, 37, 6]` relative spatial features for `(src_slot, dst_slot)` unit moves."""
        feats = torch.zeros(UNIT_SLOTS, UNIT_SLOTS, 6, dtype=torch.float32)
        for s in range(UNIT_SLOTS):
            s_bench = 1.0 if s >= BLUE_BOARD_SLOTS else 0.0
            if s < BLUE_BOARD_SLOTS:
                sr, sc = s // BOARD_COLS, s % BOARD_COLS
                sx = (sc + 0.5 * (sr % 2)) / 6.5
                sy = sr / 3.0
            else:
                sx = (s - BLUE_BOARD_SLOTS) / 8.0
                sy = 1.35
            for d in range(UNIT_SLOTS):
                d_bench = 1.0 if d >= BLUE_BOARD_SLOTS else 0.0
                if d < BLUE_BOARD_SLOTS:
                    dr, dc = d // BOARD_COLS, d % BOARD_COLS
                    dx = (dc + 0.5 * (dr % 2)) / 6.5
                    dy = dr / 3.0
                else:
                    dx = (d - BLUE_BOARD_SLOTS) / 8.0
                    dy = 1.35
                ddx = dx - sx
                ddy = dy - sy
                dist = math.hypot(ddx, ddy)
                feats[s, d, 0] = ddx
                feats[s, d, 1] = ddy
                feats[s, d, 2] = dist
                feats[s, d, 3] = s_bench
                feats[s, d, 4] = d_bench
                feats[s, d, 5] = 1.0 if (s_bench != d_bench) else 0.0
        return feats

    def _build_fourier_id_gather_tables() -> tuple[torch.Tensor, torch.Tensor]:
        """Precomputes `[75, 7]` column index & validity mask tables for scalar ID Fourier encoding.

        Maps every G2 Contract v1 token group (`public_view.rs`) to its exact normalized ID columns:
        - Board (`1..13`), Bench (`13..22`): `[champ=2, tr0=14, tr1=15, tr2=16, it0=8, it1=9, it2=10]`
        - Shop (`22..27`): `[champ=3, tr0=8, tr1=9, tr2=10]`
        - Modal (`27..31`): `[choice=4]`
        - Items (`31..46`): `[item=3]`
        - Opponents (`46..53`): `[carry=20, tr0=14, tr1=15, tr2=16, aug0=11, aug1=12, tank=24]`
        - Own Augments (`62..65`): `[aug=2]`
        - Active Traits (`65..75`): `[trait=2]`
        """
        cols = torch.zeros(NUM_TOKENS, FOURIER_ID_CHANNELS, dtype=torch.long)
        valid = torch.zeros(NUM_TOKENS, FOURIER_ID_CHANNELS, dtype=torch.bool)

        for t in range(TOK_BOARD_START, TOK_BENCH_END):
            cols[t] = torch.tensor([2, 14, 15, 16, 8, 9, 10], dtype=torch.long)
            valid[t] = True
        for t in range(TOK_SHOP_START, TOK_SHOP_END):
            cols[t, :4] = torch.tensor([3, 8, 9, 10], dtype=torch.long)
            valid[t, :4] = True
        for t in range(TOK_MODAL_START, TOK_MODAL_END):
            cols[t, 0] = 4
            valid[t, 0] = True
        for t in range(TOK_ITEM_START, TOK_ITEM_END):
            cols[t, 0] = 3
            valid[t, 0] = True
        for t in range(TOK_OPP_START, TOK_OPP_END):
            cols[t] = torch.tensor([20, 14, 15, 16, 11, 12, 24], dtype=torch.long)
            valid[t] = True
        for t in range(TOK_AUGMENT_START, TOK_AUGMENT_END):
            cols[t, 0] = 2
            valid[t, 0] = True
        for t in range(TOK_TRAIT_START, TOK_TRAIT_END):
            cols[t, 0] = 2
            valid[t, 0] = True
        return cols, valid

    def compute_relational_features(obs: torch.Tensor) -> torch.Tensor:
        """Computes exact deterministic relational features `[B, 75, 8]` purely from `[B, 75, 32]`.

        Zero G2 contract changes, 100% season-agnostic, directly exposing:
        - `[0]`: `is_dup_on_board` (Board: >1 same champ on board; Bench/Shop: champ already on board)
        - `[1]`: `same_champ_board_count / 4.0`
        - `[2]`: `owned_copies / 9.0` (1★=1, 2★=3, 3★=9 across non-summon board + bench)
        - `[3]`: `upgrade_ready` (Shop: completes 2★/3★; Board/Bench: >=2 same-star copies owned)
        - `[4]`: `active_trait_overlap_count / 3.0`
        - `[5]`: `max_active_trait_count / 12.0`
        - `[6]`: `activates_next_trait_tier` (`1.0` if any trait matches an active trait with deficit == 1)
        - `[7]`: `board_trait_synergy_units / 6.0`
        """
        b = obs.shape[0]
        device = obs.device
        obs_f = obs.float()

        b_pres = obs_f[:, TOK_BOARD_START:TOK_BOARD_END, 1] > 0.5  # [B, 12]
        b_code = obs_f[:, TOK_BOARD_START:TOK_BOARD_END, 2]
        b_valid = b_pres & (b_code > 1e-6) & (obs_f[:, TOK_BOARD_START:TOK_BOARD_END, 27] < 0.5)
        b_star = (obs_f[:, TOK_BOARD_START:TOK_BOARD_END, 4] * 3.0).round().clamp(1.0, 3.0)
        b_copies = torch.where(
            b_star >= 2.5,
            torch.full_like(b_star, 9.0),
            torch.where(b_star >= 1.5, torch.full_like(b_star, 3.0), torch.ones_like(b_star)),
        ) * b_valid.float()

        bn_pres = obs_f[:, TOK_BENCH_START:TOK_BENCH_END, 1] > 0.5  # [B, 9]
        bn_code = obs_f[:, TOK_BENCH_START:TOK_BENCH_END, 2]
        bn_valid = bn_pres & (bn_code > 1e-6) & (obs_f[:, TOK_BENCH_START:TOK_BENCH_END, 27] < 0.5)
        bn_star = (obs_f[:, TOK_BENCH_START:TOK_BENCH_END, 4] * 3.0).round().clamp(1.0, 3.0)
        bn_copies = torch.where(
            bn_star >= 2.5,
            torch.full_like(bn_star, 9.0),
            torch.where(bn_star >= 1.5, torch.full_like(bn_star, 3.0), torch.ones_like(bn_star)),
        ) * bn_valid.float()

        sh_pres = obs_f[:, TOK_SHOP_START:TOK_SHOP_END, 1] > 0.5  # [B, 5]
        sh_code = obs_f[:, TOK_SHOP_START:TOK_SHOP_END, 3]
        sh_valid = sh_pres & (sh_code > 1e-6)

        all26_code = torch.cat([b_code, bn_code, sh_code], dim=1)  # [B, 26]
        all26_valid = torch.cat([b_valid, bn_valid, sh_valid], dim=1)  # [B, 26]
        own21_code = torch.cat([b_code, bn_code], dim=1)  # [B, 21]
        own21_valid = torch.cat([b_valid, bn_valid], dim=1)  # [B, 21]
        own21_copies = torch.cat([b_copies, bn_copies], dim=1)  # [B, 21]

        eq_26_21 = (
            ((all26_code.unsqueeze(2) - own21_code.unsqueeze(1)).abs() < ID_MATCH_EPS)
            & all26_valid.unsqueeze(2)
            & own21_valid.unsqueeze(1)
        )  # [B, 26, 21]

        board_cnt_26 = eq_26_21[:, :, :12].float().sum(dim=-1)  # [B, 26]
        is_dup_board = (board_cnt_26[:, :12] > 1.5).float()
        is_dup_bench_shop = (board_cnt_26[:, 12:] > 0.5).float()
        dup_26 = torch.cat([is_dup_board, is_dup_bench_shop], dim=1)

        owned_26 = (eq_26_21.float() * own21_copies.unsqueeze(1)).sum(dim=-1)  # [B, 26]
        up_unit = (((owned_26[:, :21] % 3.0) >= 1.5) & (owned_26[:, :21] < 8.5) & own21_valid).float()
        sh_own = owned_26[:, 21:]
        up_shop = (
            (((sh_own >= 1.5) & (sh_own <= 2.5)) | ((sh_own >= 7.5) & (sh_own <= 8.5))) & sh_valid
        ).float()
        up_26 = torch.cat([up_unit, up_shop], dim=1)

        # Trait overlap against Active Traits (tok 65..75) and Board units (tok 1..13)
        b_tr = obs_f[:, TOK_BOARD_START:TOK_BOARD_END, 14:17]  # [B, 12, 3]
        bn_tr = obs_f[:, TOK_BENCH_START:TOK_BENCH_END, 14:17]  # [B, 9, 3]
        sh_tr = obs_f[:, TOK_SHOP_START:TOK_SHOP_END, 8:11]  # [B, 5, 3]
        unit_tr = torch.cat([b_tr, bn_tr, sh_tr], dim=1)  # [B, 26, 3]
        unit_pres = torch.cat([b_pres, bn_pres, sh_pres], dim=1)  # [B, 26]
        unit_tr_valid = unit_pres.unsqueeze(-1) & (unit_tr > 1e-6)  # [B, 26, 3]

        act_pres = obs_f[:, TOK_TRAIT_START:TOK_TRAIT_END, 1] > 0.5  # [B, 10]
        act_code = obs_f[:, TOK_TRAIT_START:TOK_TRAIT_END, 2]
        act_cnt = obs_f[:, TOK_TRAIT_START:TOK_TRAIT_END, 3]
        act_def = obs_f[:, TOK_TRAIT_START:TOK_TRAIT_END, 5]
        act_valid = act_pres & (act_code > 1e-6)
        act_one_away = act_valid & (act_def > 0.05) & (act_def < 0.15)

        tr_eq_act = (
            ((unit_tr.unsqueeze(-1) - act_code[:, None, None, :]).abs() < ID_MATCH_EPS)
            & unit_tr_valid.unsqueeze(-1)
            & act_valid[:, None, None, :]
        )
        tr_overlap_cnt = tr_eq_act.any(dim=-1).float().sum(dim=-1) / 3.0
        tr_max_cnt = (tr_eq_act.float() * act_cnt[:, None, None, :]).amax(dim=(-1, -2))
        tr_hits_bp = (tr_eq_act & act_one_away[:, None, None, :]).any(dim=(-1, -2)).float()

        b_tr_valid = b_pres.unsqueeze(-1) & (b_tr > 1e-6)  # [B, 12, 3]
        tr_eq_b = (
            ((unit_tr[:, :, :, None, None] - b_tr[:, None, None, :, :]).abs() < ID_MATCH_EPS)
            & unit_tr_valid[:, :, :, None, None]
            & b_tr_valid[:, None, None, :, :]
        )
        b_syn_units = tr_eq_b.any(dim=(2, 4)).float().sum(dim=-1).clamp(0.0, 6.0) / 6.0

        rel_26 = torch.stack(
            [
                dup_26,
                board_cnt_26.clamp(0.0, 4.0) / 4.0,
                owned_26.clamp(0.0, 9.0) / 9.0,
                up_26,
                tr_overlap_cnt,
                tr_max_cnt,
                tr_hits_bp,
                b_syn_units,
            ],
            dim=-1,
        )  # [B, 26, 8]

        zeros_head = torch.zeros(b, TOK_BOARD_START, REL_FEAT_DIM, device=device, dtype=torch.float32)
        zeros_tail = torch.zeros(b, NUM_TOKENS - TOK_SHOP_END, REL_FEAT_DIM, device=device, dtype=torch.float32)
        return torch.cat([zeros_head, rel_26, zeros_tail], dim=1)  # [B, 75, 8]

    class StatConditionedInputEncoder(nn.Module):
        """Per-group 11-schema input MLPs + LayerNorm + Multi-Frequency Fourier IDs + 2D Hex Spatial Embeddings."""

        def __init__(
            self,
            d_model: int,
            *,
            use_fourier_ids: bool = True,
            use_relational_features: bool = True,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.use_fourier_ids = bool(use_fourier_ids)
            self.use_relational_features = bool(use_relational_features)
            self.in_feat_dim = TOKEN_DIM + (REL_FEAT_DIM if self.use_relational_features else 0)

            # Input LayerNorm + vectorized 11-group per-schema projection MLP & residual skip
            self.input_ln = nn.LayerNorm(self.in_feat_dim)
            self.group_w1 = nn.Parameter(torch.empty(NUM_TOKEN_GROUPS, d_model, self.in_feat_dim))
            self.group_b1 = nn.Parameter(torch.zeros(NUM_TOKEN_GROUPS, d_model))
            self.group_skip_w = nn.Parameter(torch.empty(NUM_TOKEN_GROUPS, d_model, self.in_feat_dim))
            self.in_proj_norm = RMSNorm(d_model)
            self.in_proj_fc2 = nn.Linear(d_model, d_model)

            # Multi-frequency Fourier ID projection (season-agnostic exact ID equality detection)
            if self.use_fourier_ids:
                self.fourier_proj: Optional[nn.Linear] = nn.Linear(FOURIER_FEAT_DIM, d_model)
                self.fourier_norm: Optional[RMSNorm] = RMSNorm(d_model)
            else:
                self.fourier_proj = None
                self.fourier_norm = None

            self.token_group_emb = nn.Embedding(NUM_TOKEN_GROUPS, d_model)
            self.slot_emb = nn.Parameter(torch.empty(NUM_TOKENS, d_model))

            # 2D hex spatial embeddings + occupied/empty flag for unified 37 unit slots
            self.hex_2d_emb = nn.Parameter(torch.empty(BLUE_BOARD_SLOTS, d_model))
            self.hex_row_emb = nn.Parameter(torch.empty(BOARD_ROWS, d_model))
            self.hex_col_emb = nn.Parameter(torch.empty(BOARD_COLS, d_model))
            self.bench_pos_emb = nn.Parameter(torch.empty(BENCH_SLOTS, d_model))
            self.hex_geom_proj = nn.Linear(4, d_model)
            self.unit_occupied_emb = nn.Embedding(2, d_model)

            hex_coords, hex_rows, hex_cols = _build_hex_geometry_table()
            fourier_cols, fourier_valid = _build_fourier_id_gather_tables()
            freqs = torch.tensor(
                [(2.0 ** k) * math.pi for k in range(FOURIER_NUM_FREQS)], dtype=torch.float32
            )
            self.register_buffer("token_group_ids", torch.tensor(_TOKEN_GROUP_IDS, dtype=torch.long), persistent=False)
            self.register_buffer("hex_geom_coords", hex_coords, persistent=False)
            self.register_buffer("hex_rows", hex_rows, persistent=False)
            self.register_buffer("hex_cols", hex_cols, persistent=False)
            self.register_buffer("fourier_id_cols", fourier_cols, persistent=False)
            self.register_buffer("fourier_id_valid", fourier_valid, persistent=False)
            self.register_buffer("fourier_freqs", freqs, persistent=False)

        def board_spatial_embeddings(self, dtype: torch.dtype) -> torch.Tensor:
            """Returns `[28, d_model]` 2D spatial embeddings for all Blue board hexes `0..27`."""
            geom = self.hex_geom_proj(self.hex_geom_coords.to(dtype=dtype))
            return (
                self.hex_2d_emb.to(dtype=dtype)
                + self.hex_row_emb.index_select(0, self.hex_rows).to(dtype=dtype)
                + self.hex_col_emb.index_select(0, self.hex_cols).to(dtype=dtype)
                + geom
            )

        def unit_spatial_embeddings(self, dtype: torch.dtype) -> torch.Tensor:
            """Returns `[37, d_model]` spatial embeddings (`0..27` Blue board hexes, `28..36` bench)."""
            board_sp = self.board_spatial_embeddings(dtype)
            bench_sp = self.bench_pos_emb.to(dtype=dtype)
            return torch.cat([board_sp, bench_sp], dim=0)

        def _encode_fourier_ids(self, obs: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
            b = obs.shape[0]
            cols = self.fourier_id_cols.unsqueeze(0).expand(b, -1, -1)  # [B, 75, 7]
            id_vals = torch.gather(obs.float(), dim=2, index=cols)  # [B, 75, 7]
            tok_pres = obs[:, :, 1:2] > 0.5  # [B, 75, 1]
            valid = self.fourier_id_valid.unsqueeze(0) & tok_pres & (id_vals > 1e-6)  # [B, 75, 7]
            angles = id_vals.unsqueeze(-1) * self.fourier_freqs.view(1, 1, 1, FOURIER_NUM_FREQS)
            valid_f = valid.unsqueeze(-1).float()
            fourier = torch.cat([torch.sin(angles) * valid_f, torch.cos(angles) * valid_f], dim=-1)
            fourier_flat = fourier.reshape(b, NUM_TOKENS, FOURIER_FEAT_DIM).to(dtype=target_dtype)
            assert self.fourier_proj is not None and self.fourier_norm is not None
            return self.fourier_norm(self.fourier_proj(fourier_flat))

        def forward(
            self, obs: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Returns `(x_emb [B, 75, D], active_mask [B, 75], board_present [B, 12], board_rel_tid [B, 12])`."""
            b = obs.shape[0]
            if self.use_relational_features:
                rel = compute_relational_features(obs)
                raw_in = torch.cat([obs.float(), rel], dim=-1)  # [B, 75, 40]
            else:
                raw_in = obs.float()

            x_norm = self.input_ln(raw_in)
            w_both = torch.cat([self.group_w1, self.group_skip_w], dim=1)  # [11, 2*D, F]
            w_tok = w_both.index_select(0, self.token_group_ids)  # [75, 2*D, F]
            b1_tok = self.group_b1.index_select(0, self.token_group_ids)  # [75, D]

            amp_active = torch.is_autocast_enabled()
            work_dt = torch.get_autocast_dtype(obs.device.type) if amp_active else x_norm.dtype
            x_t = x_norm.to(dtype=work_dt).transpose(0, 1)  # [75, B, F]
            w_t = w_tok.to(dtype=work_dt).transpose(1, 2)  # [75, F, 2*D]
            proj_both = torch.bmm(x_t, w_t).transpose(0, 1)  # [B, 75, 2*D]
            h_pre, h_skip = proj_both.chunk(2, dim=-1)
            h_pre = h_pre + b1_tok.to(dtype=work_dt).unsqueeze(0)
            h = self.in_proj_fc2(F.silu(self.in_proj_norm(h_pre))) + h_skip
            dt = h.dtype

            if self.use_fourier_ids:
                h = h + self._encode_fourier_ids(obs, dt)

            is_present_bool = obs[:, :, 1] > 0.5  # [B, 75]
            active_mask = is_present_bool.clone()
            active_mask[:, TOK_GLOBAL] = True

            base_emb = (
                self.token_group_emb(self.token_group_ids).to(dtype=dt)
                + self.slot_emb.to(dtype=dt)
            ).unsqueeze(0)
            h = h + base_emb

            # Inject 2D hex spatial embeddings onto occupied board tokens (1..13) & bench tokens (13..22)
            board_present = is_present_bool[:, TOK_BOARD_START:TOK_BOARD_END]  # [B, 12]
            board_rel_tid = (
                (obs[:, TOK_BOARD_START:TOK_BOARD_END, 7] * 27.0)
                .round()
                .clamp(0.0, float(BLUE_BOARD_SLOTS - 1))
                .long()
            )  # [B, 12]
            board_sp_table = self.board_spatial_embeddings(dt)  # [28, D]
            board_sp = board_sp_table[board_rel_tid] * board_present.unsqueeze(-1).to(dtype=dt)
            bench_present = is_present_bool[:, TOK_BENCH_START:TOK_BENCH_END]  # [B, 9]
            bench_sp = self.bench_pos_emb.to(dtype=dt).unsqueeze(0) * bench_present.unsqueeze(-1).to(dtype=dt)

            zero_global = torch.zeros(b, 1, self.d_model, device=h.device, dtype=dt)
            zero_tail = torch.zeros(b, NUM_TOKENS - TOK_BENCH_END, self.d_model, device=h.device, dtype=dt)
            spatial_add = torch.cat([zero_global, board_sp, bench_sp, zero_tail], dim=1)
            return h + spatial_add, active_mask, board_present, board_rel_tid

    class TransformerEncoderBlock(nn.Module):
        """Pre-RMSNorm + QK-Norm + Key-Padding-Masked SDPA + SwiGLU/GELU FFN Transformer block."""

        def __init__(
            self,
            d_model: int,
            n_heads: int,
            ffn_dim: int,
            *,
            ffn_type: str = "swiglu",
            qk_norm: bool = True,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.head_dim = self.d_model // self.n_heads
            self.ffn_type = str(ffn_type).lower()
            self.qk_norm = bool(qk_norm)
            self.dropout = float(dropout)

            self.norm1 = RMSNorm(d_model)
            self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
            if self.qk_norm:
                self.q_norm: Optional[RMSNorm] = RMSNorm(self.head_dim)
                self.k_norm: Optional[RMSNorm] = RMSNorm(self.head_dim)
            else:
                self.q_norm = None
                self.k_norm = None
            self.o_proj = nn.Linear(d_model, d_model, bias=False)

            self.norm2 = RMSNorm(d_model)
            if self.ffn_type == "swiglu":
                self.gate_up_proj = nn.Linear(d_model, 2 * ffn_dim, bias=False)
                self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)
            else:
                self.fc1 = nn.Linear(d_model, ffn_dim)
                self.fc2 = nn.Linear(ffn_dim, d_model)

        def forward(
            self,
            x: torch.Tensor,
            attn_mask: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            b, t, d = x.shape
            h = self.norm1(x)
            qkv = self.qkv_proj(h).view(b, t, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # [B, H, T, Dh]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if self.q_norm is not None and self.k_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)

            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if (self.training and self.dropout > 0.0) else 0.0,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, d)
            x = x + self.o_proj(attn_out)

            h2 = self.norm2(x)
            if self.ffn_type == "swiglu":
                gate, up = self.gate_up_proj(h2).chunk(2, dim=-1)
                ff_out = self.down_proj(F.silu(gate) * up)
            else:
                ff_out = self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))
            return x + ff_out

    class SpatialUnitCrossAttention(nn.Module):
        """Contextualizes all 37 unified unit slots (28 board hexes + 9 bench) via masked cross-attention."""

        def __init__(
            self,
            d_model: int,
            n_heads: int,
            *,
            qk_norm: bool = True,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.head_dim = self.d_model // self.n_heads
            self.dropout = float(dropout)

            self.norm_q = RMSNorm(d_model)
            self.norm_kv = RMSNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
            self.q_norm: Optional[RMSNorm] = RMSNorm(self.head_dim) if qk_norm else None
            self.k_norm: Optional[RMSNorm] = RMSNorm(self.head_dim) if qk_norm else None
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.out_norm = RMSNorm(d_model)

        def forward(
            self,
            unit_slots: torch.Tensor,
            tokens: torch.Tensor,
            attn_mask: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            b, s, d = unit_slots.shape
            t = tokens.shape[1]
            q = self.q_proj(self.norm_q(unit_slots)).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
            kv = self.kv_proj(self.norm_kv(tokens)).view(b, t, 2, self.n_heads, self.head_dim)
            k, v = kv.unbind(dim=2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if self.q_norm is not None and self.k_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)
            ctx = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if (self.training and self.dropout > 0.0) else 0.0,
            )
            ctx = ctx.transpose(1, 2).contiguous().view(b, s, d)
            return self.out_norm(unit_slots + self.o_proj(ctx))

    class PointerHead(nn.Module):
        """Single-step QK-normalized bilinear pointer head (`[B, D]` x `[B, K, D]` -> `[B, K]`)."""

        def __init__(self, d_model: int, ptr_dim: int) -> None:
            super().__init__()
            self.scale = 1.0 / math.sqrt(float(ptr_dim))
            self.q_proj = nn.Linear(d_model, ptr_dim, bias=False)
            self.k_proj = nn.Linear(d_model, ptr_dim, bias=False)
            self.q_norm = RMSNorm(ptr_dim)
            self.k_norm = RMSNorm(ptr_dim)

        def forward(self, q_cond: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
            q = self.q_norm(self.q_proj(q_cond))  # [B, P]
            k = self.k_norm(self.k_proj(keys))  # [B, K, P]
            return torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) * self.scale

    class CondPointerHead(nn.Module):
        """Source-conditioned 2nd-step pointer head computing all `[B, S, M]` target logits simultaneously."""

        def __init__(self, d_model: int, ptr_dim: int) -> None:
            super().__init__()
            self.scale = 1.0 / math.sqrt(float(ptr_dim))
            self.q_cond_proj = nn.Linear(d_model, ptr_dim, bias=False)
            self.q_src_proj = nn.Linear(d_model, ptr_dim, bias=False)
            self.q_fuse = nn.Linear(ptr_dim, ptr_dim)
            self.k_proj = nn.Linear(d_model, ptr_dim, bias=False)
            self.q_norm = RMSNorm(ptr_dim)
            self.k_norm = RMSNorm(ptr_dim)

        def forward(
            self,
            q_cond: torch.Tensor,
            src_embs: torch.Tensor,
            dst_keys: torch.Tensor,
        ) -> torch.Tensor:
            q_pre = self.q_cond_proj(q_cond).unsqueeze(1) + self.q_src_proj(src_embs)  # [B, S, P]
            q = self.q_norm(q_pre + self.q_fuse(F.silu(q_pre)))  # [B, S, P]
            k = self.k_norm(self.k_proj(dst_keys))  # [B, M, P]
            return torch.matmul(q, k.transpose(-1, -2)) * self.scale

    # -----------------------------------------------------------------------
    # Module B: Season-Agnostic Recipe Lookahead & Opponent Scout Positioning
    # -----------------------------------------------------------------------

    def _build_role_lookup_tables() -> tuple[torch.Tensor, torch.Tensor]:
        """Precomputes `[7, 6]` role one-hot & fit-weight tables (`0` = unknown, `1..6` = canonical roles)."""
        onehot = torch.zeros(NUM_ROLES + 1, NUM_ROLES, dtype=torch.float32)
        fit_w = torch.zeros(NUM_ROLES + 1, NUM_ROLES, dtype=torch.float32)
        fit_w[0].fill_(1.0 / float(NUM_ROLES))
        for r in range(NUM_ROLES):
            onehot[r + 1, r] = 1.0
            fit_w[r + 1, r] = 1.0
        return onehot, fit_w

    def _build_dst_zone_static_table() -> torch.Tensor:
        """Precomputes `[37, 8]` static destination-zone geometry for 28 Blue board hexes + 9 bench slots.

        Columns: `[is_frontline, is_second_row, is_backline, is_back_corner, col_norm, row_norm, center_dist, is_bench]`.
        """
        tbl = torch.zeros(UNIT_SLOTS, 8, dtype=torch.float32)
        for tid in range(BLUE_BOARD_SLOTS):
            r = tid // BOARD_COLS
            c = tid % BOARD_COLS
            tbl[tid, 0] = 1.0 if r == 0 else 0.0
            tbl[tid, 1] = 1.0 if r == 1 else 0.0
            tbl[tid, 2] = 1.0 if r >= 2 else 0.0
            tbl[tid, 3] = 1.0 if (r == 3 and c in (0, 6)) else 0.0
            tbl[tid, 4] = float(c) / 6.0
            tbl[tid, 5] = float(r) / 3.0
            tbl[tid, 6] = abs(float(c) - 3.0) / 3.0
            tbl[tid, 7] = 0.0
        for b_idx in range(BENCH_SLOTS):
            tbl[BLUE_BOARD_SLOTS + b_idx, 7] = 1.0
        return tbl

    def build_item_recipe_tables(data_dir: str | Path) -> dict[str, torch.Tensor]:
        """Builds season-agnostic fixed-shape item stat, role-fit, and recipe craft lookup tables from `items.json`.

        Item code indexing matches `autotft_bridge.tensor_encoder.PlayerViewTensorEncoder` and Rust
        `crates/tft-macro-env/src/vocab.rs` 100%: sorted union of `items.json` IDs + `_BUILTIN_CONSUMABLE_IDS`,
        1-indexed (`0` reserved for absent/empty).

        Returns a dict containing:
        - `item_stat_table`: `[256, 16]` float32 (`ad, as, ap, mana, crit, dmg_amp, omnivamp, hp, armor, mr,
          dr_heal, is_component, is_completed_or_higher, is_emblem, is_consumable, is_unique`)
        - `item_role_fit_table`: `[256, 6]` float32 (compatibility for `[Tank, Fighter, Assassin, Marksman, Caster, Specialist]`)
        - `recipe_craft_table`: `[256, 256]` long (`(comp_a, comp_b) -> crafted_item_code`, `0` if no recipe)
        - `item_vocab_size`: `[1]` long (exact sorted item vocabulary count, e.g. 64 for S19)
        """
        root = Path(data_dir)
        items_path = root / "items.json"
        raw_items: list[dict[str, Any]] = json.loads(items_path.read_text(encoding="utf-8"))
        raw_by_id: dict[str, dict[str, Any]] = {str(it["id"]): it for it in raw_items}
        builtin_set = set(_BUILTIN_CONSUMABLE_IDS)
        all_ids = sorted(set(raw_by_id.keys()).union(builtin_set))
        if len(all_ids) >= MAX_ITEM_VOCAB:
            raise ValueError(
                f"Item vocabulary size {len(all_ids)} exceeds MAX_ITEM_VOCAB - 1 ({MAX_ITEM_VOCAB - 1})"
            )

        item_to_code: dict[str, int] = {iid: idx for idx, iid in enumerate(all_ids, start=1)}
        stat_table = torch.zeros(MAX_ITEM_VOCAB, ITEM_STAT_DIM, dtype=torch.float32)
        role_fit_table = torch.zeros(MAX_ITEM_VOCAB, NUM_ROLES, dtype=torch.float32)
        recipe_table = torch.zeros(MAX_ITEM_VOCAB, MAX_ITEM_VOCAB, dtype=torch.long)
        vocab_size = torch.tensor([len(all_ids)], dtype=torch.long)

        # Data-driven role compatibility weights over the 11 continuous stat dims:
        # [ad, as, ap, mana, crit, dmg_amp, omnivamp, hp, armor, mr, dr_heal]
        role_w = torch.tensor(
            [
                [0.05, 0.05, 0.10, 0.25, 0.00, 0.05, 0.15, 1.00, 1.00, 1.00, 0.90],  # Tank
                [0.85, 0.55, 0.20, 0.15, 0.35, 0.45, 0.95, 0.65, 0.55, 0.55, 0.50],  # Fighter
                [0.95, 0.50, 0.35, 0.20, 1.00, 0.85, 0.60, 0.15, 0.15, 0.15, 0.15],  # Assassin
                [1.00, 1.00, 0.15, 0.20, 0.85, 0.85, 0.25, 0.05, 0.05, 0.05, 0.05],  # Marksman
                [0.10, 0.25, 1.00, 1.00, 0.55, 0.75, 0.25, 0.10, 0.10, 0.10, 0.15],  # Caster
                [0.55, 0.55, 0.65, 0.65, 0.35, 0.55, 0.45, 0.45, 0.35, 0.35, 0.50],  # Specialist
            ],
            dtype=torch.float32,
        )

        for iid, code in item_to_code.items():
            raw = raw_by_id.get(iid)
            if raw is None:
                stat_table[code, 14] = 1.0  # Built-in consumable
                continue

            cat = str(raw.get("category", "Component"))
            is_cons = (cat == "Consumable") or (iid in builtin_set)
            is_comp = (cat == "Component") and (not is_cons)
            is_emb = (cat == "Emblem") or bool(raw.get("grants_trait"))
            is_done = (not is_comp) and (not is_cons)
            is_uniq = bool(raw.get("unique", False))

            ad = as_ = ap = mana = crit = dmg_amp = omni = hp = armor = mr = dr_heal = 0.0
            for m in raw.get("modifiers", []):
                st = str(m.get("stat", ""))
                val = float(m.get("value", 0.0))
                if st == "AdPct":
                    ad += val * 2.0
                elif st == "AllSourceAdAmp":
                    ad += val * 2.0
                    dmg_amp += val * 2.0
                elif st == "AsPct":
                    as_ += val * 2.0
                elif st == "ApFlat":
                    ap += val / 40.0
                elif st == "AllSourceApAmp":
                    ap += val * 2.0
                    dmg_amp += val * 2.0
                elif st == "ManaAmpFlat":
                    mana += val * 5.0
                elif st == "CritRateFlat":
                    crit += val * 2.0
                elif st == "SpellCritSource":
                    crit += val * 0.5
                elif st == "DmgAmpPct":
                    dmg_amp += val * 3.0
                elif st == "OmnivampFlat":
                    omni += val * 3.0
                elif st == "MaxHpFlat":
                    hp += val / 400.0
                elif st == "MaxHpPct":
                    hp += val * 4.0
                elif st == "ArmorFlat":
                    armor += val / 40.0
                elif st == "MrFlat":
                    mr += val / 40.0
                elif st == "DmgReductionPct":
                    dr_heal += val * 4.0
                elif st == "HealShieldPowerFlat":
                    dr_heal += val * 2.0
                elif st == "Unstoppable":
                    dr_heal += 0.25 * val

            # Data-driven trigger combat effects (season-agnostic schema inspection)
            for tr in raw.get("triggers", []):
                for act in tr.get("actions", []):
                    atype = str(act.get("action", ""))
                    if atype == "GrantMana":
                        mana += min(0.8, float(act.get("amount", 0.0)) / 10.0)
                    elif atype == "ApplyShield":
                        sh = float(act.get("max_hp_ratio", 0.0))
                        hp += sh
                        dr_heal += max(0.2, sh * 1.2)
                    elif atype == "ApplyHeal":
                        dr_heal += 0.25
                        omni += 0.20
                    elif atype == "ClearAggroOnSelf":
                        dr_heal += 0.20
                    elif atype == "ApplyBuff":
                        kind = act.get("kind", {})
                        if isinstance(kind, dict):
                            kname = str(kind.get("kind", ""))
                            if kname == "Stat":
                                kst = str(kind.get("stat", ""))
                                kval = float(kind.get("value", 0.0))
                                pol = act.get("policy", {})
                                max_stk = (
                                    float(pol.get("max", 1))
                                    if isinstance(pol, dict) and pol.get("policy") == "StackCount"
                                    else 1.0
                                )
                                eff_mult = min(max_stk, 10.0) if max_stk > 1.0 else 1.0
                                if kst == "AsPct":
                                    as_ += min(0.8, kval * eff_mult * 1.5)
                                elif kst == "AdPct":
                                    ad += min(0.6, kval * eff_mult * 1.5)
                                elif kst == "ApFlat":
                                    ap += min(0.7, (kval * eff_mult) / 40.0)
                                elif kst == "MaxHpPct":
                                    hp += min(0.6, kval * eff_mult * 2.0)
                                elif kst == "OmnivampFlat":
                                    omni += min(0.45, kval * eff_mult * 2.0)
                                elif kst in ("ArmorPctShred", "MrPctShred", "MrFlatShred"):
                                    dmg_amp += 0.25
                                elif kst == "DmgAmpPct":
                                    dmg_amp += min(0.5, kval * eff_mult * 2.0)
                            elif kname in ("Burn", "GrievousWounds"):
                                dmg_amp += 0.15

            vec = torch.tensor(
                [
                    ad,
                    as_,
                    ap,
                    mana,
                    crit,
                    dmg_amp,
                    omni,
                    hp,
                    armor,
                    mr,
                    dr_heal,
                    1.0 if is_comp else 0.0,
                    1.0 if is_done else 0.0,
                    1.0 if is_emb else 0.0,
                    1.0 if is_cons else 0.0,
                    1.0 if is_uniq else 0.0,
                ],
                dtype=torch.float32,
            )
            stat_table[code] = vec

            if not is_cons:
                raw_fit = torch.matmul(role_w, vec[:11])
                if is_emb:
                    raw_fit = raw_fit + 0.35
                role_fit_table[code] = torch.tanh(raw_fit / 1.75).clamp(0.0, 1.0)

            rec = raw.get("recipe")
            if rec and len(rec) == 2:
                ca = item_to_code.get(str(rec[0]), 0)
                cb = item_to_code.get(str(rec[1]), 0)
                if ca > 0 and cb > 0:
                    recipe_table[ca, cb] = code
                    recipe_table[cb, ca] = code

        return {
            "item_stat_table": stat_table,
            "item_role_fit_table": role_fit_table,
            "recipe_craft_table": recipe_table,
            "item_vocab_size": vocab_size,
        }

    class RecipeLookaheadModule(nn.Module):
        """Season-agnostic 1-step craft & 2-step bench-pair recipe lookahead module for itemization.

        Operates strictly on locked G2 `[B, 75, 32]` tensors plus static season-loaded item/recipe
        lookup buffers, preserving 100% key-padding mask invariance and CUDA Graph compatibility.
        """

        def __init__(self, d_model: int, pair_hidden_dim: int = 64) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.pair_hidden_dim = int(pair_hidden_dim)

            self.pair_fc1 = nn.Linear(RECIPE_PAIR_FEAT_DIM, self.pair_hidden_dim)
            self.pair_norm1 = RMSNorm(self.pair_hidden_dim)
            self.pair_fc2 = nn.Linear(self.pair_hidden_dim, self.pair_hidden_dim)
            self.pair_norm2 = RMSNorm(self.pair_hidden_dim)
            self.pair_bias_head = nn.Linear(self.pair_hidden_dim, 1, bias=False)
            self.pool_score = nn.Linear(self.pair_hidden_dim, 1, bias=False)
            self.item_proj = nn.Linear(self.pair_hidden_dim, self.d_model, bias=False)
            self.item_out_norm = RMSNorm(self.d_model)
            self.item_gate = nn.Parameter(torch.full((self.d_model,), -1.0))

            role_oh, role_fit_w = _build_role_lookup_tables()
            off_diag = (~torch.eye(ITEM_SLOTS, dtype=torch.bool)).long().unsqueeze(0)
            self.register_buffer("item_off_diag_long", off_diag, persistent=False)
            self.register_buffer("unit_scalar_cols", torch.tensor([3, 4, 11, 23], dtype=torch.long), persistent=False)
            self.register_buffer("role_onehot_table", role_oh, persistent=False)
            self.register_buffer("role_fit_weights_table", role_fit_w, persistent=False)

        def forward(
            self,
            obs: torch.Tensor,
            item_tokens: torch.Tensor,
            unit_obs_37: torch.Tensor,
            unit_present_37: torch.Tensor,
            item_stat_table: torch.Tensor,
            item_role_fit_table: torch.Tensor,
            recipe_craft_table: torch.Tensor,
            item_vocab_size: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            b = obs.shape[0]
            dt = item_tokens.dtype

            item_obs = obs[:, TOK_ITEM_START:TOK_ITEM_END, :].float()  # [B, 15, 32]
            item_pres = item_obs[:, :, 1] > 0.5  # [B, 15]
            vocab_sz_f = item_vocab_size.to(dtype=torch.float32)  # [1]

            # Strictly mask absent item/unit tokens BEFORE indexing (100% key-padding mask invariance)
            inv_code = (
                (item_obs[:, :, 3] * vocab_sz_f).round().long().clamp(0, MAX_ITEM_VOCAB - 1)
                * (item_pres & (item_obs[:, :, 3] > 1e-6)).long()
            )  # [B, 15]

            u_item_norm = unit_obs_37[:, :, 8:11]  # [B, 37, 3] (already zeroed where ~unit_present_37)
            u_items = (
                (u_item_norm * vocab_sz_f).round().long().clamp(0, MAX_ITEM_VOCAB - 1)
                * (unit_present_37.unsqueeze(-1) & (u_item_norm > 1e-6)).long()
            )  # [B, 37, 3]

            u_item_stats = F.embedding(u_items, item_stat_table)  # [B, 37, 3, 16]
            u_item_is_comp = u_item_stats[:, :, :, 11] > 0.5  # [B, 37, 3]
            first_comp_idx = u_item_is_comp.to(dtype=torch.int8).argmax(dim=-1, keepdim=True)  # [B, 37, 1]
            u_comp_code = u_items.gather(2, first_comp_idx).squeeze(-1) * u_item_is_comp.any(dim=-1).long()  # [B, 37]

            inv_is_comp = F.embedding(inv_code, item_stat_table)[:, :, 11] > 0.5  # [B, 15]
            inv_comp_code = inv_code * inv_is_comp.long()  # [B, 15]

            # 1-step exact recipe craft lookup (1D flattened gather; row/col 0 are guaranteed 0)
            flat_recipe = recipe_craft_table.reshape(-1)
            pair_flat_idx = inv_comp_code.unsqueeze(2) * MAX_ITEM_VOCAB + u_comp_code.unsqueeze(1)  # [B, 15, 37]
            crafted_code = flat_recipe.index_select(0, pair_flat_idx.reshape(-1)).view(b, ITEM_SLOTS, UNIT_SLOTS)
            will_craft = crafted_code > 0  # [B, 15, 37]
            res_code = torch.where(
                will_craft,
                crafted_code,
                inv_code.unsqueeze(2).expand(-1, -1, UNIT_SLOTS),
            )  # [B, 15, 37]

            res_stats = F.embedding(res_code, item_stat_table)  # [B, 15, 37, 16]
            unit_pres_f = unit_present_37.float().unsqueeze(-1)  # [B, 37, 1]
            existing_stats = u_item_stats.sum(dim=2) * unit_pres_f  # [B, 37, 16]

            role_idx = (unit_obs_37[:, :, 13] * float(NUM_ROLES)).round().long().clamp(0, NUM_ROLES)  # [B, 37]
            role_onehot = F.embedding(role_idx, self.role_onehot_table) * unit_pres_f  # [B, 37, 6]
            role_fit_w = F.embedding(role_idx, self.role_fit_weights_table) * unit_pres_f  # [B, 37, 6]
            unit_scalars = unit_obs_37.index_select(2, self.unit_scalar_cols) * unit_pres_f  # [B, 37, 4]

            res_role_fit = (F.embedding(res_code, item_role_fit_table) * role_fit_w.unsqueeze(1)).sum(dim=-1)

            # 2-step bench pair lookahead: best achievable crafted item's role fit for unit u
            bench_flat_idx = inv_comp_code.unsqueeze(2) * MAX_ITEM_VOCAB + inv_comp_code.unsqueeze(1)  # [B, 15, 15]
            bench_crafted = (
                flat_recipe.index_select(0, bench_flat_idx.reshape(-1)).view(b, ITEM_SLOTS, ITEM_SLOTS)
                * self.item_off_diag_long
            )
            has_bench_pair = (bench_crafted > 0).any(dim=-1).float().unsqueeze(2).expand(-1, -1, UNIT_SLOTS)
            best_bench_fit6 = F.embedding(bench_crafted, item_role_fit_table).amax(dim=2)  # [B, 15, 6]
            best_bench_pair_fit = torch.bmm(best_bench_fit6, role_fit_w.transpose(1, 2))  # [B, 15, 37]

            is_same_item_dup = (
                ((u_items.unsqueeze(1) == res_code.unsqueeze(-1)) & (res_code.unsqueeze(-1) > 0)).any(dim=-1).float()
            )  # [B, 15, 37]
            inv_is_comp_f = inv_is_comp.float().unsqueeze(2).expand(-1, -1, UNIT_SLOTS)

            unit_meta_exp = (
                torch.cat([existing_stats, role_onehot, unit_scalars], dim=-1)
                .unsqueeze(1)
                .expand(-1, ITEM_SLOTS, -1, -1)
            )  # [B, 15, 37, 26]
            scalars_6 = torch.stack(
                [
                    will_craft.float(),
                    res_role_fit,
                    best_bench_pair_fit,
                    has_bench_pair,
                    is_same_item_dup,
                    inv_is_comp_f,
                ],
                dim=-1,
            )  # [B, 15, 37, 6]

            pair_valid = item_pres.unsqueeze(2) & unit_present_37.unsqueeze(1)  # [B, 15, 37]
            pair_feats = (
                torch.cat([res_stats, unit_meta_exp, scalars_6], dim=-1) * pair_valid.unsqueeze(-1).float()
            )  # [B, 15, 37, 48]

            h = F.silu(self.pair_norm1(self.pair_fc1(pair_feats.to(dtype=dt))))
            h = F.silu(self.pair_norm2(self.pair_fc2(h)))  # [B, 15, 37, 64]
            h_masked = h * pair_valid.unsqueeze(-1).to(dtype=dt)

            pair_bias = self.pair_bias_head(h_masked).float().squeeze(-1) * pair_valid.float()  # [B, 15, 37]

            # Safe masked softmax pooling over present units [B, 15, 37] -> [B, 15, 64]
            pool_logits = self.pool_score(h).float().squeeze(-1)
            any_unit = unit_present_37.any(dim=1, keepdim=True)  # [B, 1]
            safe_u_1d = unit_present_37.clone()
            safe_u_1d[:, 0] = safe_u_1d[:, 0] | (~any_unit.squeeze(1))
            pool_w = F.softmax(pool_logits.masked_fill(~safe_u_1d.unsqueeze(1), float("-inf")), dim=-1)
            pool_w = pool_w.masked_fill(~pair_valid, 0.0).to(dtype=dt)
            pooled_h = torch.bmm(
                pool_w.reshape(b * ITEM_SLOTS, 1, UNIT_SLOTS),
                h_masked.reshape(b * ITEM_SLOTS, UNIT_SLOTS, self.pair_hidden_dim),
            ).view(b, ITEM_SLOTS, self.pair_hidden_dim)

            item_delta = (
                self.item_out_norm(self.item_proj(pooled_h))
                * torch.sigmoid(self.item_gate).to(dtype=dt).view(1, 1, -1)
                * (item_pres & any_unit).unsqueeze(-1).to(dtype=dt)
            )
            return item_tokens + item_delta, pair_bias

    class ScoutPositioningModule(nn.Module):
        """Opponent Scout Positioning Awareness module: threat geometry, cross-attention & factored move bias.

        Consumes Opponent Scout tokens `46..53`, extracts mirrored carry/tank threat geometry, runs
        QK-normalized masked cross-attention from all 37 unit slots to active opponents (with a NaN-free
        fallback global token when zero opponents are present), and computes a dynamic
        Role x Destination-Zone x Candidate-Scout-Side pairwise bias `[B, 37, 37]`.
        """

        def __init__(
            self,
            d_model: int,
            n_heads: int,
            scout_attn_dim: int = 256,
            *,
            qk_norm: bool = True,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.scout_attn_dim = int(scout_attn_dim)
            self.dropout = float(dropout)

            pref = min(int(n_heads), 4)
            if self.scout_attn_dim % pref == 0:
                s_heads = pref
            else:
                s_heads = 1
                for cand in range(min(int(n_heads), self.scout_attn_dim), 0, -1):
                    if self.scout_attn_dim % cand == 0:
                        s_heads = cand
                        break
            self.scout_n_heads = s_heads
            self.head_dim = self.scout_attn_dim // self.scout_n_heads

            # Explicit 16-dim opponent threat geometry projection
            self.threat_fc1 = nn.Linear(SCOUT_THREAT_DIM, 64)
            self.threat_fc2 = nn.Linear(64, self.d_model)
            self.threat_norm = RMSNorm(self.d_model)

            # Compact QK-norm Scout Cross-Attention (37 unit slots -> 7 opponents + 1 safe fallback)
            self.norm_q = RMSNorm(self.d_model)
            self.norm_kv = RMSNorm(self.d_model)
            self.q_proj = nn.Linear(self.d_model, self.scout_attn_dim, bias=False)
            self.kv_proj = nn.Linear(self.d_model, 2 * self.scout_attn_dim, bias=False)
            self.q_norm: Optional[RMSNorm] = RMSNorm(self.head_dim) if qk_norm else None
            self.k_norm: Optional[RMSNorm] = RMSNorm(self.head_dim) if qk_norm else None
            self.o_proj = nn.Linear(self.scout_attn_dim, self.d_model, bias=False)
            self.out_norm = RMSNorm(self.d_model)
            self.scout_gate = nn.Parameter(torch.full((self.d_model,), -1.0))

            # Dynamic Role x Destination-Zone x Candidate-Scout-Side factored pairwise bias [B, 37, 37]
            self.bias_src_fc1 = nn.Linear(18, 32)
            self.bias_src_fc2 = nn.Linear(32, 32)
            self.bias_dst_fc1 = nn.Linear(12, 32)
            self.bias_dst_fc2 = nn.Linear(32, 32, bias=False)

            role_oh, _ = _build_role_lookup_tables()
            self.register_buffer("dst_zone_static", _build_dst_zone_static_table(), persistent=False)
            self.register_buffer("role_onehot_table", role_oh, persistent=False)

        def forward(
            self,
            obs: torch.Tensor,
            h_out: torch.Tensor,
            global_vec: torch.Tensor,
            unit_slots: torch.Tensor,
            unit_obs_37: torch.Tensor,
            unit_present_37: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            b = obs.shape[0]
            dt = unit_slots.dtype

            opp_obs = obs[:, TOK_OPP_START:TOK_OPP_END, :].float()  # [B, 7, 32]
            opp_pres = opp_obs[:, :, 1] > 0.5  # [B, 7]
            opp_alive = opp_pres & (opp_obs[:, :, 3] > 0.5)  # [B, 7]
            is_cand_raw = opp_alive & (opp_obs[:, :, 7] > 0.5)  # [B, 7]
            has_cand = is_cand_raw.any(dim=1, keepdim=True)  # [B, 1]
            eff_cand = torch.where(has_cand, is_cand_raw, opp_alive)  # [B, 7]
            any_opp = opp_pres.any(dim=1, keepdim=True)  # [B, 1]

            opp_pres_f = opp_pres.float()
            carry_pres = opp_pres & (opp_obs[:, :, 20] > 1e-6)
            carry_pres_f = carry_pres.float()
            carry_star = opp_obs[:, :, 21] * carry_pres_f
            carry_row = opp_obs[:, :, 22] * carry_pres_f
            carry_col = opp_obs[:, :, 23].clamp(0.0, 1.0) * carry_pres_f
            carry_mirrored_col = (1.0 - opp_obs[:, :, 23].clamp(0.0, 1.0)) * carry_pres_f
            carry_left_threat = (1.0 - carry_mirrored_col).clamp(0.0, 1.0) * carry_pres_f
            carry_right_threat = carry_mirrored_col

            tank_pres = opp_pres & (opp_obs[:, :, 24] > 1e-6)
            tank_pres_f = tank_pres.float()
            tank_row = opp_obs[:, :, 26] * tank_pres_f
            tank_col = opp_obs[:, :, 27].clamp(0.0, 1.0) * tank_pres_f
            tank_mirrored_col = (1.0 - opp_obs[:, :, 27].clamp(0.0, 1.0)) * tank_pres_f

            # Explicit 16-dim geometric threat features (strictly zeroed for absent opponents)
            opp_threat_feats = (
                torch.stack(
                    [
                        eff_cand.float(),
                        opp_obs[:, :, 4],  # hp
                        opp_obs[:, :, 5],  # level
                        opp_obs[:, :, 8],  # unit_cnt
                        opp_obs[:, :, 9],  # sum_stars
                        opp_obs[:, :, 10],  # sum_items
                        carry_pres_f,
                        carry_row,
                        carry_col,
                        carry_mirrored_col,
                        carry_star,
                        carry_left_threat,
                        carry_right_threat,
                        tank_row,
                        tank_col,
                        tank_mirrored_col,
                    ],
                    dim=-1,
                )
                * opp_pres_f.unsqueeze(-1)
            )  # [B, 7, 16]

            opp_threat_emb = self.threat_norm(
                self.threat_fc2(F.silu(self.threat_fc1(opp_threat_feats.to(dtype=dt))))
            )
            h_opp = h_out[:, TOK_OPP_START:TOK_OPP_END, :]
            opp_tokens = (h_opp + opp_threat_emb) * opp_pres.unsqueeze(-1).to(dtype=dt)  # [B, 7, D]

            # Safe fallback global token active ONLY when all 7 opponents are absent (zero NaNs, CUDA-Graph safe)
            kv_tokens = torch.cat([global_vec.unsqueeze(1), opp_tokens], dim=1)  # [B, 8, D]
            kv_active = torch.cat([~any_opp, opp_pres], dim=1)  # [B, 8] (always >= 1 True)
            kv_mask = kv_active[:, None, None, :]  # [B, 1, 1, 8]

            q = (
                self.q_proj(self.norm_q(unit_slots))
                .view(b, UNIT_SLOTS, self.scout_n_heads, self.head_dim)
                .transpose(1, 2)
            )
            kv = self.kv_proj(self.norm_kv(kv_tokens)).view(b, 8, 2, self.scout_n_heads, self.head_dim)
            k, v = kv.unbind(dim=2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if self.q_norm is not None and self.k_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)

            ctx = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=kv_mask,
                dropout_p=self.dropout if (self.training and self.dropout > 0.0) else 0.0,
            )
            ctx = ctx.transpose(1, 2).contiguous().view(b, UNIT_SLOTS, self.scout_attn_dim)
            scout_delta = (
                self.out_norm(self.o_proj(ctx))
                * torch.sigmoid(self.scout_gate).to(dtype=dt).view(1, 1, -1)
                * any_opp.unsqueeze(-1).to(dtype=dt)
            )
            move_unit_slots = unit_slots + scout_delta

            # Candidate-scout side summary [B, 8] via fused bmm
            cand_w = eff_cand.float()  # [B, 7]
            has_any_cand = eff_cand.any(dim=1, keepdim=True).float()
            cc_w = cand_w * carry_pres_f
            cc_sum = cc_w.sum(dim=1, keepdim=True)
            has_cc = (cc_sum > 0.5).float()
            cc_norm_w = (cc_w / cc_sum.clamp_min(1.0)) * has_cc  # [B, 7]

            tk_w = cand_w * tank_pres_f
            tk_sum = tk_w.sum(dim=1, keepdim=True)
            has_tk = (tk_sum > 0.5).float()
            tk_norm_w = (tk_w / tk_sum.clamp_min(1.0)) * has_tk  # [B, 7]

            carry_agg = torch.bmm(
                cc_norm_w.unsqueeze(1),
                torch.stack([carry_mirrored_col, carry_row, carry_star], dim=-1),
            ).squeeze(1)  # [B, 3]
            mean_carry_mcol = carry_agg[:, 0:1]
            mean_carry_lthr = has_cc - mean_carry_mcol
            mean_carry_rthr = mean_carry_mcol
            mean_carry_row = carry_agg[:, 1:2]
            mean_carry_star = carry_agg[:, 2:3]
            mean_tank_mcol = (tk_norm_w * tank_mirrored_col).sum(dim=1, keepdim=True)
            mean_tank_ldens = has_tk - mean_tank_mcol

            scout_summary = torch.cat(
                [
                    mean_carry_mcol,
                    mean_carry_lthr,
                    mean_carry_rthr,
                    mean_carry_row,
                    mean_carry_star,
                    mean_tank_mcol,
                    mean_tank_ldens,
                    has_any_cand,
                ],
                dim=-1,
            )  # [B, 8]

            # Dynamic Role x Destination-Zone x Candidate-Scout-Side factored pairwise bias [B, 37, 37]
            unit_pres_f = unit_present_37.float().unsqueeze(-1)  # [B, 37, 1]
            role_idx = (unit_obs_37[:, :, 13] * float(NUM_ROLES)).round().long().clamp(0, NUM_ROLES)
            role_oh = F.embedding(role_idx, self.role_onehot_table)  # [B, 37, 6]
            range_norm = unit_obs_37[:, :, 23:24]
            is_ranged = (range_norm > 0.25).float()
            star_norm = unit_obs_37[:, :, 4:5]
            n_items_norm = unit_obs_37[:, :, 11:12]
            src_in = (
                torch.cat(
                    [
                        role_oh,
                        range_norm,
                        is_ranged,
                        star_norm,
                        n_items_norm,
                        scout_summary.unsqueeze(1).expand(-1, UNIT_SLOTS, -1),
                    ],
                    dim=-1,
                )
                * unit_pres_f
            )  # [B, 37, 18]

            dst_static = self.dst_zone_static.unsqueeze(0).expand(b, -1, -1)  # [B, 37, 8]
            is_board_f = 1.0 - dst_static[:, :, 7]  # [B, 37]
            dst_col = dst_static[:, :, 4]  # [B, 37]
            same_side_carry = (1.0 - (dst_col - mean_carry_mcol).abs()) * has_cc * is_board_f
            opp_side_carry = (dst_col - mean_carry_mcol).abs() * has_cc * is_board_f
            same_side_tank = (1.0 - (dst_col - mean_tank_mcol).abs()) * has_tk * is_board_f
            dst_side_threat = ((1.0 - dst_col) * mean_carry_lthr + dst_col * mean_carry_rthr) * is_board_f
            dst_in = torch.cat(
                [
                    dst_static,
                    torch.stack([same_side_carry, opp_side_carry, same_side_tank, dst_side_threat], dim=-1),
                ],
                dim=-1,
            )  # [B, 37, 12]

            src_vec = self.bias_src_fc2(F.silu(self.bias_src_fc1(src_in.to(dtype=dt))))  # [B, 37, 32]
            dst_vec = self.bias_dst_fc2(F.silu(self.bias_dst_fc1(dst_in.to(dtype=dt))))  # [B, 37, 32]
            scout_pos_bias = (
                torch.bmm(src_vec, dst_vec.transpose(1, 2)).float()
                * (1.0 / math.sqrt(32.0))
                * unit_pres_f
            )  # [B, 37, 37]
            return move_unit_slots, scout_pos_bias

    # -----------------------------------------------------------------------
    # Complete GPU Entity Transformer Network (`nn.Module`)
    # -----------------------------------------------------------------------

    class GpuEntityTransformerNet(nn.Module):
        """Full-scale (>18M) PyTorch GPU Entity Transformer Policy & Multi-Head Critic."""

        def __init__(self, config: GpuEntityTransformerConfig, *, _skip_init: bool = False) -> None:
            super().__init__()
            config.validate()
            self.config = config
            d = config.d_model
            p_dim = config.ptr_dim

            # 1. Per-group input encoder with Fourier IDs, relational features & 2D hex spatial embeddings
            self.input_encoder = StatConditionedInputEncoder(
                d,
                use_fourier_ids=config.use_fourier_ids,
                use_relational_features=config.use_relational_features,
            )

            # 2. Deep Pre-RMSNorm + QK-Norm Transformer encoder stack
            self.blocks = nn.ModuleList(
                [
                    TransformerEncoderBlock(
                        d_model=d,
                        n_heads=config.n_heads,
                        ffn_dim=config.ffn_dim,
                        ffn_type=config.ffn_type,
                        qk_norm=config.qk_norm,
                        dropout=config.dropout,
                    )
                    for _ in range(config.n_layers)
                ]
            )
            self.final_norm = RMSNorm(d)

            # 3. Masked attention pooling + global state fusion
            self.attn_pool_score = nn.Linear(d, 1)
            self.global_proj = nn.Linear(2 * d, d)
            self.global_norm = RMSNorm(d)

            # 4. Unified 37-slot unit representation + spatial cross-attention fusion
            self.unit_slot_emb = nn.Parameter(torch.empty(UNIT_SLOTS, d))
            self.unit_cross_attn: Optional[SpatialUnitCrossAttention] = (
                SpatialUnitCrossAttention(
                    d_model=d,
                    n_heads=config.n_heads,
                    qk_norm=config.qk_norm,
                    dropout=config.dropout,
                )
                if config.use_spatial_cross_attn
                else None
            )

            # 4b. Module B: Season-agnostic Recipe Lookahead & Opponent Scout Positioning Awareness
            # Persistent ONLY when `use_recipe_lookahead=True` so legacy v1 checkpoints load cleanly with strict=True.
            persist_recipe = bool(config.use_recipe_lookahead)
            self.register_buffer(
                "item_stat_table",
                torch.zeros(MAX_ITEM_VOCAB, ITEM_STAT_DIM, dtype=torch.float32),
                persistent=persist_recipe,
            )
            self.register_buffer(
                "item_role_fit_table",
                torch.zeros(MAX_ITEM_VOCAB, NUM_ROLES, dtype=torch.float32),
                persistent=persist_recipe,
            )
            self.register_buffer(
                "recipe_craft_table",
                torch.zeros(MAX_ITEM_VOCAB, MAX_ITEM_VOCAB, dtype=torch.long),
                persistent=persist_recipe,
            )
            self.register_buffer(
                "item_vocab_size",
                torch.zeros(1, dtype=torch.long),
                persistent=persist_recipe,
            )

            self.recipe_lookahead: Optional[RecipeLookaheadModule] = (
                RecipeLookaheadModule(d_model=d, pair_hidden_dim=64)
                if config.use_recipe_lookahead
                else None
            )
            self.scout_positioning: Optional[ScoutPositioningModule] = (
                ScoutPositioningModule(
                    d_model=d,
                    n_heads=config.n_heads,
                    scout_attn_dim=config.scout_attn_dim,
                    qk_norm=config.qk_norm,
                    dropout=config.dropout,
                )
                if config.use_scout_positioning
                else None
            )

            # 5. Step-A Action-Type Head (tied prototype embeddings so all 10 rows receive dense grads)
            self.type_query_proj = nn.Linear(d, d)
            self.act_type_emb = nn.Parameter(torch.empty(NUM_ACTION_TYPES, d))
            self.act_type_bias = nn.Parameter(torch.zeros(NUM_ACTION_TYPES))
            self.orb_slot_emb = nn.Parameter(torch.empty(MAX_LOOT_ORBS, d))

            # 6. Step-B & Step-C 2-step Autoregressive Pointer Heads
            self.ptr_shop = PointerHead(d, p_dim)
            self.ptr_modal = PointerHead(d, p_dim)
            self.ptr_sell = PointerHead(d, p_dim)
            self.ptr_move_src = PointerHead(d, p_dim)
            self.ptr_move_dst = CondPointerHead(d, p_dim)
            self.ptr_item_src = PointerHead(d, p_dim)
            self.ptr_item_dst = CondPointerHead(d, p_dim)
            self.ptr_orb = PointerHead(d, p_dim)

            # Spatial relative move displacement bias MLP (shared across all 37x37 unit slot pairs)
            self.register_buffer("unit_pair_spatial", _build_unit_pair_spatial_features(), persistent=False)
            self.move_rel_mlp = nn.Sequential(
                nn.Linear(6, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )

            # 7. Multi-Head Critic & Auxiliary Heads (value + winrate + 8-way placement distribution)
            critic_mid = max(64, d // 2)
            self.critic_fc1 = nn.Linear(d, d)
            self.critic_norm1 = RMSNorm(d)
            self.critic_fc2 = nn.Linear(d, critic_mid)
            self.critic_norm2 = RMSNorm(critic_mid)
            self.placement_head = nn.Linear(critic_mid, NUM_PLACEMENTS)
            self.value_head = nn.Linear(critic_mid, 1)
            self.value_dist_proj = nn.Linear(NUM_PLACEMENTS, 1, bias=False)
            self.winrate_head = nn.Linear(critic_mid, 1)
            self.critic_trunk_grad_scale: float = 1.0

            if not _skip_init:
                self._init_weights(seed=config.seed)

        def _init_weights(self, seed: int) -> None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
            resid_std = 0.02 / math.sqrt(float(2 * self.config.n_layers))

            with torch.no_grad():
                for mod in self.modules():
                    if isinstance(mod, nn.Linear):
                        nn.init.trunc_normal_(mod.weight, mean=0.0, std=0.02, a=-0.04, b=0.04, generator=gen)
                        if mod.bias is not None:
                            mod.bias.zero_()
                    elif isinstance(mod, nn.Embedding):
                        nn.init.normal_(mod.weight, mean=0.0, std=0.02, generator=gen)
                    elif isinstance(mod, (RMSNorm, nn.LayerNorm)):
                        mod.weight.fill_(1.0)
                        if hasattr(mod, "bias") and mod.bias is not None:
                            mod.bias.zero_()

                nn.init.trunc_normal_(
                    self.input_encoder.group_w1, mean=0.0, std=0.02, a=-0.04, b=0.04, generator=gen
                )
                self.input_encoder.group_b1.zero_()
                nn.init.trunc_normal_(
                    self.input_encoder.group_skip_w, mean=0.0, std=0.02, a=-0.04, b=0.04, generator=gen
                )

                for blk in self.blocks:
                    nn.init.trunc_normal_(
                        blk.o_proj.weight, mean=0.0, std=resid_std, a=-2 * resid_std, b=2 * resid_std, generator=gen
                    )
                    if blk.ffn_type == "swiglu":
                        nn.init.trunc_normal_(
                            blk.down_proj.weight,
                            mean=0.0,
                            std=resid_std,
                            a=-2 * resid_std,
                            b=2 * resid_std,
                            generator=gen,
                        )
                    else:
                        nn.init.trunc_normal_(
                            blk.fc2.weight,
                            mean=0.0,
                            std=resid_std,
                            a=-2 * resid_std,
                            b=2 * resid_std,
                            generator=gen,
                        )
                if self.unit_cross_attn is not None:
                    nn.init.trunc_normal_(
                        self.unit_cross_attn.o_proj.weight,
                        mean=0.0,
                        std=resid_std,
                        a=-2 * resid_std,
                        b=2 * resid_std,
                        generator=gen,
                    )
                if self.recipe_lookahead is not None:
                    nn.init.normal_(self.recipe_lookahead.pair_bias_head.weight, mean=0.0, std=1e-3, generator=gen)
                    nn.init.trunc_normal_(
                        self.recipe_lookahead.item_proj.weight,
                        mean=0.0,
                        std=resid_std,
                        a=-2 * resid_std,
                        b=2 * resid_std,
                        generator=gen,
                    )
                    self.recipe_lookahead.item_gate.fill_(-1.0)
                if self.scout_positioning is not None:
                    nn.init.trunc_normal_(
                        self.scout_positioning.o_proj.weight,
                        mean=0.0,
                        std=resid_std,
                        a=-2 * resid_std,
                        b=2 * resid_std,
                        generator=gen,
                    )
                    self.scout_positioning.scout_gate.fill_(-1.0)
                    nn.init.normal_(self.scout_positioning.bias_src_fc2.weight, mean=0.0, std=0.02, generator=gen)
                    self.scout_positioning.bias_src_fc2.bias.zero_()
                    nn.init.normal_(self.scout_positioning.bias_dst_fc2.weight, mean=0.0, std=0.02, generator=gen)

                for param, std in (
                    (self.input_encoder.slot_emb, 0.02),
                    (self.input_encoder.hex_2d_emb, 0.02),
                    (self.input_encoder.hex_row_emb, 0.02),
                    (self.input_encoder.hex_col_emb, 0.02),
                    (self.input_encoder.bench_pos_emb, 0.02),
                    (self.unit_slot_emb, 0.02),
                    (self.orb_slot_emb, 0.02),
                    (self.act_type_emb, 0.05),
                ):
                    nn.init.normal_(param, mean=0.0, std=std, generator=gen)

                self.act_type_bias.zero_()
                nn.init.normal_(self.move_rel_mlp[2].weight, mean=0.0, std=1e-3, generator=gen)
                self.move_rel_mlp[2].bias.zero_()
                nn.init.normal_(self.placement_head.weight, mean=0.0, std=0.01, generator=gen)
                self.placement_head.bias.zero_()
                nn.init.normal_(self.value_head.weight, mean=0.0, std=0.01, generator=gen)
                self.value_head.bias.zero_()
                nn.init.normal_(self.value_dist_proj.weight, mean=0.0, std=0.01, generator=gen)
                nn.init.normal_(self.winrate_head.weight, mean=0.0, std=0.01, generator=gen)
                self.winrate_head.bias.zero_()

        def load_item_recipe_tables_from_dir(self, data_dir: str | Path) -> dict[str, int]:
            """Loads season item stat, role-fit, and recipe lookup tables from `data_dir/items.json` in-place."""
            tables = build_item_recipe_tables(data_dir)
            dev = self.item_stat_table.device
            with torch.no_grad():
                self.item_stat_table.copy_(tables["item_stat_table"].to(device=dev, dtype=torch.float32))
                self.item_role_fit_table.copy_(tables["item_role_fit_table"].to(device=dev, dtype=torch.float32))
                self.recipe_craft_table.copy_(tables["recipe_craft_table"].to(device=dev, dtype=torch.long))
                self.item_vocab_size.copy_(tables["item_vocab_size"].to(device=dev, dtype=torch.long))
            return {
                "item_vocab_size": int(self.item_vocab_size.item()),
                "active_recipe_pairs": int((self.recipe_craft_table > 0).sum().item()),
            }

        def trainable_param_count(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

        def param_breakdown(self) -> dict[str, int]:
            def _cnt(mod_or_params: Any) -> int:
                if mod_or_params is None:
                    return 0
                if isinstance(mod_or_params, nn.Module):
                    return sum(p.numel() for p in mod_or_params.parameters() if p.requires_grad)
                if isinstance(mod_or_params, nn.Parameter):
                    return mod_or_params.numel() if mod_or_params.requires_grad else 0
                return sum(_cnt(x) for x in mod_or_params if x is not None)

            input_enc = _cnt(self.input_encoder)
            blocks = _cnt(self.blocks) + _cnt(self.final_norm)
            global_fus = _cnt([self.attn_pool_score, self.global_proj, self.global_norm])
            spatial_unit = _cnt([self.unit_slot_emb, self.unit_cross_attn])
            recipe_la = _cnt(self.recipe_lookahead)
            scout_pos = _cnt(self.scout_positioning)
            action_heads = _cnt(
                [
                    self.type_query_proj,
                    self.act_type_emb,
                    self.act_type_bias,
                    self.orb_slot_emb,
                    self.ptr_shop,
                    self.ptr_modal,
                    self.ptr_sell,
                    self.ptr_move_src,
                    self.ptr_move_dst,
                    self.ptr_item_src,
                    self.ptr_item_dst,
                    self.ptr_orb,
                    self.move_rel_mlp,
                ]
            )
            critic_heads = _cnt(
                [
                    self.critic_fc1,
                    self.critic_norm1,
                    self.critic_fc2,
                    self.critic_norm2,
                    self.placement_head,
                    self.value_head,
                    self.value_dist_proj,
                    self.winrate_head,
                ]
            )
            total = self.trainable_param_count()
            total_buffers = sum(b.numel() for b in self.buffers())
            return {
                "input_encoder": input_enc,
                "transformer_blocks": blocks,
                "global_fusion": global_fus,
                "spatial_unit_cross_attn": spatial_unit,
                "recipe_lookahead": recipe_la,
                "scout_positioning": scout_pos,
                "action_heads": action_heads,
                "critic_heads": critic_heads,
                "total_trainable": total,
                "total_buffers": total_buffers,
            }

        def forward_raw_logits(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
            """Runs full backbone, masked SDPA, 37-slot cross-attention, all pointer heads, and multi-head critic.

            All action logits and critic outputs are returned in **FP32** for exact masked
            distributions and stable PPO/BC optimization even under BF16 AMP.
            """
            b = obs.shape[0]
            d = self.config.d_model

            # 1. Per-group stat-conditioned encoding + Fourier IDs + relational features + 2D hex spatial
            x, active_mask, board_present, board_rel_tid = self.input_encoder(obs)
            # SDPA boolean attn_mask: True = attend, False = mask out empty padding tokens (Token 0 always True)
            sdpa_mask = active_mask[:, None, None, :] if self.config.use_key_padding_mask else None

            # 2. Deep Transformer encoder stack with key-padding mask
            for blk in self.blocks:
                x = blk(x, attn_mask=sdpa_mask)
            h_out = self.final_norm(x)  # [B, 75, D]
            dt = h_out.dtype

            # 3. Active-token masked attention pooling + Global token fusion
            pool_scores = self.attn_pool_score(h_out).float().squeeze(-1)  # [B, 75]
            if self.config.use_key_padding_mask:
                pool_scores = pool_scores.masked_fill(~active_mask, float("-inf"))
            pool_weights = F.softmax(pool_scores, dim=-1).to(dtype=dt)
            attn_pooled = torch.bmm(pool_weights.unsqueeze(1), h_out).squeeze(1)  # [B, D]
            global_vec = F.silu(
                self.global_norm(self.global_proj(torch.cat([h_out[:, TOK_GLOBAL, :], attn_pooled], dim=-1)))
            )  # [B, D]

            # 4. Unified 37-slot entity representations (0..27 Blue board hexes + 28..36 bench)
            unit_base = (
                self.unit_slot_emb.to(dtype=dt) + self.input_encoder.unit_spatial_embeddings(dt)
            ).unsqueeze(0).expand(b, -1, -1)  # [B, 37, D]

            board_scatter = torch.zeros(b, BLUE_BOARD_SLOTS, d, device=h_out.device, dtype=dt)
            board_toks = h_out[:, TOK_BOARD_START:TOK_BOARD_END, :] * board_present.unsqueeze(-1).to(dtype=dt)
            board_scatter.scatter_add_(1, board_rel_tid.unsqueeze(-1).expand(-1, -1, d), board_toks)

            board_occ_cnt = torch.zeros(b, BLUE_BOARD_SLOTS, device=h_out.device, dtype=torch.float32)
            board_occ_cnt.scatter_add_(1, board_rel_tid, board_present.float())
            board_occ = board_occ_cnt > 0.5  # [B, 28]

            bench_present = obs[:, TOK_BENCH_START:TOK_BENCH_END, 1] > 0.5  # [B, 9]
            bench_toks = h_out[:, TOK_BENCH_START:TOK_BENCH_END, :] * bench_present.unsqueeze(-1).to(dtype=dt)

            unit_occ = torch.cat([board_occ, bench_present], dim=1).long()  # [B, 37]
            occ_emb = self.input_encoder.unit_occupied_emb(unit_occ).to(dtype=dt)  # [B, 37, D]
            unit_slots = unit_base + occ_emb + torch.cat([board_scatter, bench_toks], dim=1)  # [B, 37, D]
            if self.unit_cross_attn is not None:
                unit_slots = self.unit_cross_attn(unit_slots, h_out, attn_mask=sdpa_mask)

            # 5. Step-A Action-Type logits [B, 10] (tied prototype embeddings)
            type_q = self.type_query_proj(global_vec)  # [B, D]
            act_emb = self.act_type_emb.to(dtype=dt)
            type_scale = 1.0 / math.sqrt(float(d))
            type_logits = (
                F.linear(type_q, act_emb, None).float() * type_scale + self.act_type_bias.float()
            )  # [B, 10]

            # 6. Action-type conditioned queries for all parameterized pointer heads
            q_cond_all = global_vec.unsqueeze(1) + act_emb.unsqueeze(0)  # [B, 10, D]

            # Unified 37-slot clean raw unit features (strictly masked for key-padding invariance)
            unit_obs_37: Optional[torch.Tensor] = None
            unit_present_37: Optional[torch.Tensor] = None
            if self.recipe_lookahead is not None or self.scout_positioning is not None:
                board_obs_clean = (
                    obs[:, TOK_BOARD_START:TOK_BOARD_END, :].float() * board_present.float().unsqueeze(-1)
                )  # [B, 12, 32]
                board_obs_37 = torch.zeros(
                    b, BLUE_BOARD_SLOTS, TOKEN_DIM, device=h_out.device, dtype=torch.float32
                )
                board_obs_37.scatter_add_(
                    1, board_rel_tid.unsqueeze(-1).expand(-1, -1, TOKEN_DIM), board_obs_clean
                )
                board_obs_37 = board_obs_37 / board_occ_cnt.clamp_min(1.0).unsqueeze(-1)
                bench_obs_clean = (
                    obs[:, TOK_BENCH_START:TOK_BENCH_END, :].float() * bench_present.float().unsqueeze(-1)
                )  # [B, 9, 32]
                unit_obs_37 = torch.cat([board_obs_37, bench_obs_clean], dim=1)  # [B, 37, 32]
                unit_present_37 = torch.cat([board_occ, bench_present], dim=1)  # [B, 37]

            shop_logits = self.ptr_shop(q_cond_all[:, ACTION_BUY_SHOP], h_out[:, TOK_SHOP_START:TOK_SHOP_END]).float()
            modal_logits = self.ptr_modal(
                q_cond_all[:, ACTION_PICK_MODAL_CHOICE], h_out[:, TOK_MODAL_START:TOK_MODAL_END]
            ).float()
            sell_logits = self.ptr_sell(q_cond_all[:, ACTION_SELL_SLOT], unit_slots).float()

            if self.scout_positioning is not None:
                assert unit_obs_37 is not None and unit_present_37 is not None
                move_unit_slots, scout_pos_bias = self.scout_positioning(
                    obs, h_out, global_vec, unit_slots, unit_obs_37, unit_present_37
                )
            else:
                move_unit_slots = unit_slots
                scout_pos_bias = None

            move_src_logits = self.ptr_move_src(q_cond_all[:, ACTION_MOVE_OR_SWAP_UNIT], move_unit_slots).float()

            move_rel_bias = self.move_rel_mlp(self.unit_pair_spatial.to(dtype=dt)).float().squeeze(-1)  # [37, 37]
            move_dst_logits = (
                self.ptr_move_dst(q_cond_all[:, ACTION_MOVE_OR_SWAP_UNIT], move_unit_slots, move_unit_slots).float()
                + move_rel_bias.unsqueeze(0)
            )  # [B, 37, 37]
            if scout_pos_bias is not None:
                move_dst_logits = move_dst_logits + scout_pos_bias

            item_tokens = h_out[:, TOK_ITEM_START:TOK_ITEM_END]  # [B, 15, D]
            if self.recipe_lookahead is not None:
                assert unit_obs_37 is not None and unit_present_37 is not None
                item_tokens, recipe_dst_bias = self.recipe_lookahead(
                    obs,
                    item_tokens,
                    unit_obs_37,
                    unit_present_37,
                    self.item_stat_table,
                    self.item_role_fit_table,
                    self.recipe_craft_table,
                    self.item_vocab_size,
                )
            else:
                recipe_dst_bias = None

            item_src_logits = self.ptr_item_src(
                q_cond_all[:, ACTION_APPLY_ITEM_OR_CONSUMABLE], item_tokens
            ).float()
            item_dst_logits = self.ptr_item_dst(
                q_cond_all[:, ACTION_APPLY_ITEM_OR_CONSUMABLE], item_tokens, unit_slots
            ).float()  # [B, 15, 37]
            if recipe_dst_bias is not None:
                item_dst_logits = item_dst_logits + recipe_dst_bias

            orb_keys = h_out[:, TOK_ORB_START:TOK_ORB_END] + self.orb_slot_emb.to(dtype=dt).unsqueeze(0)
            orb_logits = self.ptr_orb(q_cond_all[:, ACTION_COLLECT_LOOT_ORB], orb_keys).float()

            # 7. Multi-Head Critic (8-way placement distribution + expected LP value + winrate)
            c_scale = float(getattr(self, "critic_trunk_grad_scale", 1.0))
            if c_scale <= 0.0:
                critic_in = global_vec.detach()
            elif c_scale < 1.0:
                critic_in = global_vec * c_scale + global_vec.detach() * (1.0 - c_scale)
            else:
                critic_in = global_vec
            ch = F.silu(self.critic_norm1(self.critic_fc1(critic_in)))
            ch = F.silu(self.critic_norm2(self.critic_fc2(ch)))
            placement_logits = self.placement_head(ch).float()  # [B, 8]
            placement_probs = F.softmax(placement_logits, dim=-1)  # [B, 8]
            value = (
                self.value_head(ch).float().squeeze(-1)
                + F.linear(placement_probs, self.value_dist_proj.weight.float()).squeeze(-1)
            )  # [B]
            winrate_logit = self.winrate_head(ch).float().squeeze(-1) + 0.05 * value
            winrate_pred = torch.sigmoid(winrate_logit)

            return {
                "type_logits": type_logits,
                "shop_logits": shop_logits,
                "modal_logits": modal_logits,
                "sell_logits": sell_logits,
                "move_src_logits": move_src_logits,
                "move_dst_logits": move_dst_logits,
                "item_src_logits": item_src_logits,
                "item_dst_logits": item_dst_logits,
                "orb_logits": orb_logits,
                "value": value,
                "winrate_logit": winrate_logit,
                "winrate_pred": winrate_pred,
                "placement_logits": placement_logits,
                "placement_probs": placement_probs,
            }

        def forward_distributions(
            self,
            obs: torch.Tensor,
            mask_bool: torch.Tensor,
        ) -> dict[str, Any]:
            """Computes exact conditional FP32 distributions, exact chain-rule entropy, and decoupled entropies."""
            raw = self.forward_raw_logits(obs)
            eff = build_effective_mask_tensors(mask_bool)

            p_type, lp_type, h_type, any_type, em_type, ml_type, lpr_type = _masked_dist_fp32(
                raw["type_logits"], eff.types
            )
            p_shop, lp_shop, h_shop, _, em_shop, ml_shop, lpr_shop = _masked_dist_fp32(
                raw["shop_logits"], eff.buy_shop
            )
            p_modal, lp_modal, h_modal, _, em_modal, ml_modal, lpr_modal = _masked_dist_fp32(
                raw["modal_logits"], eff.pick_modal
            )
            p_sell, lp_sell, h_sell, _, em_sell, ml_sell, lpr_sell = _masked_dist_fp32(
                raw["sell_logits"], eff.sell_slot
            )
            p_msrc, lp_msrc, h_msrc, _, em_msrc, ml_msrc, lpr_msrc = _masked_dist_fp32(
                raw["move_src_logits"], eff.move_src
            )
            p_mdst, lp_mdst, h_mdst, _, em_mdst, ml_mdst, lpr_mdst = _masked_dist_fp32(
                raw["move_dst_logits"], eff.move_dst
            )
            p_isrc, lp_isrc, h_isrc, _, em_isrc, ml_isrc, lpr_isrc = _masked_dist_fp32(
                raw["item_src_logits"], eff.item_src
            )
            p_idst, lp_idst, h_idst, _, em_idst, ml_idst, lpr_idst = _masked_dist_fp32(
                raw["item_dst_logits"], eff.item_dst
            )
            p_orb, lp_orb, h_orb, _, em_orb, ml_orb, lpr_orb = _masked_dist_fp32(
                raw["orb_logits"], eff.collect_orb
            )

            # Exact chain-rule conditional entropy:
            # H(A_type, A0, A1) = H(A_type) + E[H(A0 | A_type)] + E[H(A1 | A_type, A0)]
            h_arg0_cond = (
                p_type[:, ACTION_BUY_SHOP] * h_shop
                + p_type[:, ACTION_PICK_MODAL_CHOICE] * h_modal
                + p_type[:, ACTION_SELL_SLOT] * h_sell
                + p_type[:, ACTION_MOVE_OR_SWAP_UNIT] * h_msrc
                + p_type[:, ACTION_APPLY_ITEM_OR_CONSUMABLE] * h_isrc
                + p_type[:, ACTION_COLLECT_LOOT_ORB] * h_orb
            )
            h_arg1_cond = (
                p_type[:, ACTION_MOVE_OR_SWAP_UNIT] * (p_msrc * h_mdst).sum(dim=-1)
                + p_type[:, ACTION_APPLY_ITEM_OR_CONSUMABLE] * (p_isrc * h_idst).sum(dim=-1)
            )
            exact_entropy = torch.where(
                any_type,
                (h_type + h_arg0_cond + h_arg1_cond).clamp_min(0.0),
                torch.zeros_like(h_type),
            )

            # Decoupled entropies: stop-grad weighting on sub_entropy eliminates high-branching MoveOrSwap bias
            type_entropy = torch.where(any_type, h_type.clamp_min(0.0), torch.zeros_like(h_type))
            p_type_det = p_type.detach()
            p_msrc_det = p_msrc.detach()
            p_isrc_det = p_isrc.detach()
            sub_entropy = torch.where(
                any_type,
                (
                    p_type_det[:, ACTION_BUY_SHOP] * h_shop
                    + p_type_det[:, ACTION_PICK_MODAL_CHOICE] * h_modal
                    + p_type_det[:, ACTION_SELL_SLOT] * h_sell
                    + p_type_det[:, ACTION_MOVE_OR_SWAP_UNIT] * (h_msrc + (p_msrc_det * h_mdst).sum(dim=-1))
                    + p_type_det[:, ACTION_APPLY_ITEM_OR_CONSUMABLE] * (h_isrc + (p_isrc_det * h_idst).sum(dim=-1))
                    + p_type_det[:, ACTION_COLLECT_LOOT_ORB] * h_orb
                ).clamp_min(0.0),
                torch.zeros_like(h_type),
            )

            return {
                "raw": raw,
                "eff": eff,
                "any_type": any_type,
                "p_type": p_type,
                "lp_type": lp_type,
                "masked_type_logits": ml_type,
                "em_type": em_type,
                "lpr_type": lpr_type,
                "lp_shop": lp_shop,
                "ml_shop": ml_shop,
                "em_shop": em_shop,
                "lpr_shop": lpr_shop,
                "lp_modal": lp_modal,
                "ml_modal": ml_modal,
                "em_modal": em_modal,
                "lpr_modal": lpr_modal,
                "lp_sell": lp_sell,
                "ml_sell": ml_sell,
                "em_sell": em_sell,
                "lpr_sell": lpr_sell,
                "lp_msrc": lp_msrc,
                "ml_msrc": ml_msrc,
                "em_msrc": em_msrc,
                "lpr_msrc": lpr_msrc,
                "lp_mdst": lp_mdst,
                "ml_mdst": ml_mdst,
                "em_mdst": em_mdst,
                "lpr_mdst": lpr_mdst,
                "lp_isrc": lp_isrc,
                "ml_isrc": ml_isrc,
                "em_isrc": em_isrc,
                "lpr_isrc": lpr_isrc,
                "lp_idst": lp_idst,
                "ml_idst": ml_idst,
                "em_idst": em_idst,
                "lpr_idst": lpr_idst,
                "lp_orb": lp_orb,
                "ml_orb": ml_orb,
                "em_orb": em_orb,
                "lpr_orb": lpr_orb,
                "exact_entropy": exact_entropy,
                "type_entropy": type_entropy,
                "sub_entropy": sub_entropy,
                "value": raw["value"],
                "winrate_logit": raw["winrate_logit"],
                "winrate_pred": raw["winrate_pred"],
                "placement_logits": raw["placement_logits"],
                "placement_probs": raw["placement_probs"],
            }

        @staticmethod
        def gather_joint_log_prob_parts(
            dist: Mapping[str, Any],
            actions: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Computes `(joint_lp, type_lp, sub_lp, valid_action)` where `joint_lp == type_lp + sub_lp`."""
            eff: EffectiveMaskTensors = dist["eff"]
            a_type = actions[:, 0]
            arg0 = actions[:, 1]
            arg1 = actions[:, 2]
            b = a_type.shape[0]
            b_idx = torch.arange(b, device=a_type.device)

            t_safe = a_type.clamp(0, NUM_ACTION_TYPES - 1)
            a0_shop = arg0.clamp(0, SHOP_SLOTS - 1)
            a0_modal = arg0.clamp(0, MODAL_SLOTS - 1)
            a0_unit = arg0.clamp(0, UNIT_SLOTS - 1)
            a0_item = arg0.clamp(0, ITEM_SLOTS - 1)
            a0_orb = arg0.clamp(0, MAX_LOOT_ORBS - 1)
            a1_unit = arg1.clamp(0, UNIT_SLOTS - 1)

            valid_type = (a_type >= 0) & (a_type < NUM_ACTION_TYPES) & eff.types[b_idx, t_safe]
            lp_t = dist["lp_type"][b_idx, t_safe]

            is_shop = a_type == ACTION_BUY_SHOP
            is_modal = a_type == ACTION_PICK_MODAL_CHOICE
            is_sell = a_type == ACTION_SELL_SLOT
            is_move = a_type == ACTION_MOVE_OR_SWAP_UNIT
            is_item = a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE
            is_orb = a_type == ACTION_COLLECT_LOOT_ORB

            zeros = torch.zeros_like(lp_t)
            ones_b = torch.ones_like(valid_type)

            valid_a0 = ones_b
            valid_a0 = torch.where(is_shop, (arg0 >= 0) & (arg0 < SHOP_SLOTS) & eff.buy_shop[b_idx, a0_shop], valid_a0)
            valid_a0 = torch.where(is_modal, (arg0 >= 0) & (arg0 < MODAL_SLOTS) & eff.pick_modal[b_idx, a0_modal], valid_a0)
            valid_a0 = torch.where(is_sell, (arg0 >= 0) & (arg0 < UNIT_SLOTS) & eff.sell_slot[b_idx, a0_unit], valid_a0)
            valid_a0 = torch.where(is_move, (arg0 >= 0) & (arg0 < UNIT_SLOTS) & eff.move_src[b_idx, a0_unit], valid_a0)
            valid_a0 = torch.where(is_item, (arg0 >= 0) & (arg0 < ITEM_SLOTS) & eff.item_src[b_idx, a0_item], valid_a0)
            valid_a0 = torch.where(is_orb, (arg0 >= 0) & (arg0 < MAX_LOOT_ORBS) & eff.collect_orb[b_idx, a0_orb], valid_a0)

            valid_a1 = ones_b
            valid_a1 = torch.where(
                is_move, (arg1 >= 0) & (arg1 < UNIT_SLOTS) & eff.move_dst[b_idx, a0_unit, a1_unit], valid_a1
            )
            valid_a1 = torch.where(
                is_item, (arg1 >= 0) & (arg1 < UNIT_SLOTS) & eff.item_dst[b_idx, a0_item, a1_unit], valid_a1
            )

            lp0 = zeros
            lp0 = torch.where(is_shop, dist["lp_shop"][b_idx, a0_shop], lp0)
            lp0 = torch.where(is_modal, dist["lp_modal"][b_idx, a0_modal], lp0)
            lp0 = torch.where(is_sell, dist["lp_sell"][b_idx, a0_unit], lp0)
            lp0 = torch.where(is_move, dist["lp_msrc"][b_idx, a0_unit], lp0)
            lp0 = torch.where(is_item, dist["lp_isrc"][b_idx, a0_item], lp0)
            lp0 = torch.where(is_orb, dist["lp_orb"][b_idx, a0_orb], lp0)

            lp1 = zeros
            lp1 = torch.where(is_move, dist["lp_mdst"][b_idx, a0_unit, a1_unit], lp1)
            lp1 = torch.where(is_item, dist["lp_idst"][b_idx, a0_item, a1_unit], lp1)

            valid_action = valid_type & valid_a0 & valid_a1
            type_lp = torch.where(valid_action, lp_t, zeros)
            sub_lp = torch.where(valid_action, lp0 + lp1, zeros)
            joint_lp = type_lp + sub_lp
            return joint_lp, type_lp, sub_lp, valid_action

        @staticmethod
        def gather_joint_log_prob(
            dist: Mapping[str, Any],
            actions: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Computes exact joint `log_prob(a_type, arg0, arg1)` and `valid_action` mask `[B]`."""
            joint_lp, _, _, valid_action = GpuEntityTransformerNet.gather_joint_log_prob_parts(dist, actions)
            return joint_lp, valid_action

        @staticmethod
        def sample_or_argmax_actions(
            dist: Mapping[str, Any],
            *,
            deterministic: bool,
            temperature: float = 1.0,
            generator: Optional[torch.Generator] = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Samples (or takes greedy argmax of) 100%-legal `(a_type, arg0, arg1)` tuples `[B, 3]`."""
            any_type: torch.Tensor = dist["any_type"]
            b = any_type.shape[0]
            device = any_type.device
            b_idx = torch.arange(b, device=device)

            a_type = _sample_from_masked_logits(
                dist["masked_type_logits"],
                dist["em_type"],
                deterministic=deterministic,
                temperature=temperature,
                generator=generator,
            )
            shop_idx = _sample_from_masked_logits(
                dist["ml_shop"],
                dist["em_shop"],
                deterministic=deterministic,
                temperature=temperature,
                generator=generator,
            )
            modal_idx = _sample_from_masked_logits(
                dist["ml_modal"],
                dist["em_modal"],
                deterministic=deterministic,
                temperature=temperature,
                generator=generator,
            )
            sell_idx = _sample_from_masked_logits(
                dist["ml_sell"],
                dist["em_sell"],
                deterministic=deterministic,
                temperature=temperature,
                generator=generator,
            )
            move_src = _sample_from_masked_logits(
                dist["ml_msrc"],
                dist["em_msrc"],
                deterministic=deterministic,
                temperature=temperature,
                generator=generator,
            )
            move_dst = _sample_from_masked_logits(
                dist["ml_mdst"][b_idx, move_src],
                dist["em_mdst"][b_idx, move_src],
                deterministic=deterministic,
                temperature=temperature,
                generator=generator,
            )
            item_src = _sample_from_masked_logits(
                dist["ml_isrc"],
                dist["em_isrc"],
                deterministic=deterministic,
                temperature=temperature,
                generator=generator,
            )
            item_dst = _sample_from_masked_logits(
                dist["ml_idst"][b_idx, item_src],
                dist["em_idst"][b_idx, item_src],
                deterministic=deterministic,
                temperature=temperature,
                generator=generator,
            )
            orb_idx = _sample_from_masked_logits(
                dist["ml_orb"],
                dist["em_orb"],
                deterministic=deterministic,
                temperature=temperature,
                generator=generator,
            )

            zeros = torch.zeros_like(a_type)
            arg0 = zeros
            arg0 = torch.where(a_type == ACTION_BUY_SHOP, shop_idx, arg0)
            arg0 = torch.where(a_type == ACTION_PICK_MODAL_CHOICE, modal_idx, arg0)
            arg0 = torch.where(a_type == ACTION_SELL_SLOT, sell_idx, arg0)
            arg0 = torch.where(a_type == ACTION_MOVE_OR_SWAP_UNIT, move_src, arg0)
            arg0 = torch.where(a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE, item_src, arg0)
            arg0 = torch.where(a_type == ACTION_COLLECT_LOOT_ORB, orb_idx, arg0)

            arg1 = zeros
            arg1 = torch.where(a_type == ACTION_MOVE_OR_SWAP_UNIT, move_dst, arg1)
            arg1 = torch.where(a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE, item_dst, arg1)

            fallback_t = torch.full_like(a_type, ACTION_END_PREP_PHASE)
            a_type = torch.where(any_type, a_type, fallback_t)
            arg0 = torch.where(any_type, arg0, zeros)
            arg1 = torch.where(any_type, arg1, zeros)

            actions = torch.stack([a_type, arg0, arg1], dim=-1)  # [B, 3]
            joint_lp, _ = GpuEntityTransformerNet.gather_joint_log_prob(dist, actions)
            return actions, joint_lp

        def forward(self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None) -> dict[str, Any]:
            if mask is None:
                return self.forward_raw_logits(obs)
            mask_b = (mask != 0) if mask.dtype != torch.bool else mask
            return self.forward_distributions(obs, mask_b)


# ---------------------------------------------------------------------------
# Drop-In High-Level Policy Wrapper (`GpuEntityTransformerPolicy`)
# ---------------------------------------------------------------------------


class GpuEntityTransformerPolicy:
    """High-level G2-locked PyTorch GPU Entity Transformer Policy (>18M params, RTX 5080).

    Drop-in compatible with `autotft_rl.model.EntityTransformerPolicy` and `DualBrainTftBenchSolver`,
    plus GPU-native tensor APIs for `gpu_trainer.py` (decoupled `type_entropy`/`sub_entropy`,
    masked `type_logits` for exact analytic BC-KL, 8-way `placement_logits`, and `.pt` + `.meta.json`
    fast binary checkpoints).
    """

    def __init__(
        self,
        config: Optional[GpuEntityTransformerConfig] = None,
        *,
        data_dir: Optional[str | Path] = None,
        net: Optional[Any] = None,
        tft_py_mod: Optional[Any] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        _require_torch()
        cfg = config if config is not None else GpuEntityTransformerConfig()
        cfg.validate()

        contract_meta: Optional[dict[str, Any]] = None
        if data_dir is not None:
            contract_meta = resolve_contract_metadata(data_dir, tft_py_mod=tft_py_mod)
            if not cfg.vocab_hash:
                cfg = GpuEntityTransformerConfig.from_dict(
                    {
                        **cfg.to_dict(),
                        "vocab_hash": str(contract_meta["vocab_hash"]),
                        "patch": str(contract_meta["patch"]),
                    }
                )

        self._config: GpuEntityTransformerConfig = cfg
        self._device: torch.device = _resolve_device(cfg.device)
        self._ensure_tf32_mode()

        self._use_amp, self._amp_dtype = _resolve_amp_dtype(cfg.amp_dtype, self._device, cfg.use_amp)
        self._model_id: str = str(cfg.model_id)
        self._parent_id: Optional[str] = cfg.parent_id
        self._vocab_hash: str = str(cfg.vocab_hash)
        self._patch: str = str(cfg.patch)
        self._step_count: int = 0
        self._eval_metrics: dict[str, Any] = {}
        self._metadata: dict[str, Any] = dict(metadata or {})
        self._metadata.setdefault("model_id", self._model_id)
        self._metadata.setdefault("parent_id", self._parent_id)
        self._metadata.setdefault("created_at", utc_now_iso())

        self._net: GpuEntityTransformerNet = (
            net if net is not None else GpuEntityTransformerNet(cfg)
        ).to(self._device)
        if data_dir is not None and (net is None or int(self._net.item_vocab_size.item()) == 0):
            self._net.load_item_recipe_tables_from_dir(data_dir)

        # Lazy B=1 CUDA Graph state (activates automatically after 2 warmup calls on CUDA)
        self._b1_calls: int = 0
        self._b1_graph: Optional[Any] = None
        self._b1_graph_failed: bool = False
        self._b1_graph_tf32: Optional[bool] = None
        self._b1_static_obs: Optional[torch.Tensor] = None
        self._b1_static_mask: Optional[torch.Tensor] = None
        self._b1_out_pack: Optional[torch.Tensor] = None

        if cfg.enforce_min_params:
            validate_full_scale_param_count(self.param_count, cfg.min_param_count)

        self._optimizer: torch.optim.AdamW = self._build_optimizer()
        self._scaler: Optional[Any] = (
            torch.amp.GradScaler("cuda", enabled=(self._use_amp and self._amp_dtype == torch.float16))
            if self._device.type == "cuda"
            else None
        )

        self._latency = LatencyTracker(budget_ms=cfg.latency_budget_ms)
        self.illegal_action_count: int = 0
        self.migration_history: list[dict[str, Any]] = list(
            self._metadata.get("migration_history", [])
        )

        self._metadata["patch"] = self._patch
        self._metadata["vocab_hash"] = self._vocab_hash
        self._metadata["contract_version"] = OBS_CONTRACT_VERSION
        self._metadata["param_count"] = self.param_count
        self._metadata["device"] = str(self._device)

        if contract_meta is not None:
            self.validate_contract(
                expected_vocab_hash=str(contract_meta["vocab_hash"]),
                expected_patch=str(contract_meta["patch"]),
                expected_contract_version=int(contract_meta["contract_version"]),
            )

    @classmethod
    def for_datapack(
        cls,
        data_dir: str | Path,
        config: Optional[GpuEntityTransformerConfig] = None,
        *,
        model_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> "GpuEntityTransformerPolicy":
        """Creates a new `GpuEntityTransformerPolicy` strictly locked to `data_dir`'s G2 vocab_hash."""
        meta = resolve_contract_metadata(data_dir, tft_py_mod=tft_py_mod)
        base = config.to_dict() if config is not None else GpuEntityTransformerConfig().to_dict()
        base["vocab_hash"] = str(meta["vocab_hash"])
        base["patch"] = str(meta["patch"])
        if model_id is not None:
            base["model_id"] = str(model_id)
        if parent_id is not None:
            base["parent_id"] = parent_id
        return cls(
            GpuEntityTransformerConfig.from_dict(base),
            data_dir=data_dir,
            tft_py_mod=tft_py_mod,
        )

    # -----------------------------------------------------------------------
    # Optimizer & Autocast Helpers
    # -----------------------------------------------------------------------

    def _build_optimizer(self) -> "torch.optim.AdamW":
        decay_params: list[torch.nn.Parameter] = []
        no_decay_params: list[torch.nn.Parameter] = []
        no_decay_keywords = ("emb", "bias", "norm", "_ln")
        for name, param in self._net.named_parameters():
            if not param.requires_grad:
                continue
            lname = name.lower()
            if param.ndim < 2 or any(k in lname for k in no_decay_keywords):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        groups = [
            {"params": decay_params, "weight_decay": float(self._config.weight_decay)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        kwargs: dict[str, Any] = {
            "lr": float(self._config.lr),
            "betas": tuple(float(x) for x in self._config.betas),
            "eps": float(self._config.adam_eps),
        }
        if self._device.type == "cuda":
            try:
                return torch.optim.AdamW(groups, fused=True, **kwargs)
            except Exception:
                pass
        return torch.optim.AdamW(groups, **kwargs)

    def _ensure_tf32_mode(self) -> None:
        if self._device.type == "cuda":
            want = bool(self._config.allow_tf32)
            if torch.backends.cuda.matmul.allow_tf32 != want:
                torch.backends.cuda.matmul.allow_tf32 = want
                torch.backends.cudnn.allow_tf32 = want
                if hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision("high" if want else "highest")

    def _reset_b1_graph(self) -> None:
        self._b1_graph = None
        self._b1_static_obs = None
        self._b1_static_mask = None
        self._b1_out_pack = None
        self._b1_graph_tf32 = None
        self._b1_calls = 0

    def _run_b1_pack(self, obs_t: "torch.Tensor", mask_t: "torch.Tensor") -> "torch.Tensor":
        """Runs single-state forward + deterministic argmax and packs `[18 + 2040]` FP32 outputs."""
        with self._autocast_ctx(batch_size=1, for_inference=True):
            dist = self._net.forward_distributions(obs_t, mask_t)
        det_actions, det_lp = self._net.sample_or_argmax_actions(dist, deterministic=True)
        return torch.cat(
            [
                det_actions[0].float(),
                det_lp.view(1),
                dist["any_type"].float().view(1),
                dist["value"].view(1),
                dist["exact_entropy"].view(1),
                dist["type_entropy"].view(1),
                dist["sub_entropy"].view(1),
                dist["winrate_pred"].view(1),
                dist["placement_probs"].view(NUM_PLACEMENTS),
                dist["lpr_type"].view(NUM_ACTION_TYPES),
                dist["lpr_shop"].view(SHOP_SLOTS),
                dist["lpr_modal"].view(MODAL_SLOTS),
                dist["lpr_sell"].view(UNIT_SLOTS),
                dist["lpr_msrc"].view(UNIT_SLOTS),
                dist["lpr_mdst"].reshape(UNIT_SLOTS * UNIT_SLOTS),
                dist["lpr_isrc"].view(ITEM_SLOTS),
                dist["lpr_idst"].reshape(ITEM_SLOTS * UNIT_SLOTS),
                dist["lpr_orb"].view(MAX_LOOT_ORBS),
            ],
            dim=0,
        )

    def _capture_b1_graph(self, obs_t: "torch.Tensor", mask_t: "torch.Tensor") -> bool:
        try:
            static_obs = obs_t.clone()
            static_mask = mask_t.clone()
            side = torch.cuda.Stream(device=self._device)
            side.wait_stream(torch.cuda.current_stream(device=self._device))
            with torch.cuda.stream(side):
                with torch.inference_mode():
                    for _ in range(3):
                        _ = self._run_b1_pack(static_obs, static_mask)
            torch.cuda.current_stream(device=self._device).wait_stream(side)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                with torch.inference_mode():
                    out_pack = self._run_b1_pack(static_obs, static_mask)

            self._b1_static_obs = static_obs
            self._b1_static_mask = static_mask
            self._b1_out_pack = out_pack
            self._b1_graph = g
            self._b1_graph_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
            return True
        except Exception:
            self._b1_graph = None
            self._b1_graph_failed = True
            return False

    def _reset_optimizer(self) -> None:
        self._optimizer = self._build_optimizer()

    def _autocast_ctx(self, *, batch_size: Optional[int] = None, for_inference: bool = False) -> Any:
        # On tiny single-state inference (B<=4), FP32+TF32 avoids BF16 autocast dispatch overhead on RTX 5080
        if not self._use_amp:
            return nullcontext()
        if for_inference and batch_size is not None and batch_size <= 4:
            return nullcontext()
        return torch.amp.autocast(device_type=self._device.type, dtype=self._amp_dtype, enabled=True)

    # -----------------------------------------------------------------------
    # Properties (Full Parity with `EntityTransformerPolicy`)
    # -----------------------------------------------------------------------

    @property
    def net(self) -> "GpuEntityTransformerNet":
        return self._net

    @property
    def model(self) -> "GpuEntityTransformerNet":
        return self._net

    @property
    def backend(self) -> "GpuEntityTransformerNet":
        return self._net

    @property
    def optimizer(self) -> "torch.optim.AdamW":
        return self._optimizer

    @property
    def config(self) -> GpuEntityTransformerConfig:
        return self._config

    @property
    def device(self) -> "torch.device":
        return self._device

    @property
    def amp_dtype(self) -> "torch.dtype":
        return self._amp_dtype

    @property
    def use_amp(self) -> bool:
        return self._use_amp

    @property
    def model_id(self) -> str:
        return self._model_id

    @model_id.setter
    def model_id(self, value: str) -> None:
        self._model_id = str(value)
        self._config.model_id = self._model_id
        self._metadata["model_id"] = self._model_id

    @property
    def parent_id(self) -> Optional[str]:
        return self._parent_id

    @parent_id.setter
    def parent_id(self, value: Optional[str]) -> None:
        self._parent_id = value
        self._config.parent_id = value
        self._metadata["parent_id"] = value

    @property
    def d_model(self) -> int:
        return int(self._config.d_model)

    @property
    def n_heads(self) -> int:
        return int(self._config.n_heads)

    @property
    def n_layers(self) -> int:
        return int(self._config.n_layers)

    @property
    def ffn_dim(self) -> int:
        return int(self._config.ffn_dim)

    @property
    def param_count(self) -> int:
        return int(self._net.trainable_param_count())

    @property
    def vocab_hash(self) -> str:
        return str(self._vocab_hash)

    @property
    def patch(self) -> str:
        return str(self._patch)

    @property
    def contract_version(self) -> int:
        return OBS_CONTRACT_VERSION

    @property
    def obs_shape(self) -> tuple[int, int]:
        return (NUM_TOKENS, TOKEN_DIM)

    @property
    def action_mask_len(self) -> int:
        return ACTION_MASK_LEN

    @property
    def step_count(self) -> int:
        return int(self._step_count)

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    @property
    def eval_metrics(self) -> dict[str, Any]:
        return dict(self._eval_metrics)

    def update_eval_metrics(self, metrics: Mapping[str, Any]) -> None:
        self._eval_metrics.update(dict(metrics))
        self._metadata["eval_metrics"] = dict(self._eval_metrics)

    @property
    def latency_stats(self) -> dict[str, Any]:
        return self._latency.summary()

    def reset_latency_stats(self) -> None:
        self._latency.reset()

    def set_lr(self, lr: float) -> None:
        val = float(lr)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"lr must be finite and >= 0, got {lr}")
        self._config.lr = val
        for group in self._optimizer.param_groups:
            group["lr"] = val

    def param_breakdown(self) -> dict[str, int]:
        return self._net.param_breakdown()

    def architecture_info(self) -> dict[str, Any]:
        return {
            "class": "GpuEntityTransformerNet",
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "ffn_dim": self.ffn_dim,
            "ffn_type": self._config.ffn_type,
            "ptr_dim": self._config.ptr_dim,
            "norm_type": "Pre-RMSNorm",
            "qk_norm": self._config.qk_norm,
            "key_padding_mask": self._config.use_key_padding_mask,
            "fourier_ids": self._config.use_fourier_ids,
            "relational_features": self._config.use_relational_features,
            "spatial_cross_attn": self._config.use_spatial_cross_attn,
            "recipe_lookahead": self._config.use_recipe_lookahead,
            "scout_positioning": self._config.use_scout_positioning,
            "scout_attn_dim": self._config.scout_attn_dim,
            "aux_heads": ["value", "winrate_pred", "placement_logits_8way"],
            "param_breakdown": self.param_breakdown(),
        }

    # -----------------------------------------------------------------------
    # G2 Contract Lock Validation
    # -----------------------------------------------------------------------

    def validate_contract(
        self,
        *,
        expected_vocab_hash: Optional[str] = None,
        expected_patch: Optional[str] = None,
        expected_contract_version: int = OBS_CONTRACT_VERSION,
        data_dir: Optional[str | Path] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Strictly validates G2 Contract v1 invariants; raises `ContractValidationError` on drift."""
        if data_dir is not None:
            meta = resolve_contract_metadata(data_dir, tft_py_mod=tft_py_mod)
            if expected_vocab_hash is None:
                expected_vocab_hash = str(meta["vocab_hash"])
            if expected_patch is None:
                expected_patch = str(meta["patch"])

        errors: list[str] = []
        if self.contract_version != int(expected_contract_version):
            errors.append(
                f"contract_version mismatch: model={self.contract_version} != expected={expected_contract_version}"
            )
        if list(self.obs_shape) != [NUM_TOKENS, TOKEN_DIM]:
            errors.append(
                f"obs_shape mismatch: model={list(self.obs_shape)} != [{NUM_TOKENS}, {TOKEN_DIM}]"
            )
        if self.action_mask_len != ACTION_MASK_LEN:
            errors.append(
                f"action_mask_len mismatch: model={self.action_mask_len} != {ACTION_MASK_LEN}"
            )
        if self._config.enforce_min_params and self.param_count < self._config.min_param_count:
            errors.append(
                f"param_count {self.param_count:,} < required floor {self._config.min_param_count:,}"
            )
        if expected_vocab_hash is not None:
            if not self.vocab_hash:
                errors.append(f"model vocab_hash is empty (expected {expected_vocab_hash!r})")
            elif self.vocab_hash != str(expected_vocab_hash):
                errors.append(
                    f"vocab_hash mismatch: model={self.vocab_hash!r} != expected={expected_vocab_hash!r}"
                )
        if expected_patch is not None and self.patch != str(expected_patch):
            errors.append(f"patch mismatch: model={self.patch!r} != expected={expected_patch!r}")

        if errors:
            raise ContractValidationError(
                f"G2 Contract validation failed for model {self.model_id!r}: " + "; ".join(errors)
            )

        return {
            "valid": True,
            "model_id": self.model_id,
            "contract_version": self.contract_version,
            "vocab_hash": self.vocab_hash,
            "patch": self.patch,
            "obs_shape": list(self.obs_shape),
            "action_mask_len": self.action_mask_len,
            "param_count": self.param_count,
            "device": str(self._device),
        }

    # -----------------------------------------------------------------------
    # Inference & Evaluation (Single, Batched, Dual-Brain, GPU-Native Tensor)
    # -----------------------------------------------------------------------

    def _make_generator(self, seed: int) -> "torch.Generator":
        gen = torch.Generator(device=self._device)
        gen.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
        return gen

    def forward_policy(
        self,
        obs: Any,
        mask: Any,
        *,
        batch_size: Optional[int] = None,
    ) -> dict[str, Any]:
        """Differentiable GPU policy & critic forward returning full masked distributions & aux heads."""
        self._ensure_tf32_mode()
        obs_t = _obs_to_tensor(obs, batch_size, self._device)
        b = int(obs_t.shape[0])
        mask_t = _mask_to_tensor(mask, b, self._device)
        with self._autocast_ctx():
            dist = self._net.forward_distributions(obs_t, mask_t)
        return {
            "type_logits": dist["masked_type_logits"],
            "type_log_probs": dist["lp_type"],
            "type_probs": dist["p_type"],
            "exact_entropy": dist["exact_entropy"],
            "type_entropy": dist["type_entropy"],
            "sub_entropy": dist["sub_entropy"],
            "type_entropies": dist["type_entropy"],
            "sub_entropies": dist["sub_entropy"],
            "value": dist["value"],
            "winrate_logit": dist["winrate_logit"],
            "winrate_pred": dist["winrate_pred"],
            "placement_logits": dist["placement_logits"],
            "placement_probs": dist["placement_probs"],
            "dist": dist,
        }

    def select_action_batch_tensors(
        self,
        obs_t: "torch.Tensor",
        mask_t: "torch.Tensor",
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> dict[str, "torch.Tensor"]:
        """GPU-native batched inference accepting and returning tensors directly on `self.device`."""
        self._ensure_tf32_mode()
        self._net.eval()
        obs_in = obs_t.to(device=self._device, dtype=torch.float32, non_blocking=True)
        if obs_in.ndim == 2:
            obs_in = obs_in.view(-1, NUM_TOKENS, TOKEN_DIM)
        b = int(obs_in.shape[0])
        mask_in = mask_t.to(device=self._device, non_blocking=True)
        if mask_in.dtype != torch.bool:
            mask_in = mask_in != 0
        mask_in = mask_in.view(b, ACTION_MASK_LEN)

        gen = None if deterministic else self._make_generator(seed)
        with torch.inference_mode():
            with self._autocast_ctx(batch_size=b, for_inference=True):
                dist = self._net.forward_distributions(obs_in, mask_in)
            actions, log_probs = self._net.sample_or_argmax_actions(
                dist,
                deterministic=bool(deterministic),
                temperature=float(temperature),
                generator=gen,
            )
        return {
            "actions": actions,
            "log_probs": log_probs,
            "values": dist["value"],
            "entropies": dist["exact_entropy"],
            "type_entropies": dist["type_entropy"],
            "sub_entropies": dist["sub_entropy"],
            "type_logits": dist["masked_type_logits"],
            "type_log_probs": dist["lp_type"],
            "winrate_preds": dist["winrate_pred"],
            "placement_logits": dist["placement_logits"],
            "placement_probs": dist["placement_probs"],
        }

    def select_action(
        self,
        obs: Any,
        mask: Any,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        seed: int = 0,
        verify_legal: bool = True,
    ) -> dict[str, Any]:
        """Single-state GPU inference with lazy CUDA Graph fast path, strict legal check & `< 30ms` budget."""
        t0 = time.perf_counter()
        self._ensure_tf32_mode()
        obs_t = _obs_to_tensor(obs, 1, self._device)
        mask_t = _mask_to_tensor(mask, 1, self._device)

        self._net.eval()
        use_graph = bool(self._device.type == "cuda" and self._config.use_cuda_graph and not self._b1_graph_failed)
        if use_graph and self._b1_graph is not None:
            if self._b1_graph_tf32 != bool(torch.backends.cuda.matmul.allow_tf32):
                self._reset_b1_graph()

        with torch.inference_mode():
            if use_graph and self._b1_graph is None and self._b1_calls >= 2:
                self._capture_b1_graph(obs_t, mask_t)

            if use_graph and self._b1_graph is not None:
                assert (
                    self._b1_static_obs is not None
                    and self._b1_static_mask is not None
                    and self._b1_out_pack is not None
                )
                self._b1_static_obs.copy_(obs_t, non_blocking=True)
                self._b1_static_mask.copy_(mask_t, non_blocking=True)
                self._b1_graph.replay()
                pack_t = self._b1_out_pack
            else:
                pack_t = self._run_b1_pack(obs_t, mask_t)

            self._b1_calls += 1
            if deterministic:
                pack_list = pack_t[:18].tolist()
                action_tuple = (int(round(pack_list[0])), int(round(pack_list[1])), int(round(pack_list[2])))
                chosen_lp = float(pack_list[3])
            else:
                pack_list = pack_t.tolist()
                action_tuple, chosen_lp = _sample_action_from_lpr2040_cpu(
                    pack_list[18:],
                    pack_list[4] > 0.5,
                    float(temperature),
                    int(seed),
                )

        wall_ms = (time.perf_counter() - t0) * 1000.0
        self._latency.record(wall_ms)

        if verify_legal:
            if isinstance(mask, torch.Tensor):
                mask_check: Any = mask.detach().cpu().reshape(-1).to(dtype=torch.uint8).tolist()
            elif NUMPY_AVAILABLE and isinstance(mask, np.ndarray):
                mask_check = mask.reshape(-1).astype(np.uint8, copy=False).tobytes()
            else:
                mask_check = mask
            any_legal_raw = any(int(mask_check[i]) != 0 for i in range(NUM_ACTION_TYPES))
            if any_legal_raw and not is_action_tuple_legal(mask_check, action_tuple):
                self.illegal_action_count += 1
                raise RuntimeError(
                    f"Model {self.model_id!r} emitted illegal action {action_tuple} under G2 mask"
                )

        return {
            "action": action_tuple,
            "log_prob": chosen_lp,
            "value": float(pack_list[5]),
            "entropy": float(pack_list[6]),
            "type_entropy": float(pack_list[7]),
            "sub_entropy": float(pack_list[8]),
            "winrate_pred": float(pack_list[9]),
            "placement_probs": [float(x) for x in pack_list[10 : 10 + NUM_PLACEMENTS]],
            "latency_ms": wall_ms,
            "wall_latency_ms": wall_ms,
        }

    def select_action_from_observation(
        self,
        obs: Any,
        encoder: Any,
        *,
        self_seat: int = 0,
        deterministic: bool = True,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> tuple[Any, dict[str, Any]]:
        """Direct `autotft_bridge` Dual-Brain entrypoint: validates `encoder.vocab_hash`,
        encodes `PlayerViewObservation`, selects legal action on GPU, and returns `(GuiAction, info)`.
        """
        enc_hash = getattr(encoder, "vocab_hash", None)
        enc_patch = getattr(encoder, "patch", None)
        if enc_hash and self.vocab_hash and enc_hash != self.vocab_hash:
            raise ContractValidationError(
                f"Policy {self.model_id!r} vocab_hash {self.vocab_hash!r} != "
                f"encoder vocab_hash {enc_hash!r}"
            )
        if enc_patch and self.patch and enc_patch != self.patch:
            raise ContractValidationError(
                f"Policy {self.model_id!r} patch {self.patch!r} != encoder patch {enc_patch!r}"
            )

        obs_vec = encoder.encode_observation(obs, self_seat=self_seat)
        mask_vec = encoder.compute_legal_action_mask(obs)
        info = self.select_action(
            obs_vec,
            mask_vec,
            deterministic=deterministic,
            temperature=temperature,
            seed=seed,
            verify_legal=True,
        )
        gui_action = action_tuple_to_gui_action(info["action"], obs=obs)
        info["model_id"] = self.model_id
        info["vocab_hash"] = self.vocab_hash
        info["patch"] = self.patch
        return gui_action, info

    def select_action_batch(
        self,
        obs_buf: Any,
        mask_buf: Any,
        batch_size: int,
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
        seed: int = 0,
        verify_legal: bool = False,
    ) -> dict[str, Any]:
        """Batched GPU inference over `batch_size` `[75, 32]` observations & `[2040]` masks."""
        b = int(batch_size)
        t0 = time.perf_counter()
        obs_t = _obs_to_tensor(obs_buf, b, self._device)
        mask_t = _mask_to_tensor(mask_buf, b, self._device)
        out_t = self.select_action_batch_tensors(
            obs_t,
            mask_t,
            deterministic=deterministic,
            temperature=temperature,
            seed=seed,
        )

        acts_raw = out_t["actions"].tolist()
        scalars = torch.stack(
            [
                out_t["log_probs"],
                out_t["values"],
                out_t["entropies"],
                out_t["type_entropies"],
                out_t["sub_entropies"],
                out_t["winrate_preds"],
            ],
            dim=0,
        ).tolist()
        place_probs = out_t["placement_probs"].tolist()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = wall_ms / max(1, b)
        self._latency.record(per_item_ms)

        actions = [(int(r[0]), int(r[1]), int(r[2])) for r in acts_raw]
        if verify_legal:
            mask_cpu = mask_t.cpu().to(dtype=torch.uint8).numpy() if NUMPY_AVAILABLE else mask_t.cpu().tolist()
            for i, act in enumerate(actions):
                mi = mask_cpu[i].tobytes() if NUMPY_AVAILABLE else [1 if x else 0 for x in mask_cpu[i]]
                if any(mi[k] != 0 for k in range(NUM_ACTION_TYPES)) and not is_action_tuple_legal(mi, act):
                    self.illegal_action_count += 1
                    raise RuntimeError(
                        f"Batch item {i} emitted illegal action {act} under G2 mask"
                    )

        return {
            "actions": actions,
            "log_probs": [float(x) for x in scalars[0]],
            "values": [float(x) for x in scalars[1]],
            "entropies": [float(x) for x in scalars[2]],
            "type_entropies": [float(x) for x in scalars[3]],
            "sub_entropies": [float(x) for x in scalars[4]],
            "winrate_preds": [float(x) for x in scalars[5]],
            "placement_probs": [[float(v) for v in row] for row in place_probs],
            "batch_latency_ms": wall_ms,
            "per_item_latency_ms": per_item_ms,
        }

    def evaluate_actions_tensors(
        self,
        obs_t: "torch.Tensor",
        mask_t: "torch.Tensor",
        actions_t: "torch.Tensor",
    ) -> dict[str, Any]:
        """Differentiable GPU-native evaluation returning joint/type/sub log_probs, decoupled entropies & aux heads."""
        self._ensure_tf32_mode()
        with self._autocast_ctx():
            dist = self._net.forward_distributions(obs_t, mask_t)
        joint_lp, type_lp, sub_lp, valid_action = self._net.gather_joint_log_prob_parts(dist, actions_t)
        return {
            "log_probs": joint_lp,
            "type_chosen_log_probs": type_lp,
            "sub_log_probs": sub_lp,
            "valid_action": valid_action,
            "values": dist["value"],
            "entropies": dist["exact_entropy"],
            "type_entropy": dist["type_entropy"],
            "sub_entropy": dist["sub_entropy"],
            "type_entropies": dist["type_entropy"],
            "sub_entropies": dist["sub_entropy"],
            "type_logits": dist["masked_type_logits"],
            "type_log_probs": dist["lp_type"],
            "type_probs": dist["p_type"],
            "winrate_logits": dist["winrate_logit"],
            "winrate_preds": dist["winrate_pred"],
            "placement_logits": dist["placement_logits"],
            "placement_probs": dist["placement_probs"],
            "dist": dist,
        }

    def evaluate_actions(
        self,
        obs_buf: Any,
        mask_buf: Any,
        actions: Any,
    ) -> dict[str, Any]:
        """Evaluates exact joint log-probs, decoupled entropies, masked type logits, critic values & aux heads."""
        actions_t = _actions_to_tensor(actions, self._device)
        b = int(actions_t.shape[0])
        obs_t = _obs_to_tensor(obs_buf, b, self._device)
        mask_t = _mask_to_tensor(mask_buf, b, self._device)
        self._net.eval()
        with torch.inference_mode():
            ev = self.evaluate_actions_tensors(obs_t, mask_t, actions_t)
            scalars = torch.stack(
                [
                    ev["log_probs"],
                    ev["sub_log_probs"],
                    ev["values"],
                    ev["entropies"],
                    ev["type_entropy"],
                    ev["sub_entropy"],
                    ev["winrate_preds"],
                ],
                dim=0,
            ).tolist()
            type_logits = ev["type_logits"].tolist()
            type_lps = ev["type_log_probs"].tolist()
            p_logits = ev["placement_logits"].tolist()
            p_probs = ev["placement_probs"].tolist()
        return {
            "log_probs": [float(x) for x in scalars[0]],
            "sub_log_probs": [float(x) for x in scalars[1]],
            "values": [float(x) for x in scalars[2]],
            "entropies": [float(x) for x in scalars[3]],
            "type_entropies": [float(x) for x in scalars[4]],
            "sub_entropies": [float(x) for x in scalars[5]],
            "winrate_preds": [float(x) for x in scalars[6]],
            "type_logits": [[float(v) for v in row] for row in type_logits],
            "type_log_probs": [[float(v) for v in row] for row in type_lps],
            "placement_logits": [[float(v) for v in row] for row in p_logits],
            "placement_probs": [[float(v) for v in row] for row in p_probs],
        }

    # -----------------------------------------------------------------------
    # GPU Behavior Cloning & PPO-Clip Training Steps (BF16 AMP + AdamW)
    # -----------------------------------------------------------------------

    def _optimizer_step(self, loss: "torch.Tensor", grad_clip: float) -> float:
        self._optimizer.zero_grad(set_to_none=True)
        if self._scaler is not None and self._scaler.is_enabled():
            self._scaler.scale(loss).backward()
            self._scaler.unscale_(self._optimizer)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                self._net.parameters(),
                max_norm=float(grad_clip) if grad_clip > 0.0 else float("inf"),
            )
            self._scaler.step(self._optimizer)
            self._scaler.update()
        else:
            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                self._net.parameters(),
                max_norm=float(grad_clip) if grad_clip > 0.0 else float("inf"),
            )
            self._optimizer.step()
        self._step_count += 1
        return float(grad_norm_t.detach().item())

    def bc_train_step(
        self,
        obs_buf: Any,
        mask_buf: Any,
        actions: Any,
        *,
        weights: Optional[Any] = None,
        value_targets: Optional[Any] = None,
        placement_targets: Optional[Any] = None,
        winrate_targets: Optional[Any] = None,
        value_coef: float = 1.0,
        placement_coef: float = 0.2,
        winrate_coef: float = 0.1,
        lr: Optional[float] = None,
        grad_clip: float = 1.0,
    ) -> dict[str, float]:
        """Executes one masked cross-entropy (+ optional value, 8-way placement & winrate) GPU BC step."""
        actions_t = _actions_to_tensor(actions, self._device)
        b = int(actions_t.shape[0])
        if b == 0:
            raise ValueError("empty batch for bc_train_step")
        obs_t = _obs_to_tensor(obs_buf, b, self._device)
        mask_t = _mask_to_tensor(mask_buf, b, self._device)

        if lr is not None:
            self.set_lr(float(lr))

        if weights is not None:
            w_raw = _float_vec_to_tensor(weights, b, "weights", self._device).clamp_min(0.0)
            w_sum = w_raw.sum()
            wn = torch.where(w_sum > 1e-12, w_raw / w_sum.clamp_min(1e-12), torch.full_like(w_raw, 1.0 / b))
        else:
            wn = torch.full((b,), 1.0 / float(b), dtype=torch.float32, device=self._device)

        self._net.train()
        ev = self.evaluate_actions_tensors(obs_t, mask_t, actions_t)
        valid_f = ev["valid_action"].float()
        policy_loss = -(wn * ev["log_probs"] * valid_f).sum()

        zero = torch.zeros((), dtype=torch.float32, device=self._device)
        value_loss = zero
        if value_targets is not None:
            vt = _float_vec_to_tensor(value_targets, b, "value_targets", self._device)
            value_loss = 0.5 * (wn * (ev["values"] - vt).pow(2)).sum()

        placement_loss = zero
        p_valid_mask: Optional[torch.Tensor] = None
        p_raw_t: Optional[torch.Tensor] = None
        if placement_targets is not None:
            p_raw_t = _long_vec_to_tensor(placement_targets, b, "placement_targets", self._device)
            p_valid_mask = (p_raw_t >= 1) & (p_raw_t <= NUM_PLACEMENTS)
            if p_valid_mask.any():
                p_idx = (p_raw_t - 1).clamp(0, NUM_PLACEMENTS - 1)
                ce = F.cross_entropy(ev["placement_logits"], p_idx, reduction="none")
                p_w = wn * p_valid_mask.float()
                p_w_sum = p_w.sum().clamp_min(1e-12)
                placement_loss = (p_w * ce).sum() / p_w_sum

        winrate_loss = zero
        if winrate_targets is not None:
            wt = _float_vec_to_tensor(winrate_targets, b, "winrate_targets", self._device).clamp(0.0, 1.0)
            bce = F.binary_cross_entropy_with_logits(ev["winrate_logits"], wt, reduction="none")
            winrate_loss = (wn * bce).sum()
        elif p_raw_t is not None and p_valid_mask is not None and p_valid_mask.any() and winrate_coef > 0.0:
            wt_auto = (p_raw_t <= 4).float()
            bce = F.binary_cross_entropy_with_logits(ev["winrate_logits"], wt_auto, reduction="none")
            p_w = wn * p_valid_mask.float()
            winrate_loss = (p_w * bce).sum() / p_w.sum().clamp_min(1e-12)

        total_loss = (
            policy_loss
            + float(value_coef) * value_loss
            + float(placement_coef) * placement_loss
            + float(winrate_coef) * winrate_loss
        )

        with torch.no_grad():
            pred_actions, _ = self._net.sample_or_argmax_actions(ev["dist"], deterministic=True)
            type_acc = (pred_actions[:, 0] == actions_t[:, 0]).float().mean()
            top1_acc = (pred_actions == actions_t).all(dim=-1).float().mean()
            mean_ent = ev["entropies"].mean()

        grad_norm = self._optimizer_step(total_loss, grad_clip=float(grad_clip))

        return {
            "loss": float(total_loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "placement_loss": float(placement_loss.detach().item()),
            "winrate_loss": float(winrate_loss.detach().item()),
            "top1_acc": float(top1_acc.item()),
            "type_acc": float(type_acc.item()),
            "entropy": float(mean_ent.detach().item()),
            "grad_norm": grad_norm,
        }

    def ppo_train_step(
        self,
        obs_buf: Any,
        mask_buf: Any,
        actions: Any,
        old_log_probs: Any,
        advantages: Any,
        returns: Any,
        old_values: Any,
        *,
        ref_log_probs: Optional[Any] = None,
        ref_type_log_probs: Optional[Any] = None,
        placement_targets: Optional[Any] = None,
        winrate_targets: Optional[Any] = None,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        sub_ent_coef: Optional[float] = None,
        kl_coef: float = 0.02,
        max_kl_term: float = 5.0,
        placement_coef: float = 0.1,
        winrate_coef: float = 0.05,
        lr: Optional[float] = None,
        grad_clip: float = 1.0,
    ) -> dict[str, float]:
        """Executes one GPU PPO-Clip + Value-Clip + Entropy + Bounded Analytic/k3 KL + Aux Heads update."""
        actions_t = _actions_to_tensor(actions, self._device)
        b = int(actions_t.shape[0])
        if b == 0:
            raise ValueError("empty batch for ppo_train_step")

        obs_t = _obs_to_tensor(obs_buf, b, self._device)
        mask_t = _mask_to_tensor(mask_buf, b, self._device)
        old_lp = _float_vec_to_tensor(old_log_probs, b, "old_log_probs", self._device)
        adv = _float_vec_to_tensor(advantages, b, "advantages", self._device)
        ret = _float_vec_to_tensor(returns, b, "returns", self._device)
        old_v = _float_vec_to_tensor(old_values, b, "old_values", self._device)
        ref_lp = (
            _float_vec_to_tensor(ref_log_probs, b, "ref_log_probs", self._device)
            if ref_log_probs is not None
            else None
        )

        if lr is not None:
            self.set_lr(float(lr))

        self._net.train()
        ev = self.evaluate_actions_tensors(obs_t, mask_t, actions_t)
        log_p = ev["log_probs"]
        v = ev["values"]
        valid_f = ev["valid_action"].float()

        # 1. PPO-Clip surrogate objective
        log_ratio = (log_p - old_lp).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        surr1 = ratio * adv
        surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
        policy_loss = (-torch.minimum(surr1, surr2) * valid_f).mean()

        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_frac = ((ratio - 1.0).abs() > float(clip_eps)).float().mean()

        # 2. Analytic Type KL (when `ref_type_log_probs` [B, 10] is supplied) or bounded k3 KL
        zero = torch.zeros((), dtype=torch.float32, device=self._device)
        if ref_type_log_probs is not None:
            if isinstance(ref_type_log_probs, torch.Tensor):
                ref_tlp = ref_type_log_probs.to(device=self._device, dtype=torch.float32)
            else:
                ref_tlp = torch.tensor(ref_type_log_probs, dtype=torch.float32, device=self._device)
            ref_tlp = ref_tlp.reshape(b, NUM_ACTION_TYPES)
            p_t = ev["type_probs"]
            lp_t = ev["type_log_probs"]
            type_kl = (p_t * (lp_t - ref_tlp)).sum(dim=-1).clamp(0.0, float(max_kl_term))
            if ref_lp is not None:
                diff = (ref_lp - log_p).clamp(-4.0, 4.0)
                sub_k3 = ((torch.exp(diff) - 1.0) - diff).clamp(0.0, float(max_kl_term))
                bc_kl = ((type_kl + 0.25 * sub_k3) * valid_f).mean()
            else:
                bc_kl = (type_kl * valid_f).mean()
        elif ref_lp is not None:
            diff = (ref_lp - log_p).clamp(-5.0, 5.0)
            bc_kl = ((((torch.exp(diff) - 1.0) - diff).clamp(0.0, float(max_kl_term))) * valid_f).mean()
        else:
            bc_kl = zero

        # 3. Clipped Value loss
        v_unclipped = (v - ret).pow(2)
        v_clamped = old_v + (v - old_v).clamp(-float(clip_eps), float(clip_eps))
        v_clipped = (v_clamped - ret).pow(2)
        value_loss = 0.5 * torch.maximum(v_unclipped, v_clipped).mean()

        # 4. Exact conditional entropy OR decoupled (type_entropy + stop-grad sub_entropy)
        exact_ent_mean = (ev["entropies"] * valid_f).mean()
        type_ent_mean = (ev["type_entropy"] * valid_f).mean()
        sub_ent_mean = (ev["sub_entropy"] * valid_f).mean()
        if sub_ent_coef is not None:
            ent_bonus = float(ent_coef) * type_ent_mean + float(sub_ent_coef) * sub_ent_mean
        else:
            ent_bonus = float(ent_coef) * exact_ent_mean

        # 5. Optional auxiliary placement & winrate heads
        placement_loss = zero
        p_valid_mask: Optional[torch.Tensor] = None
        p_raw_t: Optional[torch.Tensor] = None
        if placement_targets is not None:
            p_raw_t = _long_vec_to_tensor(placement_targets, b, "placement_targets", self._device)
            p_valid_mask = (p_raw_t >= 1) & (p_raw_t <= NUM_PLACEMENTS)
            if p_valid_mask.any():
                p_idx = (p_raw_t - 1).clamp(0, NUM_PLACEMENTS - 1)
                ce = F.cross_entropy(ev["placement_logits"], p_idx, reduction="none")
                placement_loss = (ce * p_valid_mask.float()).sum() / p_valid_mask.float().sum().clamp_min(1.0)

        winrate_loss = zero
        if winrate_targets is not None:
            wt = _float_vec_to_tensor(winrate_targets, b, "winrate_targets", self._device).clamp(0.0, 1.0)
            winrate_loss = F.binary_cross_entropy_with_logits(ev["winrate_logits"], wt)
        elif p_raw_t is not None and p_valid_mask is not None and p_valid_mask.any() and winrate_coef > 0.0:
            wt_auto = (p_raw_t <= 4).float()
            bce = F.binary_cross_entropy_with_logits(ev["winrate_logits"], wt_auto, reduction="none")
            winrate_loss = (bce * p_valid_mask.float()).sum() / p_valid_mask.float().sum().clamp_min(1.0)

        has_kl = (ref_lp is not None) or (ref_type_log_probs is not None)
        total_loss = (
            policy_loss
            + float(vf_coef) * value_loss
            - ent_bonus
            + (float(kl_coef) * bc_kl if has_kl else zero)
            + float(placement_coef) * placement_loss
            + float(winrate_coef) * winrate_loss
        )

        grad_norm = self._optimizer_step(total_loss, grad_clip=float(grad_clip))

        return {
            "total_loss": float(total_loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "placement_loss": float(placement_loss.detach().item()),
            "winrate_loss": float(winrate_loss.detach().item()),
            "entropy": float(exact_ent_mean.detach().item()),
            "type_entropy": float(type_ent_mean.detach().item()),
            "sub_entropy": float(sub_ent_mean.detach().item()),
            "approx_kl": float(approx_kl.item()),
            "bc_kl": float(bc_kl.detach().item()),
            "clip_frac": float(clip_frac.item()),
            "grad_norm": grad_norm,
        }

    # -----------------------------------------------------------------------
    # Weight Snapshots, Exact L2 Delta, Cloning, Checkpoints & Hot Migration
    # -----------------------------------------------------------------------

    def state_dict_cpu(self) -> dict[str, "torch.Tensor"]:
        """Returns a detached CPU clone of all model weights & persistent buffers (FP32 for float tensors)."""
        return {
            k: (
                v.detach().to(device="cpu", dtype=torch.float32).clone()
                if v.is_floating_point()
                else v.detach().to(device="cpu").clone()
            )
            for k, v in self._net.state_dict().items()
        }

    def load_state_dict_cpu(self, state_dict: Mapping[str, "torch.Tensor"]) -> None:
        """Restores weights from a CPU/GPU `state_dict` snapshot."""
        self._net.load_state_dict(state_dict, strict=True)
        self._reset_b1_graph()

    def weight_l2_delta(self, other: Any) -> float:
        """Computes exact FP64 Euclidean (L2) distance strictly over trainable floating-point parameters."""
        if isinstance(other, GpuEntityTransformerPolicy):
            other_sd = other._net.state_dict()
        elif isinstance(other, nn.Module):
            other_sd = other.state_dict()
        elif isinstance(other, Mapping):
            other_sd = other
        else:
            raise TypeError(f"Unsupported type for weight_l2_delta: {type(other)!r}")

        sum_sq = 0.0
        with torch.no_grad():
            for name, param in self._net.named_parameters():
                if not param.requires_grad:
                    continue
                ref = other_sd[name].to(device=param.device, dtype=torch.float64)
                diff = param.detach().to(dtype=torch.float64) - ref
                sum_sq += float((diff * diff).sum().item())
        return math.sqrt(max(0.0, sum_sq))

    def clone(
        self,
        *,
        model_id: Optional[str] = None,
        seed_offset: int = 0,
        parent_id: Optional[str] = None,
        device: Optional[str] = None,
    ) -> "GpuEntityTransformerPolicy":
        """Creates an independent weight copy with fresh AdamW moments."""
        new_cfg = GpuEntityTransformerConfig.from_dict(self._config.to_dict())
        new_cfg.seed = int(self._config.seed) + int(seed_offset)
        new_cfg.model_id = model_id or f"{self.model_id}-clone"
        new_cfg.parent_id = parent_id if parent_id is not None else self.model_id
        new_cfg.vocab_hash = self.vocab_hash
        new_cfg.patch = self.patch
        if device is not None:
            new_cfg.device = str(device)

        target_dev = _resolve_device(new_cfg.device)
        new_net = GpuEntityTransformerNet(new_cfg, _skip_init=True).to(target_dev)
        with torch.no_grad():
            copied = {k: v.detach().to(device=target_dev).clone() for k, v in self._net.state_dict().items()}
            new_net.load_state_dict(copied, strict=True)
            for b_name, buf in self._net.named_buffers():
                new_buf = new_net.get_buffer(b_name)
                new_buf.copy_(buf.detach().to(device=target_dev, dtype=new_buf.dtype))

        cloned = GpuEntityTransformerPolicy(
            new_cfg,
            net=new_net,
            metadata={
                **self._metadata,
                "model_id": new_cfg.model_id,
                "parent_id": new_cfg.parent_id,
                "cloned_from": self.model_id,
                "cloned_at": utc_now_iso(),
            },
        )
        cloned._step_count = self._step_count
        cloned._eval_metrics = dict(self._eval_metrics)
        cloned.migration_history = list(self.migration_history)
        return cloned

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        extra_metadata: Optional[Mapping[str, Any]] = None,
        include_optimizer: bool = True,
    ) -> Path:
        """Saves fast binary `.pt` checkpoint (weights + optimizer + metadata) PLUS compact `.meta.json` sidecar."""
        ckpt_path = Path(path)
        if ckpt_path.suffix == "":
            ckpt_path = ckpt_path.with_suffix(".pt")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        sidecar = meta_sidecar_path(ckpt_path)

        meta: dict[str, Any] = {
            **self._metadata,
            "format": "autotft_gpu_ckpt_v1",
            "checkpoint_file": ckpt_path.name,
            "model_id": self.model_id,
            "parent_id": self.parent_id,
            "patch": self.patch,
            "vocab_hash": self.vocab_hash,
            "contract_version": self.contract_version,
            "obs_shape": list(self.obs_shape),
            "action_mask_len": self.action_mask_len,
            "param_count": self.param_count,
            "training_steps": self.step_count,
            "step_count": self.step_count,
            "device": str(self._device),
            "amp_dtype": str(self._amp_dtype).replace("torch.", ""),
            "architecture": self.architecture_info(),
            "config": self._config.to_dict(),
            "eval_metrics": dict(self._eval_metrics),
            "latency_stats": self.latency_stats,
            "migration_history": list(self.migration_history),
            "saved_at": utc_now_iso(),
        }
        if extra_metadata:
            meta.update(dict(extra_metadata))
        self._metadata = dict(meta)

        payload: dict[str, Any] = {
            "format": "autotft_gpu_ckpt_v1",
            "config": self._config.to_dict(),
            "metadata": meta,
            "step_count": self._step_count,
            "model_state_dict": {k: v.detach().cpu() for k, v in self._net.state_dict().items()},
        }
        if include_optimizer:
            payload["optimizer_state_dict"] = self._optimizer.state_dict()

        torch.save(payload, ckpt_path)
        sidecar.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        device: Optional[str] = None,
        expected_vocab_hash: Optional[str] = None,
        expected_patch: Optional[str] = None,
        data_dir: Optional[str | Path] = None,
        tft_py_mod: Optional[Any] = None,
        load_optimizer: bool = True,
        enforce_min_params: Optional[bool] = None,
    ) -> "GpuEntityTransformerPolicy":
        """Loads a `.pt` checkpoint (or resolves from its `.meta.json` sidecar) with G2 contract lock."""
        _require_torch()
        p = Path(path)
        if p.name.endswith(".meta.json"):
            sidecar_meta = json.loads(p.read_text(encoding="utf-8"))
            ckpt_file = sidecar_meta.get("checkpoint_file")
            if not ckpt_file:
                raise ValueError(f"Sidecar {p} missing 'checkpoint_file' entry")
            p = p.parent / str(ckpt_file)

        payload = torch.load(p, map_location="cpu", weights_only=False)
        meta: dict[str, Any] = dict(payload.get("metadata", {}))
        cfg_data = dict(payload.get("config", meta.get("config", {})))
        # Legacy v1 checkpoint compatibility: missing Module B flags default to False for strict=True bit-exact load
        if "use_recipe_lookahead" not in cfg_data:
            cfg_data["use_recipe_lookahead"] = False
        if "use_scout_positioning" not in cfg_data:
            cfg_data["use_scout_positioning"] = False
        if device is not None:
            cfg_data["device"] = str(device)
        if enforce_min_params is not None:
            cfg_data["enforce_min_params"] = bool(enforce_min_params)
        cfg = GpuEntityTransformerConfig.from_dict(cfg_data)

        target_dev = _resolve_device(cfg.device)
        net = GpuEntityTransformerNet(cfg, _skip_init=True).to(target_dev)
        net.load_state_dict(payload["model_state_dict"], strict=True)
        if data_dir is not None and cfg.use_recipe_lookahead and int(net.item_vocab_size.item()) == 0:
            net.load_item_recipe_tables_from_dir(data_dir)
        policy = cls(cfg, net=net, metadata=meta)
        policy._step_count = int(payload.get("step_count", meta.get("step_count", 0)))
        policy._eval_metrics = dict(meta.get("eval_metrics", {}))
        policy.migration_history = list(meta.get("migration_history", []))

        if load_optimizer and "optimizer_state_dict" in payload:
            try:
                policy._optimizer.load_state_dict(payload["optimizer_state_dict"])
                for state in policy._optimizer.state.values():
                    for sk, sv in list(state.items()):
                        if isinstance(sv, torch.Tensor):
                            state[sk] = sv.to(device=policy._device)
            except Exception:
                policy._reset_optimizer()

        if expected_vocab_hash is not None or expected_patch is not None or data_dir is not None:
            policy.validate_contract(
                expected_vocab_hash=expected_vocab_hash,
                expected_patch=expected_patch,
                data_dir=data_dir,
                tft_py_mod=tft_py_mod,
            )
        return policy

    def hot_migrate_patch(
        self,
        new_vocab_hash: str | Path,
        new_patch: Optional[str] = None,
        *,
        stat_shift_scale: float = 1.0,
        new_model_id: Optional[str] = None,
        data_dir: Optional[str | Path] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> dict[str, Any]:
        """CardsFormer cross-patch / cross-season hot migration.

        Accepts either `(new_vocab_hash, new_patch)` OR `(new_data_dir)` (or `data_dir=...`).
        Scales continuous stat input columns `[11..27]` of `input_encoder.group_w1` and
        `input_encoder.group_skip_w` by `stat_shift_scale`, preserves all learned Transformer,
        Fourier, 2D hex spatial, cross-attention, pointer, and critic weights, updates the G2
        contract lock (`vocab_hash`, `patch`), and resets AdamW moments for fast adaptation.
        """
        target_dir: Optional[Path] = None
        if data_dir is not None:
            target_dir = Path(data_dir)
        elif new_patch is None:
            cand = Path(new_vocab_hash)
            if cand.is_dir():
                target_dir = cand

        if target_dir is not None:
            meta = resolve_contract_metadata(target_dir, tft_py_mod=tft_py_mod)
            resolved_vocab = str(meta["vocab_hash"])
            resolved_patch = str(meta["patch"])
        else:
            if new_patch is None:
                raise ValueError(
                    "hot_migrate_patch requires either (new_vocab_hash, new_patch) or a valid data_dir"
                )
            resolved_vocab = str(new_vocab_hash)
            resolved_patch = str(new_patch)

        scale = float(stat_shift_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"stat_shift_scale must be finite and > 0, got {stat_shift_scale}")

        old_patch = self.patch
        old_vocab = self.vocab_hash
        old_model_id = self.model_id

        if abs(scale - 1.0) > 1e-7:
            with torch.no_grad():
                self._net.input_encoder.group_w1[:, :, STAT_FEATURE_COL_START:STAT_FEATURE_COL_END].mul_(scale)
                self._net.input_encoder.group_skip_w[:, :, STAT_FEATURE_COL_START:STAT_FEATURE_COL_END].mul_(scale)

        recipe_tables_refreshed = False
        if target_dir is not None and (target_dir / "items.json").is_file():
            self._net.load_item_recipe_tables_from_dir(target_dir)
            recipe_tables_refreshed = True

        self._vocab_hash = resolved_vocab
        self._patch = resolved_patch
        self._config.vocab_hash = self._vocab_hash
        self._config.patch = self._patch
        self._reset_optimizer()
        self._reset_b1_graph()

        if new_model_id is not None:
            self.parent_id = old_model_id
            self.model_id = str(new_model_id)

        backend_report = {
            "old_patch": old_patch,
            "new_patch": self._patch,
            "old_vocab_hash": old_vocab,
            "new_vocab_hash": self._vocab_hash,
            "stat_shift_scale": scale,
            "weights_preserved": True,
            "optimizer_reset": True,
            "recipe_tables_refreshed": recipe_tables_refreshed,
            "param_count": self.param_count,
        }
        record = {
            "migrated_at": utc_now_iso(),
            "from_model_id": old_model_id,
            "to_model_id": self.model_id,
            "from_patch": old_patch,
            "to_patch": self._patch,
            "from_vocab_hash": old_vocab,
            "to_vocab_hash": self._vocab_hash,
            "stat_shift_scale": scale,
            "backend_report": backend_report,
        }
        self.migration_history.append(record)
        self._metadata["patch"] = self._patch
        self._metadata["vocab_hash"] = self._vocab_hash
        self._metadata["migration_history"] = list(self.migration_history)
        return {**backend_report, **record}

    def summary(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "parent_id": self.parent_id,
            "patch": self.patch,
            "vocab_hash": self.vocab_hash,
            "contract_version": self.contract_version,
            "obs_shape": list(self.obs_shape),
            "action_mask_len": self.action_mask_len,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "ffn_dim": self.ffn_dim,
            "ffn_type": self._config.ffn_type,
            "ptr_dim": self._config.ptr_dim,
            "use_recipe_lookahead": self._config.use_recipe_lookahead,
            "use_scout_positioning": self._config.use_scout_positioning,
            "scout_attn_dim": self._config.scout_attn_dim,
            "param_count": self.param_count,
            "param_breakdown": self.param_breakdown(),
            "device": str(self._device),
            "use_amp": self._use_amp,
            "amp_dtype": str(self._amp_dtype).replace("torch.", ""),
            "step_count": self.step_count,
            "illegal_action_count": self.illegal_action_count,
            "latency_stats": self.latency_stats,
            "eval_metrics": dict(self._eval_metrics),
        }


__all__ = [
    "BOARD_COLS",
    "BOARD_ROWS",
    "EffectiveMaskTensors",
    "FOURIER_FEAT_DIM",
    "FOURIER_ID_CHANNELS",
    "FOURIER_NUM_FREQS",
    "GpuEntityTransformerConfig",
    "GpuEntityTransformerNet",
    "GpuEntityTransformerPolicy",
    "ITEM_STAT_DIM",
    "MAX_ITEM_VOCAB",
    "MIN_FULL_SCALE_PARAMS",
    "NUM_PLACEMENTS",
    "NUM_ROLES",
    "NUM_TOKEN_GROUPS",
    "RECIPE_PAIR_FEAT_DIM",
    "REL_FEAT_DIM",
    "RecipeLookaheadModule",
    "SCOUT_THREAT_DIM",
    "STAT_FEATURE_COL_END",
    "STAT_FEATURE_COL_START",
    "ScoutPositioningModule",
    "TORCH_AVAILABLE",
    "build_effective_mask_tensors",
    "build_item_recipe_tables",
    "compute_relational_features",
    "meta_sidecar_path",
    "validate_full_scale_param_count",
]
