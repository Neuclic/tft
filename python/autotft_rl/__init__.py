"""AutoTFT Milestone M5 Reinforcement Learning & AlphaStar Population League (`autotft_rl`).

Exports:
- Model & G2 Contract Lock (`model.py`):
  `EntityTransformerConfig`, `EntityTransformerPolicy`, `TorchEntityTransformer`,
  `TORCH_AVAILABLE`, `ContractValidationError`, `LatencyTracker`, `resolve_contract_metadata`,
  `is_action_tuple_legal`, `action_tuple_to_gui_action`, `gui_action_to_action_tuple`
- Challenger Asymmetric LP + CVaR Rewards & GAE (`rewards.py`):
  `CHALLENGER_LP_TABLE`, `placement_to_challenger_lp`, `compute_empirical_cvar`,
  `RewardShaperConfig`, `AsymmetricLpCvarRewardShaper`, `compute_gae`
- Behavior Cloning Cold-Start (`bc_trainer.py`):
  `ExpertMacroPolicy`, `BcSample`, `BcDataset`, `BcDatasetBuilder`,
  `BehaviorCloningConfig`, `BcTrainingReport`, `BehaviorCloningTrainer`
- AlphaStar Population League & High-Regret Buffer (`league.py`):
  `OpponentEntry`, `HighRegretTurn`, `HighRegretBuffer`, `LeagueConfig`,
  `LobbyMixPlan`, `PopulationLeague`, `DEFAULT_CALIBRATED_PROFILES`, `sanitize_opponent_profile`
- League PPO Trainer & Paired Evaluation (`ppo_trainer.py`):
  `PpoConfig`, `PpoTrainingReport`, `LeaguePpoTrainer`,
  `evaluate_policy_on_vec_env`, `run_paired_policy_comparison`
- Dual-Brain TFTBench Tactical Solver (`tftbench_agent.py`):
  `DualBrainTftBenchSolver`
"""

from __future__ import annotations

from .bc_trainer import (
    EXPERT_STYLES,
    BcDataset,
    BcDatasetBuilder,
    BcSample,
    BcTrainingReport,
    BehaviorCloningConfig,
    BehaviorCloningTrainer,
    ExpertMacroPolicy,
)
from .league import (
    DEFAULT_CALIBRATED_PROFILES,
    HighRegretBuffer,
    HighRegretTurn,
    LeagueConfig,
    LobbyMixPlan,
    OpponentEntry,
    PopulationLeague,
    sanitize_opponent_profile,
)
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
    ACTION_TOGGLE_SHOP_LOCK,
    DEFAULT_LATENCY_BUDGET_MS,
    NUM_ACTION_TYPES,
    NUM_TOKENS,
    OBS_CONTRACT_VERSION,
    OBS_FLAT_LEN,
    TOKEN_DIM,
    TORCH_AVAILABLE,
    ContractValidationError,
    EntityTransformerConfig,
    EntityTransformerPolicy,
    LatencyTracker,
    TorchEntityTransformer,
    action_tuple_to_gui_action,
    gui_action_to_action_tuple,
    import_tft_py,
    is_action_tuple_legal,
    resolve_contract_metadata,
)
from .ppo_trainer import (
    LeaguePpoTrainer,
    PpoConfig,
    PpoTrainingReport,
    evaluate_policy_on_vec_env,
    run_paired_policy_comparison,
)
from .rewards import (
    CHALLENGER_LP_TABLE,
    AsymmetricLpCvarRewardShaper,
    RewardShaperConfig,
    compute_empirical_cvar,
    compute_gae,
    placement_to_challenger_lp,
)
from .tftbench_agent import DualBrainTftBenchSolver

__all__ = [
    "ACTION_APPLY_ITEM_OR_CONSUMABLE",
    "ACTION_BUY_SHOP",
    "ACTION_BUY_XP",
    "ACTION_COLLECT_LOOT_ORB",
    "ACTION_END_PREP_PHASE",
    "ACTION_MASK_LEN",
    "ACTION_MOVE_OR_SWAP_UNIT",
    "ACTION_PICK_MODAL_CHOICE",
    "ACTION_REFRESH_SHOP",
    "ACTION_SELL_SLOT",
    "ACTION_TOGGLE_SHOP_LOCK",
    "AsymmetricLpCvarRewardShaper",
    "BcDataset",
    "BcDatasetBuilder",
    "BcSample",
    "BcTrainingReport",
    "BehaviorCloningConfig",
    "BehaviorCloningTrainer",
    "CHALLENGER_LP_TABLE",
    "ContractValidationError",
    "DEFAULT_CALIBRATED_PROFILES",
    "DEFAULT_LATENCY_BUDGET_MS",
    "DualBrainTftBenchSolver",
    "EXPERT_STYLES",
    "EntityTransformerConfig",
    "EntityTransformerPolicy",
    "ExpertMacroPolicy",
    "HighRegretBuffer",
    "HighRegretTurn",
    "LatencyTracker",
    "LeagueConfig",
    "LeaguePpoTrainer",
    "LobbyMixPlan",
    "NUM_ACTION_TYPES",
    "NUM_TOKENS",
    "OBS_CONTRACT_VERSION",
    "OBS_FLAT_LEN",
    "OpponentEntry",
    "PopulationLeague",
    "PpoConfig",
    "PpoTrainingReport",
    "RewardShaperConfig",
    "TOKEN_DIM",
    "TORCH_AVAILABLE",
    "TorchEntityTransformer",
    "action_tuple_to_gui_action",
    "compute_empirical_cvar",
    "compute_gae",
    "evaluate_policy_on_vec_env",
    "gui_action_to_action_tuple",
    "import_tft_py",
    "is_action_tuple_legal",
    "placement_to_challenger_lp",
    "resolve_contract_metadata",
    "run_paired_policy_comparison",
    "sanitize_opponent_profile",
]
