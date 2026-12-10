#![forbid(unsafe_code)]

//! Full Rust 8-player TFT Macro Simulation Environment (`tft-macro-env`).
//!
//! Driven strictly by `SeasonDataPack` (`data/s19_19.1b`) + `SeasonCompiler` + `tft-sim-core`:
//! - 8-player macro state machine (`1-1` Opening Carousel -> Game Over with ranks `1..=8`)
//! - Exact shared champion pool refcounting, Champion Duplicator super-draw boundary, and
//!   auto 3-of-a-kind starring-up with lossless item merging/overflow ejection
//! - All 18 S19 unlockable champion quests across all 14 condition types
//! - Declarative `MacroTriggerDef` executor + all 14 S19 augment hooks & 5 S19 trait macro hooks
//! - Official TFT matchmaking exclusion pool tracker (`8->4..2->0`, elimination reset, ghosts)
//! - 100% exact 2040-byte parameterized legal action mask (`ACTION_MASK_LEN = 2040`)
//! - Locked G2 Contract v1 strict Player-View `[75, 32]` f32 observation encoder (`OBS_FLAT_LEN = 2400`)
//! - Zero-copy multi-core Rayon `VecMacroEnv` for RL training & `tft-py` integration

pub mod action;
pub mod env;
pub mod error;
pub mod heuristic;
pub mod human_peers;
pub mod macro_hooks;
pub mod matchmaking;
pub mod pool;
pub mod public_view;
pub mod quests;
pub mod rng;
pub mod vec_env;
pub mod vocab;

pub use action::MacroAction;
pub use env::{
    InternalLootOrb, MacroEnv, MacroEnvConfig, PlayerSeat, RoundSpec, SeatStats, StepOutcome,
    UnitEntity,
};
pub use error::MacroEnvError;
pub use heuristic::{
    choose_heuristic_action, choose_profile_action, compute_board_power, HeuristicStyle,
    OpponentProfile,
};
pub use human_peers::{
    HumanPeerBoard, HumanPeerBoardPool, HumanPeerTrajectory, HumanPeerUnit,
};
pub use macro_hooks::{
    aggregate_augment_modifiers, apply_pre_combat_trait_macro_hooks,
    compute_augment_acquire_effects, process_post_combat_trait_hooks, ActiveAugmentMacroModifiers,
    AugmentAcquireEffects, PlayerTraitMacroState, PostCombatTraitRewards,
    EIGHTBIT_SCORE_THRESHOLDS,
};
pub use matchmaking::{MatchPairing, MatchmakingTracker};
pub use pool::SharedChampionPool;
pub use public_view::{
    can_apply_item_to_unit, compute_action_mask_from_public_view, compute_action_mask_into,
    compute_active_traits_from_units, encode_public_view, encode_public_view_into,
    encode_public_view_json, ActionMaskRules, BoardUnitView, ItemSlotView, LootOrbView,
    ModalChoiceView, OpponentScoutView, PublicPlayerView, ShopSlotView,
};
pub use quests::{PlayerUnlockState, QuestUnitSnapshot, S19_BAND_TRAITS};
pub use rng::MacroRng;
pub use vec_env::{BatchStepMetrics, VecMacroEnv};
pub use vocab::{
    augment_kind_to_code, augment_tier_to_code, fnv1a_64_hex, item_category_to_code, role_to_code,
    AugmentMeta, ChampionMeta, ChampionScaling, ContractMetadata, ItemMeta, ItemStatProfile,
    SeasonVocab, ACTION_MASK_LEN,
    BENCH_SLOTS, BLUE_BOARD_SLOTS, BLUE_ROW_OFFSET, BLUE_TILE_OFFSET, BOARD_COLS, BOARD_ROWS,
    BOARD_TILES, BUILTIN_CONSUMABLE_IDS, CHALLENGER_LP_REWARDS, ITEM_CHAMPION_DUPLICATOR,
    ITEM_FORCE_OF_NATURE, ITEM_LESSER_CHAMPION_DUPLICATOR, ITEM_MAGNETIC_REMOVER, ITEM_REFORGER,
    ITEM_SLOTS, ITEM_THIEFS_GLOVES, LOOT_ORB_ANCHORS, MASK_ACTION_TYPE_OFFSET,
    MASK_BUY_SHOP_OFFSET, MASK_COLLECT_ORB_OFFSET, MASK_ITEM_DST_OFFSET, MASK_ITEM_SRC_OFFSET,
    MASK_MOVE_DST_OFFSET, MASK_MOVE_SRC_OFFSET, MASK_PICK_MODAL_OFFSET, MASK_SELL_SLOT_OFFSET,
    MODAL_SLOTS, NUM_ACTION_TYPES, NUM_SEATS, NUM_TOKENS, OBS_CONTRACT_VERSION, OBS_FLAT_LEN,
    ORB_SLOTS, SHOP_SLOTS, TOKEN_DIM, UNIT_SLOTS,
};
