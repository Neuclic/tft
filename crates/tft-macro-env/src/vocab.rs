//! Canonical G2 Contract v1 Vocabulary, FNV-1a Hash, Constants, and Season Metadata Lookup.
//!
//! 100% aligned with `python/autotft_bridge/layout_1080p.py` (`S19Registry`) and
//! `python/autotft_bridge/tensor_encoder.py` (`PlayerViewTensorEncoder`).

use crate::error::MacroEnvError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use tft_schema::{
    AbilityStepDef, AugmentDef, AugmentKind, AugmentTier, ChampionDef, FormulaScale, ItemCategory,
    ItemDef, MacroRules, RoleKey, SeasonDataPack, StatKindDef, StreakTier,
    UnlockableChampionRule,
};

/// Locked G2 Contract version.
pub const OBS_CONTRACT_VERSION: u32 = 1;
/// Number of structured entity tokens per player-view observation.
pub const NUM_TOKENS: usize = 75;
/// Float feature dimensionality per entity token.
pub const TOKEN_DIM: usize = 32;
/// Flattened observation length (`75 * 32 = 2400`).
pub const OBS_FLAT_LEN: usize = NUM_TOKENS * TOKEN_DIM;
/// Number of top-level parameterized action types (`0..10`).
pub const NUM_ACTION_TYPES: usize = 10;
/// Flattened legal action mask byte length (`2040`).
pub const ACTION_MASK_LEN: usize = 2040;

/// Number of player seats in a TFT lobby.
pub const NUM_SEATS: usize = 8;
/// Global board rows (`0..4` Red, `4..8` Blue).
pub const BOARD_ROWS: usize = 8;
/// Global board columns (`0..7`).
pub const BOARD_COLS: usize = 7;
/// Total global hex tiles (`56`).
pub const BOARD_TILES: usize = 56;
/// Global row offset for the player's own (Blue) half.
pub const BLUE_ROW_OFFSET: usize = 4;
/// Global tile offset for Blue half (`28..56`).
pub const BLUE_TILE_OFFSET: usize = BLUE_ROW_OFFSET * BOARD_COLS;
/// Number of player-local Blue board tiles (`28`).
pub const BLUE_BOARD_SLOTS: usize = 28;
/// Number of bench slots (`0..9`).
pub const BENCH_SLOTS: usize = 9;
/// Unified player unit slots (`0..28` board Blue tiles `28..55`, `28..37` bench `0..9`).
pub const UNIT_SLOTS: usize = BLUE_BOARD_SLOTS + BENCH_SLOTS;
/// Number of shop slots (`0..5`).
pub const SHOP_SLOTS: usize = 5;
/// Number of modal choice slots (`0..4`).
pub const MODAL_SLOTS: usize = 4;
/// Number of item inventory slots (`0..15`).
pub const ITEM_SLOTS: usize = 15;
/// Number of arena loot orb slots (`0..8`).
pub const ORB_SLOTS: usize = 8;

/// Flat 2040-byte legal action mask section offsets.
pub const MASK_ACTION_TYPE_OFFSET: usize = 0; // [0..10]
pub const MASK_BUY_SHOP_OFFSET: usize = 10; // [10..15]
pub const MASK_PICK_MODAL_OFFSET: usize = 15; // [15..19]
pub const MASK_SELL_SLOT_OFFSET: usize = 19; // [19..56]
pub const MASK_MOVE_SRC_OFFSET: usize = 56; // [56..93]
pub const MASK_MOVE_DST_OFFSET: usize = 93; // [93..1462] (37 * 37 row-major)
pub const MASK_ITEM_SRC_OFFSET: usize = 1462; // [1462..1477]
pub const MASK_ITEM_DST_OFFSET: usize = 1477; // [1477..2032] (15 * 37 row-major)
pub const MASK_COLLECT_ORB_OFFSET: usize = 2032; // [2032..2040]

/// Built-in consumable IDs (always unioned into the canonical item vocabulary).
pub const ITEM_CHAMPION_DUPLICATOR: &str = "TFT_Item_ChampionDuplicator";
pub const ITEM_LESSER_CHAMPION_DUPLICATOR: &str = "TFT_Item_LesserChampionDuplicator";
pub const ITEM_MAGNETIC_REMOVER: &str = "TFT_Item_MagneticRemover";
pub const ITEM_REFORGER: &str = "TFT_Item_Reforger";
pub const ITEM_THIEFS_GLOVES: &str = "TFT_Item_ThiefsGloves";
pub const ITEM_FORCE_OF_NATURE: &str = "TFT_Item_ForceOfNature";

pub const BUILTIN_CONSUMABLE_IDS: [&str; 4] = [
    ITEM_CHAMPION_DUPLICATOR,
    ITEM_LESSER_CHAMPION_DUPLICATOR,
    ITEM_MAGNETIC_REMOVER,
    ITEM_REFORGER,
];

/// Returns true if `cid` (with `cost`) is a real shop-drawable playable champion
/// (excludes `cost == 0` summons/dummies/instruments, `DA_Golem`, combat transform targets
/// `DA_Nidalee19_Cougar` / `DA_Shyvana19_Dragon`, and Sona/Seraphine form-override clones).
#[inline]
pub fn is_shop_playable_champion(cid: &str, cost: u8) -> bool {
    cost > 0
        && cid != "DA_Golem"
        && cid != "DA_Nidalee19_Cougar"
        && cid != "DA_Shyvana19_Dragon"
        && cid != "DA_SeraphineRisingStar19"
        && cid != "DA_SeraphineSuperstar19"
        && !cid.starts_with("DA_Sona19_")
}

/// Returns true if `item_id` grants +1 team size (`TFT_Item_ForceOfNature` or `DA_Tacticians*`).
#[inline]
pub fn is_tacticians_team_size_item(item_id: &str) -> bool {
    matches!(
        item_id,
        ITEM_FORCE_OF_NATURE
            | "DA_TacticiansCrown"
            | "DA_TacticiansCape"
            | "DA_TacticiansShield"
            | "TFT_Item_TacticiansCrown"
            | "TFT_Item_TacticiansCape"
            | "TFT_Item_TacticiansShield"
    )
}

/// Returns true if `item_id` is Thief's Gloves (standard or radiant, `TFT_Item_*` or `DA_*`),
/// which occupies all 3 item slots on a unit.
#[inline]
pub fn is_thiefs_gloves_item(item_id: &str) -> bool {
    matches!(
        item_id,
        ITEM_THIEFS_GLOVES
            | "DA_ThiefsGloves"
            | "DA_ThiefsGlovesRadiant"
            | "TFT_Item_ThiefsGlovesRadiant"
    )
}

/// Returns true if `item_id` is a full (any-cost) Champion Duplicator.
#[inline]
pub fn is_full_duplicator_item(item_id: &str) -> bool {
    matches!(
        item_id,
        ITEM_CHAMPION_DUPLICATOR
            | "DA_Consumable_ChampionDuplicator"
            | "TFT_Consumable_ChampionDuplicator"
    )
}

/// Returns true if `item_id` is a Lesser Champion Duplicator (`cost <= 3`).
#[inline]
pub fn is_lesser_duplicator_item(item_id: &str) -> bool {
    matches!(
        item_id,
        ITEM_LESSER_CHAMPION_DUPLICATOR
            | "DA_Consumable_LesserChampionDuplicator"
            | "TFT_Consumable_LesserChampionDuplicator"
    )
}

/// Returns true if `item_id` is a Tiny Champion Duplicator (`cost <= 1`).
#[inline]
pub fn is_tiny_duplicator_item(item_id: &str) -> bool {
    item_id == "TFT_Consumable_ChampionDuplicator_I"
}

/// Returns true if `item_id` is a reusable Golden Item Remover (returns at next round start).
#[inline]
pub fn is_golden_remover_item(item_id: &str) -> bool {
    item_id == "DA_Consumable_GoldenItemRemover"
}

/// Returns true if `item_id` is a Magnetic / Golden Item Remover.
#[inline]
pub fn is_remover_item(item_id: &str) -> bool {
    matches!(
        item_id,
        ITEM_MAGNETIC_REMOVER
            | "DA_Consumable_ItemRemover"
            | "DA_Consumable_GoldenItemRemover"
            | "TFT_Consumable_ItemRemover"
    )
}

/// Returns true if `item_id` is a Reforger consumable.
#[inline]
pub fn is_reforger_item(item_id: &str) -> bool {
    matches!(
        item_id,
        ITEM_REFORGER | "DA_Reforger" | "TFT_Consumable_ItemReforger"
    )
}

/// Filters non-droppable internal quest/selector/spatula/tactician items out of random drop pools
/// on `s19_live` while leaving `s19_19.1b` item pools 100% bit-identical.
#[inline]
pub fn is_droppable_pool_item(iid: &str, cat: ItemCategory) -> bool {
    if matches!(
        iid,
        "DA_TacticiansCrown" | "DA_TacticiansCape" | "DA_TacticiansShield"
    ) {
        return false;
    }
    if iid.contains("Selector")
        || iid.contains("PrismaticQuestItem")
        || iid.contains("UniqueItem")
        || iid.contains("Heavenscale19_")
        || iid.contains("LuckyItemChest")
        || iid.contains("CHANGEME")
        || iid.starts_with("DA_18_")
    {
        return false;
    }
    match cat {
        ItemCategory::Component => iid != "DA_Component_FryingPan" && iid != "DA_Component_Spatula",
        _ => true,
    }
}

/// Canonical 1080p loot orb anchor coordinates matching `layout_1080p.py`.
pub const LOOT_ORB_ANCHORS: [(i32, i32); ORB_SLOTS] = [
    (340, 540),
    (420, 540),
    (340, 620),
    (420, 620),
    (1400, 540),
    (1480, 540),
    (1400, 620),
    (1480, 620),
];

/// Asymmetric Challenger LP terminal rewards for placements `1..=8` (PLAN_v3.0 §7.3).
pub const CHALLENGER_LP_REWARDS: [f32; NUM_SEATS] = [
    35.0, 25.0, 18.0, 10.0, -12.0, -25.0, -45.0, -80.0,
];

/// FNV-1a 64-bit hash formatted as 16 lowercase hexadecimal characters.
pub fn fnv1a_64_hex(input: &str) -> String {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = OFFSET_BASIS;
    for &b in input.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    format!("{h:016x}")
}

/// Canonical role code matching G2 Contract v1 (`1..=6`).
#[inline]
pub fn role_to_code(role: RoleKey) -> u8 {
    match role {
        RoleKey::Tank => 1,
        RoleKey::Fighter => 2,
        RoleKey::Assassin => 3,
        RoleKey::Marksman => 4,
        RoleKey::Caster => 5,
        RoleKey::Specialist => 6,
    }
}

/// Canonical item category code matching G2 Contract v1 (`1..=7`).
#[inline]
pub fn item_category_to_code(cat: ItemCategory) -> u8 {
    match cat {
        ItemCategory::Component => 1,
        ItemCategory::Completed => 2,
        ItemCategory::Emblem => 3,
        ItemCategory::Radiant => 4,
        ItemCategory::Artifact => 5,
        ItemCategory::Consumable => 7,
    }
}

/// Canonical augment tier code matching G2 Contract v1 (`1..=3`).
#[inline]
pub fn augment_tier_to_code(tier: AugmentTier) -> u8 {
    match tier {
        AugmentTier::Silver => 1,
        AugmentTier::Gold => 2,
        AugmentTier::Prismatic => 3,
    }
}

/// Canonical augment kind code matching G2 Contract v1 (`1..=4`).
#[inline]
pub fn augment_kind_to_code(kind: AugmentKind) -> u8 {
    match kind {
        AugmentKind::Combat => 1,
        AugmentKind::Economy => 2,
        AugmentKind::Trait => 3,
        AugmentKind::RuleBreaker => 4,
    }
}

/// Exact G2 Contract v1 metadata exported for Rust/Python lock-step verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractMetadata {
    pub contract_version: u32,
    pub set_id: String,
    pub patch: String,
    pub vocab_hash: String,
    pub obs_shape: [usize; 2],
    pub action_mask_len: usize,
    pub num_action_types: usize,
    pub champion_count: usize,
    pub item_count: usize,
    pub trait_count: usize,
    pub augment_count: usize,
    pub champions: Vec<String>,
    pub items: Vec<String>,
    pub traits: Vec<String>,
    pub augments: Vec<String>,
}

/// Data-driven champion damage/role scaling profile derived purely from `champions.json`.
#[derive(Copy, Clone, Debug, Default)]
pub struct ChampionScaling {
    pub ad_affinity: f32,
    pub ap_affinity: f32,
    pub tank_affinity: f32,
    pub bruiser_affinity: f32,
    pub has_ad_spell: bool,
    pub has_ap_spell: bool,
    pub is_frontline: bool,
    pub is_ranged_carry: bool,
    pub is_assassin: bool,
}

/// Data-driven item stat profile derived purely from `items.json` modifiers.
#[derive(Copy, Clone, Debug, Default)]
pub struct ItemStatProfile {
    pub ad: f32,
    pub attack_speed: f32,
    pub ap: f32,
    pub mana: f32,
    pub crit: f32,
    pub dmg_amp: f32,
    pub omnivamp: f32,
    pub hp: f32,
    pub armor: f32,
    pub mr: f32,
    pub dr_heal: f32,
    pub is_pure_tank: bool,
    pub is_pure_ad: bool,
    pub is_pure_ap: bool,
}

/// Cached champion metadata for fast O(1) observation encoding and macro rules.
#[derive(Clone, Debug)]
pub struct ChampionMeta {
    pub id: String,
    pub code: u16,
    pub cost: u8,
    pub role: RoleKey,
    pub role_code: u8,
    pub traits: Vec<String>,
    pub trait_codes: Vec<u16>,
    pub hp: Vec<f32>,
    pub ad: Vec<f32>,
    pub base_ap: f32,
    pub armor: f32,
    pub mr: f32,
    pub attack_speed: f32,
    pub range_hex: u8,
    pub start_mana: f32,
    pub max_mana: f32,
    pub crit_rate: f32,
    pub scaling: ChampionScaling,
}

/// Cached item metadata (includes both `items.json` entries and the 4 built-in consumables).
#[derive(Clone, Debug)]
pub struct ItemMeta {
    pub id: String,
    pub code: u16,
    pub category: ItemCategory,
    pub category_code: u8,
    pub is_consumable: bool,
    pub is_component: bool,
    pub is_unique: bool,
    pub grants_trait: Option<String>,
    pub recipe: Option<[String; 2]>,
    pub stat_profile: ItemStatProfile,
}

/// Cached augment metadata.
#[derive(Clone, Debug)]
pub struct AugmentMeta {
    pub id: String,
    pub code: u16,
    pub tier: AugmentTier,
    pub tier_code: u8,
    pub kind: AugmentKind,
    pub kind_code: u8,
}

/// Immutable, thread-safe canonical vocabulary and rule index built from `SeasonDataPack`.
#[derive(Clone, Debug)]
pub struct SeasonVocab {
    pub metadata: ContractMetadata,
    pub champ_to_code: BTreeMap<String, u16>,
    pub champ_meta: BTreeMap<String, ChampionMeta>,
    pub item_to_code: BTreeMap<String, u16>,
    pub item_meta: BTreeMap<String, ItemMeta>,
    pub recipes: BTreeMap<(String, String), String>,
    pub trait_to_code: BTreeMap<String, u16>,
    pub trait_breakpoints: BTreeMap<String, Vec<u8>>,
    pub augment_to_code: BTreeMap<String, u16>,
    pub augment_meta: BTreeMap<String, AugmentMeta>,
    pub augment_defs: BTreeMap<String, AugmentDef>,

    /// Sorted champion IDs per cost tier `0..5` (cost 1..=5).
    pub champions_by_cost: [Vec<String>; 5],
    /// Count of champions per cost tier `0..5` (used for Shared Pool Beliefs denominator).
    pub champion_count_by_cost: [usize; 5],

    /// Sorted item IDs by category for deterministic sampling / Pandora's Items / Reforger / Anvils.
    pub component_items: Vec<String>,
    pub completed_items: Vec<String>,
    pub radiant_items: Vec<String>,
    pub artifact_items: Vec<String>,
    pub emblem_items: Vec<String>,
    /// Sorted augment IDs per tier (`[Silver, Gold, Prismatic]`).
    pub augments_by_tier: [Vec<String>; 3],

    /// Macro rules tables.
    pub pool_sizes: [u16; 5],
    pub shop_odds: [[f32; 5]; 10],
    pub xp_to_next_level: [u16; 11],
    pub streak_gold: Vec<StreakTier>,
    pub stage_damage: BTreeMap<u8, u8>,
    pub stage_damage_default: u8,
    pub unlockable_rules: Vec<UnlockableChampionRule>,
    pub unlockable_by_champ: BTreeMap<String, usize>,
    pub unlockable_by_code: BTreeMap<u16, usize>,
}

impl SeasonVocab {
    /// Builds the canonical vocabulary and indexed lookup tables from a validated `SeasonDataPack`.
    pub fn from_pack(pack: &SeasonDataPack) -> Result<Self, MacroEnvError> {
        let macro_rules = pack
            .macro_rules
            .as_ref()
            .ok_or(MacroEnvError::MissingMacroRules)?;

        // 1. Traits (sorted 1-indexed)
        let mut traits_sorted: Vec<String> = pack
            .traits_and_augments
            .traits
            .iter()
            .map(|t| t.id.clone())
            .collect();
        traits_sorted.sort();
        let mut trait_to_code = BTreeMap::new();
        for (idx, tid) in traits_sorted.iter().enumerate() {
            trait_to_code.insert(tid.clone(), (idx + 1) as u16);
        }
        let mut trait_breakpoints: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for tr in &pack.traits_and_augments.traits {
            let mut bps: Vec<u8> = tr.breakpoints.iter().map(|b| b.min_units).collect();
            bps.sort_unstable();
            bps.dedup();
            trait_breakpoints.insert(tr.id.clone(), bps);
        }

        // 2. Champions (sorted 1-indexed)
        let mut champs_by_id: BTreeMap<String, &ChampionDef> = BTreeMap::new();
        for ch in &pack.champions {
            champs_by_id.insert(ch.id.clone(), ch);
        }
        let champions_sorted: Vec<String> = champs_by_id.keys().cloned().collect();
        let mut champ_to_code = BTreeMap::new();
        let mut champ_meta = BTreeMap::new();
        let mut champions_by_cost: [Vec<String>; 5] = Default::default();
        let mut champion_count_by_cost = [0usize; 5];

        for (idx, cid) in champions_sorted.iter().enumerate() {
            let code = (idx + 1) as u16;
            champ_to_code.insert(cid.clone(), code);
            let ch = champs_by_id[cid];
            let trait_codes = ch
                .traits
                .iter()
                .map(|t| *trait_to_code.get(t).unwrap_or(&0))
                .collect();
            if is_shop_playable_champion(cid, ch.cost) {
                let cost_idx = ch.cost.clamp(1, 5) as usize - 1;
                champions_by_cost[cost_idx].push(cid.clone());
                champion_count_by_cost[cost_idx] += 1;
            }

            champ_meta.insert(
                cid.clone(),
                ChampionMeta {
                    id: cid.clone(),
                    code,
                    cost: ch.cost,
                    role: ch.role,
                    role_code: role_to_code(ch.role),
                    traits: ch.traits.clone(),
                    trait_codes,
                    hp: ch.stats.hp.clone(),
                    ad: ch.stats.ad.clone(),
                    base_ap: ch.stats.base_ap,
                    armor: ch.stats.armor,
                    mr: ch.stats.mr,
                    attack_speed: ch.stats.attack_speed,
                    range_hex: ch.stats.range_hex,
                    start_mana: ch.stats.start_mana,
                    max_mana: ch.stats.max_mana,
                    crit_rate: ch.stats.crit_rate,
                    scaling: compute_champion_scaling(ch),
                },
            );
        }

        // 3. Items (union of items.json + 4 BUILTIN_CONSUMABLE_IDS, sorted 1-indexed)
        let mut items_by_id: BTreeMap<String, Option<&ItemDef>> = BTreeMap::new();
        for it in &pack.items {
            items_by_id.insert(it.id.clone(), Some(it));
        }
        for &cid in &BUILTIN_CONSUMABLE_IDS {
            items_by_id.entry(cid.to_string()).or_insert(None);
        }
        let items_sorted: Vec<String> = items_by_id.keys().cloned().collect();
        let mut item_to_code = BTreeMap::new();
        let mut item_meta = BTreeMap::new();
        let mut recipes = BTreeMap::new();
        let mut component_items = Vec::new();
        let mut completed_items = Vec::new();
        let mut radiant_items = Vec::new();
        let mut artifact_items = Vec::new();
        let mut emblem_items = Vec::new();

        for (idx, iid) in items_sorted.iter().enumerate() {
            let code = (idx + 1) as u16;
            item_to_code.insert(iid.clone(), code);
            let is_builtin_consumable = BUILTIN_CONSUMABLE_IDS.contains(&iid.as_str());
            if let Some(def) = items_by_id[iid] {
                let is_consumable =
                    is_builtin_consumable || def.category == ItemCategory::Consumable;
                let is_component = def.category == ItemCategory::Component;
                let cat_code = if is_consumable {
                    7
                } else {
                    item_category_to_code(def.category)
                };
                if let Some([a, b]) = &def.recipe {
                    let key = if a <= b {
                        (a.clone(), b.clone())
                    } else {
                        (b.clone(), a.clone())
                    };
                    recipes.insert(key, iid.clone());
                }
                if is_droppable_pool_item(iid, def.category) {
                    match def.category {
                        ItemCategory::Component => component_items.push(iid.clone()),
                        ItemCategory::Completed => completed_items.push(iid.clone()),
                        ItemCategory::Radiant => radiant_items.push(iid.clone()),
                        ItemCategory::Artifact => artifact_items.push(iid.clone()),
                        ItemCategory::Emblem => emblem_items.push(iid.clone()),
                        ItemCategory::Consumable => {}
                    }
                }
                item_meta.insert(
                    iid.clone(),
                    ItemMeta {
                        id: iid.clone(),
                        code,
                        category: def.category,
                        category_code: cat_code,
                        is_consumable,
                        is_component,
                        is_unique: def.unique,
                        grants_trait: def.grants_trait.clone(),
                        recipe: def.recipe.clone(),
                        stat_profile: compute_item_stat_profile(def),
                    },
                );
            } else {
                item_meta.insert(
                    iid.clone(),
                    ItemMeta {
                        id: iid.clone(),
                        code,
                        category: ItemCategory::Consumable,
                        category_code: 7,
                        is_consumable: true,
                        is_component: false,
                        is_unique: false,
                        grants_trait: None,
                        recipe: None,
                        stat_profile: ItemStatProfile::default(),
                    },
                );
            }
        }

        // 4. Augments (sorted 1-indexed)
        let mut augs_by_id: BTreeMap<String, &AugmentDef> = BTreeMap::new();
        for aug in &pack.traits_and_augments.augments {
            augs_by_id.insert(aug.id.clone(), aug);
        }
        let augments_sorted: Vec<String> = augs_by_id.keys().cloned().collect();
        let mut augment_to_code = BTreeMap::new();
        let mut augment_meta = BTreeMap::new();
        let mut augment_defs = BTreeMap::new();
        let mut augments_by_tier: [Vec<String>; 3] = Default::default();

        for (idx, aid) in augments_sorted.iter().enumerate() {
            let code = (idx + 1) as u16;
            augment_to_code.insert(aid.clone(), code);
            let aug = augs_by_id[aid];
            let tier_idx = (augment_tier_to_code(aug.tier) as usize).saturating_sub(1).min(2);
            augments_by_tier[tier_idx].push(aid.clone());
            augment_defs.insert(aid.clone(), aug.clone());
            augment_meta.insert(
                aid.clone(),
                AugmentMeta {
                    id: aid.clone(),
                    code,
                    tier: aug.tier,
                    tier_code: augment_tier_to_code(aug.tier),
                    kind: aug.kind,
                    kind_code: augment_kind_to_code(aug.kind),
                },
            );
        }

        // 5. Canonical FNV-1a vocab hash
        let canonical = format!(
            "v{}|{}|{}|C:{}|I:{}|T:{}|A:{}|OBS:{}x{}|MASK:{}",
            OBS_CONTRACT_VERSION,
            pack.manifest.set_id,
            pack.manifest.patch,
            champions_sorted.join(","),
            items_sorted.join(","),
            traits_sorted.join(","),
            augments_sorted.join(","),
            NUM_TOKENS,
            TOKEN_DIM,
            ACTION_MASK_LEN,
        );
        let vocab_hash = fnv1a_64_hex(&canonical);

        let metadata = ContractMetadata {
            contract_version: OBS_CONTRACT_VERSION,
            set_id: pack.manifest.set_id.clone(),
            patch: pack.manifest.patch.clone(),
            vocab_hash,
            obs_shape: [NUM_TOKENS, TOKEN_DIM],
            action_mask_len: ACTION_MASK_LEN,
            num_action_types: NUM_ACTION_TYPES,
            champion_count: champions_sorted.len(),
            item_count: items_sorted.len(),
            trait_count: traits_sorted.len(),
            augment_count: augments_sorted.len(),
            champions: champions_sorted,
            items: items_sorted,
            traits: traits_sorted,
            augments: augments_sorted,
        };

        // 6. Macro rules tables
        let (shop_odds, xp_to_next_level, stage_damage, stage_damage_default) =
            parse_macro_tables(macro_rules);

        let unlockable_rules = macro_rules.unlockable_champions.clone();
        let mut unlockable_by_champ = BTreeMap::new();
        let mut unlockable_by_code = BTreeMap::new();
        for (idx, rule) in unlockable_rules.iter().enumerate() {
            unlockable_by_champ.insert(rule.champion_id.clone(), idx);
            if rule.quest_code > 0 {
                unlockable_by_code.insert(rule.quest_code, idx);
            }
        }

        Ok(Self {
            metadata,
            champ_to_code,
            champ_meta,
            item_to_code,
            item_meta,
            recipes,
            trait_to_code,
            trait_breakpoints,
            augment_to_code,
            augment_meta,
            augment_defs,
            champions_by_cost,
            champion_count_by_cost,
            component_items,
            completed_items,
            radiant_items,
            artifact_items,
            emblem_items,
            augments_by_tier,
            pool_sizes: macro_rules.pool_sizes,
            shop_odds,
            xp_to_next_level,
            streak_gold: macro_rules.streak_gold.clone(),
            stage_damage,
            stage_damage_default,
            unlockable_rules,
            unlockable_by_champ,
            unlockable_by_code,
        })
    }

    /// Returns the crafted completed/emblem item ID for two component IDs, if a valid recipe exists.
    pub fn craft_result(&self, a: &str, b: &str) -> Option<&str> {
        let key = if a <= b {
            (a.to_string(), b.to_string())
        } else {
            (b.to_string(), a.to_string())
        };
        self.recipes.get(&key).map(String::as_str)
    }

    #[inline]
    pub fn is_component(&self, item_id: &str) -> bool {
        self.item_meta.get(item_id).is_some_and(|m| m.is_component)
    }

    #[inline]
    pub fn is_consumable(&self, item_id: &str) -> bool {
        self.item_meta.get(item_id).is_some_and(|m| m.is_consumable)
    }

    #[inline]
    pub fn is_unique_item(&self, item_id: &str) -> bool {
        self.item_meta.get(item_id).is_some_and(|m| m.is_unique)
    }

    #[inline]
    pub fn item_grants_trait(&self, item_id: &str) -> Option<&str> {
        self.item_meta
            .get(item_id)
            .and_then(|m| m.grants_trait.as_deref())
    }

    #[inline]
    pub fn preferred_full_duplicator_id(&self) -> &'static str {
        if self.item_meta.contains_key("DA_Consumable_ChampionDuplicator") {
            "DA_Consumable_ChampionDuplicator"
        } else {
            ITEM_CHAMPION_DUPLICATOR
        }
    }

    #[inline]
    pub fn preferred_lesser_duplicator_id(&self) -> &'static str {
        if self.item_meta.contains_key("DA_Consumable_LesserChampionDuplicator") {
            "DA_Consumable_LesserChampionDuplicator"
        } else {
            ITEM_LESSER_CHAMPION_DUPLICATOR
        }
    }

    #[inline]
    pub fn preferred_remover_id(&self) -> &'static str {
        if self.item_meta.contains_key("DA_Consumable_ItemRemover") {
            "DA_Consumable_ItemRemover"
        } else {
            ITEM_MAGNETIC_REMOVER
        }
    }

    #[inline]
    pub fn preferred_reforger_id(&self) -> &'static str {
        if self.item_meta.contains_key("DA_Reforger") {
            "DA_Reforger"
        } else {
            ITEM_REFORGER
        }
    }

    /// Exact TFT sell value matching `virtual_client.py::champ_sell_value`.
    pub fn champ_sell_value(&self, champ_id: &str, star: u8) -> u16 {
        let cost = self.champ_meta.get(champ_id).map_or(1, |c| c.cost) as u16;
        match star {
            0 | 1 => cost,
            2 => {
                if cost <= 1 {
                    cost * 3
                } else {
                    (cost * 3).saturating_sub(1).max(1)
                }
            }
            _ => {
                if cost <= 1 {
                    cost * 9
                } else {
                    (cost * 9).saturating_sub(1).max(1)
                }
            }
        }
    }

    /// Exact 1-star copy equivalent (`1`, `3`, `9`, `27`).
    #[inline]
    pub fn star_copy_count(star: u8) -> u16 {
        match star {
            0 | 1 => 1,
            2 => 3,
            3 => 9,
            _ => 27,
        }
    }

    /// Stage base tactician damage from `macro_rules.stage_player_damage`.
    pub fn stage_base_damage(&self, stage: u8) -> u8 {
        if stage <= 1 {
            return 0;
        }
        self.stage_damage
            .get(&stage)
            .copied()
            .unwrap_or(self.stage_damage_default)
    }

    /// Win/loss streak bonus gold from `macro_rules.streak_gold`.
    pub fn streak_bonus(&self, streak: i16) -> u16 {
        let mag = streak.unsigned_abs().min(u8::MAX as u16) as u8;
        for tier in &self.streak_gold {
            let max_s = tier.max_streak.unwrap_or(u8::MAX);
            if mag >= tier.min_streak && mag <= max_s {
                return tier.bonus_gold as u16;
            }
        }
        0
    }

    /// Shop roll tier odds `[1-cost..=5-cost]` for player level `1..=10`.
    #[inline]
    pub fn shop_odds_for_level(&self, level: u8) -> [f32; 5] {
        let idx = level.clamp(1, 10) as usize - 1;
        self.shop_odds[idx]
    }

    /// XP required to advance from `level` to `level + 1` (`0` at max level 10).
    #[inline]
    pub fn xp_required_for_level(&self, level: u8) -> u16 {
        if (level as usize) < self.xp_to_next_level.len() {
            self.xp_to_next_level[level as usize]
        } else {
            0
        }
    }

    /// Returns `(active_tier, next_bp_deficit)` for a trait at `count` units.
    pub fn trait_active_tier_and_deficit(&self, trait_id: &str, count: u32) -> (u8, u32) {
        let Some(bps) = self.trait_breakpoints.get(trait_id) else {
            return (0, 0);
        };
        let mut active_tier = 0u8;
        let mut next_deficit = 0u32;
        for &bp in bps {
            if count >= bp as u32 {
                active_tier = active_tier.saturating_add(1);
            } else {
                next_deficit = (bp as u32) - count;
                break;
            }
        }
        (active_tier, next_deficit)
    }

    /// Returns true if `trait_id` is an active breakpoint at `count` units.
    #[inline]
    pub fn is_trait_active(&self, trait_id: &str, count: u32) -> bool {
        self.trait_active_tier_and_deficit(trait_id, count).0 > 0
    }

    /// Data-driven compatibility score for equipping `item_id` (component, completed, radiant,
    /// artifact, or emblem) onto `champ_id` given its `existing_items`.
    ///
    /// Positive scores indicate strong role/stat fit + multiplicative 3-item complementarity;
    /// large negative scores indicate severe role mismatch (e.g. pure tank item on ranged carry,
    /// or pure AD/AP carry item on a tank).
    pub fn score_item_fit(&self, item_id: &str, champ_id: &str, existing_items: &[String]) -> f32 {
        let Some(im) = self.item_meta.get(item_id) else {
            return 0.0;
        };
        let Some(cm) = self.champ_meta.get(champ_id) else {
            return 0.0;
        };
        if is_thiefs_gloves_item(item_id) {
            return if existing_items.is_empty() { 4.5 } else { -20.0 };
        }
        if is_tacticians_team_size_item(item_id) {
            return 3.0;
        }
        if im.category == ItemCategory::Emblem {
            return if im
                .grants_trait
                .as_deref()
                .is_some_and(|t| cm.traits.iter().any(|ct| ct == t))
            {
                -15.0
            } else {
                2.5
            };
        }

        let p = im.stat_profile;
        let sc = cm.scaling;

        // Core role-weighted stat synergy
        let ad_val = p.ad * 3.0 + p.attack_speed * 2.2 + p.crit * 1.8 + p.dmg_amp * 1.6;
        let ap_val = p.ap * 3.0 + p.mana * 2.5 + p.crit * 1.3 + p.dmg_amp * 1.6 + p.attack_speed * 0.7;
        let tank_val = p.hp * 2.3 + p.armor * 2.3 + p.mr * 2.3 + p.dr_heal * 2.8;
        let bruiser_val = p.omnivamp * 3.2
            + p.ad * 1.6
            + p.hp * 1.4
            + p.armor * 1.1
            + p.mr * 1.1
            + p.attack_speed * 1.2
            + p.crit * 0.9;

        let mut fit = sc.ad_affinity * ad_val
            + sc.ap_affinity * ap_val
            + sc.tank_affinity * tank_val
            + sc.bruiser_affinity * bruiser_val;

        // Hard role-mismatch penalties (prevents Taric+Deathblade or Jhin+Warmogs!)
        if sc.is_ranged_carry && p.is_pure_tank {
            fit -= 22.0;
        }
        if cm.role == RoleKey::Tank && (p.is_pure_ad || p.is_pure_ap) {
            fit -= 18.0;
        }
        if cm.role == RoleKey::Marksman && !sc.has_ap_spell && p.is_pure_ap {
            fit -= 16.0;
        }
        if cm.role == RoleKey::Caster && !sc.has_ad_spell && p.is_pure_ad {
            fit -= 16.0;
        }

        // 3-item multiplicative bucket complementarity bonus (reward missing multiplier axes)
        let mut has_ad = false;
        let mut has_ap = false;
        let mut has_as_mana = false;
        let mut has_crit_amp = false;
        let mut has_hp = false;
        let mut has_armor = false;
        let mut has_mr = false;
        let mut dup_same_item = false;
        for ex in existing_items {
            if ex == item_id {
                dup_same_item = true;
            }
            if let Some(ex_m) = self.item_meta.get(ex) {
                let ep = ex_m.stat_profile;
                if ep.ad >= 0.4 {
                    has_ad = true;
                }
                if ep.ap >= 0.4 {
                    has_ap = true;
                }
                if ep.attack_speed >= 0.35 || ep.mana >= 0.35 {
                    has_as_mana = true;
                }
                if ep.crit >= 0.35 || ep.dmg_amp >= 0.35 {
                    has_crit_amp = true;
                }
                if ep.hp >= 0.4 {
                    has_hp = true;
                }
                if ep.armor >= 0.4 {
                    has_armor = true;
                }
                if ep.mr >= 0.4 {
                    has_mr = true;
                }
            }
        }
        if !im.is_component {
            if sc.tank_affinity >= 0.85 {
                let mut new_axes = 0;
                if p.hp >= 0.4 && !has_hp {
                    new_axes += 1;
                }
                if p.armor >= 0.4 && !has_armor {
                    new_axes += 1;
                }
                if p.mr >= 0.4 && !has_mr {
                    new_axes += 1;
                }
                fit += (new_axes as f32) * 1.4;
            } else {
                let mut new_axes = 0;
                if sc.ad_affinity >= 0.7 && p.ad >= 0.4 && !has_ad {
                    new_axes += 1;
                }
                if sc.ap_affinity >= 0.7 && p.ap >= 0.4 && !has_ap {
                    new_axes += 1;
                }
                if (p.attack_speed >= 0.35 || p.mana >= 0.35) && !has_as_mana {
                    new_axes += 1;
                }
                if (p.crit >= 0.35 || p.dmg_amp >= 0.35) && !has_crit_amp {
                    new_axes += 1;
                }
                fit += (new_axes as f32) * 1.5;
            }
            if dup_same_item {
                fit -= 2.0;
            }
        }

        // Radiant/Artifact quality bonus when well-matched
        if fit > 0.0 {
            match im.category {
                ItemCategory::Radiant => fit += 4.5,
                ItemCategory::Artifact => fit += 3.0,
                _ => {}
            }
        }
        fit
    }
}

fn spell_steps_use_scale(steps: &[AbilityStepDef], target: FormulaScale) -> bool {
    for step in steps {
        match step {
            AbilityStepDef::DealDamage { formula, .. }
            | AbilityStepDef::DealDamageMulti { formula, .. }
            | AbilityStepDef::EmpowerAttacks {
                bonus_formula: formula,
                ..
            }
            | AbilityStepDef::SpawnProjectile { formula, .. }
            | AbilityStepDef::SpawnZone { formula, .. }
            | AbilityStepDef::ApplyShield { formula, .. }
            | AbilityStepDef::ApplyHeal { formula, .. } => {
                if formula.iter().any(|t| t.scale == target) {
                    return true;
                }
            }
            AbilityStepDef::RepeatSteps { body, .. } => {
                if spell_steps_use_scale(body, target) {
                    return true;
                }
            }
            AbilityStepDef::DashBehindTarget { on_pass_enemy, .. } => {
                if spell_steps_use_scale(on_pass_enemy, target) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn compute_champion_scaling(ch: &ChampionDef) -> ChampionScaling {
    let has_ad_spell = spell_steps_use_scale(&ch.spell.steps, FormulaScale::AdRatio);
    let has_ap_spell = spell_steps_use_scale(&ch.spell.steps, FormulaScale::ApPct)
        || spell_steps_use_scale(&ch.spell.steps, FormulaScale::ApRatio);
    let is_assassin = ch.role == RoleKey::Assassin;
    let is_ranged_carry = ch.stats.range_hex >= 3
        || matches!(ch.role, RoleKey::Marksman | RoleKey::Caster);
    let is_frontline = matches!(ch.role, RoleKey::Tank | RoleKey::Fighter)
        || (ch.stats.range_hex <= 1 && !is_assassin);

    let (ad_aff, ap_aff, tank_aff, bruiser_aff) = match ch.role {
        RoleKey::Tank => (0.0, 0.08, 1.0, 0.35),
        RoleKey::Fighter => (
            if has_ad_spell { 0.78 } else { 0.45 },
            if has_ap_spell && !has_ad_spell { 0.65 } else { 0.15 },
            0.55,
            1.0,
        ),
        RoleKey::Assassin => (
            if has_ad_spell || !has_ap_spell { 0.90 } else { 0.30 },
            if has_ap_spell && !has_ad_spell { 0.92 } else { 0.25 },
            0.05,
            0.65,
        ),
        RoleKey::Marksman => (
            1.0,
            if has_ap_spell { 0.35 } else { 0.02 },
            -0.35,
            0.25,
        ),
        RoleKey::Caster => (
            if has_ad_spell { 0.35 } else { 0.02 },
            1.0,
            -0.35,
            0.15,
        ),
        RoleKey::Specialist => (
            if has_ad_spell { 0.85 } else { 0.20 },
            if has_ap_spell || !has_ad_spell { 0.90 } else { 0.25 },
            if ch.stats.range_hex <= 2 { 0.35 } else { -0.25 },
            0.35,
        ),
    };

    ChampionScaling {
        ad_affinity: ad_aff,
        ap_affinity: ap_aff,
        tank_affinity: tank_aff,
        bruiser_affinity: bruiser_aff,
        has_ad_spell,
        has_ap_spell,
        is_frontline,
        is_ranged_carry,
        is_assassin,
    }
}

fn compute_item_stat_profile(def: &ItemDef) -> ItemStatProfile {
    let mut p = ItemStatProfile::default();
    for m in &def.modifiers {
        match m.stat {
            StatKindDef::AdFlat => p.ad += m.value / 25.0,
            StatKindDef::AdPct => p.ad += m.value * 3.0,
            StatKindDef::AllSourceAdAmp => p.ad += m.value * 4.5,
            StatKindDef::AsPct => p.attack_speed += m.value * 3.0,
            StatKindDef::FixedAsOverride => p.ad += 0.6,
            StatKindDef::ApFlat => p.ap += m.value / 25.0,
            StatKindDef::AllSourceApAmp => p.ap += m.value * 4.5,
            StatKindDef::ManaAmpFlat => p.mana += m.value * 5.0,
            StatKindDef::CritRateFlat => p.crit += m.value * 2.5,
            StatKindDef::CritMultFlat => p.crit += m.value * 2.0,
            StatKindDef::SpellCritSource => p.crit += 0.7,
            StatKindDef::DmgAmpPct | StatKindDef::BonusTrueDmgPct | StatKindDef::ExecuteThreshold => {
                p.dmg_amp += m.value * 5.0
            }
            StatKindDef::OmnivampFlat => p.omnivamp += m.value * 4.5,
            StatKindDef::MaxHpFlat => p.hp += m.value / 250.0,
            StatKindDef::MaxHpPct => p.hp += m.value * 6.0,
            StatKindDef::ArmorFlat => p.armor += m.value / 30.0,
            StatKindDef::MrFlat => p.mr += m.value / 30.0,
            StatKindDef::DmgReductionPct => p.dr_heal += m.value * 6.0,
            StatKindDef::HealShieldPowerFlat | StatKindDef::FlatDr => p.dr_heal += m.value * 3.5,
            _ => {}
        }
    }
    let off_ad = p.ad + p.attack_speed * 0.7;
    let off_ap = p.ap + p.mana * 0.6;
    let off_total = p.ad + p.attack_speed + p.ap + p.crit + p.dmg_amp + p.omnivamp;
    let tank_total = p.hp + p.armor + p.mr + p.dr_heal;

    let is_completed_tier = matches!(
        def.category,
        ItemCategory::Completed | ItemCategory::Radiant | ItemCategory::Artifact
    );
    if is_completed_tier {
        p.is_pure_tank = tank_total >= 1.2 && off_ad < 0.45 && p.ap < 0.45 && p.dmg_amp < 0.25 && p.omnivamp < 0.25;
        p.is_pure_ad = off_ad >= 0.9 && p.ap < 0.5 && p.mana < 0.4 && tank_total < 0.9 && p.omnivamp < 0.4;
        p.is_pure_ap = off_ap >= 1.0 && p.ad < 0.35 && p.attack_speed < 0.45 && tank_total < 0.9 && p.omnivamp < 0.4;
    } else if def.category == ItemCategory::Component {
        p.is_pure_tank = tank_total > 0.2 && off_total < 0.05 && p.mana < 0.05;
        p.is_pure_ad = off_ad > 0.15 && p.ap < 0.05 && tank_total < 0.05;
        p.is_pure_ap = off_ap > 0.15 && off_ad < 0.05 && tank_total < 0.05;
    }
    p
}

fn parse_macro_tables(rules: &MacroRules) -> ([[f32; 5]; 10], [u16; 11], BTreeMap<u8, u8>, u8) {
    let mut shop_odds = [[0.0f32; 5]; 10];
    let mut last_odds = [1.0, 0.0, 0.0, 0.0, 0.0];
    for lvl in 1..=10u8 {
        if let Some(&o) = rules.shop_odds.get(&lvl) {
            last_odds = o;
        }
        shop_odds[(lvl - 1) as usize] = last_odds;
    }

    let mut xp_to_next = [0u16; 11];
    for (&lvl, &xp) in &rules.xp_to_next_level {
        if (lvl as usize) < xp_to_next.len() {
            xp_to_next[lvl as usize] = xp;
        }
    }

    let mut stage_damage = BTreeMap::new();
    let mut stage_damage_default: u8 = 15;
    for (k, &v) in &rules.stage_player_damage {
        if let Some(stripped) = k.strip_suffix('+') {
            if let Ok(st) = stripped.parse::<u8>() {
                stage_damage.insert(st, v);
                stage_damage_default = v;
            }
        } else if let Ok(st) = k.parse::<u8>() {
            stage_damage.insert(st, v);
        }
    }
    if stage_damage.is_empty() {
        stage_damage.insert(2, 2);
        stage_damage.insert(3, 5);
        stage_damage.insert(4, 8);
        stage_damage.insert(5, 10);
        stage_damage.insert(6, 12);
        stage_damage.insert(7, 15);
    }

    (shop_odds, xp_to_next, stage_damage, stage_damage_default)
}
