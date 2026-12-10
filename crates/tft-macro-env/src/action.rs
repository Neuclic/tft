//! Parameterized 10-type action space and 2040-byte mask decoder/validator (PLAN_v3.0 §7.2).

use crate::vocab::{
    ACTION_MASK_LEN, ITEM_SLOTS, MASK_ACTION_TYPE_OFFSET, MASK_BUY_SHOP_OFFSET,
    MASK_COLLECT_ORB_OFFSET, MASK_ITEM_DST_OFFSET, MASK_ITEM_SRC_OFFSET, MASK_MOVE_DST_OFFSET,
    MASK_MOVE_SRC_OFFSET, MASK_PICK_MODAL_OFFSET, MASK_SELL_SLOT_OFFSET, MODAL_SLOTS, ORB_SLOTS,
    SHOP_SLOTS, UNIT_SLOTS,
};
use serde::{Deserialize, Serialize};

/// Canonical 10-primitive macro action space matching G2 Contract v1 and `autotft_bridge`.
///
/// Unified unit slot indexing (`0..37`):
/// - `0..28`: Blue board tiles `tile_id 28..55` (`local_row = slot / 7`, `col = slot % 7`).
/// - `28..37`: Bench slots `0..9` (`bench_slot = slot - 28`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MacroAction {
    /// Action type `0`: Buy champion from shop slot `0..5`.
    BuyShop(u8),
    /// Action type `1`: Reroll shop (uses free reroll if available, else 2g).
    RefreshShop,
    /// Action type `2`: Buy XP (+4 XP base, +bonus from augments, 4g).
    BuyXp,
    /// Action type `3`: Pick modal choice index `0..4` (Augment / Anvil / Encounter).
    PickModalChoice(u8),
    /// Action type `4`: Toggle shop lock flag.
    ToggleShopLock,
    /// Action type `5`: Sell unit at unified slot `0..37`.
    SellSlot(u8),
    /// Action type `6`: Move or swap unit from unified slot `src` (`0..37`) to `dst` (`0..37`).
    MoveOrSwapUnit { src: u8, dst: u8 },
    /// Action type `7`: Apply item or consumable from `item_slot` (`0..15`) onto `unit_slot` (`0..37`).
    ApplyItemOrConsumable { item_slot: u8, unit_slot: u8 },
    /// Action type `8`: Collect arena loot orb `orb_idx` (`0..8`).
    CollectLootOrb(u8),
    /// Action type `9`: Finish prep phase and proceed to combat.
    EndPrepPhase,
}

impl MacroAction {
    /// Decodes a compact 3-element tuple `(action_type, arg0, arg1)` into a `MacroAction`.
    pub fn from_tuple(action_type: u8, arg0: u8, arg1: u8) -> Option<Self> {
        match action_type {
            0 if (arg0 as usize) < SHOP_SLOTS => Some(Self::BuyShop(arg0)),
            1 => Some(Self::RefreshShop),
            2 => Some(Self::BuyXp),
            3 if (arg0 as usize) < MODAL_SLOTS => Some(Self::PickModalChoice(arg0)),
            4 => Some(Self::ToggleShopLock),
            5 if (arg0 as usize) < UNIT_SLOTS => Some(Self::SellSlot(arg0)),
            6 if (arg0 as usize) < UNIT_SLOTS && (arg1 as usize) < UNIT_SLOTS => {
                Some(Self::MoveOrSwapUnit {
                    src: arg0,
                    dst: arg1,
                })
            }
            7 if (arg0 as usize) < ITEM_SLOTS && (arg1 as usize) < UNIT_SLOTS => {
                Some(Self::ApplyItemOrConsumable {
                    item_slot: arg0,
                    unit_slot: arg1,
                })
            }
            8 if (arg0 as usize) < ORB_SLOTS => Some(Self::CollectLootOrb(arg0)),
            9 => Some(Self::EndPrepPhase),
            _ => None,
        }
    }

    /// Encodes this action into `(action_type, arg0, arg1)` for zero-copy batch stepping.
    #[inline]
    pub const fn to_tuple(self) -> (u8, u8, u8) {
        match self {
            Self::BuyShop(s) => (0, s, 0),
            Self::RefreshShop => (1, 0, 0),
            Self::BuyXp => (2, 0, 0),
            Self::PickModalChoice(m) => (3, m, 0),
            Self::ToggleShopLock => (4, 0, 0),
            Self::SellSlot(u) => (5, u, 0),
            Self::MoveOrSwapUnit { src, dst } => (6, src, dst),
            Self::ApplyItemOrConsumable {
                item_slot,
                unit_slot,
            } => (7, item_slot, unit_slot),
            Self::CollectLootOrb(o) => (8, o, 0),
            Self::EndPrepPhase => (9, 0, 0),
        }
    }

    /// Returns `true` iff this action is marked legal (`1`) in the 2040-byte mask.
    pub fn is_legal_in_mask(self, mask: &[u8; ACTION_MASK_LEN]) -> bool {
        match self {
            Self::BuyShop(s) => {
                (s as usize) < SHOP_SLOTS
                    && mask[MASK_ACTION_TYPE_OFFSET] == 1
                    && mask[MASK_BUY_SHOP_OFFSET + s as usize] == 1
            }
            Self::RefreshShop => mask[MASK_ACTION_TYPE_OFFSET + 1] == 1,
            Self::BuyXp => mask[MASK_ACTION_TYPE_OFFSET + 2] == 1,
            Self::PickModalChoice(m) => {
                (m as usize) < MODAL_SLOTS
                    && mask[MASK_ACTION_TYPE_OFFSET + 3] == 1
                    && mask[MASK_PICK_MODAL_OFFSET + m as usize] == 1
            }
            Self::ToggleShopLock => mask[MASK_ACTION_TYPE_OFFSET + 4] == 1,
            Self::SellSlot(u) => {
                (u as usize) < UNIT_SLOTS
                    && mask[MASK_ACTION_TYPE_OFFSET + 5] == 1
                    && mask[MASK_SELL_SLOT_OFFSET + u as usize] == 1
            }
            Self::MoveOrSwapUnit { src, dst } => {
                (src as usize) < UNIT_SLOTS
                    && (dst as usize) < UNIT_SLOTS
                    && mask[MASK_ACTION_TYPE_OFFSET + 6] == 1
                    && mask[MASK_MOVE_SRC_OFFSET + src as usize] == 1
                    && mask[MASK_MOVE_DST_OFFSET + (src as usize) * UNIT_SLOTS + dst as usize] == 1
            }
            Self::ApplyItemOrConsumable {
                item_slot,
                unit_slot,
            } => {
                (item_slot as usize) < ITEM_SLOTS
                    && (unit_slot as usize) < UNIT_SLOTS
                    && mask[MASK_ACTION_TYPE_OFFSET + 7] == 1
                    && mask[MASK_ITEM_SRC_OFFSET + item_slot as usize] == 1
                    && mask
                        [MASK_ITEM_DST_OFFSET + (item_slot as usize) * UNIT_SLOTS + unit_slot as usize]
                        == 1
            }
            Self::CollectLootOrb(o) => {
                (o as usize) < ORB_SLOTS
                    && mask[MASK_ACTION_TYPE_OFFSET + 8] == 1
                    && mask[MASK_COLLECT_ORB_OFFSET + o as usize] == 1
            }
            Self::EndPrepPhase => mask[MASK_ACTION_TYPE_OFFSET + 9] == 1,
        }
    }

    /// Enumerates all legal actions permitted by `mask` (useful for tests, fuzzing, and search).
    pub fn enumerate_legal(mask: &[u8; ACTION_MASK_LEN]) -> Vec<Self> {
        let mut out = Vec::new();
        if mask[MASK_ACTION_TYPE_OFFSET] == 1 {
            for s in 0..SHOP_SLOTS {
                if mask[MASK_BUY_SHOP_OFFSET + s] == 1 {
                    out.push(Self::BuyShop(s as u8));
                }
            }
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 1] == 1 {
            out.push(Self::RefreshShop);
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 2] == 1 {
            out.push(Self::BuyXp);
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 3] == 1 {
            for m in 0..MODAL_SLOTS {
                if mask[MASK_PICK_MODAL_OFFSET + m] == 1 {
                    out.push(Self::PickModalChoice(m as u8));
                }
            }
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 4] == 1 {
            out.push(Self::ToggleShopLock);
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 5] == 1 {
            for u in 0..UNIT_SLOTS {
                if mask[MASK_SELL_SLOT_OFFSET + u] == 1 {
                    out.push(Self::SellSlot(u as u8));
                }
            }
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 6] == 1 {
            for src in 0..UNIT_SLOTS {
                if mask[MASK_MOVE_SRC_OFFSET + src] == 1 {
                    let base = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS;
                    for dst in 0..UNIT_SLOTS {
                        if mask[base + dst] == 1 {
                            out.push(Self::MoveOrSwapUnit {
                                src: src as u8,
                                dst: dst as u8,
                            });
                        }
                    }
                }
            }
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 7] == 1 {
            for islot in 0..ITEM_SLOTS {
                if mask[MASK_ITEM_SRC_OFFSET + islot] == 1 {
                    let base = MASK_ITEM_DST_OFFSET + islot * UNIT_SLOTS;
                    for uslot in 0..UNIT_SLOTS {
                        if mask[base + uslot] == 1 {
                            out.push(Self::ApplyItemOrConsumable {
                                item_slot: islot as u8,
                                unit_slot: uslot as u8,
                            });
                        }
                    }
                }
            }
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 8] == 1 {
            for o in 0..ORB_SLOTS {
                if mask[MASK_COLLECT_ORB_OFFSET + o] == 1 {
                    out.push(Self::CollectLootOrb(o as u8));
                }
            }
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 9] == 1 {
            out.push(Self::EndPrepPhase);
        }
        out
    }

    /// Returns a deterministic fallback legal action from `mask` (modal first, else EndPrepPhase).
    pub fn first_legal_from_mask(mask: &[u8; ACTION_MASK_LEN]) -> Option<Self> {
        if mask[MASK_ACTION_TYPE_OFFSET + 3] == 1 {
            for m in 0..MODAL_SLOTS {
                if mask[MASK_PICK_MODAL_OFFSET + m] == 1 {
                    return Some(Self::PickModalChoice(m as u8));
                }
            }
        }
        if mask[MASK_ACTION_TYPE_OFFSET + 9] == 1 {
            return Some(Self::EndPrepPhase);
        }
        Self::enumerate_legal(mask).into_iter().next()
    }
}
