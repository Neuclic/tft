//! Shared 8-player champion pool with exact refcounting, Champion Duplicator super-draw
//! boundary, and S19 unlockable champion gating + personal pool weights.

use crate::rng::MacroRng;
use crate::vocab::{is_shop_playable_champion, SeasonVocab};
use std::collections::{BTreeMap, BTreeSet};

/// Global shared champion bag across all 8 seats (`pool_sizes = [30, 25, 18, 10, 9]` in S19).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedChampionPool {
    total_copies: BTreeMap<String, u16>,
    in_pool: BTreeMap<String, u16>,
    /// Copies created above `total_copies` by Champion Duplicator when `in_pool == 0`
    /// (absorbed first whenever copies are returned on sell/elimination so `in_pool <= total_copies`).
    duplicator_overflow: BTreeMap<String, u16>,
    /// Hidden bag permutation order (strictly internal; NEVER exposed to Player-View observations!).
    hidden_bag_order: Vec<u16>,
}

impl SharedChampionPool {
    /// Initializes a full shared champion pool from `vocab.pool_sizes`.
    pub fn new(vocab: &SeasonVocab) -> Self {
        let mut total_copies = BTreeMap::new();
        let mut in_pool = BTreeMap::new();
        let mut duplicator_overflow = BTreeMap::new();
        let mut hidden_bag_order = Vec::new();

        for cid in &vocab.metadata.champions {
            let cm = &vocab.champ_meta[cid];
            let count = if is_shop_playable_champion(cid, cm.cost) {
                let cost_idx = cm.cost.clamp(1, 5) as usize - 1;
                vocab.pool_sizes[cost_idx]
            } else {
                0
            };
            total_copies.insert(cid.clone(), count);
            in_pool.insert(cid.clone(), count);
            duplicator_overflow.insert(cid.clone(), 0);
            for _ in 0..count {
                hidden_bag_order.push(cm.code);
            }
        }

        Self {
            total_copies,
            in_pool,
            duplicator_overflow,
            hidden_bag_order,
        }
    }

    /// Permutes the internal hidden bag order (used for Player-View invariance auditing).
    pub fn permute_hidden_bag_order(&mut self, rng: &mut MacroRng) {
        rng.shuffle(&mut self.hidden_bag_order);
    }

    /// Returns the internal hidden bag order slice (for internal diagnostics/tests ONLY).
    pub fn hidden_bag_order(&self) -> &[u16] {
        &self.hidden_bag_order
    }

    #[inline]
    pub fn total_copies(&self, champ_id: &str) -> u16 {
        self.total_copies.get(champ_id).copied().unwrap_or(0)
    }

    #[inline]
    pub fn in_pool_copies(&self, champ_id: &str) -> u16 {
        self.in_pool.get(champ_id).copied().unwrap_or(0)
    }

    #[inline]
    pub fn overflow_copies(&self, champ_id: &str) -> u16 {
        self.duplicator_overflow.get(champ_id).copied().unwrap_or(0)
    }

    /// Takes exactly `count` copies from `in_pool` if available; returns `false` without mutating otherwise.
    pub fn take_exact(&mut self, champ_id: &str, count: u16) -> bool {
        let Some(avail) = self.in_pool.get_mut(champ_id) else {
            return false;
        };
        if *avail < count {
            return false;
        }
        *avail -= count;
        true
    }

    /// Champion Duplicator super-draw boundary:
    /// Draws 1 copy from `in_pool` if `> 0`; if the shared pool is empty (`in_pool == 0`),
    /// mints 1 temporary overflow copy (`duplicator_overflow += 1`) so Duplicator always succeeds.
    pub fn take_duplicator_copy(&mut self, champ_id: &str) -> bool {
        if !self.in_pool.contains_key(champ_id) {
            return false;
        }
        let avail = self.in_pool.get_mut(champ_id).unwrap();
        if *avail > 0 {
            *avail -= 1;
        } else {
            let ov = self.duplicator_overflow.entry(champ_id.to_string()).or_insert(0);
            *ov = ov.saturating_add(1);
        }
        true
    }

    /// Takes `count` copies, pulling from `in_pool` first and minting overflow copies only for
    /// any shortfall (used when transforming a 2*/3* unit via Recombobulator or Pandora's Bench).
    pub fn take_with_superdraw(&mut self, champ_id: &str, count: u16) -> bool {
        if !self.in_pool.contains_key(champ_id) {
            return false;
        }
        let avail = self.in_pool.get_mut(champ_id).unwrap();
        if *avail >= count {
            *avail -= count;
        } else {
            let shortfall = count - *avail;
            *avail = 0;
            let ov = self.duplicator_overflow.entry(champ_id.to_string()).or_insert(0);
            *ov = ov.saturating_add(shortfall);
        }
        true
    }

    /// Returns `count` copies to the shared pool (absorbing any `duplicator_overflow` copies first
    /// so `in_pool` NEVER exceeds `total_copies`).
    pub fn return_copies(&mut self, champ_id: &str, count: u16) {
        if count == 0 {
            return;
        }
        let Some(&max_total) = self.total_copies.get(champ_id) else {
            return;
        };
        let mut remaining = count;
        if let Some(ov) = self.duplicator_overflow.get_mut(champ_id) {
            let absorbed = remaining.min(*ov);
            *ov -= absorbed;
            remaining -= absorbed;
        }
        if remaining > 0 {
            if let Some(avail) = self.in_pool.get_mut(champ_id) {
                *avail = avail.saturating_add(remaining).min(max_total);
            }
        }
    }

    /// Returns whether `champ_id` is eligible to appear in a player's shop given `unlocked_champs`.
    #[inline]
    pub fn is_champion_eligible(
        vocab: &SeasonVocab,
        champ_id: &str,
        unlocked_champs: &BTreeSet<String>,
    ) -> bool {
        if vocab.unlockable_by_champ.contains_key(champ_id) {
            unlocked_champs.contains(champ_id)
        } else {
            true
        }
    }

    /// Returns the personal pool weight multiplier for `champ_id` (1.0 for normal champions,
    /// `rule.personal_pool_weight` for unlocked S19 unlockables).
    #[inline]
    pub fn personal_pool_weight(vocab: &SeasonVocab, champ_id: &str) -> f32 {
        if let Some(&idx) = vocab.unlockable_by_champ.get(champ_id) {
            vocab.unlockable_rules[idx].personal_pool_weight.max(0.0)
        } else {
            1.0
        }
    }

    /// Draws 1 champion for a shop slot using `effective_level` shop odds, optional `tier_weight_mults`,
    /// S19 unlockable gating (`unlocked_champs`), and `personal_pool_weight`.
    pub fn draw_shop_champion(
        &mut self,
        vocab: &SeasonVocab,
        effective_level: u8,
        tier_weight_mults: [f32; 5],
        unlocked_champs: &BTreeSet<String>,
        rng: &mut MacroRng,
    ) -> Option<String> {
        let base_odds = vocab.shop_odds_for_level(effective_level);
        let mut tier_weights = [0.0f32; 5];

        for tier_idx in 0..5 {
            let mut tier_avail_weight = 0.0f32;
            for cid in &vocab.champions_by_cost[tier_idx] {
                if !Self::is_champion_eligible(vocab, cid, unlocked_champs) {
                    continue;
                }
                let avail = self.in_pool_copies(cid);
                if avail > 0 {
                    tier_avail_weight += (avail as f32) * Self::personal_pool_weight(vocab, cid);
                }
            }
            if tier_avail_weight > 0.0 {
                let adj = base_odds[tier_idx] * tier_weight_mults[tier_idx].max(0.0);
                tier_weights[tier_idx] = adj;
            }
        }

        // If all positive-odds tiers are completely empty, fall back to any non-empty tier.
        let chosen_tier = if let Some(t) = rng.weighted_pick(&tier_weights) {
            t
        } else {
            let mut fallback = [0.0f32; 5];
            for tier_idx in 0..5 {
                for cid in &vocab.champions_by_cost[tier_idx] {
                    if Self::is_champion_eligible(vocab, cid, unlocked_champs)
                        && self.in_pool_copies(cid) > 0
                    {
                        fallback[tier_idx] += self.in_pool_copies(cid) as f32;
                    }
                }
            }
            rng.weighted_pick(&fallback)?
        };

        self.draw_from_cost_tier(vocab, (chosen_tier + 1) as u8, None, unlocked_champs, 1, false, rng)
    }

    /// Draws `copies` of a champion from a specific cost tier (`1..=5`), respecting unlockable gating.
    /// When `allow_superdraw` is true, falls back to super-draw if no champion in that tier has
    /// `>= copies` in pool (used for Pandora's Bench / Recombobulator preserving 2*/3* units).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_from_cost_tier(
        &mut self,
        vocab: &SeasonVocab,
        cost: u8,
        exclude_champ: Option<&str>,
        unlocked_champs: &BTreeSet<String>,
        copies: u16,
        allow_superdraw: bool,
        rng: &mut MacroRng,
    ) -> Option<String> {
        let tier_idx = cost.clamp(1, 5) as usize - 1;
        let candidates = &vocab.champions_by_cost[tier_idx];

        let mut eligible: Vec<(&str, f32)> = Vec::new();
        for cid in candidates {
            if exclude_champ == Some(cid.as_str()) {
                continue;
            }
            if !Self::is_champion_eligible(vocab, cid, unlocked_champs) {
                continue;
            }
            let avail = self.in_pool_copies(cid);
            if avail >= copies {
                let w = (avail as f32) * Self::personal_pool_weight(vocab, cid);
                eligible.push((cid.as_str(), w.max(0.01)));
            }
        }

        if eligible.is_empty() && allow_superdraw {
            for cid in candidates {
                if exclude_champ == Some(cid.as_str()) {
                    continue;
                }
                if !Self::is_champion_eligible(vocab, cid, unlocked_champs) {
                    continue;
                }
                let avail = self.in_pool_copies(cid);
                let w = ((avail as f32) + 1.0) * Self::personal_pool_weight(vocab, cid);
                eligible.push((cid.as_str(), w));
            }
        }

        if eligible.is_empty() {
            return None;
        }

        let weights: Vec<f32> = eligible.iter().map(|(_, w)| *w).collect();
        let idx = rng.weighted_pick(&weights)?;
        let picked = eligible[idx].0.to_string();

        if allow_superdraw {
            self.take_with_superdraw(&picked, copies);
        } else {
            self.take_exact(&picked, copies);
        }
        Some(picked)
    }

    /// Verifies exact conservation across every champion:
    /// `in_pool[c] + external_accounted[c] == total_copies[c] + duplicator_overflow[c]`
    /// and `in_pool[c] <= total_copies[c]`.
    pub fn verify_conservation(&self, external_accounted: &BTreeMap<String, u16>) -> Result<(), String> {
        for (cid, &total) in &self.total_copies {
            let in_p = self.in_pool_copies(cid);
            let ov = self.overflow_copies(cid);
            let ext = external_accounted.get(cid).copied().unwrap_or(0);
            if in_p > total {
                return Err(format!(
                    "pool overflow for {cid}: in_pool={in_p} > total={total}"
                ));
            }
            let lhs = (in_p as u32) + (ext as u32);
            let rhs = (total as u32) + (ov as u32);
            if lhs != rhs {
                return Err(format!(
                    "pool conservation mismatch for {cid}: in_pool({in_p}) + held({ext}) = {lhs} != total({total}) + dup_overflow({ov}) = {rhs}"
                ));
            }
        }
        Ok(())
    }
}
