//! Official TFT 8-Player Matchmaking Exclusion Pool Tracker (PLAN_v3.0 §6, §8.1).
//!
//! Matches `python/autotft_bridge/auto_scout.py::MatchmakingTracker` 100%:
//! - Exclusion window by alive player count: `8->4, 7->3, 6->2, 5->1, 4->1, 3->1, 2->0`.
//! - Pool resets across all seats whenever ANY player is eliminated.
//! - Odd living players pair the extra seat against a Ghost copy of a valid candidate opponent
//!   (ghost victories deal NO tactician damage to the ghost's owner).

use crate::rng::MacroRng;
use crate::vocab::NUM_SEATS;

/// Single scheduled PvP combat matchup for a round.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MatchPairing {
    /// Blue-side seat index (`0..8`).
    pub seat_a: u8,
    /// Red-side seat index (`0..8`), or ghost board owner when `is_ghost_b == true`.
    pub seat_b: u8,
    /// When `true`, `seat_a` fights a Ghost copy of `seat_b`'s board (ghost owner takes 0 damage on loss).
    pub is_ghost_b: bool,
}

/// Official TFT matchmaking exclusion-window tracker for all 8 seats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchmakingTracker {
    alive_mask: u8,
    recent_opponents: [Vec<u8>; NUM_SEATS],
    pool_reset_count: u32,
}

impl Default for MatchmakingTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl MatchmakingTracker {
    pub fn new() -> Self {
        Self {
            alive_mask: 0xFF,
            recent_opponents: std::array::from_fn(|_| Vec::with_capacity(4)),
            pool_reset_count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.alive_mask = 0xFF;
        for hist in &mut self.recent_opponents {
            hist.clear();
        }
        self.pool_reset_count = 0;
    }

    /// Exact official TFT exclusion window size by living player count.
    #[inline]
    pub const fn exclusion_window(alive_count: usize) -> usize {
        match alive_count {
            8.. => 4,
            7 => 3,
            6 => 2,
            5 | 4 | 3 => 1,
            _ => 0,
        }
    }

    #[inline]
    pub fn alive_mask(&self) -> u8 {
        self.alive_mask
    }

    #[inline]
    pub fn alive_count(&self) -> usize {
        self.alive_mask.count_ones() as usize
    }

    #[inline]
    pub fn pool_reset_count(&self) -> u32 {
        self.pool_reset_count
    }

    pub fn recent_opponents(&self, seat: usize) -> &[u8] {
        if seat < NUM_SEATS {
            &self.recent_opponents[seat]
        } else {
            &[]
        }
    }

    /// Updates the set of alive seats from `new_alive_mask`.
    /// Whenever any previously alive seat is eliminated, resets ALL exclusion histories
    /// and returns `true`.
    pub fn update_alive_mask(&mut self, new_alive_mask: u8) -> bool {
        let eliminated = self.alive_mask & !new_alive_mask;
        self.alive_mask = new_alive_mask;
        if eliminated != 0 {
            for hist in &mut self.recent_opponents {
                hist.clear();
            }
            self.pool_reset_count += 1;
            return true;
        }
        false
    }

    /// Records that `seat` faced `opponent` in PvP combat.
    pub fn record_opponent_faced(&mut self, seat: usize, opponent: usize) {
        if seat >= NUM_SEATS || opponent >= NUM_SEATS || seat == opponent {
            return;
        }
        if ((self.alive_mask >> opponent) & 1) == 0 {
            return;
        }
        let opp_u8 = opponent as u8;
        let win = Self::exclusion_window(self.alive_count());
        let hist = &mut self.recent_opponents[seat];
        if let Some(pos) = hist.iter().position(|&x| x == opp_u8) {
            hist.remove(pos);
        }
        hist.push(opp_u8);
        if win == 0 {
            hist.clear();
        } else if hist.len() > win {
            let excess = hist.len() - win;
            hist.drain(0..excess);
        }
    }

    /// Returns the `u8` bitmask of valid next-round opponents for `seat` (bit `s` set iff seat `s`
    /// is alive, `s != seat`, and not in `seat`'s active exclusion window; falls back to all alive
    /// opponents if exclusion would empty the set).
    pub fn candidate_opponents_mask(&self, seat: usize) -> u8 {
        if seat >= NUM_SEATS || ((self.alive_mask >> seat) & 1) == 0 {
            return 0;
        }
        let alive_opps = self.alive_mask & !(1u8 << seat);
        if alive_opps == 0 {
            return 0;
        }
        let win = Self::exclusion_window(self.alive_count());
        let mut excluded_mask = 0u8;
        if win > 0 {
            let hist = &self.recent_opponents[seat];
            let start = hist.len().saturating_sub(win);
            for &opp in &hist[start..] {
                if (opp as usize) < NUM_SEATS {
                    excluded_mask |= 1u8 << opp;
                }
            }
        }
        let candidates = alive_opps & !excluded_mask;
        if candidates != 0 {
            candidates
        } else {
            alive_opps
        }
    }

    /// Pairs all currently alive seats for a PvP round, respecting exclusion windows
    /// (backtracking maximum matching over mutual candidates with safe fallback) and creating
    /// a Ghost pairing when an odd number of players are alive. Updates exclusion history.
    pub fn pair_round(&mut self, rng: &mut MacroRng) -> Vec<MatchPairing> {
        let mut alive: Vec<u8> = (0..NUM_SEATS as u8)
            .filter(|&s| ((self.alive_mask >> s) & 1) != 0)
            .collect();
        let n = alive.len();
        if n <= 1 {
            return Vec::new();
        }

        if n == 2 {
            let a = alive[0];
            let b = alive[1];
            self.record_opponent_faced(a as usize, b as usize);
            self.record_opponent_faced(b as usize, a as usize);
            return vec![MatchPairing {
                seat_a: a,
                seat_b: b,
                is_ghost_b: false,
            }];
        }

        rng.shuffle(&mut alive);
        let cand_masks: [u8; NUM_SEATS] =
            std::array::from_fn(|s| self.candidate_opponents_mask(s));

        // Try strict mutual candidates first, then one-sided candidates, then unrestricted.
        let mut pairings = Vec::with_capacity((n + 1) / 2);
        let mut chosen_lone: Option<u8> = None;

        let mut solved = false;
        for mode in 0..=2u8 {
            pairings.clear();
            chosen_lone = None;
            let mut used_mask = 0u8;
            if backtrack_pair(
                &alive,
                &cand_masks,
                mode,
                n % 2 == 1,
                &mut used_mask,
                &mut pairings,
                &mut chosen_lone,
            ) {
                solved = true;
                break;
            }
        }

        if !solved {
            // Deterministic fallback (should never be hit since mode 2 allows any alive pair).
            pairings.clear();
            for chunk in alive.chunks(2) {
                if chunk.len() == 2 {
                    pairings.push(MatchPairing {
                        seat_a: chunk[0],
                        seat_b: chunk[1],
                        is_ghost_b: false,
                    });
                } else {
                    chosen_lone = Some(chunk[0]);
                }
            }
        }

        // Handle odd survivor: assign a Ghost copy of a valid candidate opponent.
        if let Some(lone) = chosen_lone {
            let c_mask = cand_masks[lone as usize];
            let mut ghost_hosts: Vec<u8> = (0..NUM_SEATS as u8)
                .filter(|&s| s != lone && ((c_mask >> s) & 1) != 0)
                .collect();
            if ghost_hosts.is_empty() {
                ghost_hosts = alive.iter().copied().filter(|&s| s != lone).collect();
            }
            if !ghost_hosts.is_empty() {
                let host = ghost_hosts[rng.gen_range_usize(ghost_hosts.len())];
                pairings.push(MatchPairing {
                    seat_a: lone,
                    seat_b: host,
                    is_ghost_b: true,
                });
            }
        }

        // Update exclusion history for this round.
        for p in &pairings {
            if p.is_ghost_b {
                self.record_opponent_faced(p.seat_a as usize, p.seat_b as usize);
            } else {
                self.record_opponent_faced(p.seat_a as usize, p.seat_b as usize);
                self.record_opponent_faced(p.seat_b as usize, p.seat_a as usize);
            }
        }

        pairings
    }
}

fn edge_allowed(a: u8, b: u8, cand_masks: &[u8; NUM_SEATS], mode: u8) -> bool {
    let a_ok = ((cand_masks[a as usize] >> b) & 1) != 0;
    let b_ok = ((cand_masks[b as usize] >> a) & 1) != 0;
    match mode {
        0 => a_ok && b_ok,
        1 => a_ok || b_ok,
        _ => true,
    }
}

fn backtrack_pair(
    alive: &[u8],
    cand_masks: &[u8; NUM_SEATS],
    mode: u8,
    allow_one_lone: bool,
    used_mask: &mut u8,
    out: &mut Vec<MatchPairing>,
    lone_slot: &mut Option<u8>,
) -> bool {
    let first = match alive.iter().copied().find(|&s| ((*used_mask >> s) & 1) == 0) {
        Some(s) => s,
        None => return true,
    };

    *used_mask |= 1u8 << first;

    // Try pairing `first` with another unused seat.
    for &second in alive {
        if ((*used_mask >> second) & 1) != 0 {
            continue;
        }
        if !edge_allowed(first, second, cand_masks, mode) {
            continue;
        }
        *used_mask |= 1u8 << second;
        out.push(MatchPairing {
            seat_a: first,
            seat_b: second,
            is_ghost_b: false,
        });
        if backtrack_pair(alive, cand_masks, mode, allow_one_lone, used_mask, out, lone_slot) {
            return true;
        }
        out.pop();
        *used_mask &= !(1u8 << second);
    }

    // If odd alive count and no lone seat picked yet, try leaving `first` as the ghost fighter.
    if allow_one_lone && lone_slot.is_none() {
        *lone_slot = Some(first);
        if backtrack_pair(alive, cand_masks, mode, allow_one_lone, used_mask, out, lone_slot) {
            return true;
        }
        *lone_slot = None;
    }

    *used_mask &= !(1u8 << first);
    false
}
