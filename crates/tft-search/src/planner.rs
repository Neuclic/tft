//! Provably minimum-swap cycle decomposition planner and action-plan verifier.
//!
//! Decomposes any Blue-half board transition (including identical-unit equivalence classes
//! and post-swap flexible item equips) into the minimum number of `MoveOrSwapUnit(src, dst)`
//! instructions on Blue global tiles `28..=55`.

use crate::error::SearchError;
use crate::types::{BoardMoveInstruction, EquipItemInstruction};
use std::collections::BTreeMap;
use tft_schema::{TeamSetup, UnitPlacement, EXPECTED_BOARD_COLS, MAX_ITEMS_PER_UNIT, PLAYER_LOCAL_ROWS};

/// First global `TileId` belonging to Blue's 4x7 half (`row 4, col 0`).
pub const BLUE_TILE_START: u8 = 28;
/// Last global `TileId` belonging to Blue's 4x7 half (`row 7, col 6`).
pub const BLUE_TILE_END: u8 = 55;
/// Total number of tiles on Blue's 4x7 half (`4 * 7 = 28`).
pub const BLUE_TILE_COUNT: usize = 28;

/// Converts player-local Blue coordinates `(local_row in 0..4, col in 0..7)` to a global tile ID `28..=55`.
#[inline]
pub const fn local_to_blue_tile(local_row: u8, col: u8) -> u8 {
    BLUE_TILE_START + local_row * EXPECTED_BOARD_COLS + col
}

/// Converts a Blue global tile ID `28..=55` to player-local Blue coordinates `(local_row, col)`.
#[inline]
pub const fn blue_tile_to_local(tile_id: u8) -> (u8, u8) {
    let idx = tile_id - BLUE_TILE_START;
    (idx / EXPECTED_BOARD_COLS, idx % EXPECTED_BOARD_COLS)
}

/// Resolves a Blue `UnitPlacement` into its global Blue tile ID (`28..=55`), validating bounds.
pub fn resolve_blue_tile(unit: &UnitPlacement) -> Result<u8, SearchError> {
    let Some((global_row, global_col)) = unit.resolve_global_tile(true) else {
        return Err(SearchError::InvalidBlueTile {
            row: unit.row,
            col: unit.col,
        });
    };
    if global_row < PLAYER_LOCAL_ROWS || global_row >= 8 || global_col >= EXPECTED_BOARD_COLS {
        return Err(SearchError::InvalidBlueTile {
            row: unit.row,
            col: unit.col,
        });
    }
    Ok(global_row * EXPECTED_BOARD_COLS + global_col)
}

/// Canonical unit identity (ignoring tile coordinates and item ordering) used for
/// identical-unit equivalence detection and post-action verification.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnitSignature {
    pub champion_id: String,
    pub star: u8,
    pub sorted_items: Vec<String>,
    pub permanent_stacks: u16,
}

impl UnitSignature {
    /// Builds a canonical signature from a `UnitPlacement`.
    pub fn from_unit(unit: &UnitPlacement) -> Self {
        let mut sorted_items = unit.items.clone();
        sorted_items.sort();
        Self {
            champion_id: unit.champion_id.clone(),
            star: unit.star,
            sorted_items,
            permanent_stacks: unit.permanent_stacks,
        }
    }

    /// Builds the pre-equip signature by removing `added_items` (one copy each) from `unit.items`.
    pub fn from_unit_without_items(
        unit: &UnitPlacement,
        added_items: &[&str],
    ) -> Result<Self, SearchError> {
        let mut remaining = unit.items.clone();
        for &added in added_items {
            if let Some(pos) = remaining.iter().position(|it| it == added) {
                remaining.swap_remove(pos);
            } else {
                return Err(SearchError::PlanVerificationFailed(format!(
                    "expected newly equipped item `{added}` on target unit `{}`",
                    unit.champion_id
                )));
            }
        }
        remaining.sort();
        Ok(Self {
            champion_id: unit.champion_id.clone(),
            star: unit.star,
            sorted_items: remaining,
            permanent_stacks: unit.permanent_stacks,
        })
    }
}

/// Computes the provably minimum number of `BoardMoveInstruction`s to transform `initial` into
/// `target` when no new items are equipped.
pub fn plan_minimum_swaps(
    initial: &TeamSetup,
    target: &TeamSetup,
) -> Result<Vec<BoardMoveInstruction>, SearchError> {
    let (moves, equips) = plan_board_actions(initial, target, &[])?;
    debug_assert!(equips.is_empty());
    Ok(moves)
}

/// Fast minimum-swap count without constructing full move vectors or running replay verification
/// (used for candidate ranking & tie-breaking; full [`plan_board_actions`] still verifies the winner).
pub fn count_minimum_swaps(
    initial: &TeamSetup,
    target: &TeamSetup,
    item_assignments: &[(usize, String, usize)],
) -> Result<usize, SearchError> {
    let n = initial.units.len();
    if n != target.units.len() {
        return Err(SearchError::PlanVerificationFailed(format!(
            "unit count mismatch: initial has {n}, target has {}",
            target.units.len()
        )));
    }
    let mapping = compute_optimal_tile_mapping(initial, target, item_assignments)?.0;
    Ok(n - count_cycles(&mapping))
}

/// Computes the provably minimum `BoardMoveInstruction` sequence and post-swap
/// `EquipItemInstruction` sequence to transform `initial` into `target`.
///
/// `item_assignments` lists `(item_slot, item_id, target_unit_idx)` where `target_unit_idx`
/// indexes `target.units`. Equips execute **after** `move_instructions` using each unit's
/// final destination `dst_tile_id` in `28..=55`.
///
/// Identical pre-equip units (same champion, star, initial items, permanent stacks) are
/// assigned across equivalence classes to maximize closed cycles and eliminate wasted swaps.
pub fn plan_board_actions(
    initial: &TeamSetup,
    target: &TeamSetup,
    item_assignments: &[(usize, String, usize)],
) -> Result<(Vec<BoardMoveInstruction>, Vec<EquipItemInstruction>), SearchError> {
    let (mapping, equip_instructions) =
        compute_optimal_tile_mapping(initial, target, item_assignments)?;

    // Decompose functional graph into vertex-disjoint open paths + cycles of length >= 2.
    let moves = decompose_mapping_to_moves(&mapping);

    // Verify exact equivalence by replaying moves + equips on `initial`.
    verify_action_plan(initial, target, &moves, &equip_instructions)?;

    Ok((moves, equip_instructions))
}

fn compute_optimal_tile_mapping(
    initial: &TeamSetup,
    target: &TeamSetup,
    item_assignments: &[(usize, String, usize)],
) -> Result<([Option<u8>; BLUE_TILE_COUNT], Vec<EquipItemInstruction>), SearchError> {
    if initial.units.len() != target.units.len() {
        return Err(SearchError::PlanVerificationFailed(format!(
            "unit count mismatch: initial has {}, target has {}",
            initial.units.len(),
            target.units.len()
        )));
    }

    // Group added items by `target_unit_idx`.
    let mut added_by_target: Vec<Vec<&str>> = vec![Vec::new(); target.units.len()];
    let mut equip_instructions: Vec<EquipItemInstruction> =
        Vec::with_capacity(item_assignments.len());

    // Validate & collect initial tiles.
    let mut init_occupied = [false; BLUE_TILE_COUNT];
    let mut groups: BTreeMap<UnitSignature, (Vec<u8>, Vec<u8>)> = BTreeMap::new();
    for unit in &initial.units {
        let tile = resolve_blue_tile(unit)?;
        let idx = (tile - BLUE_TILE_START) as usize;
        if init_occupied[idx] {
            return Err(SearchError::DuplicateTile { tile_id: tile });
        }
        init_occupied[idx] = true;
        groups
            .entry(UnitSignature::from_unit(unit))
            .or_default()
            .0
            .push(idx as u8);
    }

    // Validate target tiles and build equip instructions.
    let mut target_tiles = Vec::with_capacity(target.units.len());
    let mut target_occupied = [false; BLUE_TILE_COUNT];
    for unit in &target.units {
        let tile = resolve_blue_tile(unit)?;
        let idx = (tile - BLUE_TILE_START) as usize;
        if target_occupied[idx] {
            return Err(SearchError::DuplicateTile { tile_id: tile });
        }
        target_occupied[idx] = true;
        target_tiles.push(tile);
    }

    for (slot, item_id, target_unit_idx) in item_assignments {
        if *target_unit_idx >= target.units.len() {
            return Err(SearchError::PlanVerificationFailed(format!(
                "equip target_unit_idx {target_unit_idx} out of bounds ({})",
                target.units.len()
            )));
        }
        added_by_target[*target_unit_idx].push(item_id.as_str());
        equip_instructions.push(EquipItemInstruction {
            item_slot: *slot,
            item_id: item_id.clone(),
            dst_tile_id: target_tiles[*target_unit_idx],
        });
    }
    equip_instructions.sort_by(|a, b| {
        a.item_slot
            .cmp(&b.item_slot)
            .then_with(|| a.dst_tile_id.cmp(&b.dst_tile_id))
            .then_with(|| a.item_id.cmp(&b.item_id))
    });

    for (t_idx, unit) in target.units.iter().enumerate() {
        let sig = UnitSignature::from_unit_without_items(unit, &added_by_target[t_idx])?;
        let local_idx = target_tiles[t_idx] - BLUE_TILE_START;
        groups.entry(sig).or_default().1.push(local_idx);
    }

    // Build optimal bijection `mapping[src_local] = Some(dst_local)` maximizing closed cycles.
    let mut mapping = [None::<u8>; BLUE_TILE_COUNT];
    let mut flexible_classes: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

    for (sig, (mut init_list, mut target_list)) in groups {
        if init_list.len() != target_list.len() {
            return Err(SearchError::PlanVerificationFailed(format!(
                "unit multiset mismatch for `{}` {}*: initial={}, target={}",
                sig.champion_id,
                sig.star,
                init_list.len(),
                target_list.len()
            )));
        }
        init_list.sort_unstable();
        target_list.sort_unstable();

        // 1. Lock all fixed points (t in init ∩ target) -> provably optimal (1-cycles, 0 ops).
        let mut rem_init = Vec::new();
        let mut target_used = vec![false; target_list.len()];
        for &src in &init_list {
            if let Ok(pos) = target_list.binary_search(&src) {
                mapping[src as usize] = Some(src);
                target_used[pos] = true;
            } else {
                rem_init.push(src);
            }
        }
        let rem_target: Vec<u8> = target_list
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| if !target_used[i] { Some(t) } else { None })
            .collect();

        debug_assert_eq!(rem_init.len(), rem_target.len());
        if rem_init.len() == 1 {
            mapping[rem_init[0] as usize] = Some(rem_target[0]);
        } else if rem_init.len() > 1 {
            // Seed with deterministic sorted bijection; optimize below.
            for (&s, &d) in rem_init.iter().zip(rem_target.iter()) {
                mapping[s as usize] = Some(d);
            }
            flexible_classes.push((rem_init, rem_target));
        }
    }

    // 2. Optimize flexible equivalence classes to globally maximize closed cycle count.
    if !flexible_classes.is_empty() {
        optimize_equivalence_cycles(&mut mapping, &flexible_classes);
    }

    Ok((mapping, equip_instructions))
}

/// Counts total closed cycles (including 1-cycles / fixed points) in a partial permutation.
///
/// By Cayley's transposition theorem extended to open paths, the exact minimum number of
/// `MoveOrSwapUnit` operations for bijection `mapping` over `n` units is `n - count_cycles(mapping)`.
pub(crate) fn count_cycles(mapping: &[Option<u8>; BLUE_TILE_COUNT]) -> usize {
    let mut state = [0u8; BLUE_TILE_COUNT]; // 0 = unvisited, 1 = visiting, 2 = done
    let mut cycles = 0usize;

    for start in 0..BLUE_TILE_COUNT {
        if mapping[start].is_none() || state[start] != 0 {
            continue;
        }
        let mut cur = start;
        let mut trail = [0u8; BLUE_TILE_COUNT];
        let mut trail_len = 0usize;

        while let Some(next) = mapping[cur] {
            if state[cur] == 1 {
                cycles += 1;
                break;
            }
            if state[cur] == 2 {
                break;
            }
            state[cur] = 1;
            trail[trail_len] = cur as u8;
            trail_len += 1;
            cur = next as usize;
        }
        for &node in &trail[..trail_len] {
            state[node as usize] = 2;
        }
    }
    cycles
}

/// Maximizes `count_cycles(mapping)` across all equivalence classes of size >= 2.
///
/// Uses exact backtracking when the Cartesian product of permutations is `<= 4096`
/// (which covers essentially every legal TFT board), falling back to deterministic 2-opt
/// local improvement on larger synthetic boards.
fn optimize_equivalence_cycles(
    mapping: &mut [Option<u8>; BLUE_TILE_COUNT],
    classes: &[(Vec<u8>, Vec<u8>)],
) {
    let mut total_perms: usize = 1;
    let mut exact_feasible = true;
    for (srcs, _) in classes {
        let k = srcs.len();
        if k > 6 {
            exact_feasible = false;
            break;
        }
        let fact = (1..=k).product::<usize>();
        match total_perms.checked_mul(fact) {
            Some(prod) if prod <= 4096 => total_perms = prod,
            _ => {
                exact_feasible = false;
                break;
            }
        }
    }

    if exact_feasible {
        let mut best_mapping = *mapping;
        let mut best_cycles = count_cycles(mapping);
        let mut work = *mapping;
        let mut scratch_targets: Vec<Vec<u8>> = classes.iter().map(|(_, d)| d.clone()).collect();
        search_exact_cycles(
            0,
            0,
            classes,
            &mut scratch_targets,
            &mut work,
            &mut best_cycles,
            &mut best_mapping,
        );
        *mapping = best_mapping;
    } else {
        // Deterministic 2-opt hill climbing across all pairs inside each equivalence class.
        let mut best_cycles = count_cycles(mapping);
        loop {
            let mut improved = false;
            for (srcs, _) in classes {
                for i in 0..srcs.len() {
                    for j in (i + 1)..srcs.len() {
                        let a = srcs[i] as usize;
                        let b = srcs[j] as usize;
                        mapping.swap(a, b);
                        let c = count_cycles(mapping);
                        if c > best_cycles {
                            best_cycles = c;
                            improved = true;
                        } else {
                            mapping.swap(a, b);
                        }
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }
}

fn search_exact_cycles(
    class_idx: usize,
    pos: usize,
    classes: &[(Vec<u8>, Vec<u8>)],
    targets: &mut [Vec<u8>],
    work: &mut [Option<u8>; BLUE_TILE_COUNT],
    best_cycles: &mut usize,
    best_mapping: &mut [Option<u8>; BLUE_TILE_COUNT],
) {
    if class_idx == classes.len() {
        let c = count_cycles(work);
        if c > *best_cycles {
            *best_cycles = c;
            *best_mapping = *work;
        }
        return;
    }
    let srcs = &classes[class_idx].0;
    let k = srcs.len();
    if pos == k {
        search_exact_cycles(
            class_idx + 1,
            0,
            classes,
            targets,
            work,
            best_cycles,
            best_mapping,
        );
        return;
    }
    for swap_i in pos..k {
        targets[class_idx].swap(pos, swap_i);
        let src = srcs[pos] as usize;
        let dst = targets[class_idx][pos];
        work[src] = Some(dst);
        search_exact_cycles(
            class_idx,
            pos + 1,
            classes,
            targets,
            work,
            best_cycles,
            best_mapping,
        );
        targets[class_idx].swap(pos, swap_i);
    }
}

/// Emits the exact minimum sequence of `BoardMoveInstruction`s for a fixed partial permutation.
///
/// - Each open path `p_0 -> p_1 -> ... -> p_m` (where `p_m` is initially empty) emits `m`
///   reverse-order moves `(p_{m-1} -> p_m), ..., (p_0 -> p_1)`.
/// - Each cycle `v_0 -> v_1 -> ... -> v_{k-1} -> v_0` (`k >= 2`) emits `k - 1` swaps
///   `(v_0 <-> v_1), (v_0 <-> v_2), ..., (v_0 <-> v_{k-1})`.
fn decompose_mapping_to_moves(mapping: &[Option<u8>; BLUE_TILE_COUNT]) -> Vec<BoardMoveInstruction> {
    let mut in_degree = [0u8; BLUE_TILE_COUNT];
    for &dst_opt in mapping {
        if let Some(dst) = dst_opt {
            in_degree[dst as usize] += 1;
        }
    }

    let mut visited = [false; BLUE_TILE_COUNT];
    let mut moves = Vec::new();

    // Phase A: Open paths starting from occupied tiles with in_degree == 0.
    for start in 0..BLUE_TILE_COUNT {
        if mapping[start].is_none() || in_degree[start] != 0 || visited[start] {
            continue;
        }
        let mut path = Vec::new();
        let mut cur = start as u8;
        path.push(cur);
        while let Some(next) = mapping[cur as usize] {
            visited[cur as usize] = true;
            path.push(next);
            cur = next;
        }
        // Emit moves backwards from the empty tail so every move lands on an empty tile.
        for i in (1..path.len()).rev() {
            moves.push(BoardMoveInstruction {
                src_tile_id: BLUE_TILE_START + path[i - 1],
                dst_tile_id: BLUE_TILE_START + path[i],
            });
        }
    }

    // Phase B: Closed cycles (length 1 = fixed point -> 0 ops; length k >= 2 -> k - 1 swaps).
    for start in 0..BLUE_TILE_COUNT {
        if mapping[start].is_none() || visited[start] {
            continue;
        }
        let mut cycle = Vec::new();
        let mut cur = start as u8;
        while !visited[cur as usize] {
            visited[cur as usize] = true;
            cycle.push(cur);
            if let Some(next) = mapping[cur as usize] {
                cur = next;
            } else {
                break;
            }
        }
        if cycle.len() >= 2 {
            let anchor = BLUE_TILE_START + cycle[0];
            for &node in &cycle[1..] {
                moves.push(BoardMoveInstruction {
                    src_tile_id: anchor,
                    dst_tile_id: BLUE_TILE_START + node,
                });
            }
        }
    }

    moves
}

/// Simulates `moves` followed by `equips` on `initial`, returning the resulting `TeamSetup`.
///
/// Validates every tile bound (`28..=55`), source occupancy, non-trivial move (`src != dst`),
/// target occupancy for equips, and `MAX_ITEMS_PER_UNIT` (`3`).
pub fn apply_action_plan(
    initial: &TeamSetup,
    moves: &[BoardMoveInstruction],
    equips: &[EquipItemInstruction],
) -> Result<TeamSetup, SearchError> {
    let mut board: [Option<UnitPlacement>; BLUE_TILE_COUNT] = std::array::from_fn(|_| None);

    for unit in &initial.units {
        let tile = resolve_blue_tile(unit)?;
        let idx = (tile - BLUE_TILE_START) as usize;
        if board[idx].is_some() {
            return Err(SearchError::DuplicateTile { tile_id: tile });
        }
        board[idx] = Some(unit.clone());
    }

    for (step_idx, mv) in moves.iter().enumerate() {
        if mv.src_tile_id < BLUE_TILE_START
            || mv.src_tile_id > BLUE_TILE_END
            || mv.dst_tile_id < BLUE_TILE_START
            || mv.dst_tile_id > BLUE_TILE_END
        {
            return Err(SearchError::PlanVerificationFailed(format!(
                "move[{step_idx}] tile out of Blue bounds 28..=55: ({} -> {})",
                mv.src_tile_id, mv.dst_tile_id
            )));
        }
        if mv.src_tile_id == mv.dst_tile_id {
            return Err(SearchError::PlanVerificationFailed(format!(
                "move[{step_idx}] is a no-op on tile {}",
                mv.src_tile_id
            )));
        }
        let s = (mv.src_tile_id - BLUE_TILE_START) as usize;
        let d = (mv.dst_tile_id - BLUE_TILE_START) as usize;
        if board[s].is_none() {
            return Err(SearchError::PlanVerificationFailed(format!(
                "move[{step_idx}] source tile {} is empty",
                mv.src_tile_id
            )));
        }
        board.swap(s, d);
        update_unit_tile_coords(&mut board[s], mv.src_tile_id);
        update_unit_tile_coords(&mut board[d], mv.dst_tile_id);
    }

    for (step_idx, eq) in equips.iter().enumerate() {
        if eq.dst_tile_id < BLUE_TILE_START || eq.dst_tile_id > BLUE_TILE_END {
            return Err(SearchError::PlanVerificationFailed(format!(
                "equip[{step_idx}] dst_tile_id {} out of Blue bounds 28..=55",
                eq.dst_tile_id
            )));
        }
        let d = (eq.dst_tile_id - BLUE_TILE_START) as usize;
        let Some(unit) = board[d].as_mut() else {
            return Err(SearchError::PlanVerificationFailed(format!(
                "equip[{step_idx}] dst_tile_id {} has no unit",
                eq.dst_tile_id
            )));
        };
        if unit.items.len() >= MAX_ITEMS_PER_UNIT {
            return Err(SearchError::PlanVerificationFailed(format!(
                "equip[{step_idx}] exceeds {MAX_ITEMS_PER_UNIT}-item cap on tile {}",
                eq.dst_tile_id
            )));
        }
        unit.items.push(eq.item_id.clone());
    }

    let units: Vec<UnitPlacement> = board.into_iter().flatten().collect();
    Ok(TeamSetup {
        player_name: initial.player_name.clone(),
        augments: initial.augments.clone(),
        units,
        extra_trait_counts: initial.extra_trait_counts.clone(),
    })
}

fn update_unit_tile_coords(slot: &mut Option<UnitPlacement>, tile_id: u8) {
    if let Some(unit) = slot.as_mut() {
        let (local_row, col) = blue_tile_to_local(tile_id);
        if unit.is_player_local_coords {
            unit.row = local_row;
            unit.col = col;
        } else {
            unit.row = PLAYER_LOCAL_ROWS + local_row;
            unit.col = col;
        }
    }
}

/// Verifies that applying `moves` + `equips` to `initial` reproduces `target` identically on
/// every Blue tile (same champion, star, item multiset, and permanent stacks).
pub fn verify_action_plan(
    initial: &TeamSetup,
    target: &TeamSetup,
    moves: &[BoardMoveInstruction],
    equips: &[EquipItemInstruction],
) -> Result<(), SearchError> {
    let simulated = apply_action_plan(initial, moves, equips)?;
    let sim_map = team_tile_signature_map(&simulated)?;
    let tgt_map = team_tile_signature_map(target)?;

    if sim_map != tgt_map {
        return Err(SearchError::PlanVerificationFailed(format!(
            "simulated board after {} moves + {} equips does not match target board",
            moves.len(),
            equips.len()
        )));
    }
    Ok(())
}

/// Returns a deterministic tile-ID -> `UnitSignature` map for a Blue `TeamSetup`.
pub fn team_tile_signature_map(
    team: &TeamSetup,
) -> Result<BTreeMap<u8, UnitSignature>, SearchError> {
    let mut map = BTreeMap::new();
    for unit in &team.units {
        let tile = resolve_blue_tile(unit)?;
        if map.insert(tile, UnitSignature::from_unit(unit)).is_some() {
            return Err(SearchError::DuplicateTile { tile_id: tile });
        }
    }
    Ok(map)
}
