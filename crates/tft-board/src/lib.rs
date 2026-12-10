#![forbid(unsafe_code)]

//! Static `u64` bitboard geometry, compile-time lookup tables, and zero-allocation
//! BFS pathfinding for the TFT 8x7 odd-r pointy-top hex board.

/// Number of rows on the hex board (`0..=3` Red top, `4..=7` Blue bottom).
pub const BOARD_ROWS: usize = 8;
/// Number of columns per row on the hex board (`0..7` left to right).
pub const BOARD_COLS: usize = 7;
/// Total number of tiles on the hex board (`8 * 7 = 56`).
pub const BOARD_TILES: usize = 56;
/// Bitmask with bits `0..56` set.
pub const BOARD_ALL_MASK: u64 = (1u64 << 56) - 1;
/// Number of precomputed range rings (`0..MAX_RANGE_TABLE`).
pub const MAX_RANGE_TABLE: usize = 10;
/// Exact vertical row spacing `sqrt(3) / 2` for unit-width hexes.
pub const SQRT3_OVER_2: f32 = 0.866_025_4;

/// A tile index (`0..56`) on the 8x7 odd-r pointy-top hex board.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileId(pub u8);

impl TileId {
    /// Constructs a `TileId` from `(row, col)` if within `0..8` x `0..7`.
    pub const fn new(row: u8, col: u8) -> Option<Self> {
        if (row as usize) < BOARD_ROWS && (col as usize) < BOARD_COLS {
            Some(Self(row * (BOARD_COLS as u8) + col))
        } else {
            None
        }
    }

    /// Constructs a `TileId` from a raw index `0..56`.
    pub const fn from_raw(idx: u8) -> Option<Self> {
        if (idx as usize) < BOARD_TILES {
            Some(Self(idx))
        } else {
            None
        }
    }

    /// Returns the tile index as `usize` for array indexing.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns the row (`0..8`) of this tile.
    #[inline]
    pub const fn row(self) -> u8 {
        self.0 / (BOARD_COLS as u8)
    }

    /// Returns the column (`0..7`) of this tile.
    #[inline]
    pub const fn col(self) -> u8 {
        self.0 % (BOARD_COLS as u8)
    }

    /// Returns the single-bit `u64` mask corresponding to this tile.
    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << self.0
    }

    /// Returns the exact 180-degree rotational mirror tile (`55 - self.0`).
    #[inline]
    pub const fn mirror(self) -> Self {
        Self((BOARD_TILES as u8 - 1) - self.0)
    }

    /// Returns the continuous `(x, y)` center coordinates of this hex tile.
    #[inline]
    pub const fn center_xy(self) -> (f32, f32) {
        let r = self.row();
        let c = self.col();
        let x = (c as f32) + if (r & 1) == 1 { 0.5 } else { 0.0 };
        let y = (r as f32) * SQRT3_OVER_2;
        (x, y)
    }

    /// Returns `true` if the tile lies on the Red (top) half (`row in 0..=3`).
    #[inline]
    pub const fn is_red_side(self) -> bool {
        self.0 < 28
    }

    /// Returns `true` if the tile lies on the Blue (bottom) half (`row in 4..=7`).
    #[inline]
    pub const fn is_blue_side(self) -> bool {
        self.0 >= 28 && self.0 < (BOARD_TILES as u8)
    }

    /// Converts this odd-r offset tile to axial `(q, r)` coordinates.
    #[inline]
    pub const fn to_axial(self) -> (i8, i8) {
        let r = self.row() as i8;
        let q = self.col() as i8 - (r / 2);
        (q, r)
    }
}

/// Doubled horizontal integer coordinate `2 * col + (row & 1)` for exact integer distance math.
const fn x2_coord(tile: TileId) -> i32 {
    2 * (tile.col() as i32) + ((tile.row() as i32) & 1)
}

const fn abs_i32(v: i32) -> i32 {
    if v < 0 {
        -v
    } else {
        v
    }
}

const fn build_neighbors() -> [[Option<TileId>; 6]; BOARD_TILES] {
    const EVEN_DELTAS: [(i8, i8); 6] = [(0, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)];
    const ODD_DELTAS: [(i8, i8); 6] = [(0, 1), (-1, 1), (-1, 0), (0, -1), (1, 0), (1, 1)];

    let mut table = [[None; 6]; BOARD_TILES];
    let mut i = 0usize;
    while i < BOARD_TILES {
        let tile = TileId(i as u8);
        let r = tile.row() as i8;
        let c = tile.col() as i8;
        let deltas = if (r & 1) == 0 {
            &EVEN_DELTAS
        } else {
            &ODD_DELTAS
        };
        let mut d = 0usize;
        while d < 6 {
            let nr = r + deltas[d].0;
            let nc = c + deltas[d].1;
            if nr >= 0 && nr < (BOARD_ROWS as i8) && nc >= 0 && nc < (BOARD_COLS as i8) {
                table[i][d] = TileId::new(nr as u8, nc as u8);
            }
            d += 1;
        }
        i += 1;
    }
    table
}

const fn build_neighbor_masks() -> [u64; BOARD_TILES] {
    let mut masks = [0u64; BOARD_TILES];
    let mut i = 0usize;
    while i < BOARD_TILES {
        let mut mask = 0u64;
        let mut d = 0usize;
        while d < 6 {
            if let Some(n) = NEIGHBORS[i][d] {
                mask |= n.bit();
            }
            d += 1;
        }
        masks[i] = mask;
        i += 1;
    }
    masks
}

const fn build_hex_dist() -> [[u8; BOARD_TILES]; BOARD_TILES] {
    let mut dists = [[0u8; BOARD_TILES]; BOARD_TILES];
    let mut a = 0usize;
    while a < BOARD_TILES {
        let (qa, ra) = TileId(a as u8).to_axial();
        let sa = -(qa as i32) - (ra as i32);
        let mut b = 0usize;
        while b < BOARD_TILES {
            let (qb, rb) = TileId(b as u8).to_axial();
            let sb = -(qb as i32) - (rb as i32);
            let dq = abs_i32((qa as i32) - (qb as i32));
            let dr = abs_i32((ra as i32) - (rb as i32));
            let ds = abs_i32(sa - sb);
            dists[a][b] = ((dq + dr + ds) / 2) as u8;
            b += 1;
        }
        a += 1;
    }
    dists
}

const fn build_euclidean_dist_sq_4x() -> [[u16; BOARD_TILES]; BOARD_TILES] {
    let mut dists = [[0u16; BOARD_TILES]; BOARD_TILES];
    let mut a = 0usize;
    while a < BOARD_TILES {
        let ta = TileId(a as u8);
        let xa = x2_coord(ta);
        let ra = ta.row() as i32;
        let mut b = 0usize;
        while b < BOARD_TILES {
            let tb = TileId(b as u8);
            let dx2 = xa - x2_coord(tb);
            let dr = ra - (tb.row() as i32);
            dists[a][b] = (dx2 * dx2 + 3 * dr * dr) as u16;
            b += 1;
        }
        a += 1;
    }
    dists
}

const fn build_hex_center_xy() -> [(f32, f32); BOARD_TILES] {
    let mut coords = [(0.0f32, 0.0f32); BOARD_TILES];
    let mut i = 0usize;
    while i < BOARD_TILES {
        coords[i] = TileId(i as u8).center_xy();
        i += 1;
    }
    coords
}

const fn build_attack_range_mask() -> [[u64; BOARD_TILES]; MAX_RANGE_TABLE] {
    let mut table = [[0u64; BOARD_TILES]; MAX_RANGE_TABLE];
    let mut r = 0usize;
    while r < MAX_RANGE_TABLE {
        let thresh = (4 * r * r) as u16;
        let mut a = 0usize;
        while a < BOARD_TILES {
            let mut mask = 0u64;
            let mut b = 0usize;
            while b < BOARD_TILES {
                if EUCLIDEAN_DIST_SQ_4X[a][b] <= thresh {
                    mask |= 1u64 << b;
                }
                b += 1;
            }
            table[r][a] = mask;
            a += 1;
        }
        r += 1;
    }
    table
}

const fn build_hex_range_mask() -> [[u64; BOARD_TILES]; MAX_RANGE_TABLE] {
    let mut table = [[0u64; BOARD_TILES]; MAX_RANGE_TABLE];
    let mut r = 0usize;
    while r < MAX_RANGE_TABLE {
        let max_d = r as u8;
        let mut a = 0usize;
        while a < BOARD_TILES {
            let mut mask = 0u64;
            let mut b = 0usize;
            while b < BOARD_TILES {
                if HEX_DIST[a][b] <= max_d {
                    mask |= 1u64 << b;
                }
                b += 1;
            }
            table[r][a] = mask;
            a += 1;
        }
        r += 1;
    }
    table
}

/// Precomputed 6-direction neighbor table in CCW order `[E, NE, NW, W, SW, SE]`.
pub const NEIGHBORS: [[Option<TileId>; 6]; BOARD_TILES] = build_neighbors();
/// Precomputed bitmask of valid neighbors for each tile.
pub const NEIGHBOR_MASK: [u64; BOARD_TILES] = build_neighbor_masks();
/// Precomputed all-pairs hex step distance.
pub const HEX_DIST: [[u8; BOARD_TILES]; BOARD_TILES] = build_hex_dist();
/// Precomputed exact integer squared Euclidean distance scaled by 4.
pub const EUCLIDEAN_DIST_SQ_4X: [[u16; BOARD_TILES]; BOARD_TILES] = build_euclidean_dist_sq_4x();
/// Precomputed continuous `(x, y)` center coordinates for every tile.
pub const HEX_CENTER_XY: [(f32, f32); BOARD_TILES] = build_hex_center_xy();
/// Precomputed Euclidean circular range bitmasks for integer ranges `0..MAX_RANGE_TABLE`.
pub const ATTACK_RANGE_MASK: [[u64; BOARD_TILES]; MAX_RANGE_TABLE] = build_attack_range_mask();
/// Precomputed hex-step range bitmasks for integer ranges `0..MAX_RANGE_TABLE`.
pub const HEX_RANGE_MASK: [[u64; BOARD_TILES]; MAX_RANGE_TABLE] = build_hex_range_mask();

/// Result of a bitboard shortest-path query from a starting tile to a goal mask.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PathResult {
    /// `start` is already in `goal_mask`.
    AlreadyInGoal,
    /// One or more shortest next steps exist, with total step distance `dist`.
    Step {
        /// Bitmask of neighbor tiles of `start` that lie on a shortest path to `goal_mask`.
        next_candidates_mask: u64,
        /// Shortest path length in hex steps (`>= 1`).
        dist: u8,
    },
    /// No unblocked path exists from `start` to any unblocked tile in `goal_mask`.
    Unreachable,
}

/// Performs a zero-allocation reverse-wavefront bitboard BFS from `goal_mask` toward `start`.
///
/// Tiles in `blocked_mask` cannot be traversed or landed on, though `start` itself may appear
/// in `blocked_mask` (e.g. if the moving unit's current tile is marked occupied).
pub fn bfs_next_step_candidates(start: TileId, goal_mask: u64, blocked_mask: u64) -> PathResult {
    if (start.0 as usize) >= BOARD_TILES {
        return PathResult::Unreachable;
    }
    let start_bit = start.bit();
    if (start_bit & goal_mask) != 0 {
        return PathResult::AlreadyInGoal;
    }

    let passable = BOARD_ALL_MASK & !blocked_mask;
    let valid_goals = goal_mask & passable;
    if valid_goals == 0 {
        return PathResult::Unreachable;
    }

    let mut visited = valid_goals;
    let mut frontier = valid_goals;
    let mut dist: u8 = 1;

    while frontier != 0 {
        let mut next_frontier = 0u64;
        let mut bits = frontier;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            next_frontier |= NEIGHBOR_MASK[idx];
        }

        if (next_frontier & start_bit) != 0 {
            let next_candidates_mask = NEIGHBOR_MASK[start.index()] & frontier;
            return PathResult::Step {
                next_candidates_mask,
                dist,
            };
        }

        next_frontier &= passable & !visited;
        visited |= next_frontier;
        frontier = next_frontier;
        dist += 1;
    }

    PathResult::Unreachable
}

/// Selects a single shortest-path next step from `start` toward `goal_mask`.
///
/// Breaks ties among equal-length next candidates by minimizing `dist_sq_xy` to `prefer_xy`
/// when provided, then by lowest `TileId`.
pub fn bfs_next_step(
    start: TileId,
    goal_mask: u64,
    blocked_mask: u64,
    prefer_xy: Option<(f32, f32)>,
) -> Option<(TileId, u8)> {
    match bfs_next_step_candidates(start, goal_mask, blocked_mask) {
        PathResult::AlreadyInGoal | PathResult::Unreachable => None,
        PathResult::Step {
            next_candidates_mask,
            dist,
        } => {
            if next_candidates_mask == 0 {
                return None;
            }
            let chosen = match prefer_xy {
                None => TileId(next_candidates_mask.trailing_zeros() as u8),
                Some(target_xy) => {
                    let mut bits = next_candidates_mask;
                    let first_idx = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let mut best_idx = first_idx;
                    let mut best_d = dist_sq_xy(HEX_CENTER_XY[first_idx], target_xy);
                    while bits != 0 {
                        let idx = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let d = dist_sq_xy(HEX_CENTER_XY[idx], target_xy);
                        if d < best_d {
                            best_d = d;
                            best_idx = idx;
                        }
                    }
                    TileId(best_idx as u8)
                }
            };
            Some((chosen, dist))
        }
    }
}

/// Returns the bitmask of all tiles reachable from `start` without traversing `blocked_mask`.
///
/// Always includes `start.bit()` for valid tiles so callers can mark `start` itself in
/// `blocked_mask` without blocking the initial expansion.
pub fn bfs_reachable_mask(start: TileId, blocked_mask: u64) -> u64 {
    if (start.0 as usize) >= BOARD_TILES {
        return 0;
    }
    let passable = BOARD_ALL_MASK & !blocked_mask;
    let start_bit = start.bit();
    let mut visited = start_bit;
    let mut frontier = start_bit;

    while frontier != 0 {
        let mut next = 0u64;
        let mut bits = frontier;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            next |= NEIGHBOR_MASK[idx];
        }
        next &= passable & !visited;
        visited |= next;
        frontier = next;
    }

    visited
}

/// Returns the circular Euclidean range bitmask centered at `origin` for `range_hex`.
///
/// Returns `BOARD_ALL_MASK` when `range_hex >= 10`.
#[inline]
pub fn range_mask_euclidean(origin: TileId, range_hex: u8) -> u64 {
    if (origin.0 as usize) >= BOARD_TILES {
        return 0;
    }
    if (range_hex as usize) >= MAX_RANGE_TABLE {
        BOARD_ALL_MASK
    } else {
        ATTACK_RANGE_MASK[range_hex as usize][origin.index()]
    }
}

/// Returns the hex-step range bitmask centered at `origin` for `range_hex`.
///
/// Returns `BOARD_ALL_MASK` when `range_hex >= 10`.
#[inline]
pub fn range_mask_hex(origin: TileId, range_hex: u8) -> u64 {
    if (origin.0 as usize) >= BOARD_TILES {
        return 0;
    }
    if (range_hex as usize) >= MAX_RANGE_TABLE {
        BOARD_ALL_MASK
    } else {
        HEX_RANGE_MASK[range_hex as usize][origin.index()]
    }
}

/// Linearly interpolates between `a` and `b` by `t`.
#[inline]
pub fn lerp_xy(a: (f32, f32), b: (f32, f32), t: f32) -> (f32, f32) {
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

/// Returns the squared Euclidean distance between two 2D points.
#[inline]
pub fn dist_sq_xy(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    dx * dx + dy * dy
}

/// Returns the Euclidean distance between two 2D points.
#[inline]
pub fn dist_xy(a: (f32, f32), b: (f32, f32)) -> f32 {
    dist_sq_xy(a, b).sqrt()
}

/// Returns the squared Euclidean distance from point `p` to line segment `a..=b`.
#[inline]
pub fn point_to_segment_dist_sq(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let ab_x = b.0 - a.0;
    let ab_y = b.1 - a.1;
    let len_sq = ab_x * ab_x + ab_y * ab_y;
    if len_sq <= 1e-12 {
        return dist_sq_xy(p, a);
    }
    let ap_x = p.0 - a.0;
    let ap_y = p.1 - a.1;
    let t = ((ap_x * ab_x + ap_y * ab_y) / len_sq).clamp(0.0, 1.0);
    let proj = (a.0 + ab_x * t, a.1 + ab_y * t);
    dist_sq_xy(p, proj)
}

/// Picks an unblocked neighbor of `target` lying behind `target` relative to `caster`.
///
/// Ranks unblocked neighbors (excluding `caster`) by exact integer dot product with the vector
/// `caster -> target` (highest alignment first, breaking ties by lowest `TileId`).
pub fn tile_behind_target(caster: TileId, target: TileId, blocked_mask: u64) -> Option<TileId> {
    if (caster.0 as usize) >= BOARD_TILES
        || (target.0 as usize) >= BOARD_TILES
        || caster == target
    {
        return None;
    }

    let dx2 = x2_coord(target) - x2_coord(caster);
    let dr = (target.row() as i32) - (caster.row() as i32);
    let tx2 = x2_coord(target);
    let tr = target.row() as i32;

    let mut candidates = NEIGHBOR_MASK[target.index()] & BOARD_ALL_MASK & !blocked_mask & !caster.bit();
    let mut best_tile: Option<TileId> = None;
    let mut best_dot4: i32 = i32::MIN;

    while candidates != 0 {
        let idx = candidates.trailing_zeros() as u8;
        candidates &= candidates - 1;
        let cand = TileId(idx);
        let nx2_diff = x2_coord(cand) - tx2;
        let nr_diff = (cand.row() as i32) - tr;
        // Proportional to exact Euclidean dot product (scaled by 4.0).
        let dot4 = nx2_diff * dx2 + 3 * nr_diff * dr;
        if best_tile.is_none() || dot4 > best_dot4 {
            best_dot4 = dot4;
            best_tile = Some(cand);
        }
    }

    best_tile
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_id_constructors_and_sides() {
        assert_eq!(TileId::new(0, 0), Some(TileId(0)));
        assert_eq!(TileId::new(7, 6), Some(TileId(55)));
        assert_eq!(TileId::new(8, 0), None);
        assert_eq!(TileId::new(0, 7), None);
        assert_eq!(TileId::from_raw(55), Some(TileId(55)));
        assert_eq!(TileId::from_raw(56), None);

        for idx in 0..BOARD_TILES as u8 {
            let t = TileId::from_raw(idx).unwrap();
            assert_eq!(t.index(), idx as usize);
            assert_eq!(TileId::new(t.row(), t.col()), Some(t));
            assert_eq!(t.is_red_side(), t.row() < 4);
            assert_eq!(t.is_blue_side(), t.row() >= 4);
            assert_ne!(t.is_red_side(), t.is_blue_side());
            assert_eq!(t.mirror().mirror(), t);
            assert_ne!(t.mirror().is_red_side(), t.is_red_side());
        }
    }

    #[test]
    fn neighbor_symmetry_and_mirror_invariance() {
        for a in 0..BOARD_TILES {
            let ta = TileId(a as u8);
            let ma = ta.mirror();

            for (dir, maybe_b) in NEIGHBORS[a].iter().enumerate() {
                let opp_dir = (dir + 3) % 6;
                if let Some(tb) = *maybe_b {
                    assert_ne!(NEIGHBOR_MASK[a] & tb.bit(), 0);
                    // Symmetry: A's dir neighbor is B iff B's opposite dir neighbor is A.
                    assert_eq!(NEIGHBORS[tb.index()][opp_dir], Some(ta));
                    // Mirror invariance: 180-deg rotation flips direction by +3 mod 6.
                    assert_eq!(NEIGHBORS[ma.index()][opp_dir], Some(tb.mirror()));
                    // Neighbor distance is always 1 in both hex steps and Euclidean (4x = 4).
                    assert_eq!(HEX_DIST[a][tb.index()], 1);
                    assert_eq!(EUCLIDEAN_DIST_SQ_4X[a][tb.index()], 4);
                } else {
                    assert_eq!(NEIGHBORS[ma.index()][opp_dir], None);
                }
            }

            // No stray bits in NEIGHBOR_MASK.
            assert_eq!(NEIGHBOR_MASK[a] & !BOARD_ALL_MASK, 0);
        }
    }

    #[test]
    fn distances_symmetry_and_mirror_invariance() {
        for a in 0..BOARD_TILES {
            let ta = TileId(a as u8);
            let ma = ta.mirror().index();
            assert_eq!(HEX_DIST[a][a], 0);
            assert_eq!(EUCLIDEAN_DIST_SQ_4X[a][a], 0);

            for b in 0..BOARD_TILES {
                let tb = TileId(b as u8);
                let mb = tb.mirror().index();

                // Symmetry
                assert_eq!(HEX_DIST[a][b], HEX_DIST[b][a]);
                assert_eq!(EUCLIDEAN_DIST_SQ_4X[a][b], EUCLIDEAN_DIST_SQ_4X[b][a]);

                // Mirror invariance
                assert_eq!(HEX_DIST[a][b], HEX_DIST[ma][mb]);
                assert_eq!(EUCLIDEAN_DIST_SQ_4X[a][b], EUCLIDEAN_DIST_SQ_4X[ma][mb]);

                // HEX_CENTER_XY consistency with EUCLIDEAN_DIST_SQ_4X
                let d_sq_f32 = dist_sq_xy(HEX_CENTER_XY[a], HEX_CENTER_XY[b]);
                let d_sq_exact = (EUCLIDEAN_DIST_SQ_4X[a][b] as f32) * 0.25;
                assert!(
                    (d_sq_f32 - d_sq_exact).abs() < 1e-4,
                    "mismatch for ({a}, {b}): f32={d_sq_f32}, exact={d_sq_exact}"
                );
            }
        }
    }

    #[test]
    fn hex_dist_matches_unblocked_bfs_shortest_path() {
        for (a, dist_row) in HEX_DIST.iter().enumerate() {
            let ta = TileId(a as u8);
            for (b, &expected_dist) in dist_row.iter().enumerate() {
                let tb = TileId(b as u8);
                let res = bfs_next_step_candidates(ta, tb.bit(), 0);
                if a == b {
                    assert_eq!(res, PathResult::AlreadyInGoal);
                } else {
                    match res {
                        PathResult::Step {
                            next_candidates_mask,
                            dist,
                        } => {
                            assert_eq!(dist, expected_dist);
                            assert_ne!(next_candidates_mask, 0);
                        }
                        other => panic!("unexpected BFS result for ({a}, {b}): {other:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn range_masks_mirror_invariance_and_bounds() {
        for r in 0..MAX_RANGE_TABLE {
            for a in 0..BOARD_TILES {
                let ta = TileId(a as u8);
                let ma = ta.mirror();

                let euclid = range_mask_euclidean(ta, r as u8);
                let euclid_m = range_mask_euclidean(ma, r as u8);
                let hex = range_mask_hex(ta, r as u8);
                let hex_m = range_mask_hex(ma, r as u8);

                assert_ne!(euclid & ta.bit(), 0);
                assert_ne!(hex & ta.bit(), 0);

                // Every bit b in mask(a) must correspond to bit mirror(b) in mask(mirror(a)).
                for b in 0..BOARD_TILES {
                    let tb = TileId(b as u8);
                    let mb = tb.mirror();
                    assert_eq!((euclid & tb.bit()) != 0, (euclid_m & mb.bit()) != 0);
                    assert_eq!((hex & tb.bit()) != 0, (hex_m & mb.bit()) != 0);
                }
            }
        }

        // Euclidean circle at range 2: vertical 2-row jump (r=0,c=0) -> (r=2,c=0) has dist = sqrt(3) ~ 1.732 <= 2
        let t00 = TileId::new(0, 0).unwrap();
        let t20 = TileId::new(2, 0).unwrap();
        assert_ne!(range_mask_euclidean(t00, 2) & t20.bit(), 0);
        // (0,0) -> (3,0): x=0.5, y=3*sqrt(3)/2 => dist_sq = 0.25 + 6.75 = 7.0 > 4 (r=2)
        let t30 = TileId::new(3, 0).unwrap();
        assert_eq!(range_mask_euclidean(t00, 2) & t30.bit(), 0);
        assert_eq!(HEX_DIST[t00.index()][t30.index()], 3);

        // Ranges >= 10 saturate to BOARD_ALL_MASK
        assert_eq!(range_mask_euclidean(t00, 10), BOARD_ALL_MASK);
        assert_eq!(range_mask_hex(t00, 10), BOARD_ALL_MASK);
        assert_eq!(range_mask_euclidean(t00, 255), BOARD_ALL_MASK);
    }

    #[test]
    fn bfs_obstacles_surrounded_and_already_in_goal() {
        let start = TileId::new(4, 3).unwrap();
        let goal = TileId::new(1, 3).unwrap();

        // AlreadyInGoal takes precedence even if start is marked in blocked_mask.
        assert_eq!(
            bfs_next_step_candidates(start, start.bit(), start.bit()),
            PathResult::AlreadyInGoal
        );
        assert_eq!(bfs_next_step(start, start.bit(), 0, None), None);

        // Surrounded goal is Unreachable.
        let surround_goal = NEIGHBOR_MASK[goal.index()];
        assert_eq!(
            bfs_next_step_candidates(start, goal.bit(), surround_goal),
            PathResult::Unreachable
        );
        // Goal tile itself blocked is Unreachable.
        assert_eq!(
            bfs_next_step_candidates(start, goal.bit(), goal.bit()),
            PathResult::Unreachable
        );

        // Wall across row 2 except col 6 forces detour around col 6.
        let mut wall = 0u64;
        for c in 0..6 {
            wall |= TileId::new(2, c).unwrap().bit();
        }
        // Also mark start itself in blocked_mask to confirm start occupancy does not block step 1.
        let blocked = wall | start.bit();

        let (step1, dist1) =
            bfs_next_step(start, goal.bit(), blocked, Some(goal.center_xy())).unwrap();
        assert_eq!(step1.bit() & blocked, 0);

        // Follow shortest path to goal and verify actual step count matches dist1.
        let mut cur = start;
        let mut steps = 0u8;
        while cur != goal {
            let (next, rem_dist) =
                bfs_next_step(cur, goal.bit(), wall | cur.bit(), Some(goal.center_xy())).unwrap();
            assert_eq!(rem_dist, dist1 - steps);
            cur = next;
            steps += 1;
        }
        assert_eq!(steps, dist1);

        // Reachable mask check with full wall separating top and bottom halves.
        let mut full_wall = 0u64;
        for c in 0..BOARD_COLS as u8 {
            full_wall |= TileId::new(2, c).unwrap().bit();
        }
        let reachable = bfs_reachable_mask(start, full_wall | start.bit());
        assert_ne!(reachable & start.bit(), 0);
        assert_eq!(reachable & goal.bit(), 0);
        assert_eq!(bfs_reachable_mask(start, 0), BOARD_ALL_MASK);
    }

    #[test]
    fn bfs_prefer_xy_tie_break() {
        let start = TileId::new(4, 3).unwrap();
        let goal_left = TileId::new(2, 1).unwrap();
        let goal_right = TileId::new(2, 5).unwrap();
        let goals = goal_left.bit() | goal_right.bit();

        // Both goals are equal distance (3 steps), prefer_xy picks the side closer to preference.
        let (step_left, d_l) =
            bfs_next_step(start, goals, 0, Some(goal_left.center_xy())).unwrap();
        let (step_right, d_r) =
            bfs_next_step(start, goals, 0, Some(goal_right.center_xy())).unwrap();
        assert_eq!(d_l, d_r);
        assert!(step_left.col() <= start.col());
        assert!(step_right.col() >= start.col());
    }

    #[test]
    fn geometry_helpers_and_tile_behind_target() {
        let a = (1.0f32, 2.0f32);
        let b = (5.0f32, 6.0f32);
        assert_eq!(lerp_xy(a, b, 0.0), a);
        assert_eq!(lerp_xy(a, b, 1.0), b);
        assert_eq!(lerp_xy(a, b, 0.5), (3.0, 4.0));
        assert!((dist_sq_xy((0.0, 0.0), (3.0, 4.0)) - 25.0).abs() < 1e-6);
        assert!((dist_xy((0.0, 0.0), (3.0, 4.0)) - 5.0).abs() < 1e-6);

        // Point to segment distance
        assert!((point_to_segment_dist_sq((2.0, 3.0), (0.0, 0.0), (4.0, 0.0)) - 9.0).abs() < 1e-6);
        assert!(
            (point_to_segment_dist_sq((-1.0, 0.0), (0.0, 0.0), (4.0, 0.0)) - 1.0).abs() < 1e-6
        );
        assert!(
            (point_to_segment_dist_sq((5.0, 0.0), (0.0, 0.0), (4.0, 0.0)) - 1.0).abs() < 1e-6
        );
        // Degenerate segment
        assert!(
            (point_to_segment_dist_sq((3.0, 4.0), (0.0, 0.0), (0.0, 0.0)) - 25.0).abs() < 1e-6
        );

        // tile_behind_target: horizontal east (3,2) -> (3,3) => behind is (3,4)
        let caster = TileId::new(3, 2).unwrap();
        let target = TileId::new(3, 3).unwrap();
        let behind = TileId::new(3, 4).unwrap();
        assert_eq!(tile_behind_target(caster, target, 0), Some(behind));

        // If directly behind (3,4) is blocked, picks one of behind-diagonal neighbors (2,4) or (4,4)
        let ne = TileId::new(2, 4).unwrap();
        let se = TileId::new(4, 4).unwrap();
        let fallback = tile_behind_target(caster, target, behind.bit()).unwrap();
        assert!(fallback == ne || fallback == se);

        // If all neighbors of target are blocked, returns None
        assert_eq!(
            tile_behind_target(caster, target, NEIGHBOR_MASK[target.index()]),
            None
        );
        // Same tile returns None
        assert_eq!(tile_behind_target(target, target, 0), None);
    }
}
