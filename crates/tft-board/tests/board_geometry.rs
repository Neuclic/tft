use std::collections::VecDeque;
use tft_board::{
    bfs_next_step, bfs_next_step_candidates, bfs_reachable_mask, dist_sq_xy, dist_xy, lerp_xy,
    point_to_segment_dist_sq, range_mask_euclidean, range_mask_hex, tile_behind_target,
    ATTACK_RANGE_MASK, BOARD_ALL_MASK, BOARD_COLS, BOARD_ROWS, BOARD_TILES, EUCLIDEAN_DIST_SQ_4X,
    HEX_CENTER_XY, HEX_DIST, HEX_RANGE_MASK, MAX_RANGE_TABLE, NEIGHBORS, NEIGHBOR_MASK,
    PathResult, SQRT3_OVER_2, TileId,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn reference_bfs_all_dists(goal_mask: u64, blocked_mask: u64) -> [Option<u8>; BOARD_TILES] {
    let mut dists = [None; BOARD_TILES];
    let mut queue = VecDeque::new();
    let passable = BOARD_ALL_MASK & !blocked_mask;
    let valid_goals = goal_mask & passable;

    for (idx, dist_slot) in dists.iter_mut().enumerate() {
        if (valid_goals & (1u64 << idx)) != 0 {
            *dist_slot = Some(0);
            queue.push_back(idx);
        }
    }

    while let Some(cur) = queue.pop_front() {
        let cur_d = dists[cur].unwrap();
        for n in NEIGHBORS[cur].into_iter().flatten() {
            let ni = n.index();
            if (passable & n.bit()) != 0 && dists[ni].is_none() {
                dists[ni] = Some(cur_d + 1);
                queue.push_back(ni);
            }
        }
    }

    dists
}

fn reference_reachable(start: TileId, blocked_mask: u64) -> u64 {
    let passable = BOARD_ALL_MASK & !blocked_mask;
    let mut visited = start.bit();
    let mut queue = VecDeque::new();
    queue.push_back(start.index());

    while let Some(cur) = queue.pop_front() {
        for n in NEIGHBORS[cur].into_iter().flatten() {
            if (passable & n.bit()) != 0 && (visited & n.bit()) == 0 {
                visited |= n.bit();
                queue.push_back(n.index());
            }
        }
    }

    visited
}

#[test]
fn exported_constants_and_odd_r_geometry() {
    assert_eq!(BOARD_ROWS, 8);
    assert_eq!(BOARD_COLS, 7);
    assert_eq!(BOARD_TILES, 56);
    assert_eq!(BOARD_ALL_MASK, (1u64 << 56) - 1);
    assert_eq!(MAX_RANGE_TABLE, 10);
    assert!((SQRT3_OVER_2 - 0.866_025_4).abs() < 1e-7);

    for r in 0..BOARD_ROWS as u8 {
        for c in 0..BOARD_COLS as u8 {
            let t = TileId::new(r, c).unwrap();
            let idx = (r as usize) * BOARD_COLS + (c as usize);
            assert_eq!(t.index(), idx);
            assert_eq!(TileId::from_raw(idx as u8), Some(t));
            assert_eq!(t.row(), r);
            assert_eq!(t.col(), c);
            assert_eq!(t.bit(), 1u64 << idx);
            assert_eq!(t.mirror(), TileId(55 - (idx as u8)));
            assert_eq!(t.is_red_side(), r <= 3);
            assert_eq!(t.is_blue_side(), r >= 4);

            let expected_x = (c as f32) + if (r & 1) == 1 { 0.5 } else { 0.0 };
            let expected_y = (r as f32) * SQRT3_OVER_2;
            assert_eq!(t.center_xy(), (expected_x, expected_y));
            assert_eq!(HEX_CENTER_XY[idx], (expected_x, expected_y));

            let (q, ar) = t.to_axial();
            assert_eq!(ar, r as i8);
            assert_eq!(q, (c as i8) - ((r as i8) / 2));
        }
    }
}

#[test]
fn mirror_isometry_all_56x56_pairs() {
    for a in 0..BOARD_TILES {
        let ta = TileId(a as u8);
        let ma = ta.mirror();
        assert_eq!(ma.0, 55 - (a as u8));
        assert_eq!(ma.mirror(), ta);

        // Neighbor tables & bitmasks under 180-degree rotation
        for (dir, &n) in NEIGHBORS[a].iter().enumerate() {
            let opp_dir = (dir + 3) % 6;
            let nm = NEIGHBORS[ma.index()][opp_dir];
            assert_eq!(n.map(|t| t.mirror()), nm);
            if let Some(nb) = n {
                assert_ne!(NEIGHBOR_MASK[a] & nb.bit(), 0);
                assert_ne!(NEIGHBOR_MASK[ma.index()] & nb.mirror().bit(), 0);
            }
        }
        assert_eq!(NEIGHBOR_MASK[a].count_ones(), NEIGHBOR_MASK[ma.index()].count_ones());

        for b in 0..BOARD_TILES {
            let tb = TileId(b as u8);
            let mb = tb.mirror();

            // Distance symmetry and mirror invariance
            assert_eq!(HEX_DIST[a][b], HEX_DIST[b][a]);
            assert_eq!(HEX_DIST[a][b], HEX_DIST[ma.index()][mb.index()]);

            assert_eq!(EUCLIDEAN_DIST_SQ_4X[a][b], EUCLIDEAN_DIST_SQ_4X[b][a]);
            assert_eq!(
                EUCLIDEAN_DIST_SQ_4X[a][b],
                EUCLIDEAN_DIST_SQ_4X[ma.index()][mb.index()]
            );

            // Consistency with HEX_CENTER_XY
            let xy_sq = dist_sq_xy(HEX_CENTER_XY[a], HEX_CENTER_XY[b]);
            let exact_sq = (EUCLIDEAN_DIST_SQ_4X[a][b] as f32) * 0.25;
            assert!(
                (xy_sq - exact_sq).abs() < 1e-4,
                "EUCLIDEAN_DIST_SQ_4X mismatch for ({a}, {b}): xy_sq={xy_sq}, exact_sq={exact_sq}"
            );

            // Range mask mirror isometry across all 0..10 rings
            for r in 0..MAX_RANGE_TABLE {
                let atk_ab = (ATTACK_RANGE_MASK[r][a] & tb.bit()) != 0;
                let atk_m = (ATTACK_RANGE_MASK[r][ma.index()] & mb.bit()) != 0;
                assert_eq!(
                    atk_ab, atk_m,
                    "ATTACK_RANGE_MASK[{r}] mirror mismatch for ({a}, {b})"
                );
                assert_eq!(
                    atk_ab,
                    EUCLIDEAN_DIST_SQ_4X[a][b] <= (4 * r * r) as u16,
                    "ATTACK_RANGE_MASK[{r}] threshold mismatch for ({a}, {b})"
                );

                let hex_ab = (HEX_RANGE_MASK[r][a] & tb.bit()) != 0;
                let hex_m = (HEX_RANGE_MASK[r][ma.index()] & mb.bit()) != 0;
                assert_eq!(
                    hex_ab, hex_m,
                    "HEX_RANGE_MASK[{r}] mirror mismatch for ({a}, {b})"
                );
                assert_eq!(
                    hex_ab,
                    HEX_DIST[a][b] <= (r as u8),
                    "HEX_RANGE_MASK[{r}] threshold mismatch for ({a}, {b})"
                );
            }
        }
    }
}

#[test]
fn euclidean_vs_hex_range_mask_divergence_on_long_diagonals() {
    let corner_tl = TileId::new(0, 0).unwrap();
    let corner_br = TileId::new(7, 6).unwrap();
    assert_eq!(corner_tl.mirror(), corner_br);

    // (0,0) -> (7,6):
    // x2(0,0) = 0, r=0; x2(7,6) = 13, r=7 => dx2^2 + 3*dr^2 = 169 + 147 = 316.
    // Range 9 threshold: 4 * 9^2 = 324 >= 316 -> in ATTACK_RANGE_MASK[9].
    // Axial: (0,0) -> (q=3, r=7, s=-10) => hex dist = (3 + 7 + 10) / 2 = 10 > 9 -> NOT in HEX_RANGE_MASK[9].
    assert_eq!(EUCLIDEAN_DIST_SQ_4X[corner_tl.index()][corner_br.index()], 316);
    assert_eq!(HEX_DIST[corner_tl.index()][corner_br.index()], 10);

    assert_ne!(
        range_mask_euclidean(corner_tl, 9) & corner_br.bit(),
        0,
        "(7,6) must be inside Euclidean range 9 from (0,0)"
    );
    assert_eq!(
        range_mask_hex(corner_tl, 9) & corner_br.bit(),
        0,
        "(7,6) must NOT be inside Hex range 9 from (0,0)"
    );

    // Symmetric check in reverse direction
    assert_ne!(range_mask_euclidean(corner_br, 9) & corner_tl.bit(), 0);
    assert_eq!(range_mask_hex(corner_br, 9) & corner_tl.bit(), 0);

    // Also verify another diagonal divergence where Hex range includes tiles that Euclidean excludes:
    // (0,0) -> (3,0): hex dist = 3, but 4x_sq = 1 + 27 = 28 > 4*2^2=16 (outside range 2),
    // and for range 3: 4*3^2 = 36 >= 28 (inside both).
    // Check (0,0) -> (6,0) at range 5: x2(6,0)=0, r=6 => 4x_sq = 3*36 = 108 > 4*5^2 = 100 (outside Euclidean 5),
    // whereas axial (0,0) -> (q=-3, r=6, s=-3) => hex dist = (3 + 6 + 3)/2 = 6.
    // Check (0,0) -> (4,1) at range 4: x2=3, r=4 => 9 + 48 = 57 <= 64 (inside Euclidean 4),
    // axial (0,0) -> (q=-1, r=4, s=-3) => hex dist = (1 + 4 + 3)/2 = 4.
    // Verify general range >= 10 saturation
    assert_eq!(range_mask_euclidean(corner_tl, 10), BOARD_ALL_MASK);
    assert_eq!(range_mask_hex(corner_tl, 10), BOARD_ALL_MASK);
    assert_eq!(range_mask_euclidean(corner_tl, 20), BOARD_ALL_MASK);
    assert_eq!(range_mask_hex(corner_tl, 20), BOARD_ALL_MASK);
}

#[test]
fn bfs_matches_reference_across_randomized_obstacle_maps() {
    let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);

    for case in 0..400 {
        let density_pct = match case % 4 {
            0 => 15,
            1 => 30,
            2 => 50,
            _ => 70,
        };

        let mut blocked_mask = 0u64;
        for idx in 0..BOARD_TILES {
            if (rng.next_u64() % 100) < density_pct {
                blocked_mask |= 1u64 << idx;
            }
        }

        // Single-goal and multi-goal masks
        let goal_count = 1 + (rng.next_u64() % 4) as usize;
        let mut goal_mask = 0u64;
        for _ in 0..goal_count {
            let g = (rng.next_u64() % (BOARD_TILES as u64)) as u8;
            goal_mask |= 1u64 << g;
        }

        let ref_dists = reference_bfs_all_dists(goal_mask, blocked_mask);
        let passable = BOARD_ALL_MASK & !blocked_mask;

        for (start_idx, start_neighbors) in NEIGHBORS.iter().enumerate() {
            let start = TileId(start_idx as u8);
            let actual = bfs_next_step_candidates(start, goal_mask, blocked_mask);

            if (start.bit() & goal_mask) != 0 {
                assert_eq!(actual, PathResult::AlreadyInGoal);
                assert_eq!(bfs_next_step(start, goal_mask, blocked_mask, None), None);
                continue;
            }

            // Compute expected minimum neighbor distance in reverse BFS from valid goals.
            let mut min_neighbor_dist: Option<u8> = None;
            for n in start_neighbors.iter().flatten().copied() {
                if (passable & n.bit()) != 0 {
                    if let Some(d) = ref_dists[n.index()] {
                        min_neighbor_dist = Some(match min_neighbor_dist {
                            None => d,
                            Some(cur) => cur.min(d),
                        });
                    }
                }
            }

            match min_neighbor_dist {
                None => {
                    assert_eq!(
                        actual,
                        PathResult::Unreachable,
                        "case {case} start {start_idx} expected Unreachable"
                    );
                    assert_eq!(bfs_next_step(start, goal_mask, blocked_mask, None), None);
                }
                Some(best_nd) => {
                    let expected_dist = best_nd + 1;
                    let mut expected_candidates = 0u64;
                    for n in start_neighbors.iter().flatten().copied() {
                        if (passable & n.bit()) != 0 && ref_dists[n.index()] == Some(best_nd) {
                            expected_candidates |= n.bit();
                        }
                    }

                    assert_eq!(
                        actual,
                        PathResult::Step {
                            next_candidates_mask: expected_candidates,
                            dist: expected_dist,
                        },
                        "case {case} start {start_idx} mismatch"
                    );

                    // Verify bfs_next_step without prefer_xy picks lowest TileId
                    let (chosen_none, dist_none) =
                        bfs_next_step(start, goal_mask, blocked_mask, None).unwrap();
                    assert_eq!(dist_none, expected_dist);
                    assert_eq!(
                        chosen_none,
                        TileId(expected_candidates.trailing_zeros() as u8)
                    );

                    // Verify bfs_next_step with prefer_xy picks a valid candidate minimizing dist_sq_xy
                    let prefer = HEX_CENTER_XY[(rng.next_u64() % BOARD_TILES as u64) as usize];
                    let (chosen_pref, dist_pref) =
                        bfs_next_step(start, goal_mask, blocked_mask, Some(prefer)).unwrap();
                    assert_eq!(dist_pref, expected_dist);
                    assert_ne!(expected_candidates & chosen_pref.bit(), 0);
                    let chosen_d = dist_sq_xy(HEX_CENTER_XY[chosen_pref.index()], prefer);
                    let mut bits = expected_candidates;
                    while bits != 0 {
                        let cand = TileId(bits.trailing_zeros() as u8);
                        bits &= bits - 1;
                        let d = dist_sq_xy(HEX_CENTER_XY[cand.index()], prefer);
                        if d < chosen_d {
                            panic!(
                                "bfs_next_step did not pick closest candidate: cand={cand:?} d={d} < chosen={chosen_pref:?} chosen_d={chosen_d}"
                            );
                        }
                        if (d - chosen_d).abs() == 0.0 {
                            assert!(chosen_pref <= cand);
                        }
                    }
                }
            }
        }

        // Verify bfs_reachable_mask on a few random starts per obstacle map
        for _ in 0..4 {
            let s = TileId((rng.next_u64() % BOARD_TILES as u64) as u8);
            assert_eq!(
                bfs_reachable_mask(s, blocked_mask),
                reference_reachable(s, blocked_mask)
            );
        }
    }
}

#[test]
fn helpers_and_tile_behind_target_edge_cases() {
    assert_eq!(lerp_xy((0.0, 2.0), (4.0, 6.0), 0.25), (1.0, 3.0));
    assert!((dist_xy((1.0, 2.0), (4.0, 6.0)) - 5.0).abs() < 1e-6);
    assert!((point_to_segment_dist_sq((2.0, 2.0), (0.0, 0.0), (2.0, 0.0)) - 4.0).abs() < 1e-6);

    let caster = TileId::new(4, 2).unwrap();
    let target = TileId::new(3, 2).unwrap();
    let behind = tile_behind_target(caster, target, 0).unwrap();
    assert_ne!(behind, caster);
    assert_ne!(behind, target);
    assert_ne!(NEIGHBOR_MASK[target.index()] & behind.bit(), 0);

    // Out-of-bounds TileId handled safely without panicking
    let oob = TileId(60);
    assert_eq!(bfs_next_step_candidates(oob, 1, 0), PathResult::Unreachable);
    assert_eq!(bfs_reachable_mask(oob, 0), 0);
    assert_eq!(range_mask_euclidean(oob, 2), 0);
    assert_eq!(range_mask_hex(oob, 2), 0);
    assert_eq!(tile_behind_target(oob, target, 0), None);
}
