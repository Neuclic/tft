//! Comprehensive unit, integration, determinism, CRN variance-reduction, minimum-swap,
//! tactical uplift, Minimax-Regret low-HP defense, and release latency tests for `tft-search`.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::RwLock;

/// Coordinates Rayon thread-pool access across parallel `cargo test` threads:
/// functional tests acquire `.read()` (running concurrently with one another), while the
/// wall-clock latency benchmark acquires `.write()` so it measures true uncontended solver speed.
static RAYON_BENCH_GATE: RwLock<()> = RwLock::new(());
use tft_compiler::SeasonCompiler;
use tft_schema::{MatchupFile, SeasonDataPack, TeamSetup, UnitPlacement};
use tft_search::{
    apply_action_plan, combat_hp_delta_and_loss, crn_seed, generate_candidates, local_to_blue_tile,
    plan_board_actions, plan_minimum_swaps, resolve_blue_tile, resolve_risk_mode,
    stage_base_damage, team_tile_signature_map, verify_action_plan, EquippedCandidateItem,
    OpponentCandidate, PositioningSolver, RiskMode, SearchConfig, SearchRequest, BLUE_TILE_END,
    BLUE_TILE_START,
};
use tft_sim_core::{outcome_hash, run_combat, CombatWinner};

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("s19_19.1b")
}

fn load_pack() -> SeasonDataPack {
    SeasonDataPack::load_from_dir(data_dir()).expect("failed to load S19 19.1b datapack")
}

fn load_solver() -> PositioningSolver {
    PositioningSolver::from_dir(data_dir()).expect("failed to construct PositioningSolver")
}

fn load_matchup(filename: &str) -> MatchupFile {
    MatchupFile::load_from_file(data_dir().join("matchups").join(filename))
        .expect("failed to load matchup fixture")
}

fn mk_unit(champ: &str, star: u8, row: u8, col: u8, items: &[&str]) -> UnitPlacement {
    UnitPlacement {
        champion_id: champ.to_string(),
        star,
        row,
        col,
        items: items.iter().map(|s| s.to_string()).collect(),
        permanent_stacks: 0,
        is_player_local_coords: true,
        extra_traits: Vec::new(),
    }
}

fn build_three_s19_opponents() -> Vec<OpponentCandidate> {
    let m4 = load_matchup("s19_stage4_fullboard.json");
    let m5 = load_matchup("s19_stage5_lategame_5cost.json");

    // Opponent 0: Stage 4 Pentakill Slayer (8 units, full items & augments).
    let opp0 = OpponentCandidate {
        seat_idx: 2,
        weight: 1.0,
        team: m4.red.clone(),
    };

    // Opponent 1: Mirrored K/DA Arcanist rival (8 units, full items & augments).
    let mut opp1_team = m4.blue.clone();
    opp1_team.player_name = Some("Rival K/DA Arcanist".to_string());
    for u in &mut opp1_team.units {
        u.col = 6 - u.col;
    }
    let opp1 = OpponentCandidate {
        seat_idx: 5,
        weight: 1.0,
        team: opp1_team,
    };

    // Opponent 2: Stage 5 K/DA Classical Jazz subset (8 units with double Akali assassins!).
    let mut opp2_team = m5.red.clone();
    opp2_team.units.truncate(8);
    let opp2 = OpponentCandidate {
        seat_idx: 7,
        weight: 1.0,
        team: opp2_team,
    };

    vec![opp0, opp1, opp2]
}

// ============================================================================
// 1. Minimum-Swap Cycle Decomposition & Identical-Unit Equivalence Tests
// ============================================================================

#[test]
fn minimum_swap_cycle_decomposition_and_equivalence_classes() {
    // (a) Identity board -> 0 swaps.
    let base = TeamSetup {
        player_name: None,
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Garen", 2, 0, 2, &["TFT_Item_WarmogsArmor"]),
            mk_unit("TFT19_Ekko", 2, 0, 4, &["TFT_Item_SunfireCape"]),
            mk_unit("TFT19_Ahri", 2, 3, 0, &["TFT_Item_BlueBuff"]),
            mk_unit("TFT19_KaiSa", 2, 3, 6, &["TFT_Item_InfinityEdge"]),
        ],
        ..Default::default()
    };
    let id_moves = plan_minimum_swaps(&base, &base).unwrap();
    assert!(id_moves.is_empty());

    // (b) Pure 2-cycle -> 1 swap.
    let mut swap2 = base.clone();
    swap2.units[0].col = 4;
    swap2.units[1].col = 2;
    let m2 = plan_minimum_swaps(&base, &swap2).unwrap();
    assert_eq!(m2.len(), 1);
    verify_action_plan(&base, &swap2, &m2, &[]).unwrap();

    // (c) Mixed graph: 3-cycle + open path of length 2 + 1 fixed point -> (3-1) + 2 + 0 = 4 ops!
    let init_mixed = TeamSetup {
        player_name: None,
        augments: vec![],
        units: vec![
            // 3-cycle among tiles (0,0), (0,1), (0,2):
            mk_unit("TFT19_Garen", 2, 0, 0, &[]),
            mk_unit("TFT19_Ekko", 2, 0, 1, &[]),
            mk_unit("TFT19_Lillia", 2, 0, 2, &[]),
            // Open path of length 2: (3,0) -> (3,1) -> (3,2)[empty]
            mk_unit("TFT19_Ahri", 2, 3, 0, &[]),
            mk_unit("TFT19_KaiSa", 2, 3, 1, &[]),
            // Fixed point at (3,6):
            mk_unit("TFT19_Jinx", 2, 3, 6, &[]),
        ],
        ..Default::default()
    };
    let target_mixed = TeamSetup {
        player_name: None,
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Garen", 2, 0, 1, &[]),
            mk_unit("TFT19_Ekko", 2, 0, 2, &[]),
            mk_unit("TFT19_Lillia", 2, 0, 0, &[]),
            mk_unit("TFT19_Ahri", 2, 3, 1, &[]),
            mk_unit("TFT19_KaiSa", 2, 3, 2, &[]),
            mk_unit("TFT19_Jinx", 2, 3, 6, &[]),
        ],
        ..Default::default()
    };
    let m_mixed = plan_minimum_swaps(&init_mixed, &target_mixed).unwrap();
    assert_eq!(m_mixed.len(), 4, "3-cycle (2) + 2-edge open path (2) + fixed (0) = 4");
    verify_action_plan(&init_mixed, &target_mixed, &m_mixed, &[]).unwrap();

    // (d) Identical-unit equivalence class: swapping two identical units must emit 0 moves!
    let init_dup = TeamSetup {
        player_name: None,
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Garen", 2, 0, 1, &[]),
            mk_unit("TFT19_Garen", 2, 0, 5, &[]),
        ],
        ..Default::default()
    };
    let target_dup_swapped = TeamSetup {
        player_name: None,
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Garen", 2, 0, 5, &[]),
            mk_unit("TFT19_Garen", 2, 0, 1, &[]),
        ],
        ..Default::default()
    };
    let m_dup = plan_minimum_swaps(&init_dup, &target_dup_swapped).unwrap();
    assert_eq!(m_dup.len(), 0, "swapping identical units must cost 0 moves");

    // (e) Equivalence-class cycle maximization:
    // Distinct Ahri at (0,0) wants (0,1) [occupied by Garen A].
    // Two identical Garens at (0,1) and (0,4) want {(0,0), (0,5)}.
    // Naive sorted matching gives path (0,4)->(0,5) + (0,0)->(0,1)->(0,0) wait:
    //   If (0,1)->(0,5) and (0,4)->(0,0): open path (0,4)->(0,0)->(0,1)->(0,5) = 3 ops!
    //   Optimal matching pairs (0,1)->(0,0) [2-cycle with Ahri = 1 swap] + (0,4)->(0,5) [1 move] = 2 ops!
    let init_eq = TeamSetup {
        player_name: None,
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Ahri", 2, 0, 0, &[]),
            mk_unit("TFT19_Garen", 2, 0, 1, &[]),
            mk_unit("TFT19_Garen", 2, 0, 4, &[]),
        ],
        ..Default::default()
    };
    let target_eq = TeamSetup {
        player_name: None,
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Ahri", 2, 0, 1, &[]),
            mk_unit("TFT19_Garen", 2, 0, 5, &[]),
            mk_unit("TFT19_Garen", 2, 0, 0, &[]),
        ],
        ..Default::default()
    };
    let m_eq = plan_minimum_swaps(&init_eq, &target_eq).unwrap();
    assert_eq!(
        m_eq.len(),
        2,
        "equivalence cycle optimization must achieve 2 ops instead of 3"
    );
    verify_action_plan(&init_eq, &target_eq, &m_eq, &[]).unwrap();

    // (f) Identical pre-equip units where one receives a newly equipped item: 0 swaps + 1 equip!
    let mut target_dup_equip = init_dup.clone();
    // Put the item on the second Garen (at (0,5) -> tile 33), even if listed first in target!
    target_dup_equip.units = vec![
        mk_unit("TFT19_Garen", 2, 0, 5, &["TFT_Item_WarmogsArmor"]),
        mk_unit("TFT19_Garen", 2, 0, 1, &[]),
    ];
    let assigns = vec![(3usize, "TFT_Item_WarmogsArmor".to_string(), 0usize)];
    let (moves_eq, equips_eq) = plan_board_actions(&init_dup, &target_dup_equip, &assigns).unwrap();
    assert_eq!(moves_eq.len(), 0, "no swap needed before equipping on identical unit");
    assert_eq!(equips_eq.len(), 1);
    assert_eq!(equips_eq[0].item_slot, 3);
    assert_eq!(equips_eq[0].dst_tile_id, local_to_blue_tile(0, 5));
    let simulated = apply_action_plan(&init_dup, &moves_eq, &equips_eq).unwrap();
    assert_eq!(
        team_tile_signature_map(&simulated).unwrap(),
        team_tile_signature_map(&target_dup_equip).unwrap()
    );
}

#[test]
fn minimum_swap_randomized_permutations_all_verify() {
    // Deterministic LCG permutation fuzz across 40 distinct 8-unit board transitions + equips.
    let m4 = load_matchup("s19_stage4_fullboard.json");
    let initial = m4.blue;
    let mut rng: u64 = 0xDEAD_BEEF_CAFE_BABE;

    for trial in 0..40u64 {
        let mut tiles: Vec<u8> = (BLUE_TILE_START..=BLUE_TILE_END).collect();
        // Fisher-Yates shuffle with LCG.
        for i in (1..tiles.len()).rev() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = ((rng >> 33) as usize) % (i + 1);
            tiles.swap(i, j);
        }

        let mut target = initial.clone();
        for (u, &tile) in target.units.iter_mut().zip(tiles.iter()) {
            let local = tile - BLUE_TILE_START;
            u.row = local / 7;
            u.col = local % 7;
        }

        // Also equip a flexible item onto a unit with < 3 items (unit 2 Lillia has 1 item).
        let assigns = if trial % 2 == 0 {
            target.units[2].items.push("TFT_Item_DragonsClaw".to_string());
            vec![(1usize, "TFT_Item_DragonsClaw".to_string(), 2usize)]
        } else {
            vec![]
        };

        let (moves, equips) = plan_board_actions(&initial, &target, &assigns).unwrap();
        assert!(moves.len() <= initial.units.len());
        for mv in &moves {
            assert!((BLUE_TILE_START..=BLUE_TILE_END).contains(&mv.src_tile_id));
            assert!((BLUE_TILE_START..=BLUE_TILE_END).contains(&mv.dst_tile_id));
            assert_ne!(mv.src_tile_id, mv.dst_tile_id);
        }
        verify_action_plan(&initial, &target, &moves, &equips).unwrap();
    }
}

// ============================================================================
// 2. Candidate Generator Legality, Deduplication & Scaling
// ============================================================================

#[test]
fn candidate_generation_scales_40_to_80_legal_and_deduped() {
    let pack = load_pack();
    let m4 = load_matchup("s19_stage4_fullboard.json");
    let opponents = build_three_s19_opponents();

    for target_n in [40usize, 64, 80] {
        let req = SearchRequest {
            stage: 4,
            player_hp: 55,
            blue_team: m4.blue.clone(),
            unequipped_items: vec![
                EquippedCandidateItem {
                    item_slot: 0,
                    item_id: "TFT_Item_WarmogsArmor".to_string(),
                },
                // Component should be ignored gracefully (only non-component completed/radiant/artifact/emblem).
                EquippedCandidateItem {
                    item_slot: 1,
                    item_id: "TFT_Item_BFSword".to_string(),
                },
            ],
            opponents: opponents.clone(),
            config: SearchConfig {
                max_candidates: target_n,
                ..Default::default()
            },
        };

        let set1 = generate_candidates(&pack, &req).unwrap();
        let set2 = generate_candidates(&pack, &req).unwrap();

        assert_eq!(set1.candidates.len(), target_n, "must scale cleanly to {target_n}");
        assert_eq!(set1.candidates.len(), set2.candidates.len());

        // Candidate 0 is ALWAYS unmodified baseline.
        assert_eq!(set1.candidates[0].label, "baseline");
        assert_eq!(set1.candidates[0].team, m4.blue);
        assert!(set1.candidates[0].item_assignments.is_empty());

        let mut seen_boards = BTreeSet::new();
        for (idx, (c1, c2)) in set1.candidates.iter().zip(set2.candidates.iter()).enumerate() {
            assert_eq!(c1.label, c2.label);
            assert_eq!(c1.team, c2.team, "candidate {idx} must be deterministic");
            assert_eq!(c1.blue_tiles, c2.blue_tiles);

            // Check strictly valid Blue tiles and zero collisions.
            let mut tile_set = BTreeSet::new();
            for (u, &tile) in c1.team.units.iter().zip(c1.blue_tiles.iter()) {
                assert!((BLUE_TILE_START..=BLUE_TILE_END).contains(&tile));
                assert_eq!(resolve_blue_tile(u).unwrap(), tile);
                assert!(tile_set.insert(tile), "collision on candidate {idx}");
                assert!(u.items.len() <= 3, "exceeded 3-item cap on candidate {idx}");
                // Component must never be equipped.
                assert!(!u.items.iter().any(|it| it == "TFT_Item_BFSword"));
            }

            let sig = team_tile_signature_map(&c1.team).unwrap();
            assert!(seen_boards.insert(sig), "duplicate canonical board at candidate {idx}");
        }
    }
}

// ============================================================================
// 3. Bit-Exact Equivalence Between Fast Tile Relocation and Full SeasonCompiler
// ============================================================================

#[test]
fn fast_relocation_matches_full_season_compiler_bit_for_bit() {
    let pack = load_pack();
    let compiler = SeasonCompiler::new(pack.clone()).unwrap();
    let m5 = load_matchup("s19_stage5_lategame_5cost.json");

    let req = SearchRequest {
        stage: 5,
        player_hp: 50,
        blue_team: m5.blue.clone(),
        unequipped_items: vec![],
        opponents: vec![OpponentCandidate {
            seat_idx: 1,
            weight: 1.0,
            team: m5.red.clone(),
        }],
        config: SearchConfig {
            max_candidates: 24,
            seeds_per_opponent: 4,
            ..Default::default()
        },
    };

    let cands = generate_candidates(&pack, &req).unwrap();
    let base_matchup = compiler.compile_matchup(&m5).unwrap();
    let mut fast_cfg = base_matchup.config.clone();
    fast_cfg.trace_mode = false;

    for (c_idx, cand) in cands.candidates.iter().enumerate() {
        let mut full_file = m5.clone();
        full_file.blue = cand.team.clone();
        let full_compiled = compiler.compile_matchup(&full_file).unwrap();

        for k in 0..4usize {
            let seed = crn_seed(req.config.base_seed, 0, k);

            // Reference: full compile_matchup + run_with_seed.
            let mut ref_snap = full_compiled.snapshot.clone();
            ref_snap.match_seed = seed;
            let ref_out = run_combat(&mut ref_snap, &full_compiled.registry, &fast_cfg, None).unwrap();

            // Fast path: start from base_matchup snapshot, relocate Blue tiles in-place!
            let mut fast_snap = base_matchup.snapshot.clone();
            fast_snap.match_seed = seed;
            for i in 0..cand.blue_tiles.len() {
                let old = fast_snap.units[i].reserved_tile;
                fast_snap.reserved_mask &= !old.bit();
                fast_snap.hitbox_grid[old.index()] = None;
            }
            for (i, &raw_tile) in cand.blue_tiles.iter().enumerate() {
                let tile = tft_board::TileId(raw_tile);
                fast_snap.units[i].reserved_tile = tile;
                fast_snap.units[i].hitbox_tile = tile;
                fast_snap.units[i].pos_xy = tile.center_xy();
                fast_snap.reserved_mask |= tile.bit();
                fast_snap.hitbox_grid[tile.index()] = Some(tft_sim_core::UnitId(i as u16));
            }
            let fast_out = run_combat(&mut fast_snap, &base_matchup.registry, &fast_cfg, None).unwrap();

            assert_eq!(
                outcome_hash(&fast_out),
                outcome_hash(&ref_out),
                "bit-exact mismatch on candidate {c_idx} ({}) seed {seed}",
                cand.label
            );
        }
    }
}

// ============================================================================
// 4. Determinism & Strict CRN Variance Reduction
// ============================================================================

#[test]
fn solver_determinism_and_crn_variance_reduction() {
    let _gate = RAYON_BENCH_GATE.read().unwrap();
    let solver = load_solver();
    let m4 = load_matchup("s19_stage4_fullboard.json");
    let opponents = build_three_s19_opponents();

    let req = SearchRequest {
        stage: 4,
        player_hp: 65,
        blue_team: m4.blue.clone(),
        unequipped_items: vec![],
        opponents,
        config: SearchConfig {
            seeds_per_opponent: 16,
            max_candidates: 32,
            time_budget_ms: 5000,
            risk_mode: RiskMode::ExpectedValue,
            base_seed: 42_000,
            ..Default::default()
        },
    };

    let r1 = solver.solve(&req).unwrap();
    let r2 = solver.solve(&req).unwrap();

    assert_eq!(r1.best_candidate_idx, r2.best_candidate_idx);
    assert_eq!(r1.best_team, r2.best_team);
    assert_eq!(r1.best_score.to_bits(), r2.best_score.to_bits());
    assert_eq!(r1.baseline_score.to_bits(), r2.baseline_score.to_bits());
    assert_eq!(r1.per_opponent_stats, r2.per_opponent_stats);
    assert_eq!(r1.candidate_rankings, r2.candidate_rankings);
    assert_eq!(r1.move_instructions, r2.move_instructions);
    assert_eq!(r1.equip_instructions, r2.equip_instructions);
    assert!(r1.score_gain >= -1e-6);

    // Verify exact CRN seed formula.
    assert_eq!(crn_seed(19_001, 0, 0), 19_001);
    assert_eq!(crn_seed(19_001, 2, 31), 19_001 + 20_031);

    // Verify CRN variance reduction vs Independent Random Numbers (IRN) on a balanced mirror
    // matchup (~50% WR where per-fight outcomes swing sharply) across 40 replications of 16 seeds.
    let compiler = solver.compiler();
    let mirror_base = MatchupFile {
        red: m4.blue.clone(),
        ..m4.clone()
    };
    let mut mirror_alt = mirror_base.clone();
    mirror_alt.blue.units[5].col = 3; // small 1-hex shift of Seraphine
    let base_c = compiler.compile_matchup(&mirror_base).unwrap();
    let alt_c = compiler.compile_matchup(&mirror_alt).unwrap();
    let dmg = stage_base_damage(solver.pack(), 4);

    let eval_batch = |cm: &tft_compiler::CompiledMatchup, seed0: u64, n: usize| -> f64 {
        let mut score_sum = 0.0_f64;
        for k in 0..n {
            let out = cm.run_with_seed(seed0.wrapping_add(k as u64)).unwrap();
            let win = if out.winner == CombatWinner::Blue { 20.0 } else { 0.0 };
            let (delta, _) = combat_hp_delta_and_loss(out.winner, out.surviving_non_summon_count, dmg);
            score_sum += win + delta as f64;
        }
        score_sum / n as f64
    };

    let mut crn_diffs = Vec::new();
    let mut irn_diffs = Vec::new();
    for rep in 0..40u64 {
        let s_a = 100_000 + rep * 100;
        let s_b = 900_000 + rep * 100;
        let base_a = eval_batch(&base_c, s_a, 16);
        let alt_crn = eval_batch(&alt_c, s_a, 16);
        let alt_irn = eval_batch(&alt_c, s_b, 16);
        crn_diffs.push(alt_crn - base_a);
        irn_diffs.push(alt_irn - base_a);
    }
    let var = |xs: &[f64]| -> f64 {
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / xs.len() as f64
    };
    let crn_var = var(&crn_diffs);
    let irn_var = var(&irn_diffs);
    assert!(
        crn_var < irn_var,
        "CRN paired variance ({crn_var:.3}) must be < IRN variance ({irn_var:.3})"
    );
}

// ============================================================================
// 5. Tactical Uplift: Carry Cornering, Anti-Assassin Defense & Flexible Items
// ============================================================================

#[test]
fn tactical_uplift_repositioning_exposed_carries() {
    let _gate = RAYON_BENCH_GATE.read().unwrap();
    let solver = load_solver();
    let m4 = load_matchup("s19_stage4_fullboard.json");

    // Deliberately inverted terrible baseline: carries exposed on row 0, tanks hiding on row 3!
    let mut bad_blue = m4.blue.clone();
    bad_blue.units = vec![
        mk_unit("TFT19_Garen", 2, 3, 0, &["TFT_Item_WarmogsArmor", "TFT_Item_GargoyleStoneplate", "TFT_Item_Crownguard"]),
        mk_unit("TFT19_Ekko", 2, 3, 6, &["TFT_Item_SunfireCape", "TFT_Item_IonicSpark", "TFT_Item_Redemption"]),
        mk_unit("TFT19_Lillia", 2, 3, 2, &["TFT_Item_ProtectorsVow"]),
        mk_unit("TFT19_Neeko", 2, 3, 4, &["TFT_Item_BrambleVest"]),
        mk_unit("TFT19_Evelynn", 2, 2, 3, &["TFT_Item_Bloodthirster", "TFT_Item_HandOfJustice"]),
        mk_unit("TFT19_Seraphine", 2, 0, 1, &["TFT_Item_Morellonomicon"]),
        mk_unit("TFT19_Ahri", 2, 0, 3, &["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap", "TFT_Item_JeweledGauntlet"]),
        mk_unit("TFT19_KaiSa", 2, 0, 5, &["TFT_Item_SpearOfShojin", "TFT_Item_InfinityEdge", "TFT_Item_LastWhisper"]),
    ];

    // Balanced opponent: rival K/DA Arcanist mirror board so positioning directly decides victory!
    let mut rival = m4.blue.clone();
    rival.player_name = Some("Rival K/DA Arcanist".to_string());

    let req = SearchRequest {
        stage: 4,
        player_hp: 70,
        blue_team: bad_blue.clone(),
        unequipped_items: vec![],
        opponents: vec![OpponentCandidate {
            seat_idx: 1,
            weight: 1.0,
            team: rival,
        }],
        config: SearchConfig {
            seeds_per_opponent: 24,
            max_candidates: 48,
            time_budget_ms: 5000,
            risk_mode: RiskMode::ExpectedValue,
            base_seed: 777,
            ..Default::default()
        },
    };

    let res = solver.solve(&req).unwrap();
    assert_ne!(res.best_candidate_idx, 0, "solver must fix inverted frontline/backline");
    assert!(
        res.score_gain > 5.0,
        "expected major score uplift from fixing carries/tanks, got gain={:.2} (base={:.2}, best={:.2})",
        res.score_gain,
        res.baseline_score,
        res.best_score
    );
    assert!(
        res.best_win_rate > res.baseline_win_rate,
        "win rate must improve: base={:.3} -> best={:.3}",
        res.baseline_win_rate,
        res.best_win_rate
    );

    // Minimum-swap action plan reproduces best_team identically!
    let simulated = apply_action_plan(&bad_blue, &res.move_instructions, &res.equip_instructions).unwrap();
    assert_eq!(
        team_tile_signature_map(&simulated).unwrap(),
        team_tile_signature_map(&res.best_team).unwrap()
    );
}

#[test]
fn tactical_uplift_anti_assassin_defense() {
    let _gate = RAYON_BENCH_GATE.read().unwrap();
    let solver = load_solver();

    // Blue team with primary carry Ahri initially exposed in row 0 / unprotected vs heavy assassins.
    let blue_team = TeamSetup {
        player_name: Some("Blue Carry Comp".to_string()),
        augments: vec!["TFT19_Augment_UnifiedResistance".to_string()],
        units: vec![
            mk_unit("TFT19_Garen", 2, 3, 2, &["TFT_Item_BrambleVest", "TFT_Item_WarmogsArmor"]),
            mk_unit("TFT19_Mordekaiser", 2, 3, 4, &["TFT_Item_Crownguard", "TFT_Item_SunfireCape"]),
            mk_unit("TFT19_Lillia", 2, 2, 2, &["TFT_Item_ProtectorsVow"]),
            mk_unit("TFT19_Neeko", 2, 2, 4, &[]),
            mk_unit("TFT19_Ahri", 2, 0, 3, &["TFT_Item_BlueBuff", "TFT_Item_RabadonsDeathcap", "TFT_Item_JeweledGauntlet"]),
            mk_unit("TFT19_Seraphine", 2, 0, 1, &["TFT_Item_Morellonomicon"]),
        ],
        ..Default::default()
    };

    // Enemy Assassin dive squad (AkaliKDA, AkaliTD, Pyke, Zed + tanks).
    let assassin_opp = TeamSetup {
        player_name: Some("Assassin Dive Squad".to_string()),
        augments: vec!["TFT19_Augment_CyberneticImplants".to_string()],
        units: vec![
            mk_unit("TFT19_Alistar", 2, 0, 3, &["TFT_Item_WarmogsArmor"]),
            mk_unit("TFT19_Amumu", 2, 0, 1, &["TFT_Item_SunfireCape"]),
            mk_unit("TFT19_AkaliKDA", 2, 0, 0, &["TFT_Item_InfinityEdge", "TFT_Item_Bloodthirster"]),
            mk_unit("TFT19_AkaliTD", 2, 0, 6, &["TFT_Item_HandOfJustice", "TFT_Item_Quicksilver"]),
            mk_unit("TFT19_Pyke", 2, 1, 2, &["TFT_Item_InfinityEdge"]),
            mk_unit("TFT19_Zed", 2, 1, 5, &["TFT_Item_EdgeOfNight"]),
        ],
        ..Default::default()
    };

    let req = SearchRequest {
        stage: 4,
        player_hp: 50,
        blue_team: blue_team.clone(),
        unequipped_items: vec![],
        opponents: vec![OpponentCandidate {
            seat_idx: 3,
            weight: 1.0,
            team: assassin_opp,
        }],
        config: SearchConfig {
            seeds_per_opponent: 24,
            max_candidates: 48,
            time_budget_ms: 5000,
            risk_mode: RiskMode::ExpectedValue,
            base_seed: 2026,
            ..Default::default()
        },
    };

    // Verify anti-assassin templates are prioritized right after baseline & mirror!
    let cands = generate_candidates(solver.pack(), &req).unwrap();
    assert!(
        cands
            .candidates
            .iter()
            .take(10)
            .any(|c| c.label.contains("anti_assassin")),
        "anti-assassin templates must be prioritized in Chunk 0 when enemy fields assassins"
    );

    let res = solver.solve(&req).unwrap();
    assert_ne!(res.best_candidate_idx, 0);
    assert!(
        res.score_gain > 3.0,
        "anti-assassin solver should gain > 3.0 score over exposed baseline, got {:.2}",
        res.score_gain
    );
    verify_action_plan(
        &blue_team,
        &res.best_team,
        &res.move_instructions,
        &res.equip_instructions,
    )
    .unwrap();
}

#[test]
fn tactical_uplift_flexible_unequipped_items() {
    let _gate = RAYON_BENCH_GATE.read().unwrap();
    let solver = load_solver();
    let m4 = load_matchup("s19_stage4_fullboard.json");

    // Strip items off Blue's Ahri and Garen and place strong completed/radiant items on item bench!
    let mut blue = m4.blue.clone();
    blue.units[0].items.clear(); // Garen (0 items)
    blue.units[6].items.clear(); // Ahri (0 items)

    // Balanced opponent (same comp with 1 fewer item on rival Ahri) so slotting bench items flips fights!
    let mut rival = m4.blue.clone();
    rival.units[6].items.truncate(1);
    rival.units[0].items.truncate(1);

    let req = SearchRequest {
        stage: 4,
        player_hp: 60,
        blue_team: blue.clone(),
        unequipped_items: vec![
            EquippedCandidateItem {
                item_slot: 2,
                item_id: "TFT_Item_Radiant_RabadonsDeathcap".to_string(),
            },
            EquippedCandidateItem {
                item_slot: 5,
                item_id: "TFT_Item_WarmogsArmor".to_string(),
            },
        ],
        opponents: vec![OpponentCandidate {
            seat_idx: 4,
            weight: 1.0,
            team: rival,
        }],
        config: SearchConfig {
            seeds_per_opponent: 24,
            max_candidates: 48,
            time_budget_ms: 5000,
            risk_mode: RiskMode::ExpectedValue,
            base_seed: 9001,
            ..Default::default()
        },
    };

    let res = solver.solve(&req).unwrap();
    assert_eq!(
        res.equip_instructions.len(),
        2,
        "solver should equip both flexible bench items for big power spike"
    );
    assert!(
        res.score_gain > 5.0,
        "equipping Radiant Deathcap + Warmog's must yield strong uplift, got {:.2}",
        res.score_gain
    );
    for eq in &res.equip_instructions {
        assert!((BLUE_TILE_START..=BLUE_TILE_END).contains(&eq.dst_tile_id));
        assert!(eq.item_slot == 2 || eq.item_slot == 5);
    }
    verify_action_plan(
        &blue,
        &res.best_team,
        &res.move_instructions,
        &res.equip_instructions,
    )
    .unwrap();
}

// ============================================================================
// 6. Minimax Regret Low-HP Defense & Stage Player Damage
// ============================================================================

#[test]
fn minimax_regret_auto_activation_and_low_hp_defense() {
    let _gate = RAYON_BENCH_GATE.read().unwrap();
    let solver = load_solver();
    let pack = solver.pack();

    // Verify exact macro_rules.stage_player_damage lookup.
    assert_eq!(stage_base_damage(pack, 1), 0);
    assert_eq!(stage_base_damage(pack, 2), 2);
    assert_eq!(stage_base_damage(pack, 3), 5);
    assert_eq!(stage_base_damage(pack, 4), 8);
    assert_eq!(stage_base_damage(pack, 5), 10);
    assert_eq!(stage_base_damage(pack, 6), 12);
    assert_eq!(stage_base_damage(pack, 7), 15);
    assert_eq!(stage_base_damage(pack, 9), 15);

    // Verify RiskMode::Auto resolution around low_hp_threshold.
    assert_eq!(resolve_risk_mode(RiskMode::Auto, 30, 30), RiskMode::MinimaxRegret);
    assert_eq!(resolve_risk_mode(RiskMode::Auto, 15, 30), RiskMode::MinimaxRegret);
    assert_eq!(resolve_risk_mode(RiskMode::Auto, 31, 30), RiskMode::ExpectedValue);
    assert_eq!(resolve_risk_mode(RiskMode::ExpectedValue, 10, 30), RiskMode::ExpectedValue);
    assert_eq!(resolve_risk_mode(RiskMode::MinimaxRegret, 95, 30), RiskMode::MinimaxRegret);

    // Build a Stage 5 low-HP (18 HP) 3-opponent scenario:
    // Opponents 0 & 1 are weaker mid-game boards; Opponent 2 is a lethal capped board!
    let m4 = load_matchup("s19_stage4_fullboard.json");
    let mut weak_opp = m4.red.clone();
    weak_opp.units.truncate(4); // easily beaten regardless of positioning
    let mut med_opp = m4.red.clone();
    med_opp.units.truncate(6);
    let lethal_opp = m4.red.clone(); // full 8-unit board that deals 10 + 2*k >= 18 on big losses!

    // Start Blue in an exposed bad formation (cleanly swapping frontline tanks & backline carries)
    // so baseline takes catastrophic loss vs Opponent 2 without any tile collision!
    let mut blue = m4.blue.clone();
    // Swap Garen (0,2) <-> Ahri (3,0) and Ekko (0,4) <-> KaiSa (3,6).
    let (r0, c0) = (blue.units[0].row, blue.units[0].col);
    blue.units[0].row = blue.units[6].row;
    blue.units[0].col = blue.units[6].col;
    blue.units[6].row = r0;
    blue.units[6].col = c0;

    let (r1, c1) = (blue.units[1].row, blue.units[1].col);
    blue.units[1].row = blue.units[7].row;
    blue.units[1].col = blue.units[7].col;
    blue.units[7].row = r1;
    blue.units[7].col = c1;

    let req_low_hp = SearchRequest {
        stage: 5,
        player_hp: 18,
        blue_team: blue.clone(),
        unequipped_items: vec![],
        opponents: vec![
            OpponentCandidate { seat_idx: 1, weight: 1.0, team: weak_opp.clone() },
            OpponentCandidate { seat_idx: 2, weight: 1.0, team: med_opp.clone() },
            OpponentCandidate { seat_idx: 3, weight: 1.0, team: lethal_opp.clone() },
        ],
        config: SearchConfig {
            seeds_per_opponent: 16,
            max_candidates: 40,
            time_budget_ms: 5000,
            risk_mode: RiskMode::Auto,
            low_hp_threshold: 30,
            base_seed: 5555,
            ..Default::default()
        },
    };

    let res_low = solver.solve(&req_low_hp).unwrap();
    assert_eq!(res_low.active_risk_mode, RiskMode::MinimaxRegret);
    assert!(res_low.score_gain > 0.0, "low-HP MinimaxRegret must improve over exposed baseline");

    // Verify exact minimax_regret accounting against per_opponent_stats.
    let max_regret = res_low
        .per_opponent_stats
        .iter()
        .map(|s| {
            let expected_reg = (s.oracle_best_score - s.score).max(0.0);
            assert!((s.regret - expected_reg).abs() < 1e-4);
            s.regret
        })
        .fold(0.0_f32, f32::max);
    assert!((res_low.minimax_regret - max_regret).abs() < 1e-4);

    // Check high-HP Auto resolves to ExpectedValue.
    let mut req_high_hp = req_low_hp;
    req_high_hp.player_hp = 65;
    let res_high = solver.solve(&req_high_hp).unwrap();
    assert_eq!(res_high.active_risk_mode, RiskMode::ExpectedValue);
    // In ExpectedValue mode, total_score equals weighted sum of per_opponent_stats.score.
    let ev_check: f32 = res_high
        .per_opponent_stats
        .iter()
        .map(|s| s.weight * s.score)
        .sum();
    assert!((res_high.best_score - ev_check).abs() < 1e-4);

    // Verify that MinimaxRegret strongly prefers avoiding a lethal loss over baseline.
    let base_rank = res_low
        .candidate_rankings
        .iter()
        .find(|r| r.candidate_idx == 0)
        .unwrap();
    assert!(
        res_low.worst_case_loss_hp <= base_rank.worst_case_loss_hp,
        "MinimaxRegret should reduce or cap worst-case HP loss: best={:.1} vs base={:.1}",
        res_low.worst_case_loss_hp,
        base_rank.worst_case_loss_hp
    );
}

// ============================================================================
// 7. Serde JSON Roundtrip & Time-Budget Compliance
// ============================================================================

#[test]
fn serde_json_roundtrip_and_time_budget_compliance() {
    let _gate = RAYON_BENCH_GATE.read().unwrap();
    let solver = load_solver();
    let m4 = load_matchup("s19_stage4_fullboard.json");

    let req = SearchRequest {
        stage: 4,
        player_hp: 45,
        blue_team: m4.blue.clone(),
        unequipped_items: vec![EquippedCandidateItem {
            item_slot: 0,
            item_id: "TFT_Item_WarmogsArmor".to_string(),
        }],
        opponents: vec![OpponentCandidate {
            seat_idx: 2,
            weight: 2.0,
            team: m4.red.clone(),
        }],
        config: SearchConfig {
            seeds_per_opponent: 8,
            max_candidates: 24,
            time_budget_ms: 5000,
            risk_mode: RiskMode::Auto,
            low_hp_threshold: 30,
            base_seed: 1234,
            sim_config_overrides: None,
        },
    };

    let req_json = serde_json::to_string(&req).unwrap();
    let res_json = solver.solve_json(&req_json).unwrap();
    let res_from_json: tft_search::SearchResult = serde_json::from_str(&res_json).unwrap();
    let res_direct = solver.solve(&req).unwrap();

    assert_eq!(res_from_json.best_candidate_idx, res_direct.best_candidate_idx);
    assert_eq!(res_from_json.best_team, res_direct.best_team);
    assert_eq!(res_from_json.move_instructions, res_direct.move_instructions);
    assert_eq!(res_from_json.equip_instructions, res_direct.equip_instructions);
    assert_eq!(res_from_json.total_combats_run, res_direct.total_combats_run);

    // Tight 1ms budget must still complete Chunk 0 (>= 16 candidates including baseline) cleanly.
    let mut tight_req = req;
    tight_req.config.max_candidates = 64;
    tight_req.config.seeds_per_opponent = 32;
    tight_req.config.time_budget_ms = 1;
    let tight_res = solver.solve(&tight_req).unwrap();
    assert!(tight_res.candidates_evaluated >= 16);
    assert!(tight_res.candidates_evaluated <= 64);
    verify_action_plan(
        &tight_req.blue_team,
        &tight_res.best_team,
        &tight_res.move_instructions,
        &tight_res.equip_instructions,
    )
    .unwrap();
}

// ============================================================================
// 8. Release Performance Benchmark: 64 candidates x 3 opponents x 32 seeds = 6,144 combats < 200ms!
// ============================================================================

#[test]
fn flexible_item_legality_thiefs_gloves_unique_and_emblem_rules() {
    let pack = load_pack();
    let blue = TeamSetup {
        player_name: Some("Item Rules Check".to_string()),
        augments: vec![],
        units: vec![
            // Unit 0: Garen with 1 item (cannot take Thief's Gloves!)
            mk_unit("TFT19_Garen", 2, 0, 2, &["TFT_Item_SunfireCape"]),
            // Unit 1: Ahri with 0 items (only legal recipient for Thief's Gloves; has K/DA trait)
            mk_unit("TFT19_Ahri", 2, 3, 0, &[]),
            // Unit 2: Jinx with 3 items (at 3-item cap — cannot take ANY item!)
            mk_unit(
                "TFT19_Jinx",
                2,
                3,
                6,
                &[
                    "TFT_Item_InfinityEdge",
                    "TFT_Item_LastWhisper",
                    "TFT_Item_GiantSlayer",
                ],
            ),
        ],
        ..Default::default()
    };

    let req = SearchRequest {
        stage: 4,
        player_hp: 50,
        blue_team: blue,
        unequipped_items: vec![
            // Unique item already on Garen -> must NOT double-equip on Garen!
            EquippedCandidateItem {
                item_slot: 0,
                item_id: "TFT_Item_SunfireCape".to_string(),
            },
            // Thief's Gloves -> can ONLY go on an empty unit (Ahri), and blocks other items on Ahri!
            EquippedCandidateItem {
                item_slot: 1,
                item_id: "TFT_Item_ThiefsGloves".to_string(),
            },
            // ForceOfNature -> passive bench item, must NOT be equipped onto a unit!
            EquippedCandidateItem {
                item_slot: 2,
                item_id: "TFT_Item_ForceOfNature".to_string(),
            },
        ],
        opponents: vec![OpponentCandidate {
            seat_idx: 1,
            weight: 1.0,
            team: TeamSetup {
                player_name: None,
                augments: vec![],
                units: vec![mk_unit("TFT19_Olaf", 2, 0, 3, &[])],
                ..Default::default()
            },
        }],
        config: SearchConfig {
            max_candidates: 40,
            ..Default::default()
        },
    };

    let set = generate_candidates(&pack, &req).unwrap();
    for cand in &set.candidates {
        for (u_idx, u) in cand.team.units.iter().enumerate() {
            assert!(u.items.len() <= 3, "unit {u_idx} exceeded 3-item cap");
            assert!(
                !u.items.iter().any(|id| id == "TFT_Item_ForceOfNature"),
                "ForceOfNature must not occupy a unit item slot"
            );
            // Thief's Gloves exclusivity: if present, must be the ONLY item!
            if u.items.iter().any(|id| id == "TFT_Item_ThiefsGloves") {
                assert_eq!(
                    u.items.len(),
                    1,
                    "Thief's Gloves must occupy a unit exclusively, got {:?}",
                    u.items
                );
            }
            // Unique SunfireCape must appear at most once per unit.
            let sunfire_cnt = u.items.iter().filter(|id| *id == "TFT_Item_SunfireCape").count();
            assert!(sunfire_cnt <= 1, "duplicate unique SunfireCape on unit {u_idx}");
        }
    }
}

#[test]
fn release_latency_benchmark_64x3x32_under_200ms() {
    let _gate = RAYON_BENCH_GATE.write().unwrap();
    let solver = load_solver();
    let m6 = load_matchup("s19_mirror_determinism.json");
    let m4 = load_matchup("s19_stage4_fullboard.json");

    // Build 3 realistic, properly balanced S19 Stage 4 6v6 opponents (2 tanks + 1 fighter/assassin
    // + 3 carries, full completed items & augments — NOT tank-only stall slices!).
    let mut opp6_0 = m6.red.clone();
    opp6_0.player_name = Some("Stage4 K/DA Mirror (6)".to_string());

    // Pentakill Slayer 6-unit core (Morde, Alistar, Viego, Pyke, Kayle, Jinx).
    let opp6_1 = TeamSetup {
        player_name: Some("Stage4 Pentakill Slayer (6)".to_string()),
        augments: m4.red.augments.clone(),
        units: vec![
            m4.red.units[0].clone(), // Mordekaiser
            m4.red.units[1].clone(), // Alistar
            m4.red.units[3].clone(), // Viego
            m4.red.units[4].clone(), // Pyke
            m4.red.units[6].clone(), // Kayle
            m4.red.units[7].clone(), // Jinx
        ],
        ..Default::default()
    };

    // K/DA Arcanist 6-unit core (Garen, Ekko, Evelynn, Seraphine, Ahri, KaiSa — mirrored).
    let mut opp6_2 = TeamSetup {
        player_name: Some("Stage4 K/DA Arcanist (6)".to_string()),
        augments: m4.blue.augments.clone(),
        units: vec![
            m4.blue.units[0].clone(), // Garen
            m4.blue.units[1].clone(), // Ekko
            m4.blue.units[4].clone(), // Evelynn
            m4.blue.units[5].clone(), // Seraphine
            m4.blue.units[6].clone(), // Ahri
            m4.blue.units[7].clone(), // KaiSa
        ],
        ..Default::default()
    };
    for u in &mut opp6_2.units {
        u.col = 6 - u.col;
    }

    let req_6v6 = SearchRequest {
        stage: 4,
        player_hp: 40,
        blue_team: m6.blue.clone(),
        unequipped_items: vec![],
        opponents: vec![
            OpponentCandidate { seat_idx: 2, weight: 1.0, team: opp6_0 },
            OpponentCandidate { seat_idx: 5, weight: 1.0, team: opp6_1 },
            OpponentCandidate { seat_idx: 7, weight: 1.0, team: opp6_2 },
        ],
        config: SearchConfig {
            seeds_per_opponent: 32,
            max_candidates: 64,
            // Generous wall cap so ALL 64 candidates MUST complete all 6,144 combats!
            time_budget_ms: 5000,
            risk_mode: RiskMode::Auto,
            low_hp_threshold: 30,
            base_seed: 19_101,
            sim_config_overrides: None,
        },
    };

    // Warm up Rayon thread pool and thread-local scratch snapshots.
    let mut warmup_req = req_6v6.clone();
    warmup_req.config.max_candidates = 4;
    warmup_req.config.seeds_per_opponent = 4;
    let _ = solver.solve(&warmup_req).unwrap();

    // Primary benchmark: 64 candidates x 3 opponents x 32 seeds = 6,144 combats (S19 6v6).
    let res = solver.solve(&req_6v6).unwrap();
    assert_eq!(res.candidates_generated, 64);
    assert_eq!(res.candidates_evaluated, 64);
    assert_eq!(res.total_combats_run, 64 * 3 * 32);

    let combats_per_sec = (res.total_combats_run as f64) / (res.elapsed_ms / 1000.0);
    println!(
        "[tft-search BENCH 6v6] 64x3x32 = {} combats in {:.2} ms ({:.0} combats/sec) | best=#{} ({}) gain={:+.2} swaps={}",
        res.total_combats_run,
        res.elapsed_ms,
        combats_per_sec,
        res.best_candidate_idx,
        res.candidate_rankings[0].label,
        res.score_gain,
        res.move_instructions.len()
    );

    verify_action_plan(
        &req_6v6.blue_team,
        &res.best_team,
        &res.move_instructions,
        &res.equip_instructions,
    )
    .unwrap();

    // Stage 3 4v4 balanced comps (2 tanks + 2 carries each, 64x3x32 = 6,144 combats).
    let blue4 = TeamSetup {
        player_name: Some("Stage3 K/DA (4)".to_string()),
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Lillia", 2, 0, 2, &["TFT_Item_ChainVest"]),
            mk_unit("TFT19_Neeko", 2, 0, 4, &[]),
            mk_unit("TFT19_Ziggs", 2, 3, 0, &["TFT_Item_SpearOfShojin"]),
            mk_unit("TFT19_Seraphine", 2, 3, 6, &["TFT_Item_Morellonomicon"]),
        ],
        ..Default::default()
    };
    let opp4_a = TeamSetup {
        player_name: Some("Stage3 Slayer (4)".to_string()),
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Olaf", 2, 0, 3, &["TFT_Item_Bloodthirster"]),
            mk_unit("TFT19_Gnar", 2, 0, 1, &[]),
            mk_unit("TFT19_Elise", 2, 0, 5, &[]),
            mk_unit("TFT19_Tristana", 2, 3, 6, &["TFT_Item_InfinityEdge"]),
        ],
        ..Default::default()
    };
    let opp4_b = TeamSetup {
        player_name: Some("Stage3 Punk (4)".to_string()),
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Taric", 2, 0, 2, &["TFT_Item_WarmogsArmor"]),
            mk_unit("TFT19_Jax", 2, 0, 4, &[]),
            mk_unit("TFT19_Ashe", 2, 3, 0, &["TFT_Item_GuinsoosRageblade"]),
            mk_unit("TFT19_Varus", 2, 3, 5, &["TFT_Item_LastWhisper"]),
        ],
        ..Default::default()
    };
    let opp4_c = TeamSetup {
        player_name: Some("Stage3 Assassin (4)".to_string()),
        augments: vec![],
        units: vec![
            mk_unit("TFT19_Gragas", 2, 0, 3, &["TFT_Item_SunfireCape"]),
            mk_unit("TFT19_Qiyana", 2, 0, 0, &["TFT_Item_InfinityEdge"]),
            mk_unit("TFT19_Katarina", 2, 0, 6, &["TFT_Item_HandOfJustice"]),
            mk_unit("TFT19_Lux", 2, 3, 3, &["TFT_Item_BlueBuff"]),
        ],
        ..Default::default()
    };
    let req_4v4 = SearchRequest {
        stage: 3,
        player_hp: 65,
        blue_team: blue4,
        unequipped_items: vec![],
        opponents: vec![
            OpponentCandidate { seat_idx: 1, weight: 1.0, team: opp4_a },
            OpponentCandidate { seat_idx: 3, weight: 1.0, team: opp4_b },
            OpponentCandidate { seat_idx: 6, weight: 1.0, team: opp4_c },
        ],
        config: SearchConfig {
            seeds_per_opponent: 32,
            max_candidates: 64,
            time_budget_ms: 5000,
            risk_mode: RiskMode::Auto,
            low_hp_threshold: 30,
            base_seed: 19_101,
            sim_config_overrides: None,
        },
    };
    let res4 = solver.solve(&req_4v4).unwrap();
    assert_eq!(res4.candidates_evaluated, 64);
    assert_eq!(res4.total_combats_run, 64 * 3 * 32);
    let cps4 = (res4.total_combats_run as f64) / (res4.elapsed_ms / 1000.0);
    println!(
        "[tft-search BENCH 4v4] 64x3x32 = {} combats in {:.2} ms ({:.0} combats/sec) | best=#{} ({}) gain={:+.2}",
        res4.total_combats_run,
        res4.elapsed_ms,
        cps4,
        res4.best_candidate_idx,
        res4.candidate_rankings[0].label,
        res4.score_gain
    );

    // Stage 4 8v8 capped board under 200ms real-time budget.
    let req_8v8 = SearchRequest {
        stage: 4,
        player_hp: 40,
        blue_team: m4.blue.clone(),
        unequipped_items: vec![],
        opponents: build_three_s19_opponents(),
        config: SearchConfig {
            seeds_per_opponent: 32,
            max_candidates: 64,
            time_budget_ms: 200,
            risk_mode: RiskMode::Auto,
            low_hp_threshold: 30,
            base_seed: 19_101,
            sim_config_overrides: None,
        },
    };
    let res8 = solver.solve(&req_8v8).unwrap();
    let cps8 = (res8.total_combats_run as f64) / (res8.elapsed_ms / 1000.0);
    println!(
        "[tft-search BENCH 8v8 budget=200ms] evaluated {}/{} cands ({} combats) in {:.2} ms ({:.0} combats/sec)",
        res8.candidates_evaluated, res8.candidates_generated, res8.total_combats_run, res8.elapsed_ms, cps8
    );

    #[cfg(not(debug_assertions))]
    assert!(
        res.elapsed_ms < 200.0,
        "RELEASE LATENCY BUDGET EXCEEDED (6v6): {:.2} ms >= 200.0 ms for 6,144 combats ({:.0} combats/sec)",
        res.elapsed_ms,
        combats_per_sec
    );
    #[cfg(not(debug_assertions))]
    assert!(
        res4.elapsed_ms < 200.0,
        "RELEASE LATENCY BUDGET EXCEEDED (4v4): {:.2} ms >= 200.0 ms for 6,144 combats ({:.0} combats/sec)",
        res4.elapsed_ms,
        cps4
    );
}
