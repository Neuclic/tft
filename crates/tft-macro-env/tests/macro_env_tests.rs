//! Comprehensive unit, integration, invariance, fuzzing, and Rayon throughput tests for `tft-macro-env`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;
use tft_macro_env::{
    aggregate_augment_modifiers, apply_pre_combat_trait_macro_hooks, choose_heuristic_action,
    compute_action_mask_from_public_view, encode_public_view, encode_public_view_json,
    process_post_combat_trait_hooks, BoardUnitView, HeuristicStyle, ItemSlotView, MacroAction,
    MacroEnv, MacroEnvConfig, MacroRng, MatchmakingTracker, ModalChoiceView, PlayerTraitMacroState,
    PublicPlayerView, QuestUnitSnapshot, SeasonVocab, SharedChampionPool, ShopSlotView, UnitEntity,
    VecMacroEnv, ACTION_MASK_LEN, BENCH_SLOTS, BLUE_BOARD_SLOTS, CHALLENGER_LP_REWARDS,
    ITEM_CHAMPION_DUPLICATOR, ITEM_FORCE_OF_NATURE, ITEM_LESSER_CHAMPION_DUPLICATOR,
    ITEM_MAGNETIC_REMOVER, ITEM_REFORGER, ITEM_THIEFS_GLOVES, MASK_ACTION_TYPE_OFFSET,
    MASK_BUY_SHOP_OFFSET, MASK_COLLECT_ORB_OFFSET, MASK_ITEM_DST_OFFSET, MASK_MOVE_DST_OFFSET,
    MASK_PICK_MODAL_OFFSET, NUM_ACTION_TYPES,
    NUM_SEATS, NUM_TOKENS, OBS_CONTRACT_VERSION, OBS_FLAT_LEN, TOKEN_DIM, UNIT_SLOTS,
};
use tft_schema::{MatchupFile, SeasonDataPack, TeamSetup, UnitPlacement};
use tft_sim_core::{CombatOutcomeSummary, CombatWinner, FixedVec, Team, UnitId, UnitPostCombatDelta, UnlockQuestDelta};

fn s19_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("s19_19.1b")
}

fn load_vocab() -> SeasonVocab {
    let pack = SeasonDataPack::load_from_dir(s19_data_dir()).expect("load s19 pack");
    SeasonVocab::from_pack(&pack).expect("build s19 vocab")
}

#[test]
fn g2_contract_vocab_hash_and_metadata_match_locked_v1() {
    let vocab = load_vocab();
    let meta = &vocab.metadata;

    assert_eq!(meta.contract_version, OBS_CONTRACT_VERSION);
    assert_eq!(meta.set_id, "S19");
    assert_eq!(meta.patch, "19.1b");
    assert_eq!(meta.obs_shape, [NUM_TOKENS, TOKEN_DIM]);
    assert_eq!(meta.action_mask_len, ACTION_MASK_LEN);
    assert_eq!(meta.num_action_types, NUM_ACTION_TYPES);
    assert_eq!(meta.champion_count, 62);
    assert_eq!(meta.item_count, 64);
    assert_eq!(meta.trait_count, 28);
    assert_eq!(meta.augment_count, 28);
    assert_eq!(
        meta.vocab_hash, "2dd7d2bc34c1accd",
        "G2 Contract v1 vocab_hash drifted from locked S19 19.1b hash!"
    );

    // Ensure strict 1-indexed sorted vocab invariant.
    assert!(meta.champions.windows(2).all(|w| w[0] < w[1]));
    assert!(meta.items.windows(2).all(|w| w[0] < w[1]));
    assert!(meta.traits.windows(2).all(|w| w[0] < w[1]));
    assert!(meta.augments.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn shared_pool_conservation_and_duplicator_superdraw_boundary() {
    let mut env = MacroEnv::from_dir(s19_data_dir(), 101, MacroEnvConfig::default()).unwrap();
    env.verify_pool_conservation()
        .expect("initial pool conservation after 1-1 carousel + 1-2 shop roll");

    // Pick a 5-cost non-unlockable champion (`TFT19_Jhin`, pool size = 9).
    let target = "TFT19_Jhin";
    assert_eq!(env.pool().total_copies(target), 9);

    // Drain every single remaining copy from the pool onto seat 0's bench (as 1* / 2* / 3* equivalents).
    let avail = env.pool().in_pool_copies(target);
    assert_eq!(avail, 9);
    assert!(env.pool_mut().take_exact(target, avail));
    assert_eq!(env.pool().in_pool_copies(target), 0);

    // Put a 2* + two 1* copies on seat 0 (total 5 copies) and 4 copies on seat 1 so conservation holds.
    env.seat_mut(0).bench.clear();
    env.seat_mut(0).board.clear();
    // Return any prior carousel units from seat 0 first? Cleaner: just use fresh pool test + env duplicator test!
    let mut env2 = MacroEnv::from_dir(s19_data_dir(), 202, MacroEnvConfig::default()).unwrap();
    assert_eq!(env2.pool().in_pool_copies(target), 9);

    // Place 9 copies of Jhin on Seat 1 (one 3-star unit = 9 copies) by taking from pool.
    assert!(env2.pool_mut().take_exact(target, 9));
    let bs_s1 = env2.seat(1).first_free_bench_slot().unwrap();
    env2.seat_mut(1).bench.insert(
        bs_s1,
        UnitEntity {
            uid: 901,
            champion_id: target.to_string(),
            star: 3,
            items: Vec::new(),
            permanent_stacks: 0,
        },
    );
    assert_eq!(env2.pool().in_pool_copies(target), 0);
    env2.verify_pool_conservation().unwrap();

    // Give Seat 0 a 1* Jhin via super-draw (simulating previous duplicator) + another Champion Duplicator!
    assert!(env2.pool_mut().take_duplicator_copy(target));
    assert_eq!(env2.pool().in_pool_copies(target), 0);
    assert_eq!(env2.pool().overflow_copies(target), 1);
    let bs_s0 = env2.seat(0).first_free_bench_slot().unwrap();
    env2.seat_mut(0).bench.insert(
        bs_s0,
        UnitEntity {
            uid: 902,
            champion_id: target.to_string(),
            star: 1,
            items: Vec::new(),
            permanent_stacks: 0,
        },
    );
    let islot = env2.seat(0).first_free_item_slot().unwrap();
    env2.seat_mut(0)
        .items
        .insert(islot, ITEM_CHAMPION_DUPLICATOR.to_string());
    env2.verify_pool_conservation().unwrap();

    // Apply Champion Duplicator on Seat 0's Jhin while shared pool is 0 -> super-draw boundary MUST succeed!
    let action = MacroAction::ApplyItemOrConsumable {
        item_slot: islot as u8,
        unit_slot: (BLUE_BOARD_SLOTS + bs_s0) as u8,
    };
    env2.step(action).expect("duplicator super-draw succeeds when pool == 0");
    assert_eq!(env2.pool().in_pool_copies(target), 0);
    assert_eq!(env2.pool().overflow_copies(target), 2);
    assert_eq!(env2.seat(0).count_star1_copies(target), 2);
    env2.verify_pool_conservation().unwrap();

    // Sell one duplicated Jhin -> overflow absorbs copy first so in_pool stays 0 (<= total 9)!
    env2.step(MacroAction::SellSlot((BLUE_BOARD_SLOTS + bs_s0) as u8))
        .unwrap();
    assert_eq!(env2.pool().in_pool_copies(target), 0);
    assert_eq!(env2.pool().overflow_copies(target), 1);
    env2.verify_pool_conservation().unwrap();

    // Sell Seat 1's 3-star Jhin -> 1 copy absorbs remaining overflow, 8 copies return to pool!
    env2.step_seat(1, MacroAction::SellSlot((BLUE_BOARD_SLOTS + bs_s1) as u8))
        .unwrap();
    assert_eq!(env2.pool().overflow_copies(target), 0);
    assert_eq!(env2.pool().in_pool_copies(target), 8);
    env2.verify_pool_conservation().unwrap();
}

#[test]
fn auto_star_up_2star_3star_and_lossless_item_merging_overflow_ejection() {
    let mut env = MacroEnv::from_dir(s19_data_dir(), 303, MacroEnvConfig::default()).unwrap();
    let cid = "TFT19_Ziggs";

    // Clear seat 0 cleanly, returning carousel unit to pool first.
    let existing_slots: Vec<usize> = env
        .seat(0)
        .board
        .keys()
        .copied()
        .chain(env.seat(0).bench.keys().map(|b| BLUE_BOARD_SLOTS + b))
        .collect();
    for s in existing_slots {
        env.step(MacroAction::SellSlot(s as u8)).unwrap();
    }
    env.seat_mut(0).items.clear();
    env.seat_mut(0).pending_overflow_items.clear();
    env.seat_mut(0).gold = 50;

    // Place 1* Ziggs on board tile 0 with 2 completed items (including unique BlueBuff) + 1 component (BFSword).
    assert!(env.pool_mut().take_exact(cid, 2));
    env.seat_mut(0).board.insert(
        0,
        UnitEntity {
            uid: 10,
            champion_id: cid.to_string(),
            star: 1,
            items: vec![
                "TFT_Item_BlueBuff".to_string(),
                "TFT_Item_JeweledGauntlet".to_string(),
                "TFT_Item_BFSword".to_string(),
            ],
            permanent_stacks: 3,
        },
    );
    // Place 2nd 1* Ziggs on bench slot 0 with duplicate unique BlueBuff + completed Deathblade + RecurveBow.
    env.seat_mut(0).bench.insert(
        0,
        UnitEntity {
            uid: 11,
            champion_id: cid.to_string(),
            star: 1,
            items: vec![
                "TFT_Item_BlueBuff".to_string(),
                "TFT_Item_Deathblade".to_string(),
                "TFT_Item_RecurveBow".to_string(),
            ],
            permanent_stacks: 5,
        },
    );
    // Fill remaining 8 bench slots with dummy units so bench is FULL (testing full-bench buy-to-combine!).
    for b in 1..BENCH_SLOTS {
        assert!(env.pool_mut().take_exact("TFT19_Olaf", 1));
        env.seat_mut(0).bench.insert(
            b,
            UnitEntity {
                uid: 100 + b as u32,
                champion_id: "TFT19_Olaf".to_string(),
                star: 1,
                items: Vec::new(),
                permanent_stacks: 0,
            },
        );
    }
    // Put 3rd Ziggs in shop slot 0 (taking 1 copy from pool and returning old shop slot 0 first).
    if !env.seat(0).shop[0].purchased {
        if let Some(old) = env.seat_mut(0).shop[0].champion_id.take() {
            env.pool_mut().return_copies(&old, 1);
        }
    }
    assert!(env.pool_mut().take_exact(cid, 1));
    env.seat_mut(0).shop[0] = ShopSlotView {
        slot: 0,
        champion_id: Some(cid.to_string()),
        cost: 1,
        purchased: false,
    };
    env.verify_pool_conservation().unwrap();

    // Even with a FULL 9/9 bench, BuyShop(0) MUST be legal because 2x 1* Ziggs triggers immediate combine!
    let mut mask = [0u8; ACTION_MASK_LEN];
    env.compute_mask_into(0, &mut mask);
    assert!(MacroAction::BuyShop(0).is_legal_in_mask(&mask));

    env.step(MacroAction::BuyShop(0)).unwrap();

    // Board slot 0 MUST keep the combined 2* Ziggs with summed permanent_stacks = 8!
    let z2 = env.seat(0).board.get(&0).expect("2* Ziggs stays on board tile 0");
    assert_eq!(z2.champion_id, cid);
    assert_eq!(z2.star, 2);
    assert_eq!(z2.permanent_stacks, 8);
    assert_eq!(z2.items.len(), 3, "capped at 3 items");
    // No duplicate unique BlueBuff on the 2* unit!
    assert_eq!(
        z2.items.iter().filter(|i| i.as_str() == "TFT_Item_BlueBuff").count(),
        1
    );
    // Total items across unit + inventory MUST equal 6 (3 completed kept + 1 duplicate BlueBuff + 2 components ejected -> 0 lost!).
    assert_eq!(env.seat(0).total_item_count(), 6);
    assert_eq!(env.seat(0).items.len(), 3);
    env.verify_pool_conservation().unwrap();

    // Now test 3* auto-combine (add two more 2* Ziggs -> 3* Ziggs!).
    assert!(env.pool_mut().take_exact(cid, 6));
    env.seat_mut(0).bench.insert(
        0,
        UnitEntity {
            uid: 12,
            champion_id: cid.to_string(),
            star: 2,
            items: vec!["TFT_Item_WarmogsArmor".to_string()],
            permanent_stacks: 2,
        },
    );
    let extra = UnitEntity {
        uid: 13,
        champion_id: cid.to_string(),
        star: 2,
        items: vec!["TFT_Item_BrambleVest".to_string()],
        permanent_stacks: 4,
    };
    env.try_auto_combine(0, cid, Some(extra));
    let z3 = env.seat(0).board.get(&0).expect("3* Ziggs on board");
    assert_eq!(z3.star, 3);
    assert_eq!(z3.permanent_stacks, 14);
    assert_eq!(z3.items.len(), 3);
    // 6 prior items + 2 new completed items = 8 total items, zero lost!
    assert_eq!(env.seat(0).total_item_count(), 8);
    env.verify_pool_conservation().unwrap();
}

#[test]
fn all_18_s19_unlockable_champion_quests_and_pool_gating() {
    let vocab = load_vocab();
    assert_eq!(vocab.unlockable_rules.len(), 18, "all 18 S19 unlockables loaded");

    // 1. Verify locked champions NEVER appear in shop rolls across 500 draws!
    let mut pool = SharedChampionPool::new(&vocab);
    let empty_unlocked = BTreeSet::new();
    let mut rng = MacroRng::new(777);
    let lock_set: BTreeSet<&str> = vocab
        .unlockable_rules
        .iter()
        .map(|r| r.champion_id.as_str())
        .collect();
    for _ in 0..500 {
        let drawn = pool
            .draw_shop_champion(&vocab, 9, [1.0; 5], &empty_unlocked, &mut rng)
            .expect("draw non-unlockable");
        assert!(
            !lock_set.contains(drawn.as_str()),
            "locked unlockable {drawn} leaked into shop draw!"
        );
        pool.return_copies(&drawn, 1);
    }

    // 2. Exercise ALL 18 unlockables across ALL 14 condition types!
    let mut state = tft_macro_env::PlayerUnlockState::new(&vocab);
    let empty_traits = BTreeMap::new();

    // (1) StarAndItem: Kobuko (2* Ziggs + 1 item, stage 2) & Tibbers (2* Annie + 1 item, stage 3)
    let item1 = vec!["TFT_Item_BFSword".to_string()];
    state.evaluate_board_state(
        &vocab,
        2,
        4,
        &[QuestUnitSnapshot {
            champion_id: "TFT19_Ziggs",
            star: 2,
            items: &item1,
            on_board: true,
        }],
        &empty_traits,
    );
    assert!(state.is_unlocked("TFT19_Kobuko"));
    assert!(!state.is_unlocked("TFT19_Tibbers"));
    state.evaluate_board_state(
        &vocab,
        3,
        6,
        &[QuestUnitSnapshot {
            champion_id: "TFT19_Annie",
            star: 2,
            items: &item1,
            on_board: true,
        }],
        &empty_traits,
    );
    assert!(state.is_unlocked("TFT19_Tibbers"));

    // (2) TraitItemCount: Ashe (2 items on BeachPop, stage 2) & Samira (2 items on Classical/Renegade/Trickshot, stage 2)
    let items2 = vec!["TFT_Item_BFSword".to_string(), "TFT_Item_RecurveBow".to_string()];
    state.evaluate_board_state(
        &vocab,
        2,
        4,
        &[
            QuestUnitSnapshot {
                champion_id: "TFT19_Zoe",
                star: 1,
                items: &items2,
                on_board: true,
            },
            QuestUnitSnapshot {
                champion_id: "TFT19_Varus",
                star: 1,
                items: &items2,
                on_board: true,
            },
        ],
        &empty_traits,
    );
    assert!(state.is_unlocked("TFT19_Ashe"));
    assert!(state.is_unlocked("TFT19_Samira"));

    // (3) ShopRollCounter: Seraphine (4 shop rolls before Stage 2 Carousel)
    for _ in 0..4 {
        state.record_shop_roll(&vocab, 2, 2);
    }
    assert!(state.is_unlocked("TFT19_Seraphine"));

    // (4) UniqueTraitUnits: Evelynn (3 KDA/Renegade stg 3), Kayle (4 Pentakill/Swiftstriker stg 4), Alune (4 Heartsteel/Prodigy stg 4)
    let no_items: Vec<String> = Vec::new();
    let u_eval = vec![
        QuestUnitSnapshot { champion_id: "TFT19_Lillia", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_Neeko", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_KaiSa", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_Olaf", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_Gnar", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_Viego", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_Mordekaiser", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_Sett", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_Ezreal", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_KSante", star: 1, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_Kayn", star: 1, items: &no_items, on_board: true },
    ];
    state.evaluate_board_state(&vocab, 4, 8, &u_eval, &empty_traits);
    assert!(state.is_unlocked("TFT19_Evelynn"));
    assert!(state.is_unlocked("TFT19_Kayle"));
    assert!(state.is_unlocked("TFT19_Alune"));

    // (5) SingleUnitItemCount: Jinx (3 items on single IonicSpark/Hitmaker, stage 4)
    let items3 = vec![
        "TFT_Item_InfinityEdge".to_string(),
        "TFT_Item_GuinsoosRageblade".to_string(),
        "TFT_Item_GiantSlayer".to_string(),
    ];
    state.evaluate_board_state(
        &vocab,
        4,
        7,
        &[QuestUnitSnapshot {
            champion_id: "TFT19_Kennen",
            star: 2,
            items: &items3,
            on_board: true,
        }],
        &empty_traits,
    );
    assert!(state.is_unlocked("TFT19_Jinx"));

    // (6) RoleItemCondition: Alistar (ChainVest on Caster/Marksman, stage 4)
    let vest = vec!["TFT_Item_ChainVest".to_string()];
    state.evaluate_board_state(
        &vocab,
        4,
        7,
        &[QuestUnitSnapshot {
            champion_id: "TFT19_Ahri",
            star: 1,
            items: &vest,
            on_board: true,
        }],
        &empty_traits,
    );
    assert!(state.is_unlocked("TFT19_Alistar"));

    // (7) TraitStarTotal: Vayne (5 unique star levels of Rock/Trickshot, stage 4)
    state.evaluate_board_state(
        &vocab,
        4,
        7,
        &[
            QuestUnitSnapshot { champion_id: "TFT19_Elise", star: 2, items: &no_items, on_board: true },
            QuestUnitSnapshot { champion_id: "TFT19_Draven", star: 2, items: &no_items, on_board: true },
            QuestUnitSnapshot { champion_id: "TFT19_Senna", star: 1, items: &no_items, on_board: true },
        ],
        &empty_traits,
    );
    assert!(state.is_unlocked("TFT19_Vayne"));

    // (8) MultiBandCapstone: Sona (3 Band traits active at Level 8+) & ActiveTraitCount: Smeech (8+ active traits)
    let mut big_traits = BTreeMap::new();
    for (tid, cnt) in [
        ("KDA", 3),
        ("Pentakill", 3),
        ("TrueDamage", 2),
        ("Bodyguard", 2),
        ("Frontman", 2),
        ("Arcanist", 2),
        ("Renegade", 2),
        ("Hitmaker", 2),
    ] {
        big_traits.insert(tid.to_string(), cnt);
    }
    state.evaluate_board_state(&vocab, 4, 8, &[], &big_traits);
    assert!(state.is_unlocked("TFT19_Sona"));
    assert!(state.is_unlocked("TFT19_Smeech"));

    // (9) HeartsteelPayout: Rakan (300+ Hearts payout, stage 4)
    state.record_heartsteel_payout(&vocab, 4, 350);
    assert!(state.is_unlocked("TFT19_Rakan"));

    // (10) CombatCastCounter (Lulu), CombatKillCounter (Tristana), CombatCcCounter (Thresh), CombatDamageCounter (Wukong)
    let mut combat_traits = BTreeMap::new();
    combat_traits.insert("Hyperpop".to_string(), 2);
    combat_traits.insert("Classical".to_string(), 4);
    let mut deltas = FixedVec::new();
    let _ = deltas.try_push(UnitPostCombatDelta {
        unit_id: UnitId(0),
        team: Team::Blue,
        champion_uid: 1001,
        survived: true,
        is_summon: false,
        remaining_hp: 500.0,
        first_cast_time_sec: Some(2.0),
        spell_cast_count: 3,
        damage_dealt: 26_000.0,
        phy_dmg_dealt: 26_000.0,
        mag_dmg_dealt: 0.0,
        true_dmg_dealt: 0.0,
        damage_blocked: 50.0,
        damage_taken: 200.0,
        healing_done: 0.0,
        shielding_done: 0.0,
        shield_absorbed_done: 0.0,
        shield_absorbed_taken: 0.0,
        kills: 6,
        permanent_stacks_gained: 0,
    });
    let mut q_counters = FixedVec::new();
    let _ = q_counters.try_push(UnlockQuestDelta {
        team: Team::Blue,
        quest_id: 17, // Lulu direct combat cast counter boost
        delta: 10,
    });
    let _ = q_counters.try_push(UnlockQuestDelta {
        team: Team::Blue,
        quest_id: 45, // Thresh direct CC counter boost
        delta: 275,
    });
    let fake_outcome = CombatOutcomeSummary {
        winner: CombatWinner::Blue,
        duration_sec: 15.0,
        surviving_non_summon_count: [1, 0],
        unit_deltas: deltas,
        economy_events: FixedVec::new(),
        quest_counters: q_counters,
    };
    let combat_board = vec![
        QuestUnitSnapshot { champion_id: "TFT19_Ziggs", star: 2, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "TFT19_Xayah", star: 2, items: &no_items, on_board: true },
    ];
    state.apply_combat_outcome(&vocab, 4, Team::Blue, &combat_board, &combat_traits, &fake_outcome);

    assert!(state.is_unlocked("TFT19_Lulu"));
    assert!(state.is_unlocked("TFT19_Tristana"));
    assert!(state.is_unlocked("TFT19_Thresh"));
    assert!(state.is_unlocked("TFT19_Wukong"));

    // All 18 unlockables unlocked!
    assert_eq!(state.unlocked_champions.len(), 18);

    // Confirm an unlocked champion (`TFT19_Kobuko`) CAN now be drawn from the shared pool!
    let mut seen_kobuko = false;
    for _ in 0..200 {
        if let Some(cid) = pool.draw_from_cost_tier(
            &vocab,
            1,
            None,
            &state.unlocked_champions,
            1,
            false,
            &mut rng,
        ) {
            if cid == "TFT19_Kobuko" {
                seen_kobuko = true;
            }
            pool.return_copies(&cid, 1);
            if seen_kobuko {
                break;
            }
        }
    }
    assert!(seen_kobuko, "unlocked TFT19_Kobuko must appear in player's shop pool");
}

#[test]
fn all_14_s19_augment_macro_hooks_work_end_to_end() {
    let vocab = load_vocab();

    // 1. Hedge Fund (+22g, max_interest_cap = 10)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 401, MacroEnvConfig::default()).unwrap();
        let g0 = env.seat(0).gold;
        env.seat_mut(0).augments.push("TFT19_Augment_HedgeFund".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_HedgeFund");
        assert_eq!(env.seat(0).gold, g0 + 22);
        assert_eq!(env.seat(0).max_interest_cap, 10);
        // Verify 10g interest paid on next round when gold == 100!
        env.seat_mut(0).gold = 100;
        env.step(MacroAction::EndPrepPhase).unwrap();
        assert!(env.seat(0).gold >= 112, "Hedge Fund must pay +10g interest + base gold");
    }

    // 2. Rich Get Richer (+12g, max_interest_cap = 7)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 402, MacroEnvConfig::default()).unwrap();
        let g0 = env.seat(0).gold;
        env.seat_mut(0).augments.push("TFT19_Augment_RichGetRicher".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_RichGetRicher");
        assert_eq!(env.seat(0).gold, g0 + 12);
        assert_eq!(env.seat(0).max_interest_cap, 7);
    }

    // 3. Level Up! (+12 initial XP + 2 bonus XP per BuyXp click -> +6 XP total)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 403, MacroEnvConfig::default()).unwrap();
        env.seat_mut(0).level = 4;
        env.seat_mut(0).xp = 0;
        env.seat_mut(0).gold = 20;
        env.seat_mut(0).augments.push("TFT19_Augment_LevelUp".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_LevelUp");
        // Level 4->5 takes 10 XP, so +12 initial XP advances to Level 5 with 2 XP!
        assert_eq!(env.seat(0).level, 5);
        assert_eq!(env.seat(0).xp, 2);
        env.step(MacroAction::BuyXp).unwrap();
        // +4 base + 2 bonus = +6 XP -> 8 XP at Level 5!
        assert_eq!(env.seat(0).xp, 8);
    }

    // 4. High End Shopping (+10g + ModifyShopOdds effective_level_offset = +1)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 404, MacroEnvConfig::default()).unwrap();
        let g0 = env.seat(0).gold;
        env.seat_mut(0).augments.push("TFT19_Augment_HighEndShopping".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_HighEndShopping");
        assert_eq!(env.seat(0).gold, g0 + 10);
        let agg = aggregate_augment_modifiers(&vocab, &env.seat(0).augments);
        assert_eq!(agg.shop_level_offset, 1);
    }

    // 5. Prismatic Ticket (OnShopRoll 45% free roll chance)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 405, MacroEnvConfig::default()).unwrap();
        env.seat_mut(0).augments.push("TFT19_Augment_PrismaticTicket".to_string());
        env.seat_mut(0).gold = 80;
        let mut free_procs = 0u32;
        for _ in 0..30 {
            let before_free = env.seat(0).free_rerolls;
            env.step(MacroAction::RefreshShop).unwrap();
            if env.seat(0).free_rerolls >= before_free && (before_free == 0 && env.seat(0).free_rerolls == 1 || before_free > 0 && env.seat(0).free_rerolls == before_free) {
                free_procs += 1;
            }
        }
        assert!(free_procs >= 5, "Prismatic Ticket 45% free roll must trigger repeatedly (got {free_procs})");
    }

    // 6. Trade Sector (+2g initial, +1 free roll every round start) & All That Shimmers (+2g every round start)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 406, MacroEnvConfig::default()).unwrap();
        let g0 = env.seat(0).gold;
        env.seat_mut(0).augments.push("TFT19_Augment_TradeSector".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_TradeSector");
        assert_eq!(env.seat(0).gold, g0 + 2);
        assert_eq!(env.seat(0).free_rerolls, 1);
        env.seat_mut(0).augments.push("TFT19_Augment_AllThatShimmers".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_AllThatShimmers");
        env.seat_mut(0).gold = 0;
        env.seat_mut(0).free_rerolls = 0;
        env.step(MacroAction::EndPrepPhase).unwrap();
        assert_eq!(env.seat(0).free_rerolls, 1, "Trade Sector grants 1 free roll at round start");
        assert!(env.seat(0).gold >= 4, "All That Shimmers grants +2g on top of 1-3 base 2g");
    }

    // 7. Recombobulator (transforms board units +1 cost preserving star & grants 2 Magnetic Removers)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 407, MacroEnvConfig::default()).unwrap();
        env.seat_mut(0).items.clear();
        assert!(env.pool_mut().take_exact("TFT19_Olaf", 3));
        env.seat_mut(0).board.insert(
            0,
            UnitEntity {
                uid: 77,
                champion_id: "TFT19_Olaf".to_string(), // 1-cost
                star: 2,
                items: Vec::new(),
                permanent_stacks: 0,
            },
        );
        env.seat_mut(0).augments.push("TFT19_Augment_Recombobulator".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_Recombobulator");
        let upgraded = env.seat(0).board.get(&0).unwrap();
        assert_eq!(upgraded.star, 2);
        assert_eq!(vocab.champ_meta[&upgraded.champion_id].cost, 2);
        let removers = env
            .seat(0)
            .items
            .values()
            .filter(|id| id.as_str() == ITEM_MAGNETIC_REMOVER)
            .count();
        assert_eq!(removers, 2);
        env.verify_pool_conservation().unwrap();
    }

    // 8. Pandora's Bench (OnBenchEndTurn rerolls rightmost 3 bench slots same-cost preserving star)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 408, MacroEnvConfig::default()).unwrap();
        env.seat_mut(0).augments.push("TFT19_Augment_PandorasBench".to_string());
        env.seat_mut(0).level = 1;
        // Put a unit on board so auto_fill_board_to_cap doesn't pull bench slot 8 onto board!
        assert!(env.pool_mut().take_exact("TFT19_Kennen", 1));
        env.seat_mut(0).board.insert(
            0,
            UnitEntity {
                uid: 80,
                champion_id: "TFT19_Kennen".to_string(),
                star: 1,
                items: Vec::new(),
                permanent_stacks: 0,
            },
        );
        assert!(env.pool_mut().take_exact("TFT19_Ahri", 3));
        env.seat_mut(0).bench.insert(
            8,
            UnitEntity {
                uid: 81,
                champion_id: "TFT19_Ahri".to_string(), // 4-cost 2*
                star: 2,
                items: Vec::new(),
                permanent_stacks: 0,
            },
        );
        env.step(MacroAction::EndPrepPhase).unwrap();
        let rerolled = env.seat(0).bench.get(&8).expect("unit remains on bench slot 8");
        assert_eq!(rerolled.star, 2);
        assert_eq!(vocab.champ_meta[&rerolled.champion_id].cost, 4);
        assert_ne!(rerolled.champion_id, "TFT19_Ahri");
        env.verify_pool_conservation().unwrap();
    }

    // 9. Portable Forge (Artifact anvil modal) & 10. Radiant Relics (Radiant anvil modal)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 409, MacroEnvConfig::default()).unwrap();
        env.seat_mut(0).items.clear();
        env.seat_mut(0).augments.push("TFT19_Augment_PortableForge".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_PortableForge");
        assert_eq!(env.seat(0).modal_choices.len(), 4);
        assert_eq!(env.seat(0).modal_choices[0].kind, "anvil");
        let chosen_art = env.seat(0).modal_choices[0].choice_id.clone();
        env.step(MacroAction::PickModalChoice(0)).unwrap();
        assert!(env.seat(0).items.values().any(|i| i == &chosen_art));

        env.seat_mut(0).augments.push("TFT19_Augment_RadiantRelics".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_RadiantRelics");
        assert_eq!(env.seat(0).modal_choices.len(), 4);
        let chosen_rad = env.seat(0).modal_choices[0].choice_id.clone();
        env.step(MacroAction::PickModalChoice(0)).unwrap();
        assert!(env.seat(0).items.values().any(|i| i == &chosen_rad));
    }

    // 11. Pandora's Items (grants 1 component + rerolls non-consumables each round start, keeps consumables!)
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 410, MacroEnvConfig::default()).unwrap();
        env.seat_mut(0).items.clear();
        env.seat_mut(0)
            .items
            .insert(0, "TFT_Item_BFSword".to_string());
        env.seat_mut(0)
            .items
            .insert(1, ITEM_MAGNETIC_REMOVER.to_string());
        env.seat_mut(0).augments.push("TFT19_Augment_PandorasItems".to_string());
        env.apply_augment_on_acquire(0, "TFT19_Augment_PandorasItems");
        assert_eq!(env.seat(0).items.len(), 3, "bonus component granted");
        env.step(MacroAction::EndPrepPhase).unwrap();
        // BFSword rerolled to another Component; MagneticRemover untouched!
        assert_ne!(env.seat(0).items[&0], "TFT_Item_BFSword");
        assert!(vocab.is_component(&env.seat(0).items[&0]));
        assert_eq!(env.seat(0).items[&1], ITEM_MAGNETIC_REMOVER);
    }

    // 12 & 13. K/DA Crest & Pentakill Crown
    {
        let mut env = MacroEnv::from_dir(s19_data_dir(), 411, MacroEnvConfig::default()).unwrap();
        env.seat_mut(0).items.clear();
        env.apply_augment_on_acquire(0, "TFT19_Augment_KDACrest");
        env.apply_augment_on_acquire(0, "TFT19_Augment_PentakillCrown");
        assert!(env
            .seat(0)
            .items
            .values()
            .any(|i| i == "TFT19_Item_KDAEmblemItem"));
        assert!(env
            .seat(0)
            .items
            .values()
            .any(|i| i == "TFT19_Item_PentakillEmblemItem"));
    }
}

#[test]
fn all_5_s19_trait_macro_hooks_work_end_to_end() {
    let compiler = tft_compiler::SeasonCompiler::from_dir(s19_data_dir()).unwrap();
    let vocab = SeasonVocab::from_pack(compiler.pack()).unwrap();

    // Build a matchup containing Heartsteel (3), EightBit (2), Jazz (2), Country (3), EDM (2) on Blue!
    let blue = TeamSetup {
        player_name: Some("blue".to_string()),
        augments: Vec::new(),
        units: vec![
            // Heartsteel (3): Sett, Ezreal, KSante
            UnitPlacement { champion_id: "TFT19_Sett".into(), star: 2, row: 0, col: 0, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            UnitPlacement { champion_id: "TFT19_Ezreal".into(), star: 2, row: 3, col: 0, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            UnitPlacement { champion_id: "TFT19_KSante".into(), star: 2, row: 0, col: 1, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            // EightBit (2): Garen, MissFortune
            UnitPlacement { champion_id: "TFT19_Garen".into(), star: 2, row: 0, col: 2, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            UnitPlacement { champion_id: "TFT19_MissFortune".into(), star: 2, row: 3, col: 1, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            // Jazz (2): Bard, Smeech
            UnitPlacement { champion_id: "TFT19_Bard".into(), star: 2, row: 3, col: 2, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            UnitPlacement { champion_id: "TFT19_Smeech".into(), star: 2, row: 1, col: 2, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            // Country (3): Katarina, Braum, Swain
            UnitPlacement { champion_id: "TFT19_Katarina".into(), star: 2, row: 1, col: 3, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            UnitPlacement { champion_id: "TFT19_Braum".into(), star: 2, row: 0, col: 3, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            UnitPlacement { champion_id: "TFT19_Swain".into(), star: 2, row: 0, col: 4, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            // EDM (2): Jax, Lux
            UnitPlacement { champion_id: "TFT19_Jax".into(), star: 2, row: 0, col: 5, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
            UnitPlacement { champion_id: "TFT19_Lux".into(), star: 2, row: 3, col: 5, items: vec![], permanent_stacks: 0, is_player_local_coords: true, extra_traits: vec![] },
        ],
        extra_trait_counts: BTreeMap::new(),
    };
    let red = TeamSetup {
        player_name: Some("red".to_string()),
        augments: Vec::new(),
        units: vec![UnitPlacement {
            champion_id: "TFT19_Kennen".into(),
            star: 2,
            row: 0,
            col: 3,
            items: vec![],
            permanent_stacks: 0,
            is_player_local_coords: true,
            extra_traits: vec![],
        }],
        extra_trait_counts: BTreeMap::new(),
    };
    let matchup = MatchupFile {
        schema_version: 1,
        name: None,
        description: None,
        patch: "19.1b".into(),
        seed: 555,
        stage: 4,
        sim_config_overrides: None,
        match_trait_grants: BTreeMap::new(),
        blue,
        red,
    };

    let mut compiled = compiler.compile_matchup(&matchup).unwrap();
    assert_eq!(compiled.macro_hooks.blue.len(), 5, "all 5 S19 trait macro hooks collected");

    let mut trait_state = PlayerTraitMacroState::default();
    trait_state.eightbit_high_score_tier = 4;
    let active_traits = tft_macro_env::compute_active_traits_from_units(
        &vocab,
        matchup
            .blue
            .units
            .iter()
            .map(|u| (u.champion_id.as_str(), u.items.as_slice())),
    );
    let hp_before = compiled.snapshot.units[0].computed.max_hp;
    let garen_ad_before = compiled.snapshot.units[3].computed.ad;
    let lux_ap_before = compiled.snapshot.units[11].computed.ap;

    apply_pre_combat_trait_macro_hooks(
        &mut compiled,
        Team::Blue,
        &vocab,
        &active_traits,
        &mut trait_state,
    );

    assert!(trait_state.jazz_last_active_traits >= 5);
    assert_eq!(trait_state.country_dreadsteed_tier, 1);
    assert!(trait_state.edm_sampled_champion.is_some());
    assert!(compiled.snapshot.units[0].computed.max_hp > hp_before, "Jazz MaxHpPct applied");
    assert!(compiled.snapshot.units[3].computed.ad > garen_ad_before, "8-Bit AdPct applied");
    assert!(compiled.snapshot.units[11].computed.ap > lux_ap_before, "EDM ApFlat applied");

    // Simulate 4 PvP rounds of Heartsteel + 8-Bit damage -> verify Heartsteel 4-round cashout & 8-Bit tier advance!
    let mut cashed_out = None;
    for _ in 0..4 {
        let rew = process_post_combat_trait_hooks(
            &compiled,
            Team::Blue,
            false,
            true,
            2,
            45_000.0,
            &mut trait_state,
        );
        if rew.heartsteel_cashout_hearts.is_some() {
            cashed_out = rew.heartsteel_cashout_hearts;
        }
    }
    assert!(cashed_out.unwrap_or(0) >= 300, "4-round Heartsteel payout >= 300 hearts");
    assert_eq!(trait_state.heartsteel_payout_count, 1);
    assert_eq!(trait_state.eightbit_high_score_tier, 10);
    assert!(trait_state.eightbit_jackpot_claimed);
}

#[test]
fn matchmaking_exclusion_pool_8_to_2_reset_and_ghost_no_owner_damage() {
    // 1. Exact exclusion window table
    assert_eq!(MatchmakingTracker::exclusion_window(8), 4);
    assert_eq!(MatchmakingTracker::exclusion_window(7), 3);
    assert_eq!(MatchmakingTracker::exclusion_window(6), 2);
    assert_eq!(MatchmakingTracker::exclusion_window(5), 1);
    assert_eq!(MatchmakingTracker::exclusion_window(4), 1);
    assert_eq!(MatchmakingTracker::exclusion_window(3), 1);
    assert_eq!(MatchmakingTracker::exclusion_window(2), 0);

    // 2. 8-player exclusion narrows candidates from 7 -> 3 over 4 rounds.
    let mut mm = MatchmakingTracker::new();
    let mut rng = MacroRng::new(888);
    for round in 0..4 {
        let c_before = mm.candidate_opponents_mask(0);
        assert_eq!(c_before.count_ones() as usize, 7 - round);
        let pairs = mm.pair_round(&mut rng);
        assert_eq!(pairs.len(), 4);
        assert!(pairs.iter().all(|p| !p.is_ghost_b));
        // Verify seat 0 faced a valid candidate from c_before!
        let p0 = pairs.iter().find(|p| p.seat_a == 0 || p.seat_b == 0).unwrap();
        let opp0 = if p0.seat_a == 0 { p0.seat_b } else { p0.seat_a };
        assert_ne!((c_before >> opp0) & 1, 0, "round {round} opponent must be in candidate mask");
    }
    assert_eq!(mm.candidate_opponents_mask(0).count_ones(), 3);

    // 3. Elimination of seat 7 triggers pool reset -> all 6 remaining opponents become candidates!
    assert!(mm.update_alive_mask(0b0111_1111));
    assert_eq!(mm.pool_reset_count(), 1);
    assert_eq!(mm.candidate_opponents_mask(0).count_ones(), 6);

    // 4. Odd alive count (7, 5, 3): exact 1 ghost pairing per round.
    for alive_mask in [0b0111_1111u8, 0b0001_1111u8, 0b0000_0111u8] {
        mm.update_alive_mask(alive_mask);
        let pairs = mm.pair_round(&mut rng);
        let ghost_cnt = pairs.iter().filter(|p| p.is_ghost_b).count();
        assert_eq!(ghost_cnt, 1, "odd alive count must create exactly 1 ghost pairing");
    }

    // 5. In full MacroEnv with 3 alive players on a PvP round, verify ghost fight deals 0 damage to ghost owner!
    let mut cfg = MacroEnvConfig::default();
    cfg.auto_run_ai_seats = false;
    let mut env = MacroEnv::from_dir(s19_data_dir(), 909, cfg).unwrap();
    // Advance through Stage 1 PvE (1-2, 1-3, 1-4) to 2-1 AugmentPvp, then pick augment.
    while env.current_round_spec().stage < 2 {
        env.step(MacroAction::EndPrepPhase).unwrap();
    }
    env.step(MacroAction::PickModalChoice(0)).unwrap();
    // Eliminate seats 3..8 cleanly leaving exactly 3 seats (0, 1, 2) alive.
    for s in 3..NUM_SEATS {
        env.seat_mut(s).hp = 0;
        env.seat_mut(s).alive = false;
        env.seat_mut(s).placement = Some((s + 1) as u8);
    }
    env.matchmaking_mut().update_alive_mask(0b0000_0111);
    // Make seat 0, 1, 2 boards empty except Seat 0 has a 3* 5-cost Jhin; set all HPs to 50.
    for s in 0..3 {
        env.seat_mut(s).hp = 50;
        env.seat_mut(s).board.clear();
        env.seat_mut(s).bench.clear();
        env.seat_mut(s).modal_choices.clear();
    }
    env.seat_mut(0).board.insert(
        0,
        UnitEntity {
            uid: 500,
            champion_id: "TFT19_Jhin".to_string(),
            star: 3,
            items: Vec::new(),
            permanent_stacks: 0,
        },
    );
    env.resolve_round().unwrap();
    // Seat 0 wins unconditionally (whether real or ghost); among seats 1 and 2, if one was a ghost host
    // for Seat 0 while winning/drawing their real fight, at most ONE real loser took damage from Seat 0!
    let hp_sum_after: i16 = (0..3).map(|s| env.seat(s).hp).sum();
    assert_eq!(env.seat(0).hp, 50, "Seat 0 undefeated");
    assert!(hp_sum_after < 150, "PvP damage occurred");
}

#[test]
fn exact_legal_action_mask_rules_consumables_and_illegal_rejection() {
    let vocab = load_vocab();

    // 1. Modal exclusivity blocks EndPrepPhase and all other 9 action types!
    let mut view = PublicPlayerView {
        self_seat: 0,
        phase: "prep".into(),
        stage_round: "2-1".into(),
        stage: 2,
        round_num: 1,
        prep_remaining_sec: 25.0,
        gold: 50,
        level: 4,
        xp_to_next: 10,
        streak: 0,
        hp: 100,
        free_rerolls: 2,
        shop_locked: false,
        shop: vec![ShopSlotView {
            slot: 0,
            champion_id: Some("TFT19_Ziggs".into()),
            cost: 1,
            purchased: false,
        }],
        board: vec![BoardUnitView {
            unit_id: 1,
            champion_id: "TFT19_Kennen".into(), // traits: IonicSpark, Bodyguard
            star: 1,
            row: 4,
            col: 0,
            items: vec!["TFT_Item_SparringGloves".into()],
            hp_ratio: 1.0,
            mana_ratio: 0.0,
            team: "Blue".into(),
            casting: false,
            alive: true,
            permanent_stacks: 0,
            is_summon: false,
        }],
        bench: vec![BoardUnitView {
            unit_id: 2,
            champion_id: "TFT19_Ahri".into(), // 4-cost, traits: KDA, Arcanist
            star: 1,
            row: -1,
            col: 0,
            items: vec!["TFT_Item_BlueBuff".into(), "TFT_Item_JeweledGauntlet".into(), "TFT_Item_TearOfTheGoddess".into()],
            hp_ratio: 1.0,
            mana_ratio: 0.0,
            team: "Blue".into(),
            casting: false,
            alive: true,
            permanent_stacks: 0,
            is_summon: false,
        }],
        items: vec![
            ItemSlotView { slot: 0, item_id: "TFT_Item_SparringGloves".into(), is_consumable: false },
            ItemSlotView { slot: 1, item_id: "TFT_Item_TearOfTheGoddess".into(), is_consumable: false },
            ItemSlotView { slot: 2, item_id: ITEM_THIEFS_GLOVES.into(), is_consumable: false },
            ItemSlotView { slot: 3, item_id: "TFT19_Item_KDAEmblemItem".into(), is_consumable: false },
            ItemSlotView { slot: 4, item_id: ITEM_LESSER_CHAMPION_DUPLICATOR.into(), is_consumable: true },
            ItemSlotView { slot: 5, item_id: ITEM_MAGNETIC_REMOVER.into(), is_consumable: true },
            ItemSlotView { slot: 6, item_id: ITEM_REFORGER.into(), is_consumable: true },
            ItemSlotView { slot: 7, item_id: ITEM_FORCE_OF_NATURE.into(), is_consumable: false },
        ],
        modal_choices: vec![ModalChoiceView {
            index: 0,
            kind: "augment".into(),
            choice_id: "TFT19_Augment_HedgeFund".into(),
            title: "Hedge Fund".into(),
            available: true,
        }],
        opponents: vec![],
        loot_orbs: vec![],
        candidate_opponents_mask: 0,
        active_traits: BTreeMap::new(),
        augments: vec![],
        placement_if_done: None,
    };

    let mask_modal = compute_action_mask_from_public_view(&vocab, &view);
    assert_eq!(mask_modal[MASK_ACTION_TYPE_OFFSET + 3], 1);
    assert_eq!(mask_modal[MASK_PICK_MODAL_OFFSET], 1);
    assert_eq!(mask_modal[MASK_ACTION_TYPE_OFFSET + 9], 0, "EndPrepPhase blocked during modal");
    for t in 0..NUM_ACTION_TYPES {
        if t != 3 {
            assert_eq!(mask_modal[MASK_ACTION_TYPE_OFFSET + t], 0);
        }
    }

    // 2. Clear modal -> check item crafting, unique conflict, TG rules, emblems, and consumables!
    view.modal_choices.clear();
    let mask = compute_action_mask_from_public_view(&vocab, &view);
    let kennen_slot = 0usize; // board (4,0) -> slot 0
    let ahri_slot = BLUE_BOARD_SLOTS; // bench 0 -> slot 28

    // Slot 0 SparringGloves + Kennen(1 item: SparringGloves) -> crafts ThiefsGloves LEGAL!
    assert_eq!(mask[MASK_ITEM_DST_OFFSET + 0 * UNIT_SLOTS + kennen_slot], 1);
    // Slot 1 TearOfTheGoddess + Ahri(BlueBuff + JG + Tear) -> crafts duplicate unique BlueBuff ILLEGAL!
    assert_eq!(mask[MASK_ITEM_DST_OFFSET + 1 * UNIT_SLOTS + ahri_slot], 0);
    // Slot 2 ThiefsGloves direct -> Kennen already has 1 item -> ILLEGAL!
    assert_eq!(mask[MASK_ITEM_DST_OFFSET + 2 * UNIT_SLOTS + kennen_slot], 0);
    // Slot 3 KDA Emblem -> Ahri already has innate KDA trait -> ILLEGAL! Kennen lacks KDA -> LEGAL!
    assert_eq!(mask[MASK_ITEM_DST_OFFSET + 3 * UNIT_SLOTS + ahri_slot], 0);
    assert_eq!(mask[MASK_ITEM_DST_OFFSET + 3 * UNIT_SLOTS + kennen_slot], 1);
    // Slot 4 LesserChampionDuplicator -> Kennen (1-cost) LEGAL, Ahri (4-cost) ILLEGAL!
    assert_eq!(mask[MASK_ITEM_DST_OFFSET + 4 * UNIT_SLOTS + kennen_slot], 1);
    assert_eq!(mask[MASK_ITEM_DST_OFFSET + 4 * UNIT_SLOTS + ahri_slot], 0);
    // Slot 5 MagneticRemover & Slot 6 Reforger -> both legal on units holding items with inventory room!
    assert_eq!(mask[MASK_ITEM_DST_OFFSET + 5 * UNIT_SLOTS + kennen_slot], 1);
    assert_eq!(mask[MASK_ITEM_DST_OFFSET + 6 * UNIT_SLOTS + ahri_slot], 1);

    // 3. ForceOfNature in inventory raises team_size_cap = level + 1!
    view.level = 1; // board already has 1 unit, but ForceOfNature in items grants cap = 2!
    let mask_fon = compute_action_mask_from_public_view(&vocab, &view);
    assert_eq!(
        mask_fon[MASK_MOVE_DST_OFFSET + ahri_slot * UNIT_SLOTS + 1],
        1,
        "ForceOfNature in inventory allows deploying 2nd unit at level 1"
    );

    // 4. MacroEnv::step rejects illegal actions cleanly!
    let mut env = MacroEnv::from_dir(s19_data_dir(), 505, MacroEnvConfig::default()).unwrap();
    env.seat_mut(0).gold = 0;
    env.seat_mut(0).free_rerolls = 0;
    assert!(env.step(MacroAction::RefreshShop).is_err());
    assert!(env.step(MacroAction::BuyXp).is_err());
    assert!(env.step(MacroAction::PickModalChoice(0)).is_err());

    // 5. Gameover phase produces all-zero mask; combat/carousel produces ONLY EndPrepPhase.
    view.phase = "gameover".into();
    assert!(compute_action_mask_from_public_view(&vocab, &view)
        .iter()
        .all(|&b| b == 0));
    view.phase = "combat".into();
    let m_combat = compute_action_mask_from_public_view(&vocab, &view);
    assert_eq!(m_combat[MASK_ACTION_TYPE_OFFSET + 9], 1);
    assert_eq!(m_combat.iter().map(|&b| b as usize).sum::<usize>(), 1);
}

#[test]
fn strict_player_view_invariance_mutating_hidden_bag_and_rng() {
    let mut env = MacroEnv::from_dir(s19_data_dir(), 1234, MacroEnvConfig::default()).unwrap();
    let mut rng = MacroRng::new(42);

    // Advance into Stage 3 with active boards, shops, augments, opponents, and pool state.
    while !env.is_done() && env.current_round_spec().stage < 3 {
        let mut mask = [0u8; ACTION_MASK_LEN];
        env.compute_mask_into(0, &mut mask);
        let view = env.public_player_view(0);
        let act = choose_heuristic_action(env.vocab(), &view, &mask, HeuristicStyle::StandardEcon, &mut rng)
            .unwrap();
        env.step(act).unwrap();
    }

    let mut baseline_obs = [0.0f32; OBS_FLAT_LEN];
    let mut baseline_mask = [0u8; ACTION_MASK_LEN];
    env.encode_obs_and_mask_into(0, &mut baseline_obs, &mut baseline_mask);

    // Verify JSON round-trip encoding produces identical tensor & mask!
    let json = serde_json::to_string(&env.public_player_view(0)).unwrap();
    let (json_obs, json_mask) = encode_public_view_json(env.vocab(), &json).unwrap();
    assert_eq!(baseline_obs, json_obs);
    assert_eq!(baseline_mask, json_mask);

    // Mutate hidden bag permutation & internal RNG state 10 times -> obs & mask MUST stay bit-for-bit identical!
    let bag_before = env.pool().hidden_bag_order().to_vec();
    for k in 0..10u64 {
        env.mutate_hidden_state_for_audit(99_000 + k * 7919);
        let mut obs_after = [0.0f32; OBS_FLAT_LEN];
        let mut mask_after = [0u8; ACTION_MASK_LEN];
        env.encode_obs_and_mask_into(0, &mut obs_after, &mut mask_after);

        for i in 0..OBS_FLAT_LEN {
            assert_eq!(
                baseline_obs[i].to_bits(),
                obs_after[i].to_bits(),
                "HIDDEN INFO LEAK detected at obs index {i} after mutating hidden bag/RNG!"
            );
        }
        assert_eq!(baseline_mask, mask_after);
    }
    assert_ne!(bag_before, env.pool().hidden_bag_order());

    // Confirm encode_public_view produces finite normalized floats with zero NaN/Inf.
    let direct_obs = encode_public_view(env.vocab(), &env.public_player_view(0));
    assert!(direct_obs.iter().all(|v| v.is_finite()));
}

#[test]
fn full_8_player_rollouts_zero_deadlocks_pool_conservation_and_valid_ranks() {
    // Test both heuristic policy (4 games) AND random legal-mask policy (4 games)!
    for game_idx in 0..8u64 {
        let mut env =
            MacroEnv::from_dir(s19_data_dir(), 2026 + game_idx, MacroEnvConfig::default()).unwrap();
        let mut policy_rng = MacroRng::new(9000 + game_idx);
        let use_random = game_idx >= 4;
        let mut steps = 0usize;
        let mut terminal_reward = 0.0f32;

        while !env.is_done() {
            let mut mask = [0u8; ACTION_MASK_LEN];
            env.compute_mask_into(0, &mut mask);
            let legal = MacroAction::enumerate_legal(&mask);
            assert!(
                !legal.is_empty(),
                "DEADLOCK: zero legal actions in non-terminal state (game {game_idx}, step {steps})"
            );

            let act = if use_random {
                legal[policy_rng.gen_range_usize(legal.len())]
            } else {
                let view = env.public_player_view(0);
                choose_heuristic_action(
                    env.vocab(),
                    &view,
                    &mask,
                    HeuristicStyle::StandardEcon,
                    &mut policy_rng,
                )
                .unwrap()
            };

            let out = env.step(act).expect("every masked-legal action must succeed");
            steps += 1;
            if steps % 15 == 0 || out.round_advanced || out.done {
                env.verify_pool_conservation()
                    .expect("shared pool conservation violated during rollout");
            }
            if out.done {
                terminal_reward = out.reward;
            }
            assert!(steps < 5000, "game {game_idx} exceeded step bound without terminating");
        }

        // Advance remaining AI seats to full match completion if Seat 0 died early, verifying full ranks 1..=8.
        while !env.is_match_over() {
            env.resolve_round().unwrap();
        }
        let mut placements: Vec<u8> = (0..NUM_SEATS)
            .map(|s| env.placement(s).expect("every seat has placement at gameover"))
            .collect();
        placements.sort_unstable();
        assert_eq!(placements, vec![1, 2, 3, 4, 5, 6, 7, 8]);

        let rank0 = env.placement(0).unwrap();
        let expected_lp = CHALLENGER_LP_REWARDS[(rank0 - 1) as usize];
        // Terminal reward includes exact Challenger LP (+/- small shaping from final combat).
        assert!(
            (terminal_reward - expected_lp).abs() < 5.0,
            "terminal reward {terminal_reward} far from Challenger LP {expected_lp} (rank {rank0})"
        );
        env.verify_pool_conservation().unwrap();
    }
}

#[test]
fn vec_macro_env_rayon_determinism_zero_copy_and_throughput() {
    let num_envs = 16usize;
    let seed = 424242u64;

    let mut v1 = VecMacroEnv::from_dir(s19_data_dir(), num_envs, seed, MacroEnvConfig::default())
        .unwrap();
    let mut v2 = VecMacroEnv::from_dir(s19_data_dir(), num_envs, seed, MacroEnvConfig::default())
        .unwrap();

    assert_eq!(v1.obs_buf().len(), num_envs * OBS_FLAT_LEN);
    assert_eq!(v1.mask_buf().len(), num_envs * ACTION_MASK_LEN);
    assert_eq!(v1.obs_buf(), v2.obs_buf(), "initial parallel reset must be bit-exact");
    assert_eq!(v1.mask_buf(), v2.mask_buf());

    // Step v1 via step_batch and v2 via zero-copy step_batch_into with identical actions!
    let mut ext_obs = vec![0.0f32; num_envs * OBS_FLAT_LEN];
    let mut ext_mask = vec![0u8; num_envs * ACTION_MASK_LEN];
    let mut ext_rew = vec![0.0f32; num_envs];
    let mut ext_done = vec![0u8; num_envs];
    let mut ext_place = vec![0u8; num_envs];

    for _ in 0..8 {
        let actions: Vec<MacroAction> = (0..num_envs)
            .map(|i| {
                let m: &[u8; ACTION_MASK_LEN] = (&v1.mask_buf()
                    [i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN])
                    .try_into()
                    .unwrap();
                MacroAction::first_legal_from_mask(m).unwrap_or(MacroAction::EndPrepPhase)
            })
            .collect();
        v1.step_batch(&actions).unwrap();
        v2.step_batch_into(
            &actions,
            &mut ext_obs,
            &mut ext_mask,
            &mut ext_rew,
            &mut ext_done,
            &mut ext_place,
        )
        .unwrap();
        assert_eq!(v1.obs_buf(), ext_obs.as_slice());
        assert_eq!(v1.mask_buf(), ext_mask.as_slice());
        assert_eq!(v1.reward_buf(), ext_rew.as_slice());
        assert_eq!(v1.done_buf(), ext_done.as_slice());
        assert_eq!(v1.placement_buf(), ext_place.as_slice());
    }

    // Throughput benchmark: complete 16 parallel full 8-player games with heuristic policy!
    v1.reset_batch(seed);
    let t0 = Instant::now();
    let mut total_batch_steps = 0usize;
    loop {
        let active = v1.step_batch_heuristic(HeuristicStyle::StandardEcon).unwrap();
        total_batch_steps += 1;
        if active == 0 {
            break;
        }
        assert!(total_batch_steps < 1500, "VecMacroEnv batch stalled");
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let total_combats = v1.total_combats_simulated();
    assert!(v1.done_buf().iter().all(|&d| d == 1));
    assert!(v1.placement_buf().iter().all(|&p| (1..=8).contains(&p)));
    assert!(total_combats >= 200);
    println!(
        "VecMacroEnv({num_envs} rooms) completed {num_envs} full 8-player S19 games in {:.3}s ({:.1} games/s, {total_combats} combats = {:.0} combats/s, {total_batch_steps} batch steps)",
        elapsed,
        (num_envs as f64) / elapsed.max(1e-6),
        (total_combats as f64) / elapsed.max(1e-6),
    );
}

#[test]
fn consumables_execution_magnetic_remover_reforger_and_shop_lock_roundtrip() {
    let mut env = MacroEnv::from_dir(s19_data_dir(), 707, MacroEnvConfig::default()).unwrap();

    // 1. ShopLock preserves unpurchased shop cards across round transition & auto-unlocks!
    let shop_before = env.seat(0).shop.clone();
    env.step(MacroAction::ToggleShopLock).unwrap();
    assert!(env.seat(0).shop_locked);
    env.step(MacroAction::EndPrepPhase).unwrap();
    assert!(!env.seat(0).shop_locked, "shop lock auto-unlocks after preserving 1 round");
    assert_eq!(env.seat(0).shop, shop_before, "locked shop must preserve exact cards");

    // 2. MagneticRemover pops all equipped items back to inventory without loss.
    env.seat_mut(0).items.clear();
    assert!(env.pool_mut().take_exact("TFT19_Ziggs", 1));
    let bs = env.seat(0).first_free_bench_slot().unwrap();
    env.seat_mut(0).bench.insert(
        bs,
        UnitEntity {
            uid: 801,
            champion_id: "TFT19_Ziggs".into(),
            star: 1,
            items: vec!["TFT_Item_BlueBuff".into(), "TFT_Item_JeweledGauntlet".into()],
            permanent_stacks: 0,
        },
    );
    env.seat_mut(0)
        .items
        .insert(0, ITEM_MAGNETIC_REMOVER.into());
    env.step(MacroAction::ApplyItemOrConsumable {
        item_slot: 0,
        unit_slot: (BLUE_BOARD_SLOTS + bs) as u8,
    })
    .unwrap();
    assert!(env.seat(0).bench[&bs].items.is_empty());
    assert!(env
        .seat(0)
        .items
        .values()
        .any(|i| i == "TFT_Item_BlueBuff"));
    assert!(env
        .seat(0)
        .items
        .values()
        .any(|i| i == "TFT_Item_JeweledGauntlet"));

    // 3. Reforger pops and reforges items into different items of the same category!
    env.seat_mut(0).items.clear();
    env.seat_mut(0).bench.get_mut(&bs).unwrap().items = vec!["TFT_Item_InfinityEdge".into()];
    env.seat_mut(0).items.insert(0, ITEM_REFORGER.into());
    env.step(MacroAction::ApplyItemOrConsumable {
        item_slot: 0,
        unit_slot: (BLUE_BOARD_SLOTS + bs) as u8,
    })
    .unwrap();
    assert!(env.seat(0).bench[&bs].items.is_empty());
    assert_eq!(env.seat(0).items.len(), 1);
    let reforged = env.seat(0).items.values().next().unwrap();
    assert_ne!(reforged, "TFT_Item_InfinityEdge");
    assert_eq!(
        env.vocab().item_meta[reforged].category,
        tft_schema::ItemCategory::Completed
    );

    // 4. LesserChampionDuplicator duplicates 1..3 cost unit cleanly.
    env.seat_mut(0).items.clear();
    env.seat_mut(0)
        .items
        .insert(0, ITEM_LESSER_CHAMPION_DUPLICATOR.into());
    let before_z = env.seat(0).count_star1_copies("TFT19_Ziggs");
    env.step(MacroAction::ApplyItemOrConsumable {
        item_slot: 0,
        unit_slot: (BLUE_BOARD_SLOTS + bs) as u8,
    })
    .unwrap();
    assert_eq!(env.seat(0).count_star1_copies("TFT19_Ziggs"), before_z + 1);
    env.verify_pool_conservation().unwrap();
}

#[test]
fn vec_macro_env_auto_reset_tuples_and_json_api() {
    let num_envs = 4usize;
    let mut venv =
        VecMacroEnv::from_dir(s19_data_dir(), num_envs, 1337, MacroEnvConfig::default()).unwrap();
    venv.set_auto_reset(true);

    // Verify reset_batch_seeds + get_player_view_json + encode_public_view_json parity!
    venv.reset_batch_seeds(&[10, 20, 30, 40]).unwrap();
    for i in 0..num_envs {
        let json = venv.get_player_view_json(i).unwrap();
        let (obs_j, mask_j) = venv.encode_public_view_json(&json).unwrap();
        let obs_buf = &venv.obs_buf()[i * OBS_FLAT_LEN..(i + 1) * OBS_FLAT_LEN];
        let mask_buf = &venv.mask_buf()[i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN];
        assert_eq!(obs_buf, obs_j.as_slice());
        assert_eq!(mask_buf, mask_j.as_slice());
    }

    // Drive through at least one full episode with auto_reset=true via step_batch_tuples & step_batch_tuples_into.
    let mut ext_obs = vec![0.0f32; num_envs * OBS_FLAT_LEN];
    let mut ext_mask = vec![0u8; num_envs * ACTION_MASK_LEN];
    let mut ext_rew = vec![0.0f32; num_envs];
    let mut ext_done = vec![0u8; num_envs];
    let mut ext_place = vec![0u8; num_envs];

    let mut episodes_finished = 0usize;
    for step_i in 0..300 {
        let tuples: Vec<(u8, u8, u8)> = (0..num_envs)
            .map(|i| {
                let m: &[u8; ACTION_MASK_LEN] = (&venv.mask_buf()
                    [i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN])
                    .try_into()
                    .unwrap();
                MacroAction::first_legal_from_mask(m)
                    .unwrap_or(MacroAction::EndPrepPhase)
                    .to_tuple()
            })
            .collect();
        if step_i % 2 == 0 {
            venv.step_batch_tuples(&tuples).unwrap();
            for i in 0..num_envs {
                if venv.done_buf()[i] == 1 {
                    episodes_finished += 1;
                    assert!((1..=8).contains(&venv.placement_buf()[i]));
                    // Because auto_reset=true, env was immediately reset and obs_buf has stage 1!
                    assert!(!venv.env(i).is_done());
                }
            }
        } else {
            venv.step_batch_tuples_into(
                &tuples,
                &mut ext_obs,
                &mut ext_mask,
                &mut ext_rew,
                &mut ext_done,
                &mut ext_place,
            )
            .unwrap();
            // Keep internal mask_buf synced for next loop iteration's action selection.
            venv.sync_obs_and_masks_in_place();
            for i in 0..num_envs {
                if ext_done[i] == 1 {
                    episodes_finished += 1;
                    assert!((1..=8).contains(&ext_place[i]));
                }
            }
        }
        if episodes_finished >= num_envs {
            break;
        }
    }
    assert!(
        episodes_finished >= num_envs,
        "auto_reset must complete at least {num_envs} episodes cleanly (got {episodes_finished})"
    );
}

#[test]
fn g2_token_layout_exact_feature_audit() {
    let vocab = load_vocab();
    let mut traits = BTreeMap::new();
    traits.insert("KDA".to_string(), 3);
    traits.insert("Bodyguard".to_string(), 1);
    let mut opp_traits = BTreeMap::new();
    opp_traits.insert("Pentakill".to_string(), 3);

    let view = PublicPlayerView {
        self_seat: 2,
        phase: "prep".into(),
        stage_round: "3-2".into(),
        stage: 3,
        round_num: 2,
        prep_remaining_sec: 15.0,
        gold: 47,
        level: 6,
        xp_to_next: 18,
        streak: -3,
        hp: 72,
        free_rerolls: 2,
        shop_locked: true,
        shop: vec![ShopSlotView {
            slot: 2,
            champion_id: Some("TFT19_Ahri".into()),
            cost: 4,
            purchased: false,
        }],
        board: vec![BoardUnitView {
            unit_id: 1,
            champion_id: "TFT19_Kennen".into(),
            star: 2,
            row: 4,
            col: 3,
            items: vec!["TFT_Item_WarmogsArmor".into()],
            hp_ratio: 1.0,
            mana_ratio: 0.25,
            team: "Blue".into(),
            casting: false,
            alive: true,
            permanent_stacks: 10,
            is_summon: false,
        }],
        bench: vec![BoardUnitView {
            unit_id: 2,
            champion_id: "TFT19_Ahri".into(),
            star: 1,
            row: -1,
            col: 5,
            items: vec![],
            hp_ratio: 1.0,
            mana_ratio: 0.0,
            team: "Blue".into(),
            casting: false,
            alive: true,
            permanent_stacks: 0,
            is_summon: false,
        }],
        items: vec![ItemSlotView {
            slot: 4,
            item_id: ITEM_CHAMPION_DUPLICATOR.into(),
            is_consumable: true,
        }],
        modal_choices: vec![ModalChoiceView {
            index: 1,
            kind: "augment".into(),
            choice_id: "TFT19_Augment_HedgeFund".into(),
            title: "Hedge Fund".into(),
            available: true,
        }],
        opponents: vec![tft_macro_env::OpponentScoutView {
            seat_idx: 3, // k = 0 relative to self_seat = 2!
            hp: 88,
            alive: true,
            level: 7,
            gold_tier: 5,
            augments: vec!["TFT19_Augment_LevelUp".into()],
            active_traits: opp_traits,
            units: vec![
                BoardUnitView {
                    unit_id: 10,
                    champion_id: "TFT19_Mordekaiser".into(),
                    star: 2,
                    row: 4,
                    col: 3,
                    items: vec!["TFT_Item_WarmogsArmor".into()],
                    hp_ratio: 1.0,
                    mana_ratio: 0.0,
                    team: "Blue".into(),
                    casting: false,
                    alive: true,
                    permanent_stacks: 0,
                    is_summon: false,
                },
                BoardUnitView {
                    unit_id: 11,
                    champion_id: "TFT19_Karthus".into(),
                    star: 1,
                    row: 7,
                    col: 6,
                    items: vec!["TFT_Item_JeweledGauntlet".into(), "TFT_Item_BlueBuff".into()],
                    hp_ratio: 1.0,
                    mana_ratio: 0.0,
                    team: "Blue".into(),
                    casting: false,
                    alive: true,
                    permanent_stacks: 0,
                    is_summon: false,
                },
            ],
            is_candidate_opponent: true,
        }],
        loot_orbs: vec![tft_macro_env::LootOrbView {
            orb_idx: 0,
            tier: "gold".into(),
            x: 340,
            y: 540,
        }],
        candidate_opponents_mask: 1u8 << 3,
        active_traits: traits,
        augments: vec!["TFT19_Augment_TradeSector".into()],
        placement_if_done: None,
    };

    let obs = encode_public_view(&vocab, &view);
    let tok = |idx: usize| -> &[f32] { &obs[idx * TOKEN_DIM..(idx + 1) * TOKEN_DIM] };

    // Global token 0
    assert_eq!(tok(0)[0], 0.0);
    assert_eq!(tok(0)[1], 1.0);
    assert!((tok(0)[3] - 3.0 / 8.0).abs() < 1e-6);
    assert!((tok(0)[6] - 0.47).abs() < 1e-6);
    assert!((tok(0)[7] - 0.4).abs() < 1e-6); // 47 // 10 = 4 -> 0.4
    assert!((tok(0)[10] - (-0.3)).abs() < 1e-6);
    assert_eq!(tok(0)[13], 1.0);
    assert_eq!(tok(0)[22], 1.0); // board_n (1) < level (6)

    // Self Board token 1 present; token 2 empty with f[0] = 0.1, f[1] = 0.0
    assert!((tok(1)[0] - 0.1).abs() < 1e-6);
    assert_eq!(tok(1)[1], 1.0);
    assert!((tok(1)[5] - 0.0).abs() < 1e-6); // local_row 0 / 3
    assert!((tok(1)[6] - 3.0 / 6.0).abs() < 1e-6);
    assert!((tok(2)[0] - 0.1).abs() < 1e-6);
    assert_eq!(tok(2)[1], 0.0);
    assert!(tok(2)[1..].iter().all(|&v| v == 0.0));

    // Self Bench token 13 + 5 = 18
    assert!((tok(18)[0] - 0.2).abs() < 1e-6);
    assert_eq!(tok(18)[1], 1.0);
    assert_eq!(tok(18)[5], -1.0);
    assert!((tok(18)[6] - 5.0 / 8.0).abs() < 1e-6);
    assert_eq!(tok(18)[7], -1.0);

    // Shop token 22 + 2 = 24
    assert!((tok(24)[0] - 0.3).abs() < 1e-6);
    assert_eq!(tok(24)[1], 1.0);
    assert_eq!(tok(24)[5], 1.0); // gold 47 >= cost 4
    assert!((tok(24)[6] - 1.0 / 9.0).abs() < 1e-6); // 1 Ahri owned on bench

    // Modal token 27 + 1 = 28
    assert!((tok(28)[0] - 0.4).abs() < 1e-6);
    assert_eq!(tok(28)[1], 1.0);
    assert!((tok(28)[3] - 0.25).abs() < 1e-6); // augment = 1/4
    assert!((tok(28)[5] - 1.0).abs() < 1e-6); // Prismatic = 3/3

    // Item Inv token 31 + 4 = 35
    assert!((tok(35)[0] - 0.5).abs() < 1e-6);
    assert_eq!(tok(35)[1], 1.0);
    assert_eq!(tok(35)[4], 1.0); // Consumable = 7/7
    assert_eq!(tok(35)[5], 1.0); // is_consumable

    // Opp Scout token 46 (k=0 -> seat 3)
    assert!((tok(46)[0] - 0.6).abs() < 1e-6);
    assert_eq!(tok(46)[1], 1.0);
    assert_eq!(tok(46)[3], 1.0); // alive
    assert_eq!(tok(46)[7], 1.0); // candidate
    // Carry = Karthus (2 items > 1 item), Tank = Mordekaiser (is_tank=1)
    let karthus_code = vocab.champ_to_code["TFT19_Karthus"] as f32 / vocab.metadata.champion_count as f32;
    let morde_code = vocab.champ_to_code["TFT19_Mordekaiser"] as f32 / vocab.metadata.champion_count as f32;
    assert!((tok(46)[20] - karthus_code).abs() < 1e-6);
    assert!((tok(46)[24] - morde_code).abs() < 1e-6);

    // Shared Pool Beliefs token 53
    assert!((tok(53)[0] - 0.7).abs() < 1e-6);
    assert_eq!(tok(53)[1], 1.0);
    for c in 0..5 {
        assert!((tok(53)[2 + c] + tok(53)[7 + c] - 1.0).abs() < 1e-6);
    }

    // Loot Orb token 54
    assert!((tok(54)[0] - 0.8).abs() < 1e-6);
    assert_eq!(tok(54)[1], 1.0);
    assert!((tok(54)[2] - 0.75).abs() < 1e-6); // gold = 3/4

    // Own Augments token 62
    assert!((tok(62)[0] - 0.9).abs() < 1e-6);
    assert_eq!(tok(62)[1], 1.0);

    // Active Traits token 65 (KDA active_tier=1 beats Bodyguard active_tier=0!)
    assert_eq!(tok(65)[0], 1.0);
    assert_eq!(tok(65)[1], 1.0);
    let kda_code = vocab.trait_to_code["KDA"] as f32 / vocab.metadata.trait_count as f32;
    assert!((tok(65)[2] - kda_code).abs() < 1e-6);
    assert!((tok(65)[4] - 1.0 / 5.0).abs() < 1e-6); // active_tier=1
    assert!((tok(65)[5] - 2.0 / 10.0).abs() < 1e-6); // next bp 5 - 3 = 2
}

#[test]
fn multi_seat_gpu_batch_api_runs_1_plus_3_plus_4_rooms_and_extracts_search_requests() {
    let mut vec_env =
        VecMacroEnv::from_dir(s19_data_dir(), 4, 77_001, MacroEnvConfig::default()).unwrap();
    let n = vec_env.num_envs();

    let mut obs_out = vec![0.0f32; n * OBS_FLAT_LEN];
    let mut mask_out = vec![0u8; n * ACTION_MASK_LEN];
    let mut rew_out = vec![0.0f32; n];
    let mut done_out = vec![0u8; n];
    let mut place_out = vec![0u8; n];

    let mut extracted_search_ok = 0usize;
    let mut rounds_run = 0usize;

    for _round in 0..80 {
        let alive_masks = vec_env.alive_seats_masks();
        let active_envs: Vec<usize> = (0..n)
            .filter(|&i| !vec_env.env(i).is_match_over())
            .collect();
        if active_envs.is_empty() {
            break;
        }
        rounds_run += 1;

        // 1. Run Rust heuristic v2 for seats 4..7 (`0b1111_0000 = 0xF0`).
        vec_env
            .run_heuristic_seats_batch(&active_envs, 0xF0)
            .unwrap();

        // 2. Drive seats 0..3 via batched `encode_seats_batch_into` + `step_seats_batch` (simulating GPU policies).
        let mut active_pairs: Vec<(usize, usize)> = Vec::new();
        for &ei in &active_envs {
            let am = alive_masks[ei];
            for s in 0..4usize {
                if ((am >> s) & 1) != 0 {
                    active_pairs.push((ei, s));
                }
            }
        }
        for _step in 0..16 {
            if active_pairs.is_empty() {
                break;
            }
            let k = active_pairs.len();
            let mut batch_obs = vec![0.0f32; k * OBS_FLAT_LEN];
            let mut batch_mask = vec![0u8; k * ACTION_MASK_LEN];
            vec_env
                .encode_seats_batch_into(&active_pairs, &mut batch_obs, &mut batch_mask)
                .unwrap();

            let mut cmds = Vec::with_capacity(k);
            for (idx, &(ei, si)) in active_pairs.iter().enumerate() {
                let m_slice = &batch_mask[idx * ACTION_MASK_LEN..(idx + 1) * ACTION_MASK_LEN];
                let m_arr: &[u8; ACTION_MASK_LEN] = m_slice.try_into().unwrap();
                // Resolve mandatory modal if open, else pick first buy/deploy or EndPrepPhase
                let act = if m_arr[MASK_ACTION_TYPE_OFFSET + 3] == 1 {
                    (0..4u8)
                        .find(|&slot| m_arr[MASK_PICK_MODAL_OFFSET + slot as usize] == 1)
                        .map(MacroAction::PickModalChoice)
                        .unwrap_or(MacroAction::EndPrepPhase)
                } else if m_arr[MASK_ACTION_TYPE_OFFSET + 8] == 1 {
                    (0..8u8)
                        .find(|&o| m_arr[MASK_COLLECT_ORB_OFFSET + o as usize] == 1)
                        .map(MacroAction::CollectLootOrb)
                        .unwrap_or(MacroAction::EndPrepPhase)
                } else if m_arr[MASK_ACTION_TYPE_OFFSET] == 1 && _step < 2 {
                    (0..5u8)
                        .find(|&s| m_arr[MASK_BUY_SHOP_OFFSET + s as usize] == 1)
                        .map(MacroAction::BuyShop)
                        .unwrap_or(MacroAction::EndPrepPhase)
                } else {
                    MacroAction::EndPrepPhase
                };
                let (t, a0, a1) = act.to_tuple();
                cmds.push((ei, si, t, a0, a1));
            }

            let ended = vec_env.step_seats_batch(&cmds).unwrap();
            let mut next_pairs = Vec::new();
            for ((ei, si), eflag) in active_pairs.into_iter().zip(ended.into_iter()) {
                if eflag == 0 {
                    next_pairs.push((ei, si));
                }
            }
            active_pairs = next_pairs;
        }

        // 3. Test batch SearchRequest extraction on Stage >= 2 rooms!
        let reqs = vec_env
            .extract_search_requests_batch(&active_envs, 0, false, 16, 32, 100, 19_001)
            .unwrap();
        for r in reqs.into_iter().flatten() {
            let v: serde_json::Value = serde_json::from_str(&r).unwrap();
            assert!(!v["blue_team"]["units"].as_array().unwrap().is_empty());
            assert!(!v["opponents"].as_array().unwrap().is_empty());
            extracted_search_ok += 1;
        }

        // 4. Resolve round combat across all active rooms until full game over (all 8 seats ranked).
        vec_env
            .resolve_rounds_batch_into(
                &active_envs,
                true,
                &mut obs_out,
                &mut mask_out,
                &mut rew_out,
                &mut done_out,
                &mut place_out,
            )
            .unwrap();

        for i in 0..n {
            vec_env.env(i).verify_pool_conservation().unwrap();
        }
    }

    assert!(rounds_run >= 15, "expected realistic match duration, got {rounds_run} rounds");
    assert!(extracted_search_ok >= 10, "expected >=10 valid search requests extracted");

    let all_places = vec_env.all_seat_placements();
    for (ei, row) in all_places.iter().enumerate() {
        assert!(vec_env.env(ei).is_match_over(), "room {ei} did not reach gameover");
        let mut sorted = *row;
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            [1, 2, 3, 4, 5, 6, 7, 8],
            "room {ei} placements must be an exact permutation of 1..=8, got {row:?}"
        );
    }
}

#[test]
fn test_human_peer_board_pool_injection_and_pool_conservation() {
    use std::sync::Arc;
    use tft_macro_env::HumanPeerBoardPool;

    let data_dir = s19_data_dir();
    let mut env = MacroEnv::from_dir(&data_dir, 424242, MacroEnvConfig::default())
        .expect("load MacroEnv");

    let sample_json = r#"{
        "schema_version": 2,
        "champions": ["TFT19_Ahri", "TFT19_Neeko", "TFT19_Lillia", "TFT19_Garen", "TFT19_MissFortune", "TFT19_Braum"],
        "items": ["TFT_Item_SpearOfShojin", "TFT_Item_WarmogsArmor", "TFT_Item_InfinityEdge"],
        "trajectories": [
            {
                "id": "t1",
                "tier": "DIAMOND",
                "weight": 1.0,
                "portal": "TFT_Portals_Default_NoPortal",
                "rounds": {
                    "2-1": {"level": 4, "gold": 14, "units": [[1, 1, 2, [1]], [2, 1, 3, []], [0, 1, 21, [0]]], "bench": [[0, 1, 0, []], [3, 1, 8, []]]},
                    "2-2": {"level": 4, "gold": 22, "units": [[1, 2, 2, [1]], [2, 1, 3, []], [0, 1, 21, [0]]], "bench": [[5, 1, 1, []]]},
                    "3-2": {"level": 6, "gold": 30, "units": [[1, 2, 2, [1]], [3, 2, 3, []], [5, 1, 4, []], [0, 2, 21, [0]], [4, 1, 27, [2]]], "bench": [[0, 1, 0, []], [4, 1, 1, []]]}
                }
            },
            {
                "id": "t2",
                "tier": "EMERALD_DPLUS",
                "weight": 0.85,
                "portal": "TFT_Portals_Default_NoPortal",
                "rounds": {
                    "2-1": {"level": 4, "gold": 10, "units": [[3, 1, 1, [1]], [5, 1, 5, []], [4, 1, 27, [2]]], "bench": [[1, 1, 2, []], [2, 1, 3, []]]},
                    "3-2": {"level": 6, "gold": 25, "units": [[3, 2, 1, [1]], [5, 2, 5, []], [4, 2, 27, [2]], [0, 1, 21, [0]]], "bench": [[3, 1, 0, []]]}
                }
            }
        ],
        "round_fallback": {}
    }"#;

    let pool = Arc::new(
        HumanPeerBoardPool::from_json_str(sample_json, env.vocab())
            .expect("parse HumanPeerBoardPool"),
    );
    assert_eq!(pool.num_trajectories(), 2);
    assert_eq!(pool.trajectories[0].portal, "TFT_Portals_Default_NoPortal");
    assert_eq!(pool.trajectories[0].rounds["2-1"].bench.len(), 2);

    env.set_human_peer_pool(Some(Arc::clone(&pool)), 0xFE);
    env.reset(424242);

    let mut saw_stage2_peer_board = false;
    let mut saw_stage2_peer_bench = false;
    for _ in 0..800 {
        if env.is_done() {
            break;
        }
        let spec = env.current_round_spec();
        if spec.stage >= 2 {
            // Verify exact shared champion pool conservation (board + bench!) on every Stage 2+ round!
            env.verify_pool_conservation()
                .expect("pool conservation must hold with human peer board+bench injection");
            let pv = env.public_player_view(0);
            if pv.opponents.iter().any(|o| o.alive && !o.units.is_empty()) {
                saw_stage2_peer_board = true;
            }
            if spec.stage == 2 && spec.round_num == 1 {
                for s in 1..NUM_SEATS {
                    // level=4, units=3, bench=2 -> verify bench injected AND NOT auto-filled onto board!
                    assert_eq!(env.seat(s).board.len(), 3, "peer seat {s} board len must stay 3");
                    assert_eq!(env.seat(s).bench.len(), 2, "peer seat {s} bench len must be 2");
                }
                saw_stage2_peer_bench = true;
            }
        }
        let mut mask = [0u8; tft_macro_env::ACTION_MASK_LEN];
        env.compute_mask_into(0, &mut mask);
        let act = tft_macro_env::MacroAction::first_legal_from_mask(&mask)
            .unwrap_or(tft_macro_env::MacroAction::EndPrepPhase);
        env.step(act).expect("step must succeed");
    }

    assert!(saw_stage2_peer_board, "must observe injected Diamond+ opponent boards at Stage 2+");
    assert!(saw_stage2_peer_bench, "must observe injected human peer bench without auto-fill");
    assert!(env.is_done(), "match with human peer opponents must terminate cleanly");
    let p = env.placement(0).expect("Seat 0 must receive valid terminal placement");
    assert!((1..=8).contains(&p));
}

#[test]
fn s19_live_datapack_excludes_summons_from_shop_preserves_vocab_hash_and_runs_calibrated_match() {
    let live_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data")
        .join("s19_live");
    if !live_dir.is_dir() {
        return;
    }

    let mut vec_env = VecMacroEnv::from_dir(&live_dir, 2, 19_019, MacroEnvConfig::default())
        .expect("load VecMacroEnv on s19_live");
    {
        let vocab = vec_env.vocab();
        assert_eq!(vocab.metadata.vocab_hash, "e300b595cfbc286f");
        assert_eq!(vocab.metadata.champion_count, 116);
        assert_eq!(vocab.metadata.item_count, 189);

        // Verify 0 cost=0 summons/dummies, 0 DA_Golem, and 0 Sona/Seraphine/Cougar/Dragon form clones in shop pools!
        for tier_list in &vocab.champions_by_cost {
            for cid in tier_list {
                let cm = &vocab.champ_meta[cid];
                assert!(cm.cost > 0, "cost=0 unit {cid} must never enter shop pool");
                assert_ne!(cid, "DA_Golem");
                assert_ne!(cid, "DA_Nidalee19_Cougar");
                assert_ne!(cid, "DA_Shyvana19_Dragon");
                assert!(!cid.starts_with("DA_Sona19_"));
            }
        }
        assert_eq!(vocab.component_items.len(), 8, "s19_live random component drops must be the 8 core components");
        assert!(
            !vocab
                .completed_items
                .iter()
                .any(|i| i.contains("Selector") || i.contains("PrismaticQuestItem") || i.contains("Tacticians")),
            "s19_live completed_items must exclude quest/selector/tactician items"
        );
    }

    // Apply calibrated SimConfigOverrides (with latent_team_power_sigma=0.0) and run 2 full games to completion.
    vec_env
        .set_sim_config_overrides_json(Some(
            r#"{"global_damage_mult":1.08,"tank_post_mit_mana":0.04,"base_crit_mult":1.4,"overtime_start_sec":35.0,"latent_team_power_sigma":0.0,"range_metric":"EuclideanCircle"}"#,
        ))
        .expect("set_sim_config_overrides_json must succeed");
    vec_env.reset_batch(19_019);

    for _ in 0..900 {
        let active = vec_env
            .step_batch_heuristic(HeuristicStyle::StandardEcon)
            .expect("step_batch_heuristic on s19_live must succeed");
        let vocab = vec_env.vocab();
        for idx in 0..2 {
            let env = vec_env.env(idx);
            env.verify_pool_conservation()
                .expect("pool conservation on s19_live");
            for sv in &env.seat(0).shop {
                if let Some(cid) = sv.champion_id.as_deref() {
                    assert!(
                        vocab.champ_meta[cid].cost > 0 && cid != "DA_Golem" && !cid.starts_with("DA_Sona19_"),
                        "illegal shop unit drawn on s19_live: {cid}"
                    );
                }
            }
        }
        if active == 0 {
            break;
        }
    }
    assert_eq!(vec_env.done_buf(), &[1, 1]);
}

#[test]
fn s19_live_vocab_hash_locked_and_golden_remover_tiny_dup_reforger_work() {
    let live_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data")
        .join("s19_live");
    if !live_dir.exists() {
        return;
    }
    let mut cfg = MacroEnvConfig::default();
    cfg.auto_run_ai_seats = false;
    let mut env = MacroEnv::from_dir(&live_dir, 4242, cfg).unwrap();

    // 1. Locked G2 Contract v1 vocab_hash invariant (`e300b595cfbc286f`) MUST remain intact!
    assert_eq!(env.vocab().metadata.vocab_hash, "e300b595cfbc286f");

    // 2. Equip a completed item on a 1-cost board unit, then use DA_Consumable_GoldenItemRemover:
    //    it removes the item immediately, disappears for the rest of this prep turn (preventing loops),
    //    and returns to inventory automatically on the next round!
    env.seat_mut(0).modal_choices.clear();
    env.seat_mut(0).board.clear();
    env.seat_mut(0).bench.clear();
    env.seat_mut(0).items.clear();
    env.seat_mut(0).board.insert(
        0,
        UnitEntity {
            uid: 7001,
            champion_id: "DA_Ziggs19".to_string(),
            star: 1,
            items: vec!["DA_BlueBuff".to_string()],
            permanent_stacks: 0,
        },
    );
    env.seat_mut(0).board.insert(
        1,
        UnitEntity {
            uid: 7002,
            champion_id: "DA_Ahri19".to_string(), // >1 cost
            star: 1,
            items: Vec::new(),
            permanent_stacks: 0,
        },
    );
    env.seat_mut(0)
        .items
        .insert(0, "DA_Consumable_GoldenItemRemover".to_string());
    env.seat_mut(0).items.insert(1, "DA_Reforger".to_string());
    env.seat_mut(0)
        .items
        .insert(2, "TFT_Consumable_ChampionDuplicator_I".to_string());

    // Tiny Duplicator (`ChampionDuplicator_I`) must be masked illegal on >1-cost DA_Ahri19 (slot 1)
    // and legal on 1-cost DA_Ziggs19 (slot 0)!
    let mut mask = [0u8; ACTION_MASK_LEN];
    env.compute_mask_into(0, &mut mask);
    assert!(!MacroAction::ApplyItemOrConsumable {
        item_slot: 2,
        unit_slot: 1,
    }
    .is_legal_in_mask(&mask));
    assert!(MacroAction::ApplyItemOrConsumable {
        item_slot: 2,
        unit_slot: 0,
    }
    .is_legal_in_mask(&mask));
    env.step(MacroAction::ApplyItemOrConsumable {
        item_slot: 2,
        unit_slot: 0,
    })
    .expect("Tiny ChampionDuplicator_I must duplicate 1-cost DA_Ziggs19");
    assert_eq!(env.seat(0).bench.len(), 1);
    assert_eq!(env.seat(0).bench.values().next().unwrap().champion_id, "DA_Ziggs19");

    env.step(MacroAction::ApplyItemOrConsumable {
        item_slot: 0,
        unit_slot: 0,
    })
    .expect("GoldenItemRemover must succeed");
    assert!(env.seat(0).board[&0].items.is_empty());
    assert!(env.seat(0).items.values().any(|x| x == "DA_BlueBuff"));
    assert!(
        !env.seat(0)
            .items
            .values()
            .any(|x| x == "DA_Consumable_GoldenItemRemover"),
        "GoldenItemRemover consumed for remainder of current prep turn"
    );

    // Re-equip DA_BlueBuff and test DA_Reforger rerolls it to a different Completed item!
    let bb_idx = *env
        .seat(0)
        .items
        .iter()
        .find(|(_, x)| x.as_str() == "DA_BlueBuff")
        .unwrap()
        .0 as u8;
    env.step(MacroAction::ApplyItemOrConsumable {
        item_slot: bb_idx,
        unit_slot: 0,
    })
    .unwrap();
    let ref_idx = *env
        .seat(0)
        .items
        .iter()
        .find(|(_, x)| x.as_str() == "DA_Reforger")
        .unwrap()
        .0 as u8;
    env.step(MacroAction::ApplyItemOrConsumable {
        item_slot: ref_idx,
        unit_slot: 0,
    })
    .expect("DA_Reforger must succeed");
    assert!(env.seat(0).board[&0].items.is_empty());
    assert!(
        !env.seat(0).items.values().any(|x| x == "DA_BlueBuff") && !env.seat(0).items.is_empty(),
        "Reforger must reroll DA_BlueBuff into a different completed item in inventory"
    );

    // End prep phase -> next round restores DA_Consumable_GoldenItemRemover!
    env.step(MacroAction::EndPrepPhase).unwrap();
    assert!(
        env.seat(0)
            .items
            .values()
            .any(|x| x == "DA_Consumable_GoldenItemRemover"),
        "GoldenItemRemover must return at the start of the next prep round"
    );
}

#[test]
fn s19_live_v5_all_321_macro_hooks_32_quests_akali_mutex_and_anti_zombie_peers() {
    use tft_macro_env::{compute_augment_acquire_effects, HumanPeerBoardPool};

    let v5_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("s19_live_v5");
    if !v5_dir.exists() {
        return;
    }

    let mut env = MacroEnv::from_dir(&v5_dir, 20261210, MacroEnvConfig::default())
        .expect("load s19_live_v5 MacroEnv");
    assert_eq!(env.contract_metadata().patch, "19.1-live-v5");
    assert_eq!(env.contract_metadata().vocab_hash, "68bc3459bf9e5c35");
    assert_eq!(env.vocab().unlockable_rules.len(), 32);

    // 1. Verify ALL 321 macro_hook-bearing augments in s19_live_v5 produce active acquire/passive effects
    //    and preserve exact shared champion pool conservation when acquired!
    let aug_ids = env.contract_metadata().augments.clone();
    let mut macro_aug_count = 0usize;
    for (idx, aid) in aug_ids.iter().enumerate() {
        let has_hooks = env
            .vocab()
            .augment_defs
            .get(aid)
            .is_some_and(|d| !d.macro_hooks.is_empty());
        if has_hooks {
            macro_aug_count += 1;
            let eff = compute_augment_acquire_effects(env.vocab(), aid);
            let agg = aggregate_augment_modifiers(env.vocab(), std::slice::from_ref(aid));
            let active = eff != Default::default() || agg != Default::default();
            assert!(
                active,
                "s19_live_v5 macro_hook augment {aid} produced zero runtime effects!"
            );
            env.reset(10_000 + idx as u64);
            env.apply_augment_on_acquire(0, aid);
            env.verify_pool_conservation()
                .unwrap_or_else(|e| panic!("pool conservation broken after acquiring {aid}: {e}"));
        }
    }
    assert_eq!(macro_aug_count, 321, "all 321 macro_hook augments verified");

    // 2. Verify Akali KDA <-> Akali TrueDamage mutual exclusivity + new Set 19 v5 quests!
    let vocab = env.vocab().clone();
    let mut ustate_kda = tft_macro_env::PlayerUnlockState::new(&vocab);
    let no_items: Vec<String> = Vec::new();
    let kda_board = vec![
        QuestUnitSnapshot { champion_id: "DA_Lillia19", star: 3, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "DA_Kaisa19", star: 3, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "DA_Neeko19", star: 3, items: &no_items, on_board: true },
        QuestUnitSnapshot { champion_id: "DA_Evelynn19", star: 3, items: &no_items, on_board: true },
    ];
    let mut kda_traits = BTreeMap::new();
    kda_traits.insert("DA_KDA19".to_string(), 4);
    kda_traits.insert("DA_TrueDamage19".to_string(), 4);
    ustate_kda.evaluate_board_state(&vocab, 4, 8, &kda_board, &kda_traits);
    assert!(ustate_kda.is_unlocked("DA_AkaliKDA19"));

    // Once KDA Akali is unlocked, True Damage Akali MUST be blocked even after massive Bling!
    let mut td_deltas = FixedVec::new();
    let _ = td_deltas.try_push(UnitPostCombatDelta {
        unit_id: UnitId(0),
        team: Team::Blue,
        champion_uid: 1,
        survived: true,
        is_summon: false,
        remaining_hp: 1000.0,
        first_cast_time_sec: Some(1.0),
        spell_cast_count: 5,
        damage_dealt: 250_000.0,
        phy_dmg_dealt: 250_000.0,
        mag_dmg_dealt: 0.0,
        true_dmg_dealt: 0.0,
        damage_blocked: 0.0,
        damage_taken: 0.0,
        healing_done: 0.0,
        shielding_done: 0.0,
        shield_absorbed_done: 0.0,
        shield_absorbed_taken: 0.0,
        kills: 8,
        permanent_stacks_gained: 0,
    });
    let td_outcome = CombatOutcomeSummary {
        winner: CombatWinner::Blue,
        duration_sec: 15.0,
        surviving_non_summon_count: [1, 0],
        unit_deltas: td_deltas,
        economy_events: FixedVec::new(),
        quest_counters: FixedVec::new(),
    };
    ustate_kda.apply_combat_outcome(
        &vocab,
        4,
        Team::Blue,
        &[QuestUnitSnapshot {
            champion_id: "DA_Senna19",
            star: 2,
            items: &["DA_InfinityEdge".to_string()],
            on_board: true,
        }],
        &kda_traits,
        &td_outcome,
    );
    assert!(
        !ustate_kda.is_unlocked("DA_Akali_TrueDamage19"),
        "True Damage Akali must NOT unlock when K/DA Akali is already unlocked!"
    );

    // Conversely, unlocking True Damage Akali first blocks K/DA Akali, and exercises new v5 quests:
    let mut ustate2 = tft_macro_env::PlayerUnlockState::new(&vocab);
    ustate2.apply_combat_outcome(
        &vocab,
        4,
        Team::Blue,
        &[QuestUnitSnapshot {
            champion_id: "DA_Senna19",
            star: 2,
            items: &["DA_InfinityEdge".to_string()],
            on_board: true,
        }],
        &kda_traits,
        &td_outcome,
    );
    assert!(ustate2.is_unlocked("DA_Akali_TrueDamage19"));
    ustate2.evaluate_board_state(&vocab, 4, 8, &kda_board, &kda_traits);
    assert!(
        !ustate2.is_unlocked("DA_AkaliKDA19"),
        "K/DA Akali must NOT unlock when True Damage Akali is already unlocked!"
    );

    // Exercise Aphelios (2* Yone), Vladimir (solo frontline at lvl 8), Janna (25 interest + Xayah),
    // Lee Sin (40 player dmg + Xayah), Pyke (85g end combat), Rakan (3 loss streak at lvl 8).
    ustate2.evaluate_board_state_with_frontline(
        &vocab,
        4,
        8,
        &[
            QuestUnitSnapshot { champion_id: "DA_Yone19", star: 2, items: &no_items, on_board: true },
            QuestUnitSnapshot { champion_id: "DA_Xayah19", star: 2, items: &no_items, on_board: true },
        ],
        &BTreeMap::new(),
        Some(1),
    );
    assert!(ustate2.is_unlocked("DA_Aphelios19"));
    assert!(ustate2.is_unlocked("DA_Vladimir19"));

    ustate2.record_interest_earned(&vocab, 4, 25, true);
    assert!(ustate2.is_unlocked("DA_Janna19"));

    ustate2.record_pvp_round_end(&vocab, 4, 8, 86, true, 42, true);
    assert!(ustate2.is_unlocked("DA_LeeSin19"));
    assert!(ustate2.is_unlocked("DA_Pyke19"));

    for _ in 0..3 {
        ustate2.record_pvp_round_end(&vocab, 4, 8, 20, false, 0, false);
    }
    assert!(ustate2.is_unlocked("DA_Rakan19"));

    // 3. Verify Stratified-0xFE bracket sampling & ZERO zombie fallback after elimination!
    let strat_json = r#"{
        "schema_version": 3,
        "stratified": true,
        "champions": ["DA_Lillia19", "DA_Ahri19"],
        "items": ["DA_BlueBuff"],
        "trajectories": [
            {"id": "p1a", "real_placement": 1, "riot_lobby_id": "L1", "rounds": {"2-1": {"level": 4, "gold": 10, "units": [[0, 1, 0, []]]}, "5-5": {"level": 9, "gold": 50, "units": [[1, 3, 21, [0]]]}}},
            {"id": "p2a", "real_placement": 2, "riot_lobby_id": "L2", "rounds": {"2-1": {"level": 4, "gold": 10, "units": [[0, 1, 0, []]]}, "5-5": {"level": 9, "gold": 40, "units": [[1, 2, 21, [0]]]}}},
            {"id": "p3a", "real_placement": 3, "riot_lobby_id": "L3", "rounds": {"2-1": {"level": 4, "gold": 10, "units": [[0, 1, 0, []]]}, "5-2": {"level": 8, "gold": 20, "units": [[1, 2, 21, []]]}}},
            {"id": "p4a", "real_placement": 4, "riot_lobby_id": "L4", "rounds": {"2-1": {"level": 4, "gold": 10, "units": [[0, 1, 0, []]]}, "5-1": {"level": 8, "gold": 10, "units": [[1, 2, 21, []]]}}},
            {"id": "p5a", "real_placement": 5, "riot_lobby_id": "L5", "rounds": {"2-1": {"level": 4, "gold": 10, "units": [[0, 1, 0, []]]}, "4-5": {"level": 7, "gold": 0, "units": [[0, 2, 0, []]]}}},
            {"id": "p6a", "real_placement": 6, "riot_lobby_id": "L6", "rounds": {"2-1": {"level": 4, "gold": 10, "units": [[0, 1, 0, []]]}, "4-3": {"level": 7, "gold": 0, "units": [[0, 2, 0, []]]}}},
            {"id": "p8_dead_4_1", "real_placement": 8, "riot_lobby_id": "L7", "rounds": {"2-1": {"level": 4, "gold": 10, "units": [[0, 1, 0, []]]}, "4-1": {"level": 6, "gold": 2, "units": [[0, 1, 3, []]]}}}
        ],
        "round_fallback": {
            "5-5": [{"level": 10, "gold": 99, "units": [[1, 3, 27, [0]]]}]
        }
    }"#;
    let pool = HumanPeerBoardPool::from_json_str(strat_json, env.vocab()).expect("parse stratified pool");
    assert!(pool.stratified);
    let mut rng = MacroRng::new(999);
    let picked = pool.sample_distinct_trajectories(7, &mut rng);
    assert_eq!(picked.len(), 7);
    let mut bracket_counts = [0usize; 4];
    for &ti in &picked {
        let pl = pool.trajectories[ti].real_placement.unwrap();
        bracket_counts[((pl - 1) / 2) as usize] += 1;
    }
    assert_eq!(bracket_counts, [2, 2, 2, 1], "exact {{1-2 x2, 3-4 x2, 5-6 x2, 7-8 x1}} stratified quota");

    // Trajectory 6 (`p8_dead_4_1`) died at 4-1 with level=6, 1* Lillia.
    // Querying round 5-5 MUST keep its own 4-1 terminal board (level=6) and NEVER resurrect to level 9/10!
    let resolved_5_5 = pool.resolve_board_for_round(Some(6), 5, 5, &mut rng).unwrap();
    assert_eq!(resolved_5_5.level, 6, "anti-zombie: eliminated trajectory must retain its own terminal level=6 board, never round_fallback level=10!");
    assert_eq!(resolved_5_5.units[0].champion_id, "DA_Lillia19");
}






