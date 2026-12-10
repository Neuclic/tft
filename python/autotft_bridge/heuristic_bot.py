"""Lightweight Player-View Heuristic S19 Baseline Bot (`PLAN_v3.0.md` §8, §11 M3 Item 2).

Strictly consumes ONLY `PlayerViewObservation` (zero access to `VirtualTftClient`
internals, hidden bags, or RNG seeds) and emits typed `GuiAction` primitives for
`ClosedLoopGuiFsm`, plus a `(component, champion)` priority scorer for
`CarouselReflexController`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .contracts import (
    BENCH_SLOTS,
    BLUE_TILE_OFFSET,
    BOARD_COLS,
    ApplyItemOrConsumableAction,
    BoardUnitView,
    BuyShopAction,
    BuyXpAction,
    CarouselEntityView,
    CollectLootOrbAction,
    EndPrepPhaseAction,
    GuiAction,
    ItemSlotView,
    MoveOrSwapUnitAction,
    PickModalChoiceAction,
    PlayerViewObservation,
    RefreshShopAction,
    SellSlotAction,
    ShopSlotView,
    blue_tile_id,
    tile_id_to_blue_local,
)
from .virtual_client import S19GameData, load_s19_game_data


# Role-specific item affinity tables (S19 19.1b)
_TANK_ITEMS: set[str] = {
    "TFT_Item_WarmogsArmor",
    "TFT_Item_GargoyleStoneplate",
    "TFT_Item_BrambleVest",
    "TFT_Item_DragonsClaw",
    "TFT_Item_SunfireCape",
    "TFT_Item_Crownguard",
    "TFT_Item_Redemption",
    "TFT_Item_ProtectorsVow",
    "TFT_Item_SteadfastHeart",
    "TFT_Item_Evenshroud",
    "TFT_Item_IonicSpark",
    "TFT_Item_AdaptiveHelm",
    "TFT_Item_Radiant_Crownguard",
}

_AD_CARRY_ITEMS: set[str] = {
    "TFT_Item_InfinityEdge",
    "TFT_Item_LastWhisper",
    "TFT_Item_GuinsoosRageblade",
    "TFT_Item_Deathblade",
    "TFT_Item_GiantSlayer",
    "TFT_Item_RedBuff",
    "TFT_Item_RunaansHurricane",
    "TFT_Item_Guardbreaker",
    "TFT_Item_Quicksilver",
    "TFT_Item_HandOfJustice",
    "TFT_Item_Radiant_Deathblade",
}

_AP_CARRY_ITEMS: set[str] = {
    "TFT_Item_RabadonsDeathcap",
    "TFT_Item_SpearOfShojin",
    "TFT_Item_JeweledGauntlet",
    "TFT_Item_BlueBuff",
    "TFT_Item_ArchangelsStaff",
    "TFT_Item_NashorsTooth",
    "TFT_Item_HextechGunblade",
    "TFT_Item_StatikkShiv",
    "TFT_Item_Morellonomicon",
    "TFT_Item_AdaptiveHelm",
    "TFT_Item_Radiant_RabadonsDeathcap",
    "TFT_Item_Artifact_BlightedJewel",
}

_FIGHTER_ITEMS: set[str] = {
    "TFT_Item_Bloodthirster",
    "TFT_Item_TitansResolve",
    "TFT_Item_SteraksGage",
    "TFT_Item_EdgeOfNight",
    "TFT_Item_HandOfJustice",
    "TFT_Item_Quicksilver",
    "TFT_Item_InfinityEdge",
    "TFT_Item_Artifact_DeathsDefiance",
}

_TANK_COMPONENTS: set[str] = {
    "TFT_Item_ChainVest",
    "TFT_Item_NegatronCloak",
    "TFT_Item_GiantsBelt",
}

_AD_COMPONENTS: set[str] = {
    "TFT_Item_BFSword",
    "TFT_Item_RecurveBow",
    "TFT_Item_SparringGloves",
}

_AP_COMPONENTS: set[str] = {
    "TFT_Item_NeedlesslyLargeRod",
    "TFT_Item_TearOfTheGoddess",
}

_AUGMENT_BASE_VALUE: dict[str, float] = {
    "TFT19_Augment_JeweledLotusPrismatic": 9.8,
    "TFT19_Augment_SoulAwakening": 9.5,
    "TFT19_Augment_LevelUp": 9.3,
    "TFT19_Augment_HedgeFund": 9.2,
    "TFT19_Augment_RadiantRelics": 9.1,
    "TFT19_Augment_PrismaticTicket": 8.9,
    "TFT19_Augment_PentakillCrown": 8.7,
    "TFT19_Augment_HighEndShopping": 8.6,
    "TFT19_Augment_JeweledLotus": 8.5,
    "TFT19_Augment_CyberneticImplants": 8.4,
    "TFT19_Augment_UnifiedResistance": 8.3,
    "TFT19_Augment_Harmacist": 8.2,
    "TFT19_Augment_Ascension": 8.1,
    "TFT19_Augment_PortableForge": 8.1,
    "TFT19_Augment_RichGetRicher": 8.0,
    "TFT19_Augment_TradeSector": 8.0,
    "TFT19_Augment_TheDrop": 7.9,
    "TFT19_Augment_LastStand": 7.8,
    "TFT19_Augment_CyberneticUplink": 7.8,
    "TFT19_Augment_SpiritOfRedemption": 7.7,
    "TFT19_Augment_KnowYourEnemy": 7.7,
    "TFT19_Augment_KDACrest": 7.6,
    "TFT19_Augment_AllThatShimmers": 7.5,
    "TFT19_Augment_SoloPlate": 7.2,
    "TFT19_Augment_Espresso": 7.1,
    "TFT19_Augment_PandorasItems": 6.8,
    "TFT19_Augment_PandorasBench": 6.6,
    "TFT19_Augment_Recombobulator": 6.2,
}


@dataclass(slots=True)
class PrepRoundMemory:
    stage_round: str = ""
    actions_taken: int = 0
    rolls_taken: int = 0
    failed_actions: set[str] = field(default_factory=set)
    positioned_once: bool = False


class HeuristicS19Bot:
    """Player-View-only S19 heuristic baseline policy for M3 bridge verification."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        max_actions_per_prep: int = 28,
    ) -> None:
        self.data: S19GameData = load_s19_game_data(data_dir)
        self.max_actions_per_prep = max(8, int(max_actions_per_prep))
        self._mem = PrepRoundMemory()

    def reset_game(self) -> None:
        self._mem = PrepRoundMemory()

    def notify_action_failed(self, action: GuiAction) -> None:
        """Remember an action signature that failed this prep round so we never loop on it."""
        self._mem.failed_actions.add(repr(action))

    def _is_blocked(self, action: GuiAction) -> bool:
        return repr(action) in self._mem.failed_actions

    def _sync_round(self, obs: PlayerViewObservation) -> None:
        if obs.stage_round != self._mem.stage_round:
            self._mem = PrepRoundMemory(stage_round=obs.stage_round)

    # -----------------------------------------------------------------------
    # Main Prep Decision Step (Consumes ONLY PlayerViewObservation!)
    # -----------------------------------------------------------------------

    def next_prep_action(self, obs: PlayerViewObservation) -> GuiAction:
        """Select the next `GuiAction` for Seat 0 during `phase == "prep"`.

        Returns `EndPrepPhaseAction()` when ready for Auto-Scout & combat.
        """
        self._sync_round(obs)

        if obs.phase != "prep":
            return EndPrepPhaseAction()

        # 1. Modal choices (Augments / Anvils / Encounters) always take absolute priority!
        if obs.modal_choices:
            avail = [m for m in obs.modal_choices if m.available]
            if avail:
                best = max(avail, key=lambda m: self._score_modal_choice(m.choice_id, obs))
                act = PickModalChoiceAction(index=best.index)
                if not self._is_blocked(act):
                    self._mem.actions_taken += 1
                    return act
                # Fallback to any unblocked modal choice
                for m in avail:
                    alt = PickModalChoiceAction(index=m.index)
                    if not self._is_blocked(alt):
                        self._mem.actions_taken += 1
                        return alt

        # Safety cap on actions per prep phase so we stay comfortably inside §8.1 budget
        if self._mem.actions_taken >= self.max_actions_per_prep:
            return EndPrepPhaseAction()

        # 2. Collect loot orbs first (PLAN §8.1 T=0..1.5s window)
        if obs.loot_orbs:
            for orb in obs.loot_orbs:
                act = CollectLootOrbAction(orb_idx=orb.orb_idx, x=orb.x, y=orb.y)
                if not self._is_blocked(act):
                    self._mem.actions_taken += 1
                    return act

        # 3. Buy high-priority upgrades / pairs / synergistic units from current shop
        buy_act = self._choose_shop_purchase(obs)
        if buy_act is not None and not self._is_blocked(buy_act):
            self._mem.actions_taken += 1
            return buy_act

        # 4. Level on standard curve while respecting interest economy
        xp_act = self._choose_level_up(obs)
        if xp_act is not None and not self._is_blocked(xp_act):
            self._mem.actions_taken += 1
            return xp_act

        # 5. Roll down when holding free rerolls, low HP, or strong upgrade opportunities
        roll_act = self._choose_reroll(obs)
        if roll_act is not None and not self._is_blocked(roll_act):
            self._mem.actions_taken += 1
            self._mem.rolls_taken += 1
            return roll_act

        # 6. Deploy strongest units up to team size cap / swap stronger bench onto board
        deploy_act = self._choose_deploy_or_upgrade_board(obs)
        if deploy_act is not None and not self._is_blocked(deploy_act):
            self._mem.actions_taken += 1
            return deploy_act

        # 7. Position frontline Tanks/Fighters (rows 0..1), Assassins flanking, Marksmen/Casters back (rows 2..3)
        pos_act = self._choose_positioning_swap(obs)
        if pos_act is not None and not self._is_blocked(pos_act):
            self._mem.actions_taken += 1
            return pos_act

        # 8. Craft & slam optimal items without duplicate unique items
        item_act = self._choose_item_slam(obs)
        if item_act is not None and not self._is_blocked(item_act):
            self._mem.actions_taken += 1
            return item_act

        # 9. Trim excess low-value 1* bench clutter if bench is almost full (>=7)
        sell_act = self._choose_bench_trim(obs)
        if sell_act is not None and not self._is_blocked(sell_act):
            self._mem.actions_taken += 1
            return sell_act

        return EndPrepPhaseAction()

    # -----------------------------------------------------------------------
    # Augment / Modal Scoring
    # -----------------------------------------------------------------------

    def _score_modal_choice(self, choice_id: str, obs: PlayerViewObservation) -> float:
        base = _AUGMENT_BASE_VALUE.get(choice_id, 7.0)
        adef = self.data.augments.get(choice_id)
        if adef is None:
            return base

        kind = str(adef.get("kind", "Combat"))
        # Economy augments shine on 2-1, combat augments shine on 3-2 / 4-2
        if kind == "Economy":
            base += 1.2 if obs.stage <= 2 else (-0.8 if obs.stage >= 4 else 0.0)
        elif kind == "Combat":
            base += 0.9 if obs.stage >= 3 else 0.2

        # Synergy bonuses
        if choice_id == "TFT19_Augment_KDACrest":
            base += obs.active_traits.get("KDA", 0) * 0.8
        elif choice_id == "TFT19_Augment_PentakillCrown":
            base += obs.active_traits.get("Pentakill", 0) * 0.8
        elif choice_id in ("TFT19_Augment_JeweledLotus", "TFT19_Augment_JeweledLotusPrismatic"):
            casters = sum(
                1 for u in obs.board if self.data.champions.get(u.champion_id, {}).get("role") == "Caster"
            )
            base += casters * 0.4
        elif choice_id == "TFT19_Augment_CyberneticImplants":
            itemized = sum(1 for u in obs.board if u.items)
            base += itemized * 0.35

        return base

    # -----------------------------------------------------------------------
    # Economy, Shop, Leveling & Rolling
    # -----------------------------------------------------------------------

    def _team_cap(self, obs: PlayerViewObservation) -> int:
        fon = sum(
            1
            for u in obs.board
            for iid in u.items
            if iid == "TFT_Item_ForceOfNature"
        )
        return obs.level + fon

    def _reserve_gold_target(self, obs: PlayerViewObservation) -> int:
        if obs.stage == 1:
            return 0
        if obs.hp <= 28:
            return 0
        if obs.hp <= 45:
            return 10
        if obs.stage == 2:
            return 10 if obs.gold < 20 else (obs.gold // 10) * 10
        if obs.stage == 3:
            return 20 if obs.gold < 30 else min(50, (obs.gold // 10) * 10)
        return 30 if obs.gold < 40 else min(50, (obs.gold // 10) * 10)

    def _owned_summary(
        self,
        obs: PlayerViewObservation,
    ) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        star1_counts: dict[str, int] = {}
        star2_counts: dict[str, int] = {}
        trait_counts: dict[str, int] = dict(obs.active_traits)

        for u in list(obs.board) + list(obs.bench):
            if u.star == 1:
                star1_counts[u.champion_id] = star1_counts.get(u.champion_id, 0) + 1
            elif u.star == 2:
                star2_counts[u.champion_id] = star2_counts.get(u.champion_id, 0) + 1
        return star1_counts, star2_counts, trait_counts

    def _choose_shop_purchase(self, obs: PlayerViewObservation) -> BuyShopAction | None:
        star1_counts, star2_counts, trait_counts = self._owned_summary(obs)
        bench_full = len(obs.bench) >= BENCH_SLOTS
        cap = self._team_cap(obs)
        total_units = len(obs.board) + len(obs.bench)
        need_bodies = len(obs.board) < cap or total_units < cap + 1
        reserve = self._reserve_gold_target(obs)

        # Count board frontline vs backline to balance team comp
        front_n = sum(
            1 for u in obs.board
            if self.data.champions.get(u.champion_id, {}).get("role") in ("Tank", "Fighter")
        )
        back_n = len(obs.board) - front_n

        best_slot: int | None = None
        best_score = -1e9

        for sv in obs.shop:
            if sv.purchased or not sv.champion_id:
                continue
            if obs.gold < sv.cost:
                continue
            cid = sv.champion_id
            ch = self.data.champions.get(cid)
            if ch is None:
                continue

            c1 = star1_counts.get(cid, 0)
            c2 = star2_counts.get(cid, 0)
            completes_2star = c1 >= 2
            completes_3star = c2 >= 2 and c1 >= 2

            if bench_full and not completes_2star:
                continue

            score = float(sv.cost) * 1.15
            if completes_3star:
                score += 30.0
            elif completes_2star:
                score += 18.0
            elif c1 == 1:
                score += 6.0  # building a pair

            # Trait synergy & breakpoint completion bonus
            traits = ch.get("traits", [])
            already_on_board = any(u.champion_id == cid for u in obs.board)
            for t in traits:
                cur = trait_counts.get(t, 0)
                score += cur * 1.4
                if not already_on_board:
                    bps = self.data.trait_breakpoints.get(t, [])
                    if (cur + 1) in bps:
                        score += 5.5

            # Role balance
            role = str(ch.get("role", "Fighter"))
            if role in ("Tank", "Fighter") and front_n <= back_n:
                score += 2.2
            elif role in ("Marksman", "Caster") and back_n < front_n:
                score += 2.2

            # High-cost carry preference in Stages 4+
            if obs.stage >= 4 and sv.cost >= 4:
                score += 3.5

            # Decide affordability threshold
            must_buy = completes_2star or completes_3star or need_bodies
            affordable_above_econ = (obs.gold - sv.cost >= reserve)
            # Early game (Stage 1-2) buy pairs & traits freely if we have bench room
            early_pair = (obs.stage <= 2 and c1 >= 1 and len(obs.bench) < 6)
            min_threshold = 3.0 if need_bodies else (7.5 if affordable_above_econ else 15.0)
            if early_pair:
                min_threshold = min(min_threshold, 6.0)

            if (must_buy or affordable_above_econ or early_pair) and score >= min_threshold:
                if score > best_score:
                    best_score = score
                    best_slot = sv.slot

        if best_slot is not None:
            return BuyShopAction(slot=best_slot)
        return None

    def _choose_level_up(self, obs: PlayerViewObservation) -> BuyXpAction | None:
        if obs.level >= 9 or obs.gold < 4:
            return None

        sr = obs.stage_round
        desired_lvl = obs.level
        if sr == "2-1":
            desired_lvl = 4
        elif sr in ("2-5", "2-6"):
            desired_lvl = 5
        elif sr in ("3-1", "3-2", "3-3", "3-5", "3-6"):
            desired_lvl = 6
        elif sr in ("4-1", "4-2", "4-3"):
            desired_lvl = 7
        elif sr in ("4-5", "4-6", "5-1", "5-2", "5-3"):
            desired_lvl = 8
        elif obs.stage >= 5 and obs.gold >= 54:
            desired_lvl = 9

        if obs.level >= desired_lvl:
            return None

        # Respect economy floor unless hitting key curve or low HP
        min_keep = 0 if obs.hp <= 30 else (
            0 if sr in ("2-1", "2-5") else (
                10 if sr == "3-2" else (20 if sr in ("4-1", "4-2") else 30)
            )
        )
        # Allow spending down to min_keep (or if 1 click finishes the level!)
        if obs.gold - 4 >= min_keep or (obs.xp_to_next <= 4 and obs.gold >= 4 and obs.stage >= 2):
            return BuyXpAction()
        return None

    def _choose_reroll(self, obs: PlayerViewObservation) -> RefreshShopAction | None:
        if obs.stage == 1:
            return None

        # Always spend free rerolls first
        if obs.free_rerolls > 0 and self._mem.rolls_taken < 6:
            return RefreshShopAction()

        if obs.gold < 2:
            return None

        star1_counts, _, _ = self._owned_summary(obs)
        pair_count = sum(1 for c in star1_counts.values() if c == 2)
        one_star_board = sum(1 for u in obs.board if u.star == 1)

        # Low-HP desperation rolldown to stabilize
        if obs.hp <= 32 and obs.gold >= 10 and self._mem.rolls_taken < 5:
            return RefreshShopAction()

        # Stage 4+ rolldown above 30g when board needs upgrades
        if obs.stage >= 4 and obs.level >= 7 and one_star_board >= 3 and obs.gold >= 34 and self._mem.rolls_taken < 4:
            return RefreshShopAction()

        # Healthy economy slow-roll above 50g when holding pairs
        if obs.gold >= 52 and (pair_count >= 1 or obs.level >= 8) and self._mem.rolls_taken < 3:
            return RefreshShopAction()

        return None

    # -----------------------------------------------------------------------
    # Strongest Board Deployment & Role-Aware Positioning
    # -----------------------------------------------------------------------

    def _unit_combat_value(self, unit: BoardUnitView, board_traits: dict[str, int]) -> float:
        ch = self.data.champions.get(unit.champion_id, {})
        cost = int(ch.get("cost", 1))
        star_mult = 1.0 if unit.star == 1 else (2.45 if unit.star == 2 else 5.2)
        val = (cost * 1.45 + 2.0) * star_mult
        for iid in unit.items:
            val += 1.2 if self.data.is_component(iid) else 3.2
        for t in ch.get("traits", []):
            cnt = board_traits.get(t, 0)
            bps = self.data.trait_breakpoints.get(t, [])
            if any(cnt >= bp for bp in bps):
                val += 1.8
        return val

    def _preferred_tile_for_unit(
        self,
        unit: BoardUnitView,
        occupied: set[int],
    ) -> int | None:
        role = str(self.data.champions.get(unit.champion_id, {}).get("role", "Fighter"))
        if role in ("Tank", "Fighter"):
            rows = (0, 1, 2, 3)
            cols = (3, 2, 4, 1, 5, 0, 6)
        elif role == "Assassin":
            rows = (1, 0, 2, 3)
            cols = (0, 6, 1, 5, 2, 4, 3)
        else:
            # Marksman, Caster, Specialist
            rows = (3, 2, 1, 0)
            cols = (0, 6, 1, 5, 2, 4, 3)
        for lr in rows:
            for c in cols:
                tid = blue_tile_id(lr, c)
                if tid not in occupied:
                    return tid
        return None

    def _choose_deploy_or_upgrade_board(
        self,
        obs: PlayerViewObservation,
    ) -> MoveOrSwapUnitAction | None:
        if not obs.bench:
            return None
        cap = self._team_cap(obs)
        occupied = {u.tile_id for u in obs.board if u.tile_id >= BLUE_TILE_OFFSET}

        # Case A: Open board slot -> deploy highest-value bench unit!
        if len(obs.board) < cap:
            best_b = max(
                obs.bench,
                key=lambda u: (self._unit_combat_value(u, obs.active_traits), -u.bench_slot),
            )
            dst_tile = self._preferred_tile_for_unit(best_b, occupied)
            if dst_tile is not None:
                return MoveOrSwapUnitAction("bench", best_b.bench_slot, "board", dst_tile)

        # Case B: Board at cap -> swap in clearly stronger bench unit for weakest board unit
        if obs.board:
            best_b = max(
                obs.bench,
                key=lambda u: (self._unit_combat_value(u, obs.active_traits), -u.bench_slot),
            )
            worst_on_board = min(
                obs.board,
                key=lambda u: (self._unit_combat_value(u, obs.active_traits), u.tile_id),
            )
            b_val = self._unit_combat_value(best_b, obs.active_traits)
            w_val = self._unit_combat_value(worst_on_board, obs.active_traits)
            # Require clear upgrade margin (+1.5) to prevent back-and-forth swap oscillation
            if b_val > w_val + 1.5 and worst_on_board.tile_id >= BLUE_TILE_OFFSET:
                return MoveOrSwapUnitAction(
                    "bench", best_b.bench_slot, "board", worst_on_board.tile_id
                )

        return None

    def _is_well_positioned(self, unit: BoardUnitView) -> bool:
        if unit.tile_id < BLUE_TILE_OFFSET:
            return True
        lr, lc = tile_id_to_blue_local(unit.tile_id)
        role = str(self.data.champions.get(unit.champion_id, {}).get("role", "Fighter"))
        if role in ("Tank", "Fighter"):
            return lr in (0, 1)
        if role == "Assassin":
            return lr in (0, 1) and lc in (0, 1, 5, 6)
        return lr in (2, 3)

    def _choose_positioning_swap(
        self,
        obs: PlayerViewObservation,
    ) -> MoveOrSwapUnitAction | None:
        if len(obs.board) == 0:
            return None

        occupied = {u.tile_id for u in obs.board if u.tile_id >= BLUE_TILE_OFFSET}
        for u in sorted(obs.board, key=lambda x: x.tile_id):
            if self._is_well_positioned(u):
                continue
            dst_tile = self._preferred_tile_for_unit(u, occupied)
            if dst_tile is not None and dst_tile != u.tile_id:
                lr_dst, _ = tile_id_to_blue_local(dst_tile)
                role = str(self.data.champions.get(u.champion_id, {}).get("role", "Fighter"))
                # Only move if destination actually improves role zone
                improves = (
                    (role in ("Tank", "Fighter") and lr_dst in (0, 1))
                    or (role == "Assassin" and lr_dst in (0, 1))
                    or (role not in ("Tank", "Fighter", "Assassin") and lr_dst in (2, 3))
                )
                if improves:
                    act = MoveOrSwapUnitAction("board", u.tile_id, "board", dst_tile)
                    if not self._is_blocked(act):
                        return act
        return None

    # -----------------------------------------------------------------------
    # Optimal Recipe-Driven Item Crafting & Slamming
    # -----------------------------------------------------------------------

    def _item_role_score(self, item_id: str, role: str) -> float:
        if role == "Tank":
            if item_id in _TANK_ITEMS:
                return 10.0
            if item_id in _TANK_COMPONENTS:
                return 5.0
            return 2.0
        if role == "Caster":
            if item_id in _AP_CARRY_ITEMS:
                return 10.0
            if item_id in _AP_COMPONENTS:
                return 5.0
            return 2.5
        if role == "Marksman":
            if item_id in _AD_CARRY_ITEMS:
                return 10.0
            if item_id in _AD_COMPONENTS:
                return 5.0
            return 2.5
        # Fighter / Assassin / Specialist
        if item_id in _FIGHTER_ITEMS or item_id in _AD_CARRY_ITEMS:
            return 9.5
        if item_id in _TANK_ITEMS:
            return 6.5
        if item_id in _AD_COMPONENTS or item_id in _TANK_COMPONENTS:
            return 4.5
        return 3.0

    def _can_legally_apply(self, item_id: str, unit: BoardUnitView) -> tuple[bool, str]:
        """Check legality against `items.json` recipes, 3-item cap, and unique constraint.

        Returns `(is_legal, resulting_item_id)`.
        """
        if item_id not in self.data.items:
            return (False, item_id)
        if self.data.is_component(item_id):
            for existing in unit.items:
                if self.data.is_component(existing):
                    crafted = self.data.craft_result(existing, item_id)
                    if crafted is not None:
                        if crafted in self.data.unique_items and crafted in unit.items:
                            return (False, crafted)
                        return (True, crafted)
        if len(unit.items) >= 3:
            return (False, item_id)
        if item_id in self.data.unique_items and item_id in unit.items:
            return (False, item_id)
        return (True, item_id)

    def _choose_item_slam(
        self,
        obs: PlayerViewObservation,
    ) -> ApplyItemOrConsumableAction | None:
        if not obs.items or not obs.board:
            return None

        board_units = [u for u in obs.board if u.tile_id >= BLUE_TILE_OFFSET]
        if not board_units:
            return None

        best_action: ApplyItemOrConsumableAction | None = None
        best_score = -1e9

        # Evaluate every (item_slot, board_unit) pair
        # 1. Completing a recipe on a unit holding a component gets massive priority
        # 2. Equipping completed/radiant/artifact/emblem items gets high priority
        # 3. Starting a component on a unit if another bench component crafts a great item!
        from .tensor_encoder import (
            is_full_duplicator_item,
            is_lesser_duplicator_item,
            is_reforger_item,
            is_remover_item,
            is_thiefs_gloves_item,
            is_tiny_duplicator_item,
        )

        # 0. Consumable pivots: Magnetic Remover (Stage 3-5+), Reforger (bad item), Duplicator (2*/3*)
        free_item_slots = 15 - len(obs.items)
        has_high_carry_slot = any(
            int(self.data.champions.get(u.champion_id, {}).get("cost", 1)) >= 4 and len(u.items) < 3
            for u in list(board_units) + list(obs.bench)
        )
        if (obs.stage >= 4 or (obs.stage == 3 and obs.round_num >= 5)) and has_high_carry_slot:
            for it in obs.items:
                if not is_remover_item(it.item_id):
                    continue
                for u in board_units:
                    c_u = int(self.data.champions.get(u.champion_id, {}).get("cost", 1))
                    if c_u <= 2 and u.star < 3 and u.items and (free_item_slots + 1) >= len(u.items):
                        act = ApplyItemOrConsumableAction(item_slot=it.slot, dst_kind="board", dst_idx=u.tile_id)
                        if not self._is_blocked(act):
                            return act

        for it in obs.items:
            if is_reforger_item(it.item_id):
                for u in board_units:
                    if not u.items or (free_item_slots + 1) < len(u.items):
                        continue
                    role_u = str(self.data.champions.get(u.champion_id, {}).get("role", "Fighter"))
                    if all(
                        not self.data.is_component(iid) and self._item_role_score(iid, role_u) <= 0.5
                        for iid in u.items
                    ):
                        act = ApplyItemOrConsumableAction(item_slot=it.slot, dst_kind="board", dst_idx=u.tile_id)
                        if not self._is_blocked(act):
                            return act
            elif (
                is_full_duplicator_item(it.item_id)
                or is_lesser_duplicator_item(it.item_id)
                or is_tiny_duplicator_item(it.item_id)
            ):
                star1_by_cid: dict[str, int] = {}
                for cu in list(board_units) + list(obs.bench):
                    if cu.star == 1:
                        star1_by_cid[cu.champion_id] = star1_by_cid.get(cu.champion_id, 0) + 1
                for u in board_units:
                    c_u = int(self.data.champions.get(u.champion_id, {}).get("cost", 1))
                    if is_lesser_duplicator_item(it.item_id) and c_u > 3:
                        continue
                    if is_tiny_duplicator_item(it.item_id) and c_u > 1:
                        continue
                    if star1_by_cid.get(u.champion_id, 0) >= 2 and (c_u >= 3 or not is_full_duplicator_item(it.item_id)):
                        act = ApplyItemOrConsumableAction(item_slot=it.slot, dst_kind="board", dst_idx=u.tile_id)
                        if not self._is_blocked(act):
                            return act

        inv_comps = [it for it in obs.items if self.data.is_component(it.item_id)]

        for it in obs.items:
            if it.is_consumable or it.item_id not in self.data.items:
                continue
            if any(is_thiefs_gloves_item(x) for x in [it.item_id]) and False:
                pass
            is_comp = self.data.is_component(it.item_id)

            for u in board_units:
                if any(is_thiefs_gloves_item(x) for x in u.items):
                    continue
                if is_thiefs_gloves_item(it.item_id) and u.items:
                    continue
                legal, resulting = self._can_legally_apply(it.item_id, u)
                if not legal:
                    continue
                act = ApplyItemOrConsumableAction(
                    item_slot=it.slot, dst_kind="board", dst_idx=u.tile_id
                )
                if self._is_blocked(act):
                    continue

                ch = self.data.champions.get(u.champion_id, {})
                role = str(ch.get("role", "Fighter"))
                cost = int(ch.get("cost", 1))
                holder_weight = u.star * 2.5 + cost * 0.8

                crafted_now = is_comp and (resulting != it.item_id)
                if crafted_now:
                    sc = 25.0 + self._item_role_score(resulting, role) * 2.0 + holder_weight
                elif not is_comp:
                    # Completed / Radiant / Artifact / Emblem item
                    sc = 20.0 + self._item_role_score(resulting, role) * 1.8 + holder_weight
                    # Bonus if emblem grants a trait the holder does not already have
                    granted = self.data.item_grants_trait.get(it.item_id)
                    if granted and granted not in ch.get("traits", []):
                        sc += 4.0
                else:
                    # Loose component: check if we have a second component in inventory to craft right away!
                    best_pair_sc = -1.0
                    for other in inv_comps:
                        if other.slot == it.slot:
                            continue
                        res2 = self.data.craft_result(it.item_id, other.item_id)
                        if res2 is not None and not (res2 in self.data.unique_items and res2 in u.items):
                            pair_sc = self._item_role_score(res2, role)
                            if pair_sc > best_pair_sc:
                                best_pair_sc = pair_sc
                    if best_pair_sc >= 0.0:
                        sc = 14.0 + best_pair_sc * 1.4 + holder_weight
                    elif obs.stage >= 2 or len(obs.items) >= 3:
                        # Slam lone component for early tempo
                        sc = 6.0 + self._item_role_score(it.item_id, role) + holder_weight * 0.6
                    else:
                        continue

                if sc > best_score:
                    best_score = sc
                    best_action = act

        return best_action

    # -----------------------------------------------------------------------
    # Bench Cleanup
    # -----------------------------------------------------------------------

    def _choose_bench_trim(self, obs: PlayerViewObservation) -> SellSlotAction | None:
        if len(obs.bench) < 7:
            return None
        star1_counts, _, _ = self._owned_summary(obs)
        # Sell the lowest-value non-pair 1* unit on bench
        candidates = [
            u
            for u in obs.bench
            if u.star == 1 and star1_counts.get(u.champion_id, 0) <= 1 and not u.items
        ]
        if not candidates:
            return None
        worst = min(
            candidates,
            key=lambda u: (self._unit_combat_value(u, obs.active_traits), -u.bench_slot),
        )
        return SellSlotAction(source_kind="bench", index=worst.bench_slot)

    # -----------------------------------------------------------------------
    # Carousel (Component, Champion) Priority Scorer
    # -----------------------------------------------------------------------

    def score_carousel_pair(
        self,
        item_id: str,
        champion_id: str,
        obs: PlayerViewObservation | None = None,
    ) -> float:
        """Priority score for `(item_id, champion_id)` (higher = more desirable)."""
        score = 0.0

        # 1. Item value + recipe completion synergy with current loose components
        iid = item_id
        if iid in self.data.items:
            if not self.data.is_component(iid):
                score += 12.0  # Stage 5+ completed item on carousel
            else:
                # Prefer flexible carry/tank components
                comp_base = {
                    "TFT_Item_BFSword": 6.2,
                    "TFT_Item_RecurveBow": 6.4,
                    "TFT_Item_NeedlesslyLargeRod": 6.1,
                    "TFT_Item_TearOfTheGoddess": 6.0,
                    "TFT_Item_SparringGloves": 5.8,
                    "TFT_Item_GiantsBelt": 5.5,
                    "TFT_Item_ChainVest": 5.4,
                    "TFT_Item_NegatronCloak": 5.2,
                }
                score += comp_base.get(iid, 5.0)

                if obs is not None:
                    # Bonus if this component completes a strong item with an existing loose component
                    loose = [it.item_id for it in obs.items if self.data.is_component(it.item_id)]
                    for u in obs.board:
                        for ui in u.items:
                            if self.data.is_component(ui):
                                loose.append(ui)
                    best_craft_bonus = 0.0
                    for lc in loose:
                        res = self.data.craft_result(iid, lc)
                        if res is not None:
                            if res in _AD_CARRY_ITEMS or res in _AP_CARRY_ITEMS or res in _TANK_ITEMS:
                                best_craft_bonus = max(best_craft_bonus, 4.5)
                            else:
                                best_craft_bonus = max(best_craft_bonus, 2.5)
                    score += best_craft_bonus

        # 2. Champion cost + pair/trait synergy
        ch = self.data.champions.get(champion_id)
        if ch is not None:
            score += float(ch.get("cost", 1)) * 1.4
            if obs is not None:
                owned_c1 = sum(
                    1
                    for u in list(obs.board) + list(obs.bench)
                    if u.champion_id == champion_id and u.star == 1
                )
                if owned_c1 >= 2:
                    score += 8.0
                elif owned_c1 == 1:
                    score += 2.5
                for t in ch.get("traits", []):
                    score += obs.active_traits.get(t, 0) * 0.7

        return score

    def score_carousel_entity(
        self,
        entity: CarouselEntityView,
        obs: PlayerViewObservation | None = None,
    ) -> float:
        """Priority score for a `CarouselEntityView` (higher = more desirable)."""
        return self.score_carousel_pair(entity.item_id, entity.champion_id, obs)

    def make_carousel_scorer(
        self,
        obs: PlayerViewObservation | None = None,
    ) -> Callable[[str, str], float]:
        """Return `(item_id, champion_id) -> float` scorer for `CarouselReflexController`."""
        return lambda item_id, champion_id: self.score_carousel_pair(item_id, champion_id, obs)
