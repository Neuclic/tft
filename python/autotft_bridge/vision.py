"""Pure-pixel 1080p anchored visual parser (`FrameBuffer -> PlayerViewObservation`).

Strictly reads `frame.rgb_bytes` at canonical `layout_1080p` ROIs using direct
byte indexing (no per-pixel PIL copies, no internal client state access). Targets
`<15ms` full-frame parse time in pure Python (typically `~1-2.5ms`).
"""

from __future__ import annotations

import math
import time
from typing import Iterable

from .contracts import (
    BENCH_SLOTS,
    BOARD_COLS,
    BOARD_TILES,
    ITEM_SLOTS,
    MODAL_SLOTS,
    NUM_SEATS,
    SHOP_SLOTS,
    BoardUnitView,
    CarouselEntityView,
    CombatFrameObservation,
    FrameBuffer,
    IconClassifierProtocol,
    ItemSlotView,
    LootOrbView,
    ModalChoiceView,
    ModalKind,
    OpponentScoutView,
    OrbTier,
    PhaseName,
    PlayerViewObservation,
    Rect,
    ShopSlotView,
    WinnerName,
    tile_id_to_rc,
)
from .layout_1080p import (
    BENCH_SLOT_RECTS,
    BOARD_HEX_RECTS,
    CANDIDATE_BIT_RECTS,
    CAROUSEL_ARENA_RECT,
    CAROUSEL_CENTER_X,
    CAROUSEL_CENTER_Y,
    CAROUSEL_RING_SAMPLE_XY,
    CODE_TO_MODAL_KIND,
    COMBAT_HP_SUMMARY_RECT,
    COMBAT_STATUS_RECT,
    FONT_MASK35_ITEMS,
    FONT_MASK35_TO_CHAR,
    FREE_REROLLS_RECT,
    GOLD_RECT,
    HUD_ANCHOR_SPECS,
    ITEM_SLOT_RECTS,
    LEVEL_RECT,
    LOOT_ORB_ANCHORS,
    MODAL_ACTIVE_MARKER_RECT,
    MODAL_BANNER_RGB,
    MODAL_CHOICE_RECTS,
    ORB_TIER_COLORS,
    OWN_AUGMENT_RECTS,
    PHASE_BANNER_RECT,
    PLACEMENT_BANNER_RECT,
    PLAYER_HP_RECT,
    PLAYER_RAIL_RECTS,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    SHOP_CARD_RECTS,
    SHOP_LOCK_INDICATOR_RECT,
    STAGE_ROUND_RECT,
    STREAK_RECT,
    TIMER_RECT,
    TRAIT_ROW_RECTS,
    VIEWED_SEAT_RECT,
    XP_TO_NEXT_RECT,
    S19Registry,
    decode_id_patch_from_bytes,
    get_default_registry,
    unpack_unit_meta,
)

_VALID_PHASES: set[str] = {"prep", "combat", "carousel", "gameover"}
_ORB_TIER_ITEMS: tuple[tuple[OrbTier, tuple[int, int, int]], ...] = tuple(ORB_TIER_COLORS.items())


def read_5x7_text(
    rgb_bytes: bytes | bytearray | memoryview,
    width: int,
    x: int,
    y: int,
    max_chars: int,
    scale: int = 2,
    lum_threshold: int = 330,
) -> str:
    """Fast pure-Python OCR for crisp 5x7 pixel-bitmap HUD text."""
    stride = width * 3
    advance = 6 * scale
    half = scale >> 1
    out: list[str] = []
    consec_spaces = 0

    for i in range(max_chars):
        gx = x + i * advance + half
        mask = 0
        for r in range(7):
            row_off = (y + r * scale + half) * stride
            row_shift = r * 5
            for c in range(5):
                off = row_off + (gx + c * scale) * 3
                if rgb_bytes[off] + rgb_bytes[off + 1] + rgb_bytes[off + 2] > lum_threshold:
                    mask |= 1 << (row_shift + (4 - c))
        ch = FONT_MASK35_TO_CHAR.get(mask)
        if ch is None:
            # Fuzzy Hamming-distance <= 2 fallback
            best_ch = " "
            best_d = 3
            for ref_mask, ref_ch in FONT_MASK35_ITEMS:
                d = (mask ^ ref_mask).bit_count()
                if d < best_d:
                    best_d = d
                    best_ch = ref_ch
                    if d == 1:
                        break
            ch = best_ch
        if ch == " ":
            consec_spaces += 1
            if consec_spaces >= 2:
                break
        else:
            consec_spaces = 0
        out.append(ch)
    return "".join(out).strip()


def _parse_int(text: str, default: int = 0) -> int:
    cleaned = text.strip().lstrip("LlSsPp+")
    if not cleaned:
        return default
    try:
        return int(cleaned)
    except ValueError:
        digits = []
        sign = ""
        for idx, ch in enumerate(text.strip()):
            if ch == "-" and idx == 0:
                sign = "-"
            elif ch.isdigit():
                digits.append(ch)
        if not digits:
            return default
        return int(sign + "".join(digits))


def _parse_float(text: str, default: float = 0.0) -> float:
    cleaned = text.strip()
    if not cleaned:
        return default
    try:
        return float(cleaned)
    except ValueError:
        return default


def _measure_bar_ratio(
    rgb_bytes: bytes | bytearray | memoryview,
    width: int,
    x: int,
    y: int,
    bar_w: int,
    mode: str = "hp",
) -> float:
    """Measure contiguous left-to-right fill ratio in O(log bar_w) pixel lookups."""
    row_off = y * width * 3

    def is_lit(px_offset: int) -> bool:
        off = row_off + (x + px_offset) * 3
        r = rgb_bytes[off]
        g = rgb_bytes[off + 1]
        b = rgb_bytes[off + 2]
        if mode == "mana":
            return b > 140 and (g > 110 or r < 120)
        return (r + g + b) > 190

    if not is_lit(0):
        return 0.0
    if is_lit(bar_w - 1):
        return 1.0
    lo = 0
    hi = bar_w - 1
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if is_lit(mid):
            lo = mid
        else:
            hi = mid
    return (lo + 1) / float(bar_w)


class AnchoredVisionParser:
    """Fast pure-pixel 1080p anchored visual parser for `autotft_bridge`."""

    def __init__(
        self,
        registry: S19Registry | None = None,
        icon_classifier: IconClassifierProtocol | None = None,
    ) -> None:
        self.registry = registry if registry is not None else get_default_registry()
        self.icon_classifier = icon_classifier

    def check_occluded(self, frame: FrameBuffer) -> bool:
        """Return `True` if corner HUD calibration anchors are obscured by an overlay."""
        buf = frame.rgb_bytes
        stride = frame.width * 3
        matched = 0
        for rect, (er, eg, eb) in HUD_ANCHOR_SPECS:
            off = rect.cy * stride + rect.cx * 3
            if (
                abs(buf[off] - er) <= 24
                and abs(buf[off + 1] - eg) <= 24
                and abs(buf[off + 2] - eb) <= 24
            ):
                matched += 1
        return matched < 3

    def _classify_patch(
        self,
        frame: FrameBuffer,
        x: int,
        y: int,
        domain: str,
    ) -> str | None:
        if self.icon_classifier is not None:
            patch = frame.crop_rgb(Rect(x, y, 16, 16))
            pred, conf = self.icon_classifier.classify(patch, 16, 16, domain)
            if pred is not None and conf >= 0.5:
                return pred
        code = decode_id_patch_from_bytes(frame.rgb_bytes, frame.width, x, y)
        if code is None or code <= 0:
            return None
        if domain == "champion":
            return self.registry.code_to_champ.get(code)
        if domain == "item":
            return self.registry.code_to_item.get(code)
        if domain == "trait":
            return self.registry.code_to_trait.get(code)
        if domain == "augment":
            return self.registry.code_to_augment.get(code)
        return None

    def _parse_unit_cell(
        self,
        frame: FrameBuffer,
        rect: Rect,
        row: int,
        col: int,
    ) -> BoardUnitView | None:
        buf = frame.rgb_bytes
        w = frame.width
        champ_code = decode_id_patch_from_bytes(buf, w, rect.x + 6, rect.y + 19)
        if champ_code is None or champ_code == 0:
            return None

        if self.icon_classifier is not None:
            champ_id = self._classify_patch(frame, rect.x + 6, rect.y + 19, "champion")
        else:
            champ_id = self.registry.code_to_champ.get(champ_code)
        if not champ_id:
            return None

        meta_code = decode_id_patch_from_bytes(buf, w, rect.x + 26, rect.y + 19)
        meta = unpack_unit_meta(meta_code) if (meta_code is not None and meta_code > 0) else None
        if meta is not None:
            unit_id, team, star, is_summon, alive = meta
        else:
            unit_id = (row * BOARD_COLS + col) if row >= 0 else (32 + col)
            team = "Red" if (0 <= row < 4) else "Blue"
            # Count visible star pips
            star = 0
            stride = w * 3
            for s in range(4):
                off = (rect.y + 25) * stride + (rect.x + 49 + s * 9) * 3
                if buf[off] > 200 and buf[off + 1] > 160:
                    star += 1
            star = max(1, star)
            is_summon = False
            alive = True

        # Detect casting halo on top border center pixel
        border_off = rect.y * (w * 3) + rect.cx * 3
        casting = buf[border_off] > 220 and buf[border_off + 1] > 200 and buf[border_off + 2] < 95

        hp_ratio = _measure_bar_ratio(buf, w, rect.x + 6, rect.y + 7, 84, mode="hp")
        mana_ratio = _measure_bar_ratio(buf, w, rect.x + 6, rect.y + 14, 84, mode="mana")

        items: list[str] = []
        for idx in range(3):
            ic = decode_id_patch_from_bytes(buf, w, rect.x + 6 + idx * 20, rect.y + 44)
            if ic is not None and ic > 0:
                iid = self.registry.code_to_item.get(ic)
                if iid is not None:
                    items.append(iid)

        stacks_code = decode_id_patch_from_bytes(buf, w, rect.x + 68, rect.y + 44)
        permanent_stacks = stacks_code if (stacks_code is not None and stacks_code > 0) else 0

        return BoardUnitView(
            unit_id=unit_id,
            champion_id=champ_id,
            star=star,
            row=row,
            col=col,
            items=items,
            hp_ratio=round(hp_ratio, 4),
            mana_ratio=round(mana_ratio, 4),
            team="Red" if team == "Red" else "Blue",
            casting=casting,
            alive=alive,
            permanent_stacks=permanent_stacks,
            is_summon=is_summon,
        )

    def _parse_shop(self, frame: FrameBuffer) -> list[ShopSlotView]:
        buf = frame.rgb_bytes
        w = frame.width
        out: list[ShopSlotView] = []
        for slot_idx, rect in enumerate(SHOP_CARD_RECTS):
            code = decode_id_patch_from_bytes(buf, w, rect.x + 12, rect.y + 12)
            if code is None or code <= 0:
                out.append(ShopSlotView(slot=slot_idx, champion_id=None, cost=0, purchased=True))
                continue
            champ_id = self.registry.code_to_champ.get(code)
            if champ_id is None:
                out.append(ShopSlotView(slot=slot_idx, champion_id=None, cost=0, purchased=True))
                continue
            cost_txt = read_5x7_text(buf, w, rect.x + 168, rect.y + 14, max_chars=2, scale=2)
            cost = _parse_int(cost_txt, default=self.registry.champ_cost.get(champ_id, 1))
            out.append(ShopSlotView(slot=slot_idx, champion_id=champ_id, cost=cost, purchased=False))
        return out

    def _parse_items(self, frame: FrameBuffer) -> list[ItemSlotView]:
        buf = frame.rgb_bytes
        w = frame.width
        out: list[ItemSlotView] = []
        for slot_idx, rect in enumerate(ITEM_SLOT_RECTS):
            code = decode_id_patch_from_bytes(buf, w, rect.x + 20, rect.y + 20)
            if code is None or code <= 0:
                continue
            iid = self.registry.code_to_item.get(code)
            if iid is not None:
                out.append(
                    ItemSlotView(
                        slot=slot_idx,
                        item_id=iid,
                        is_consumable=(iid in self.registry.consumable_ids),
                    )
                )
        return out

    def _parse_modal_choices(self, frame: FrameBuffer) -> list[ModalChoiceView]:
        buf = frame.rgb_bytes
        w = frame.width
        stride = w * 3
        m_off = (MODAL_ACTIVE_MARKER_RECT.y + 4) * stride + (MODAL_ACTIVE_MARKER_RECT.x + 4) * 3
        mr, mg, mb = MODAL_BANNER_RGB
        if not (abs(buf[m_off] - mr) <= 28 and abs(buf[m_off + 1] - mg) <= 28 and abs(buf[m_off + 2] - mb) <= 28):
            return []

        choices: list[ModalChoiceView] = []
        for idx, rect in enumerate(MODAL_CHOICE_RECTS):
            bar_off = (rect.y + 12) * stride + (rect.x + 20) * 3
            if not (buf[bar_off + 1] > 180 and buf[bar_off + 2] > 190):
                continue
            kind_code = decode_id_patch_from_bytes(buf, w, rect.x + 12, rect.y + 28)
            choice_code = decode_id_patch_from_bytes(buf, w, rect.x + 40, rect.y + 28)
            if kind_code is None or choice_code is None or choice_code <= 0:
                continue
            kind: ModalKind = CODE_TO_MODAL_KIND.get(kind_code, "other")
            choice_id = self.registry.decode_modal_choice(kind, choice_code)
            if choice_id is None:
                continue
            choices.append(
                ModalChoiceView(
                    index=idx,
                    kind=kind,
                    choice_id=choice_id,
                    title=choice_id,
                    available=True,
                )
            )
        return choices

    def _parse_traits_and_augments(self, frame: FrameBuffer) -> tuple[dict[str, int], list[str]]:
        buf = frame.rgb_bytes
        w = frame.width
        traits: dict[str, int] = {}
        for rect in TRAIT_ROW_RECTS:
            tcode = decode_id_patch_from_bytes(buf, w, rect.x + 6, rect.y + 8)
            if tcode is None or tcode <= 0:
                continue
            tid = self.registry.code_to_trait.get(tcode)
            if tid is not None:
                cnt_txt = read_5x7_text(buf, w, rect.x + 34, rect.y + 9, max_chars=2, scale=2)
                traits[tid] = _parse_int(cnt_txt, default=1)

        augments: list[str] = []
        for rect in OWN_AUGMENT_RECTS:
            acode = decode_id_patch_from_bytes(buf, w, rect.x + 8, rect.y + 10)
            if acode is not None and acode > 0:
                aid = self.registry.code_to_augment.get(acode)
                if aid is not None:
                    augments.append(aid)
        return traits, augments

    def _parse_opponents(self, frame: FrameBuffer, candidate_mask: int) -> list[OpponentScoutView]:
        buf = frame.rgb_bytes
        w = frame.width
        stride = w * 3
        opponents: list[OpponentScoutView] = []
        for seat in range(1, NUM_SEATS):
            rect = PLAYER_RAIL_RECTS[seat]
            alive_off = (rect.y + 30) * stride + (rect.x + 12) * 3
            alive = buf[alive_off + 1] > 150

            hp_txt = read_5x7_text(buf, w, rect.x + 56, rect.y + 10, max_chars=3, scale=2)
            lvl_txt = read_5x7_text(buf, w, rect.x + 104, rect.y + 10, max_chars=3, scale=2)
            hp = _parse_int(hp_txt, default=0)
            level = max(1, _parse_int(lvl_txt, default=1))

            gold_tier = 0
            for g in range(5):
                goff = (rect.y + 17) * stride + (rect.x + 159 + g * 14) * 3
                if buf[goff] > 180 and buf[goff + 1] > 150:
                    gold_tier += 1

            cand_off = (rect.y + 20) * stride + (rect.x + 266) * 3
            is_cand = (buf[cand_off] > 180 and buf[cand_off + 1] < 140) or bool((candidate_mask >> seat) & 1)

            augs: list[str] = []
            for a_idx in range(3):
                ac = decode_id_patch_from_bytes(buf, w, rect.x + 176 + a_idx * 22, rect.y + 44)
                if ac is not None and ac > 0:
                    aid = self.registry.code_to_augment.get(ac)
                    if aid is not None:
                        augs.append(aid)

            opponents.append(
                OpponentScoutView(
                    seat_idx=seat,
                    hp=hp,
                    alive=alive,
                    level=level,
                    gold_tier=gold_tier,
                    augments=augs,
                    active_traits={},
                    units=[],
                    is_candidate_opponent=is_cand,
                )
            )
        return opponents

    def _parse_loot_orbs(self, frame: FrameBuffer) -> list[LootOrbView]:
        buf = frame.rgb_bytes
        stride = frame.width * 3
        orbs: list[LootOrbView] = []
        for idx, (ox, oy) in enumerate(LOOT_ORB_ANCHORS):
            c_off = oy * stride + ox * 3
            if not (buf[c_off] > 235 and buf[c_off + 1] > 235 and buf[c_off + 2] > 235):
                continue
            r_off = oy * stride + (ox + 9) * 3
            rr, rg, rb = buf[r_off], buf[r_off + 1], buf[r_off + 2]
            best_tier: OrbTier = "gray"
            best_dist = 10**9
            for tier_name, (tr, tg, tb) in _ORB_TIER_ITEMS:
                dist = abs(rr - tr) + abs(rg - tg) + abs(rb - tb)
                if dist < best_dist:
                    best_dist = dist
                    best_tier = tier_name
            orbs.append(LootOrbView(orb_idx=idx, tier=best_tier, x=ox, y=oy))
        return orbs

    def parse_carousel_frame(
        self,
        frame: FrameBuffer,
    ) -> tuple[list[CarouselEntityView], tuple[float, float] | None]:
        """Parse rotating carousel entities & Little Legend position purely from pixels."""
        buf = frame.rgb_bytes
        w = frame.width
        stride = w * 3

        # 1. Sample 360 points around carousel ring to locate signature beacons
        hit_degs: list[int] = []
        for deg, (sx, sy, _rad) in enumerate(CAROUSEL_RING_SAMPLE_XY):
            off = sy * stride + sx * 3
            if buf[off] > 220 and buf[off + 1] > 205 and buf[off + 2] < 95:
                hit_degs.append(deg)

        # Group contiguous angular clusters (handling 359 -> 0 wraparound)
        clusters: list[list[int]] = []
        for d in hit_degs:
            if not clusters or d > clusters[-1][-1] + 2:
                clusters.append([d])
            else:
                clusters[-1].append(d)
        if len(clusters) >= 2 and clusters[0][0] == 0 and clusters[-1][-1] == 359:
            clusters[0] = clusters[-1] + clusters[0]
            clusters.pop()

        entities: list[CarouselEntityView] = []
        seen_slots: set[int] = set()
        for cl in clusters:
            # Circular mean angle for approximate beacon center
            sx_sum = 0.0
            sy_sum = 0.0
            for d in cl:
                rad = math.radians(d)
                sx_sum += math.cos(rad)
                sy_sum += math.sin(rad)
            approx_angle = math.atan2(sy_sum, sx_sum)
            ax = int(round(CAROUSEL_CENTER_X + math.cos(approx_angle) * 240.0))
            ay = int(round(CAROUSEL_CENTER_Y + math.sin(approx_angle) * 240.0))

            # Refine exact beacon centroid in local 18x14 window
            bx_sum = 0
            by_sum = 0
            b_cnt = 0
            for py in range(max(0, ay - 7), min(frame.height, ay + 8)):
                row_off = py * stride
                for px in range(max(0, ax - 9), min(w, ax + 10)):
                    off = row_off + px * 3
                    if buf[off] > 220 and buf[off + 1] > 205 and buf[off + 2] < 95:
                        bx_sum += px
                        by_sum += py
                        b_cnt += 1
            if b_cnt == 0:
                continue
            # Beacon fill_rect is [ex-5 .. ex+4] (mean = ex - 0.5) and [ey-3 .. ey+2] (mean = ey - 0.5)
            ex = int(round((bx_sum / b_cnt) + 0.5))
            ey = int(round((by_sum / b_cnt) + 0.5))
            angle_rad = math.atan2(ey - CAROUSEL_CENTER_Y, ex - CAROUSEL_CENTER_X)

            slot_code = decode_id_patch_from_bytes(buf, w, ex - 8, ey - 22)
            champ_code = decode_id_patch_from_bytes(buf, w, ex - 18, ey + 5)
            item_code = decode_id_patch_from_bytes(buf, w, ex + 2, ey + 5)
            if slot_code is None or slot_code <= 0 or champ_code is None or item_code is None:
                continue
            slot_idx = slot_code - 1
            if slot_idx in seen_slots:
                continue
            champ_id = self.registry.code_to_champ.get(champ_code)
            item_id = self.registry.code_to_item.get(item_code)
            if champ_id is None or item_id is None:
                continue
            seen_slots.add(slot_idx)
            entities.append(
                CarouselEntityView(
                    slot_idx=slot_idx,
                    champion_id=champ_id,
                    item_id=item_id,
                    x=float(ex),
                    y=float(ey),
                    angle_rad=angle_rad,
                    available=True,
                )
            )
        entities.sort(key=lambda e: e.slot_idx)

        # 2. Detect Little Legend bright neon-lime marker inside CAROUSEL_ARENA_RECT
        ll_xy: tuple[float, float] | None = None
        seed_x = -1
        seed_y = -1
        for py in range(CAROUSEL_ARENA_RECT.y, CAROUSEL_ARENA_RECT.y2, 6):
            row_off = py * stride
            for px in range(CAROUSEL_ARENA_RECT.x, CAROUSEL_ARENA_RECT.x2, 6):
                off = row_off + px * 3
                if buf[off] < 90 and buf[off + 1] > 220 and 80 < buf[off + 2] < 150:
                    seed_x = px
                    seed_y = py
                    break
            if seed_x >= 0:
                break

        if seed_x >= 0:
            lx_sum = 0
            ly_sum = 0
            l_cnt = 0
            for py in range(max(0, seed_y - 16), min(frame.height, seed_y + 17)):
                row_off = py * stride
                for px in range(max(0, seed_x - 16), min(w, seed_x + 17)):
                    off = row_off + px * 3
                    if buf[off] < 90 and buf[off + 1] > 220 and 80 < buf[off + 2] < 150:
                        lx_sum += px
                        ly_sum += py
                        l_cnt += 1
            if l_cnt > 0:
                ll_xy = (round((lx_sum / l_cnt) + 0.5, 2), round((ly_sum / l_cnt) + 0.5, 2))

        return entities, ll_xy

    def parse_combat_frame(self, frame: FrameBuffer) -> CombatFrameObservation:
        """Parse live combat visual ground truth (timer, winner, alive units, casting halo)."""
        buf = frame.rgb_bytes
        w = frame.width
        occluded = self.check_occluded(frame)

        stage_round = read_5x7_text(buf, w, STAGE_ROUND_RECT.x + 8, STAGE_ROUND_RECT.y + 7, max_chars=5, scale=2)
        time_txt = read_5x7_text(buf, w, TIMER_RECT.x + 8, TIMER_RECT.y + 7, max_chars=6, scale=2)
        time_sec = _parse_float(time_txt, default=0.0)

        status_txt = read_5x7_text(buf, w, COMBAT_STATUS_RECT.x + 8, COMBAT_STATUS_RECT.y + 7, max_chars=8, scale=2).upper()
        winner: WinnerName | None = None
        active = False
        if status_txt == "BLUE":
            winner = "Blue"
        elif status_txt == "RED":
            winner = "Red"
        elif status_txt == "DRAW":
            winner = "Draw"
        elif status_txt == "ACTIVE":
            active = True

        hp_sum_txt = read_5x7_text(
            buf,
            w,
            COMBAT_HP_SUMMARY_RECT.x + 8,
            COMBAT_HP_SUMMARY_RECT.y + 7,
            max_chars=15,
            scale=2,
        )
        blue_rem_hp: float | None = None
        red_rem_hp: float | None = None
        if hp_sum_txt.startswith("B") and "R" in hp_sum_txt:
            parts = hp_sum_txt.split()
            if len(parts) >= 2:
                blue_rem_hp = float(_parse_int(parts[0][1:], default=0))
                red_rem_hp = float(_parse_int(parts[1][1:], default=0))

        units: list[BoardUnitView] = []
        if not occluded:
            for tile_id, rect in enumerate(BOARD_HEX_RECTS):
                row, col = tile_id_to_rc(tile_id)
                u = self._parse_unit_cell(frame, rect, row=row, col=col)
                if u is not None:
                    units.append(u)

        return CombatFrameObservation(
            time_sec=time_sec,
            active=active,
            winner=winner,
            units=units,
            stage_round=stage_round,
            blue_remaining_hp=blue_rem_hp,
            red_remaining_hp=red_rem_hp,
            frame_seq=frame.frame_seq,
            timestamp_monotonic=frame.timestamp_monotonic,
            occluded=occluded,
        )

    def parse(self, frame: FrameBuffer) -> PlayerViewObservation:
        """Parse a full 1920x1080 RGB24 `FrameBuffer` into `PlayerViewObservation`."""
        if frame.width != SCREEN_WIDTH or frame.height != SCREEN_HEIGHT:
            raise ValueError(
                f"AnchoredVisionParser expects {SCREEN_WIDTH}x{SCREEN_HEIGHT}, "
                f"got {frame.width}x{frame.height}"
            )

        buf = frame.rgb_bytes
        w = frame.width
        stride = w * 3
        occluded = self.check_occluded(frame)

        # 1. Top HUD scalars
        phase_raw = read_5x7_text(buf, w, PHASE_BANNER_RECT.x + 8, PHASE_BANNER_RECT.y + 7, max_chars=9, scale=2).lower()
        phase: PhaseName = phase_raw if phase_raw in _VALID_PHASES else "prep"  # type: ignore[assignment]

        stage_round = read_5x7_text(buf, w, STAGE_ROUND_RECT.x + 8, STAGE_ROUND_RECT.y + 7, max_chars=5, scale=2)
        if "-" in stage_round:
            s_part, r_part = stage_round.split("-", 1)
            stage = _parse_int(s_part, default=1)
            round_num = _parse_int(r_part, default=1)
        else:
            stage, round_num = 1, 1

        timer_val = _parse_float(read_5x7_text(buf, w, TIMER_RECT.x + 8, TIMER_RECT.y + 7, max_chars=6, scale=2), 0.0)
        gold = _parse_int(read_5x7_text(buf, w, GOLD_RECT.x + 8, GOLD_RECT.y + 7, max_chars=4, scale=2), 0)
        level = max(1, _parse_int(read_5x7_text(buf, w, LEVEL_RECT.x + 8, LEVEL_RECT.y + 7, max_chars=3, scale=2), 1))
        xp_to_next = _parse_int(read_5x7_text(buf, w, XP_TO_NEXT_RECT.x + 8, XP_TO_NEXT_RECT.y + 7, max_chars=4, scale=2), 0)
        streak = _parse_int(read_5x7_text(buf, w, STREAK_RECT.x + 8, STREAK_RECT.y + 7, max_chars=4, scale=2), 0)
        hp = _parse_int(read_5x7_text(buf, w, PLAYER_HP_RECT.x + 8, PLAYER_HP_RECT.y + 7, max_chars=4, scale=2), 0)
        free_rerolls = _parse_int(read_5x7_text(buf, w, FREE_REROLLS_RECT.x + 8, FREE_REROLLS_RECT.y + 7, max_chars=3, scale=2), 0)
        viewed_seat = _parse_int(read_5x7_text(buf, w, VIEWED_SEAT_RECT.x + 8, VIEWED_SEAT_RECT.y + 7, max_chars=3, scale=2), 0)

        lock_off = (SHOP_LOCK_INDICATOR_RECT.y + 4) * stride + (SHOP_LOCK_INDICATOR_RECT.x + 4) * 3
        shop_locked = buf[lock_off] > 180 and buf[lock_off + 1] > 140

        place_txt = read_5x7_text(buf, w, PLACEMENT_BANNER_RECT.x + 8, PLACEMENT_BANNER_RECT.y + 7, max_chars=3, scale=2)
        placement_if_done: int | None = None
        if place_txt.startswith("P") and len(place_txt) >= 2:
            p_val = _parse_int(place_txt[1:], default=0)
            if 1 <= p_val <= 8:
                placement_if_done = p_val

        candidate_mask = 0
        for seat, rect in enumerate(CANDIDATE_BIT_RECTS):
            c_off = rect.cy * stride + rect.cx * 3
            if buf[c_off] > 180 and buf[c_off + 1] < 140:
                candidate_mask |= 1 << seat

        # 2. Left sidebar, items, shop, modal, opponents
        active_traits, augments = self._parse_traits_and_augments(frame)
        items = self._parse_items(frame)
        shop = self._parse_shop(frame)
        modal_choices = self._parse_modal_choices(frame) if not occluded else []
        opponents = self._parse_opponents(frame, candidate_mask)

        # 3. Center arena: Carousel vs Board/Bench/Orbs
        board: list[BoardUnitView] = []
        bench: list[BoardUnitView] = []
        loot_orbs: list[LootOrbView] = []
        carousel_entities: list[CarouselEntityView] = []
        little_legend_xy: tuple[float, float] | None = None

        if not occluded:
            if phase == "carousel":
                carousel_entities, little_legend_xy = self.parse_carousel_frame(frame)
            else:
                # When a modal overlay is open, skip top Red rows (0..3) covered by modal cards
                start_tile = 28 if modal_choices else 0
                for tile_id in range(start_tile, BOARD_TILES):
                    row, col = tile_id_to_rc(tile_id)
                    u = self._parse_unit_cell(frame, BOARD_HEX_RECTS[tile_id], row=row, col=col)
                    if u is not None:
                        board.append(u)
                for b_idx, rect in enumerate(BENCH_SLOT_RECTS):
                    u = self._parse_unit_cell(frame, rect, row=-1, col=b_idx)
                    if u is not None:
                        bench.append(u)
                if phase == "prep" and viewed_seat == 0:
                    loot_orbs = self._parse_loot_orbs(frame)

        # If currently scouting an opponent seat, attach visible board/traits to that OpponentScoutView
        if 1 <= viewed_seat <= 7 and not occluded:
            opp = opponents[viewed_seat - 1]
            opp.units = list(board)
            opp.active_traits = dict(active_traits)

        return PlayerViewObservation(
            phase=phase,
            stage_round=stage_round,
            stage=stage,
            round_num=round_num,
            prep_remaining_sec=timer_val if phase == "prep" else 0.0,
            gold=gold,
            level=level,
            xp_to_next=xp_to_next,
            streak=streak,
            hp=hp,
            free_rerolls=free_rerolls,
            shop_locked=shop_locked,
            shop=shop,
            board=board,
            bench=bench,
            items=items,
            modal_choices=modal_choices,
            opponents=opponents,
            loot_orbs=loot_orbs,
            carousel_entities=carousel_entities,
            little_legend_xy=little_legend_xy,
            candidate_opponents_mask=candidate_mask,
            active_traits=active_traits,
            placement_if_done=placement_if_done,
            frame_seq=frame.frame_seq,
            timestamp_monotonic=frame.timestamp_monotonic,
            viewed_seat=viewed_seat,
            augments=augments,
            occluded=occluded,
        )


def benchmark_vision_parser(
    parser: AnchoredVisionParser,
    frames: Iterable[FrameBuffer],
) -> dict[str, float]:
    """Benchmark `AnchoredVisionParser.parse()` across a sequence of 1080p frames."""
    latencies: list[float] = []
    for fb in frames:
        t0 = time.perf_counter()
        parser.parse(fb)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    if not latencies:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    latencies.sort()
    n = len(latencies)
    return {
        "mean_ms": sum(latencies) / n,
        "p50_ms": latencies[n // 2],
        "p95_ms": latencies[min(n - 1, int(round(0.95 * (n - 1))))],
        "max_ms": latencies[-1],
    }
