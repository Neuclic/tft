"""Diamond+ Human Peer Board Corpus Builder for Round-by-Round Opponent Injection.

Reads downloaded MetaTFT App match replays strictly read-only from
`E:\\TFT\\data\\metatft_positions\\raw\\*.json`, filters to S19 Diamond+ matches
(`DIAMOND`, `MASTER`, `GRANDMASTER`, `CHALLENGER`), maps champions & items cleanly
into the frozen `data/s19_19.1b` vocabulary (without mutating the datapack), and
emits compact integer-indexed JSON pools consumed directly by Rust `VecMacroEnv`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Optional, Sequence

DIAMOND_PLUS_TIERS: frozenset[str] = frozenset({"DIAMOND", "MASTER", "GRANDMASTER", "CHALLENGER"})

TIER_WEIGHTS: dict[str, float] = {
    "EMERALD": 0.85,
    "EMERALD_DPLUS": 0.85,
    "DIAMOND": 1.0,
    "MASTER": 1.5,
    "GRANDMASTER": 2.0,
    "CHALLENGER": 2.5,
}

# Non-champion summons, props, and dummies that must be skipped rather than proxied.
NON_CHAMPION_SUBSTRINGS: tuple[str, ...] = (
    "infernalidol",
    "trainingdummy",
    "maracas",
    "rainstick",
    "bongos",
    "steeldrum",
    "panflute",
    "ukelele",
    "ukulele",
    "voidspawn",
    "ghoul",
    "maiden",
    "baronnashor19grant",
    "hexgate",
    "turret",
    "crab",
    "scuttle",
    "golem",
    "sentinel",
    "elder",
    "krug",
    "wolf",
    "raptor",
    "minion",
)

DIRECT_CHAMP_ALIASES: dict[str, str] = {
    "seraphineindie": "TFT19_Seraphine",
    "seraphinerisingstar": "TFT19_Seraphine",
    "seraphinesuperstar": "TFT19_Seraphine",
    "akalitruedamage": "TFT19_AkaliTD",
    "akalitd": "TFT19_AkaliTD",
    "akalikda": "TFT19_AkaliKDA",
    "sonakda": "TFT19_Sona",
    "sonaheartsteel": "TFT19_Sona",
    "sonapentakill": "TFT19_Sona",
    "sonatruedamage": "TFT19_Sona",
    "sonadisco": "TFT19_Sona",
    "taric18": "TFT19_Taric",
    "leona18": "TFT19_Neeko",
    "kennen18": "TFT19_Kennen",
    "gnarsmall": "TFT19_Gnar",
    "18kennen": "TFT19_Kennen",
    "18gnarsmall": "TFT19_Gnar",
    "18leona": "TFT19_Neeko",
}

# Deterministic same-role, same-cost-tier, trait-compatible S19 proxies for extra
# live Set 19 champions that are not in the frozen 62-champion s19_19.1b datapack.
# When populating a board, the first proxy not already on that board is chosen.
PROXY_CHAMPION_CANDIDATES: dict[str, tuple[str, ...]] = {
    # Frontline Tanks
    "galio": ("TFT19_Braum", "TFT19_Alistar", "TFT19_Garen", "TFT19_Mordekaiser"),
    "nasus": ("TFT19_Amumu", "TFT19_KSante", "TFT19_Ekko", "TFT19_Taric"),
    "leona": ("TFT19_Neeko", "TFT19_Thresh", "TFT19_Lillia", "TFT19_Braum"),
    "zac": ("TFT19_Mordekaiser", "TFT19_Illaoi", "TFT19_Garen", "TFT19_Alistar"),
    "shyvana": ("TFT19_Tibbers", "TFT19_Garen", "TFT19_Braum", "TFT19_Mordekaiser"),
    "drmundo": ("TFT19_Yorick", "TFT19_Thresh", "TFT19_Mordekaiser", "TFT19_Alistar"),
    "rell": ("TFT19_Thresh", "TFT19_Alistar", "TFT19_Braum", "TFT19_KSante"),
    "nunu": ("TFT19_Mordekaiser", "TFT19_Yorick", "TFT19_Garen", "TFT19_Braum"),
    # Melee Fighters / Assassins
    "graves": ("TFT19_Pyke", "TFT19_Evelynn", "TFT19_Zed", "TFT19_Qiyana"),
    "yone": ("TFT19_Kayn", "TFT19_Viego", "TFT19_Wukong", "TFT19_Sett"),
    "locke": ("TFT19_Zed", "TFT19_Wukong", "TFT19_Pyke", "TFT19_Viego"),
    "camille": ("TFT19_Jax", "TFT19_Renekton", "TFT19_Olaf", "TFT19_Sett"),
    "briar": ("TFT19_Viego", "TFT19_Olaf", "TFT19_Jax", "TFT19_Wukong"),
    "vi": ("TFT19_Wukong", "TFT19_Sett", "TFT19_Viego", "TFT19_Renekton"),
    "yasuo": ("TFT19_AkaliTD", "TFT19_Qiyana", "TFT19_Viego", "TFT19_Zed"),
    "leesin": ("TFT19_Wukong", "TFT19_Kayn", "TFT19_Viego", "TFT19_Zed"),
    "gwen": ("TFT19_AkaliKDA", "TFT19_Evelynn", "TFT19_AkaliTD", "TFT19_Pyke"),
    # Backline Casters / Specialists
    "mel": ("TFT19_Ahri", "TFT19_Alune", "TFT19_Karthus", "TFT19_Malzahar"),
    "renataglasc": ("TFT19_Lux", "TFT19_Seraphine", "TFT19_Lulu", "TFT19_Annie"),
    "syndra": ("TFT19_Malzahar", "TFT19_Alune", "TFT19_Ahri", "TFT19_Lux"),
    "vladimir": ("TFT19_Ahri", "TFT19_Karthus", "TFT19_Alune", "TFT19_Swain"),
    "aurora": ("TFT19_Ahri", "TFT19_Alune", "TFT19_Malzahar", "TFT19_Annie"),
    "yuumi": ("TFT19_Malzahar", "TFT19_Bard", "TFT19_Lulu", "TFT19_Seraphine"),
    "nidalee": ("TFT19_Karthus", "TFT19_Ahri", "TFT19_Alune", "TFT19_Sona"),
    "taliyah": ("TFT19_Sona", "TFT19_Karthus", "TFT19_Alune", "TFT19_Seraphine"),
    "teemo": ("TFT19_Karthus", "TFT19_Ziggs", "TFT19_Ahri", "TFT19_Alune"),
    "janna": ("TFT19_Alune", "TFT19_Lulu", "TFT19_Sona", "TFT19_Seraphine"),
    # Backline Marksmen
    "lucian": ("TFT19_MissFortune", "TFT19_KaiSa", "TFT19_Jinx", "TFT19_Ezreal"),
    "yunara": ("TFT19_Ashe", "TFT19_Tristana", "TFT19_Ezreal", "TFT19_Varus"),
    "twistedfate": ("TFT19_Vayne", "TFT19_Xayah", "TFT19_Jhin", "TFT19_MissFortune"),
    "zeri": ("TFT19_Kayle", "TFT19_Jhin", "TFT19_Jinx", "TFT19_Xayah"),
    "aphelios": ("TFT19_Ezreal", "TFT19_Jinx", "TFT19_Jhin", "TFT19_Vayne"),
}

# Modern TFT item renames & artifact/emblem remappings into s19_19.1b items.json
ITEM_SYNONYMS: dict[str, str] = {
    "spiritvisage": "TFT_Item_Redemption",
    "voidstaff": "TFT_Item_StatikkShiv",
    "strikersflail": "TFT_Item_Guardbreaker",
    "krakensfury": "TFT_Item_RunaansHurricane",
    "kda19emblem": "TFT19_Item_KDAEmblemItem",
    "pentakill19emblem": "TFT19_Item_PentakillEmblemItem",
    "truedamage19emblem": "TFT19_Item_TrueDamageEmblemItem",
    "heartsteel19emblem": "TFT19_Item_HeartsteelEmblemItem",
    "tacticianscrown": "TFT_Item_ForceOfNature",
    "tacticianscape": "TFT_Item_ForceOfNature",
    "tacticiansshield": "TFT_Item_ForceOfNature",
    "chaliceofpower": "TFT_Item_SpearOfShojin",
    "zzrotportal": "TFT_Item_WarmogsArmor",
    # Artifacts -> frozen S19 artifacts
    "artifactblightingjewel": "TFT_Item_Artifact_BlightedJewel",
    "artifactblightedjewel": "TFT_Item_Artifact_BlightedJewel",
    "artifactdeathsdefiance": "TFT_Item_Artifact_DeathsDefiance",
    "artifacthullcrusher": "TFT_Item_Artifact_Hullcrusher",
    "artifactsilvermeredawn": "TFT_Item_Artifact_SilvermereDawn",
    "artifactzhonyasparadox": "TFT_Item_Artifact_ZhonyasParadox",
    "artifactgoldcollector": "TFT_Item_Artifact_SilvermereDawn",
    "artifactgamblersblade": "TFT_Item_Artifact_BlightedJewel",
    "artifactmogulsmail": "TFT_Item_Artifact_Hullcrusher",
    "artifactdawncore": "TFT_Item_Artifact_BlightedJewel",
    "artifactfishbones": "TFT_Item_Artifact_SilvermereDawn",
    "artifactmanazane": "TFT_Item_Artifact_ZhonyasParadox",
    "artifactlichbane": "TFT_Item_Artifact_BlightedJewel",
    "artifactlightshieldcrest": "TFT_Item_Artifact_Hullcrusher",
    "artifactnavoriflickerblade": "TFT_Item_Artifact_SilvermereDawn",
    "artifactinfinityforce": "TFT_Item_Artifact_DeathsDefiance",
    "artifacttheindomitable": "TFT_Item_Artifact_Hullcrusher",
    "artifacttitanichydra": "TFT_Item_Artifact_DeathsDefiance",
    "artifacteternalpact": "TFT_Item_Artifact_ZhonyasParadox",
    "artifacthellfirehatchet": "TFT_Item_Artifact_DeathsDefiance",
}

_CELL_RE = re.compile(r"^cell_(\d+)$")
_TAIL_TIER_RE = re.compile(rb'"summoner_tier"\s*:\s*"([^"]+)"')
_TAIL_SET_RE = re.compile(rb'"(?:tft_set_core_name|set)"\s*:\s*"([^"]+)"')
_TAIL_NAME_RE = re.compile(rb'"summoner_name"\s*:\s*"((?:[^"\\]|\\.)*)"')
_TAIL_TAG_RE = re.compile(rb'"tagline"\s*:\s*"((?:[^"\\]|\\.)*)"')
_TAIL_REGION_RE = re.compile(rb'"region"\s*:\s*"([^"]+)"')
_TAIL_DT_RE = re.compile(rb'"datetime"\s*:\s*(\d+)')
_TAIL_PUUID_RE = re.compile(rb'puuid\\+"\s*:\s*\\+"([0-9a-f\-]{20,})')


def _decode_json_bytes_str(raw: bytes) -> str:
    try:
        return str(json.loads(b'"' + raw + b'"'))
    except Exception:
        return raw.decode("utf-8", "ignore")


def cell_to_bench_slot(cell: str) -> Optional[int]:
    """Converts MetaTFT bench `cell_1..cell_9` to `MacroEnv` bench slot `0..8`."""
    m = _CELL_RE.match(str(cell))
    if not m:
        return None
    idx = int(m.group(1)) - 1
    if not (0 <= idx < 9):
        return None
    return idx


def _load_dplus_players_from_state(
    state_dir: Optional[Path],
) -> tuple[set[tuple[str, str, str]], set[tuple[str, str]]]:
    """Loads players currently rated Diamond+ from `state/players.json` (read-only)."""
    rnt: set[tuple[str, str, str]] = set()
    nt: set[tuple[str, str]] = set()
    if state_dir is None:
        return rnt, nt
    players_path = state_dir / "players.json"
    if not players_path.is_file():
        return rnt, nt
    try:
        pj = json.loads(players_path.read_text(encoding="utf-8"))
    except Exception:
        return rnt, nt
    if not isinstance(pj, dict):
        return rnt, nt
    for v in pj.values():
        if not isinstance(v, dict):
            continue
        rating = str(v.get("rating") or "").upper()
        top_tier = rating.split()[0] if rating else ""
        if top_tier not in DIAMOND_PLUS_TIERS:
            continue
        reg = str(v.get("region") or "").upper()
        rid = str(v.get("riot_id") or "")
        if "#" in rid:
            nm, tg = rid.rsplit("#", 1)
            nm_l = nm.strip().lower()
            tg_l = tg.strip().lower()
            if nm_l and tg_l:
                rnt.add((reg, nm_l, tg_l))
                nt.add((nm_l, tg_l))
    return rnt, nt


def _scan_tail_chunk(
    file_paths: list[str],
) -> list[tuple[str, str, str, str, str, int, str]]:
    """Fast tail-only pass across raw replay JSONs extracting `(fp, tier, name, tag, region, dt, puuid)`."""
    out: list[tuple[str, str, str, str, str, int, str]] = []
    for fp in file_paths:
        try:
            with open(fp, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                sz = fh.tell()
                fh.seek(max(0, sz - 24576))
                tail = fh.read()
            m_s = _TAIL_SET_RE.search(tail)
            if not m_s or b"19" not in m_s.group(1):
                continue
            m_t = _TAIL_TIER_RE.search(tail)
            tier = m_t.group(1).decode("utf-8", "ignore").upper() if m_t else "UNKNOWN"
            m_nm = _TAIL_NAME_RE.search(tail)
            m_tg = _TAIL_TAG_RE.search(tail)
            m_reg = _TAIL_REGION_RE.search(tail)
            m_dt = _TAIL_DT_RE.search(tail)
            m_puuid = _TAIL_PUUID_RE.search(tail)
            nm = _decode_json_bytes_str(m_nm.group(1)).strip().lower() if m_nm else ""
            tg = _decode_json_bytes_str(m_tg.group(1)).strip().lower() if m_tg else ""
            reg = m_reg.group(1).decode("utf-8", "ignore").upper() if m_reg else ""
            dt = int(m_dt.group(1)) if m_dt else 0
            puuid = m_puuid.group(1).decode("utf-8", "ignore").lower() if m_puuid else ""
            out.append((fp, tier, nm, tg, reg, dt, puuid))
        except Exception:
            continue
    return out


def discover_eligible_replay_files(
    raw_dir: str | Path,
    *,
    state_dir: Optional[str | Path] = None,
    include_emerald_from_dplus_players: bool = True,
    use_corpus_keep_manifest: bool = True,
    num_workers: int = 12,
    max_files: Optional[int] = None,
) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    """Selects eligible S19 replays: honors `corpus_keep_manifest.jsonl` (`corpus_keep == True`)
    when present alongside `raw_dir`, plus all direct Diamond+ matches and (when enabled)
    `EMERALD` matches whose source player is currently Diamond+ (union of `state/players.json`
    and latest raw match tier by `puuid` or `(region, summoner_name, tagline)`).

    Returns `(eligible_entries, discovery_stats)` where each entry is
    `(file_path, effective_tier, player_split_key)`.
    """
    raw_path = Path(raw_dir)
    st_path: Optional[Path]
    if state_dir is not None:
        st_path = Path(state_dir)
    else:
        cand = raw_path.parent / "state"
        st_path = cand if cand.is_dir() else None

    manifest_keep: dict[str, str] = {}
    manifest_reject: set[str] = set()
    manifest_path = raw_path.parent / "corpus_keep_manifest.jsonl"
    if use_corpus_keep_manifest and manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as mfh:
            for line in mfh:
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    mrow = json.loads(line_s)
                except Exception:
                    continue
                fname = str(mrow.get("file") or "")
                if not fname:
                    continue
                if bool(mrow.get("corpus_keep")) and bool(mrow.get("has_boards", True)):
                    mtier = str(mrow.get("summoner_tier") or mrow.get("recording_tier") or "DIAMOND").upper()
                    manifest_keep[fname] = mtier
                else:
                    manifest_reject.add(fname)

    all_files = sorted(
        os.path.join(raw_path, f) for f in os.listdir(raw_path) if f.endswith(".json")
    )
    if max_files is not None and max_files > 0:
        all_files = all_files[: int(max_files)]

    workers = max(1, min(int(num_workers), os.cpu_count() or 1, max(1, len(all_files))))
    chunks = [all_files[i::workers] for i in range(workers)]
    if workers == 1:
        meta_rows = _scan_tail_chunk(chunks[0]) if chunks else []
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            meta_rows = [row for sub in ex.map(_scan_tail_chunk, chunks) for row in sub]

    pj_rnt, pj_nt = (
        _load_dplus_players_from_state(st_path)
        if include_emerald_from_dplus_players
        else (set(), set())
    )

    latest_by_puuid: dict[str, tuple[int, str]] = {}
    latest_by_rnt: dict[tuple[str, str, str], tuple[int, str]] = {}
    latest_by_nt: dict[tuple[str, str], tuple[int, str]] = {}
    if include_emerald_from_dplus_players:
        for _fp, tier, nm, tg, reg, dt, puuid in meta_rows:
            if puuid:
                prev = latest_by_puuid.get(puuid)
                if prev is None or dt > prev[0]:
                    latest_by_puuid[puuid] = (dt, tier)
            if nm and tg:
                k_rnt = (reg, nm, tg)
                prev = latest_by_rnt.get(k_rnt)
                if prev is None or dt > prev[0]:
                    latest_by_rnt[k_rnt] = (dt, tier)
                k_nt = (nm, tg)
                prev = latest_by_nt.get(k_nt)
                if prev is None or dt > prev[0]:
                    latest_by_nt[k_nt] = (dt, tier)

    eligible: list[tuple[str, str, str]] = []
    dstats: Counter = Counter()
    dstats["total_raw_files_scanned"] = len(all_files)
    dstats["total_s19_files"] = len(meta_rows)
    if manifest_keep or manifest_reject:
        dstats["corpus_keep_manifest_entries"] = len(manifest_keep)

    for fp, tier, nm, tg, reg, _dt, puuid in meta_rows:
        fname = os.path.basename(fp)
        split_key = puuid or (f"{reg}|{nm}#{tg}" if (nm and tg) else Path(fp).stem)
        if fname in manifest_keep:
            eff_tier = tier if tier in DIAMOND_PLUS_TIERS else manifest_keep[fname]
            if eff_tier == "EMERALD":
                eff_tier = "EMERALD_DPLUS"
                if not include_emerald_from_dplus_players:
                    dstats["emerald_non_dplus_skipped"] += 1
                    continue
                dstats["emerald_dplus_files"] += 1
            else:
                dstats["direct_dplus_files"] += 1
            eligible.append((fp, eff_tier, split_key))
            dstats["manifest_kept_files"] += 1
            dstats[f"tier_{eff_tier}"] += 1
            continue
        if fname in manifest_reject:
            dstats["manifest_rejected_files"] += 1
            continue
        if tier in DIAMOND_PLUS_TIERS:
            eligible.append((fp, tier, split_key))
            dstats["direct_dplus_files"] += 1
            dstats[f"tier_{tier}"] += 1
        elif include_emerald_from_dplus_players and tier == "EMERALD":
            in_pj = bool(nm and tg and (((reg, nm, tg) in pj_rnt) or ((nm, tg) in pj_nt)))
            in_raw = bool(
                (puuid and latest_by_puuid.get(puuid, (0, ""))[1] in DIAMOND_PLUS_TIERS)
                or (nm and tg and latest_by_rnt.get((reg, nm, tg), (0, ""))[1] in DIAMOND_PLUS_TIERS)
                or (nm and tg and latest_by_nt.get((nm, tg), (0, ""))[1] in DIAMOND_PLUS_TIERS)
            )
            if in_pj or in_raw:
                eligible.append((fp, "EMERALD_DPLUS", split_key))
                dstats["emerald_dplus_files"] += 1
                dstats["tier_EMERALD_DPLUS"] += 1
            else:
                dstats["emerald_non_dplus_skipped"] += 1

    return eligible, dict(dstats)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def cell_to_local_slot(cell: str) -> Optional[int]:
    """Converts MetaTFT `cell_1..cell_28` (back-left -> front-right) to `MacroEnv` Blue-local slot `0..27`.

    In `MacroEnv`: `local_row = 0` is frontline (closest to enemy), `local_row = 3` is backline,
    `col = 0..6` left-to-right, `slot = local_row * 7 + col`.
    """
    m = _CELL_RE.match(str(cell))
    if not m:
        return None
    idx = int(m.group(1)) - 1
    if not (0 <= idx < 28):
        return None
    depth_from_back = idx // 7  # 0 = D (back) .. 3 = A (front)
    local_row = 3 - depth_from_back
    col = idx % 7
    return local_row * 7 + col


def _load_pack_tables(pack_dir: Path) -> dict[str, Any]:
    champs_raw = json.loads((pack_dir / "champions.json").read_text(encoding="utf-8"))
    items_raw = json.loads((pack_dir / "items.json").read_text(encoding="utf-8"))
    items_list = items_raw if isinstance(items_raw, list) else items_raw.get("items", [])

    aliases_path = pack_dir / "id_aliases.json"
    pack_champ_aliases: dict[str, str] = {}
    pack_item_aliases: dict[str, str] = {}
    if aliases_path.is_file():
        try:
            al = json.loads(aliases_path.read_text(encoding="utf-8"))
            if isinstance(al.get("champions"), dict):
                pack_champ_aliases = {str(k): str(v) for k, v in al["champions"].items()}
            if isinstance(al.get("items"), dict):
                pack_item_aliases = {str(k): str(v) for k, v in al["items"].items()}
        except Exception:
            pass

    champ_ids: list[str] = sorted(c["id"] for c in champs_raw if c.get("id"))
    item_ids: list[str] = sorted(i["id"] for i in items_list if i.get("id"))
    champ_to_idx = {cid: i for i, cid in enumerate(champ_ids)}
    item_to_idx = {iid: i for i, iid in enumerate(item_ids)}

    champ_norm_map: dict[str, str] = {}
    champ_innate_traits: dict[str, set[str]] = {}
    frontline_by_cost: dict[int, list[str]] = defaultdict(list)
    backline_by_cost: dict[int, list[str]] = defaultdict(list)

    for c in champs_raw:
        cid = c["id"]
        stripped_c = cid
        if stripped_c.startswith("TFT19_"):
            stripped_c = stripped_c[6:]
        elif stripped_c.startswith("DA_"):
            stripped_c = stripped_c[3:]
        champ_norm_map[_norm(stripped_c)] = cid
        champ_norm_map[_norm(stripped_c.replace("19", ""))] = cid
        champ_innate_traits[cid] = set(c.get("traits") or [])
        cost = int(c.get("cost", 1))
        if any(sub in _norm(cid) for sub in NON_CHAMPION_SUBSTRINGS):
            continue
        role = str(c.get("role", "Tank"))
        if role in ("Tank", "Fighter", "Assassin"):
            frontline_by_cost[cost].append(cid)
        else:
            backline_by_cost[cost].append(cid)

    for k_al, v_al in pack_champ_aliases.items():
        if v_al in champ_to_idx:
            sk = k_al[3:] if k_al.startswith("DA_") else (k_al[6:] if k_al.startswith("TFT19_") else k_al)
            champ_norm_map.setdefault(_norm(sk), v_al)
            champ_norm_map.setdefault(_norm(sk.replace("19", "")), v_al)

    item_norm_map: dict[str, str] = {}
    unique_items: set[str] = set()
    item_grants_trait: dict[str, str] = {}
    thiefs_gloves_ids: set[str] = {"TFT_Item_ThiefsGloves"}
    for it in items_list:
        iid = it["id"]
        stripped_i = (
            iid.replace("TFT_Item_", "")
            .replace("TFT19_Item_", "")
            .replace("DA_Component_", "")
        )
        if stripped_i.startswith("DA_"):
            stripped_i = stripped_i[3:]
        item_norm_map[_norm(stripped_i)] = iid
        item_norm_map.setdefault(_norm(iid), iid)
        if "thiefsgloves" in _norm(iid):
            thiefs_gloves_ids.add(iid)
        if it.get("unique") or it.get("is_unique"):
            unique_items.add(iid)
        gt = it.get("grants_trait")
        if gt:
            item_grants_trait[iid] = str(gt)

    for k_al, v_al in pack_item_aliases.items():
        if v_al in item_to_idx:
            si = k_al.replace("TFT_Item_", "").replace("TFT19_Item_", "").replace("DA_Component_", "")
            if si.startswith("DA_"):
                si = si[3:]
            item_norm_map.setdefault(_norm(si), v_al)

    manifest_path = pack_dir / "manifest.json"
    patch = "19.1b"
    set_id = "S19"
    if manifest_path.is_file():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        patch = str(mf.get("patch", patch))
        set_id = str(mf.get("set_id", set_id))

    return {
        "set_id": set_id,
        "patch": patch,
        "champ_ids": champ_ids,
        "item_ids": item_ids,
        "champ_to_idx": champ_to_idx,
        "item_to_idx": item_to_idx,
        "pack_champ_aliases": pack_champ_aliases,
        "pack_item_aliases": pack_item_aliases,
        "champ_norm_map": champ_norm_map,
        "champ_innate_traits": champ_innate_traits,
        "frontline_by_cost": dict(frontline_by_cost),
        "backline_by_cost": dict(backline_by_cost),
        "item_norm_map": item_norm_map,
        "unique_items": unique_items,
        "item_grants_trait": item_grants_trait,
        "thiefs_gloves_ids": thiefs_gloves_ids,
    }


def _resolve_champion_id(
    raw_name: Optional[str],
    local_row: int,
    stage: int,
    used_on_board: set[str],
    tables: Mapping[str, Any],
) -> tuple[Optional[str], str]:
    """Maps a MetaTFT champion name into a valid datapack `champion_id` (`s19_live` or `s19_19.1b`).

    Returns `(champ_id, kind)` where `kind` is `'exact'`, `'proxy'`, `'skip_summon'`, or `'unmapped'`.
    """
    if not raw_name:
        return None, "unmapped"
    raw_str = str(raw_name).strip()
    s = raw_str[3:] if raw_str.startswith("DA_") else raw_str
    low_norm = _norm(s)
    if low_norm == "sold":
        return None, "skip_summon"
    for sub in NON_CHAMPION_SUBSTRINGS:
        if sub in low_norm:
            return None, "skip_summon"

    champ_to_idx = tables["champ_to_idx"]
    if "baronnashor" in low_norm and "DA_BaronNashor19" not in champ_to_idx:
        return None, "skip_summon"
    if raw_str in champ_to_idx:
        return raw_str, "exact"
    pack_aliases = tables.get("pack_champ_aliases") or {}
    if raw_str in pack_aliases and pack_aliases[raw_str] in champ_to_idx:
        mapped_al = pack_aliases[raw_str]
        if any(sub in _norm(mapped_al) for sub in NON_CHAMPION_SUBSTRINGS):
            return None, "skip_summon"
        return mapped_al, "exact"

    if low_norm in DIRECT_CHAMP_ALIASES:
        cid = DIRECT_CHAMP_ALIASES[low_norm]
        if cid in champ_to_idx:
            return cid, "exact"
        if cid in pack_aliases and pack_aliases[cid] in champ_to_idx:
            return pack_aliases[cid], "exact"

    key = low_norm.replace("19", "")
    if key in DIRECT_CHAMP_ALIASES:
        cid = DIRECT_CHAMP_ALIASES[key]
        if cid in champ_to_idx:
            return cid, "exact"
        if cid in pack_aliases and pack_aliases[cid] in champ_to_idx:
            return pack_aliases[cid], "exact"

    champ_norm_map = tables["champ_norm_map"]
    if low_norm in champ_norm_map:
        return champ_norm_map[low_norm], "exact"
    if key in champ_norm_map:
        return champ_norm_map[key], "exact"
    key_no_prefix = key[2:] if key.startswith("19") else key
    if key_no_prefix in champ_norm_map:
        return champ_norm_map[key_no_prefix], "exact"

    # Curated same-role, same-cost-tier, trait-compatible S19 proxy (only needed on 62-champ s19_19.1b)
    cands = PROXY_CHAMPION_CANDIDATES.get(key) or PROXY_CHAMPION_CANDIDATES.get(key_no_prefix)
    if cands:
        for cand in cands:
            if cand in champ_to_idx and cand not in used_on_board:
                return cand, "proxy"
        for cand in cands:
            if cand in champ_to_idx:
                return cand, "proxy"

    # Generic fallback strictly for real champions (has `19` suffix, not a summon)
    if "19" in low_norm:
        est_cost = 1 if stage <= 2 else (3 if stage == 3 else 4)
        pool = (
            tables["frontline_by_cost"].get(est_cost, [])
            if local_row <= 1
            else tables["backline_by_cost"].get(est_cost, [])
        )
        for cand in pool:
            if cand not in used_on_board:
                return cand, "proxy"
        if pool:
            return pool[0], "proxy"
    return None, "unmapped"


def _resolve_item_id(raw_name: Optional[str], tables: Mapping[str, Any]) -> Optional[str]:
    if not raw_name:
        return None
    raw_str = str(raw_name).strip()
    item_to_idx = tables["item_to_idx"]
    if raw_str in item_to_idx:
        return raw_str
    pack_item_aliases = tables.get("pack_item_aliases") or {}
    if raw_str in pack_item_aliases:
        al_i = pack_item_aliases[raw_str]
        if al_i in item_to_idx:
            return al_i
        if al_i in pack_item_aliases and pack_item_aliases[al_i] in item_to_idx:
            return pack_item_aliases[al_i]

    s = raw_str[3:] if raw_str.startswith("DA_") else raw_str
    s = s.replace("Component_", "")
    key = _norm(s)
    if not key:
        return None
    item_norm_map = tables["item_norm_map"]
    if key in item_norm_map:
        return item_norm_map[key]
    if key in ITEM_SYNONYMS:
        cand = ITEM_SYNONYMS[key]
        if cand in item_to_idx:
            return cand
        if cand in pack_item_aliases and pack_item_aliases[cand] in item_to_idx:
            return pack_item_aliases[cand]
    # Radiant variants: try exact S19 Radiant first, else base completed item
    m = re.match(r"^(.*?)_?radiant$", s, flags=re.IGNORECASE)
    if m:
        base_k = _norm(m.group(1))
        for rk in ("radiant" + base_k, base_k + "radiant"):
            if rk in item_norm_map:
                return item_norm_map[rk]
        if base_k in item_norm_map:
            return item_norm_map[base_k]
        if base_k in ITEM_SYNONYMS:
            cand = ITEM_SYNONYMS[base_k]
            if cand in item_to_idx:
                return cand
            if cand in pack_item_aliases and pack_item_aliases[cand] in item_to_idx:
                return pack_item_aliases[cand]
    return None


def _clean_unit_items(
    champ_id: str,
    raw_items: Sequence[str],
    tables: Mapping[str, Any],
) -> list[int]:
    kept_ids: list[str] = []
    innate = tables["champ_innate_traits"].get(champ_id, set())
    unique_set = tables["unique_items"]
    grants_trait = tables["item_grants_trait"]
    item_to_idx = tables["item_to_idx"]
    tg_ids = tables.get("thiefs_gloves_ids") or {"TFT_Item_ThiefsGloves"}

    for raw_it in raw_items:
        iid = _resolve_item_id(raw_it, tables)
        if not iid or iid not in item_to_idx:
            continue
        if any(x in tg_ids for x in kept_ids):
            continue
        if iid in tg_ids:
            if kept_ids:
                continue
            kept_ids.append(iid)
            break
        if len(kept_ids) >= 3:
            break
        if iid in unique_set and iid in kept_ids:
            continue
        tr = grants_trait.get(iid)
        if tr and (tr in innate or any(grants_trait.get(x) == tr for x in kept_ids)):
            continue
        kept_ids.append(iid)
    return [item_to_idx[iid] for iid in kept_ids]


def _nearest_free_slot(desired: int, occupied: set[int]) -> Optional[int]:
    if desired not in occupied:
        return desired
    r0, c0 = divmod(desired, 7)
    best: Optional[tuple[int, int]] = None
    for s in range(28):
        if s in occupied:
            continue
        r, c = divmod(s, 7)
        dist = abs(r - r0) * 10 + abs(c - c0)
        if best is None or dist < best[0]:
            best = (dist, s)
    return best[1] if best is not None else None


def _min_units_for_stage(stage: int) -> int:
    if stage <= 2:
        return 2
    if stage == 3:
        return 3
    if stage == 4:
        return 5
    return 6


def _extract_board_snapshot(
    pieces: Any,
    stage: int,
    level_hint: Optional[int],
    gold_hint: Optional[int],
    tables: Mapping[str, Any],
    bench_pieces: Any = None,
) -> tuple[Optional[dict[str, Any]], Counter]:
    stats: Counter = Counter()
    if not isinstance(pieces, dict) or not pieces:
        return None, stats

    # Process exact-mapped units first so proxy choices avoid colliding with exact champs on the board
    parsed_raw: list[tuple[int, dict[str, Any]]] = []
    for cell, u in pieces.items():
        if not isinstance(u, dict):
            continue
        slot = cell_to_local_slot(cell)
        if slot is None:
            continue
        parsed_raw.append((slot, u))
    if not parsed_raw:
        return None, stats

    parsed_raw.sort(key=lambda x: x[0])
    champ_to_idx = tables["champ_to_idx"]
    used_champs: set[str] = set()
    raw_name_to_cid: dict[str, str] = {}
    occupied_slots: set[int] = set()
    resolved_units: list[list[Any]] = []

    def _extract_raw_items(u_dict: Mapping[str, Any]) -> list[str]:
        raw_its = [u_dict.get(k) for k in ("item_1", "item_2", "item_3") if u_dict.get(k)]
        if not raw_its:
            raw_its = [x for x in (u_dict.get("items") or []) if x]
        return raw_its

    # First pass: exact mappings
    deferred: list[tuple[int, dict[str, Any]]] = []
    for slot, u in parsed_raw:
        local_row = slot // 7
        raw_nm = str(u.get("name") or "")
        cid, kind = _resolve_champion_id(raw_nm, local_row, stage, used_champs, tables)
        if kind == "exact" and cid is not None:
            free_slot = _nearest_free_slot(slot, occupied_slots)
            if free_slot is None:
                continue
            occupied_slots.add(free_slot)
            used_champs.add(cid)
            if raw_nm:
                raw_name_to_cid[raw_nm] = cid
            try:
                star = max(1, min(3, int(u.get("level") or 1)))
            except (TypeError, ValueError):
                star = 1
            item_idxs = _clean_unit_items(cid, _extract_raw_items(u), tables)
            resolved_units.append([champ_to_idx[cid], star, free_slot, item_idxs])
            stats["units_exact"] += 1
            stats["items_mapped"] += len(item_idxs)
        elif kind == "skip_summon":
            stats["units_summon_skipped"] += 1
        else:
            deferred.append((slot, u))

    # Second pass: proxy mappings (reusing same proxy if same raw_name repeats)
    for slot, u in deferred:
        local_row = slot // 7
        raw_nm = str(u.get("name") or "")
        if raw_nm and raw_nm in raw_name_to_cid:
            cid, kind = raw_name_to_cid[raw_nm], "proxy"
        else:
            cid, kind = _resolve_champion_id(raw_nm, local_row, stage, used_champs, tables)
        if cid is None:
            stats["units_unmapped"] += 1
            continue
        free_slot = _nearest_free_slot(slot, occupied_slots)
        if free_slot is None:
            continue
        occupied_slots.add(free_slot)
        used_champs.add(cid)
        if raw_nm:
            raw_name_to_cid[raw_nm] = cid
        try:
            star = max(1, min(3, int(u.get("level") or 1)))
        except (TypeError, ValueError):
            star = 1
        item_idxs = _clean_unit_items(cid, _extract_raw_items(u), tables)
        resolved_units.append([champ_to_idx[cid], star, free_slot, item_idxs])
        stats["units_proxy"] += 1
        stats["items_mapped"] += len(item_idxs)

    if len(resolved_units) < _min_units_for_stage(stage):
        stats["boards_too_small_dropped"] += 1
        return None, stats

    # Cap to 12 units (G2 Contract v1 board token limit)
    if len(resolved_units) > 12:
        resolved_units.sort(key=lambda x: (-x[1], -len(x[3]), x[2]))
        resolved_units = resolved_units[:12]
    resolved_units.sort(key=lambda x: x[2])

    # Extract optional bench snapshot (cell_1..cell_9 -> bench slot 0..8)
    resolved_bench: list[list[Any]] = []
    if isinstance(bench_pieces, dict) and bench_pieces:
        parsed_bench: list[tuple[int, dict[str, Any]]] = []
        for cell, u in bench_pieces.items():
            if not isinstance(u, dict):
                continue
            bslot = cell_to_bench_slot(cell)
            if bslot is None:
                continue
            parsed_bench.append((bslot, u))
        parsed_bench.sort(key=lambda x: x[0])
        used_bench_slots: set[int] = set()
        for bslot, u in parsed_bench:
            if bslot in used_bench_slots:
                continue
            raw_nm = str(u.get("name") or "")
            if raw_nm and raw_nm in raw_name_to_cid:
                cid = raw_name_to_cid[raw_nm]
                kind = "exact" if cid in tables["champ_to_idx"] else "proxy"
            else:
                cid, kind = _resolve_champion_id(raw_nm, 2, stage, used_champs, tables)
            if kind == "skip_summon":
                stats["bench_summon_skipped"] += 1
                continue
            if cid is None:
                stats["bench_unmapped"] += 1
                continue
            used_bench_slots.add(bslot)
            if raw_nm and raw_nm not in raw_name_to_cid:
                raw_name_to_cid[raw_nm] = cid
            try:
                star = max(1, min(3, int(u.get("level") or 1)))
            except (TypeError, ValueError):
                star = 1
            item_idxs = _clean_unit_items(cid, _extract_raw_items(u), tables)
            resolved_bench.append([champ_to_idx[cid], star, bslot, item_idxs])
            stats["bench_units_mapped"] += 1
            stats["bench_items_mapped"] += len(item_idxs)
        if resolved_bench:
            stats["rounds_with_bench"] += 1

    lvl = level_hint if (level_hint is not None and 1 <= level_hint <= 10) else len(resolved_units)
    lvl = max(lvl, len(resolved_units))
    lvl = max(1, min(10, int(lvl)))
    gold = max(0, min(100, int(gold_hint))) if gold_hint is not None else (20 if stage >= 3 else 10)

    snap: dict[str, Any] = {"level": lvl, "gold": gold, "units": resolved_units}
    if resolved_bench:
        snap["bench"] = resolved_bench
    return snap, stats


def _fast_check_diamond_plus_s19(fp: str) -> Optional[str]:
    """Reads the last 24 KB of a raw replay JSON to verify S19 + Diamond+ tier in ~50 us."""
    try:
        with open(fp, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            sz = fh.tell()
            fh.seek(max(0, sz - 24576))
            tail = fh.read()
        m_t = _TAIL_TIER_RE.search(tail)
        if not m_t:
            return None
        tier = m_t.group(1).decode("utf-8", "ignore").upper()
        if tier not in DIAMOND_PLUS_TIERS:
            return None
        m_s = _TAIL_SET_RE.search(tail)
        if not m_s or b"19" not in m_s.group(1):
            return None
        return tier
    except Exception:
        return None


def _process_file_chunk(
    args: tuple[list[tuple[str, str, str]], dict[str, Any], int, int],
) -> tuple[list[tuple[dict[str, Any], str]], dict[str, list[dict[str, Any]]], Counter]:
    eligible_entries, tables, min_traj_rounds, max_fallback_per_chunk_round = args
    trajectories: list[tuple[dict[str, Any], str]] = []
    fallback_boards: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stats: Counter = Counter()

    for fp, tier, split_key in eligible_entries:
        stats[f"tier_{tier}"] += 1
        try:
            with open(fp, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            stats["parse_errors"] += 1
            continue

        portal = str(d.get("portal") or "")
        stats[f"portal_{portal or 'NONE'}"] += 1

        sd = d.get("stage_data")
        if isinstance(sd, str):
            try:
                sd = json.loads(sd)
            except Exception:
                stats["stage_data_errors"] += 1
                continue
        if not isinstance(sd, list):
            continue

        uuid = Path(fp).stem
        traj_rounds: dict[str, dict[str, Any]] = {}

        for s in sd:
            if not isinstance(s, dict):
                continue
            mi = s.get("match_info") or {}
            rt = mi.get("round_type") or {}
            if rt.get("type") != "PVP":
                continue
            sr = rt.get("stage")
            if not sr or "-" not in str(sr):
                continue
            sr_str = str(sr)
            try:
                stage = int(sr_str.split("-")[0])
            except ValueError:
                continue
            if stage < 2:
                continue

            me = s.get("me") or {}
            lvl_hint: Optional[int] = None
            gold_hint: Optional[int] = None
            try:
                xp_lvl = (me.get("xp") or {}).get("level")
                if xp_lvl is not None:
                    lvl_hint = int(xp_lvl)
            except (TypeError, ValueError):
                pass
            try:
                g_val = me.get("gold")
                if g_val not in (None, ""):
                    gold_hint = int(g_val)
            except (TypeError, ValueError):
                pass

            bd = s.get("board") or {}
            bench_dict = (s.get("bench") or {}).get("bench_pieces")
            self_snap, st1 = _extract_board_snapshot(
                bd.get("board_pieces"),
                stage,
                lvl_hint,
                gold_hint,
                tables,
                bench_pieces=bench_dict,
            )
            stats.update(st1)
            if self_snap is not None:
                traj_rounds[sr_str] = self_snap
                stats["self_boards_kept"] += 1

            opp_snap, st2 = _extract_board_snapshot(bd.get("opponent_board_pieces"), stage, None, None, tables)
            stats.update(st2)
            if opp_snap is not None:
                stats["opp_boards_kept"] += 1
                if len(fallback_boards[sr_str]) < max_fallback_per_chunk_round:
                    fallback_boards[sr_str].append(opp_snap)

        if len(traj_rounds) >= min_traj_rounds:
            traj_obj: dict[str, Any] = {
                "id": uuid,
                "tier": tier,
                "weight": float(TIER_WEIGHTS.get(tier, 1.0)),
                "portal": portal,
                "rounds": traj_rounds,
            }
            trajectories.append((traj_obj, split_key))
            stats["trajectories_kept"] += 1
        else:
            stats["trajectories_too_short"] += 1

    return trajectories, dict(fallback_boards), stats


def extract_final_placement(d: Mapping[str, Any], sd: Sequence[Mapping[str, Any]]) -> Optional[int]:
    """Extracts exact final placement `1..8` from a replay's terminal roster / `me` state."""
    me_name = str(d.get("summoner_name") or "").strip()
    me_tag = str(d.get("tagline") or "").strip().lower()

    for s in reversed(sd):
        if not isinstance(s, dict):
            continue
        ps = (s.get("roster") or {}).get("player_status") or {}
        if isinstance(ps, dict):
            entry = ps.get(me_name)
            if not isinstance(entry, dict) and me_name:
                me_low = me_name.lower()
                for k, v in ps.items():
                    if not isinstance(v, dict):
                        continue
                    if k.strip().lower() == me_low or (
                        me_tag and str(v.get("tag_line") or "").strip().lower() == me_tag
                    ):
                        entry = v
                        break
            if isinstance(entry, dict):
                try:
                    rk = int(entry.get("rank") or 0)
                    if 1 <= rk <= 8:
                        return rk
                except (TypeError, ValueError):
                    pass
        me = s.get("me") or {}
        try:
            rk = int(me.get("rank") or 0)
            if 1 <= rk <= 8:
                return rk
        except (TypeError, ValueError):
            pass
    return None


def assign_lobby_split_v2(riot_lobby_id: str) -> str:
    """Assigns deterministic lobby split matching `export_benchmark.py` (`train` 67%, `val` 16.5%, `holdout_test` 16.5%)."""
    h_split = hashlib.sha256(f"tft_s19_lobby_split_v2:{riot_lobby_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(h_split[:4], "big") % 10000
    if bucket < 6700:
        return "train"
    if bucket < 8350:
        return "val"
    return "holdout_test"


def _process_file_chunk_v5(
    args: tuple[list[tuple[str, str, str]], dict[str, Any], int],
) -> tuple[list[dict[str, Any]], Counter]:
    """Single-pass worker extracting trajectory + server/datetime/roster + real_placement for v5 dual-track pools."""
    eligible_entries, tables, min_traj_rounds = args
    rows: list[dict[str, Any]] = []
    stats: Counter = Counter()

    for fp, tier, split_key in eligible_entries:
        stats[f"tier_{tier}"] += 1
        uuid = Path(fp).stem
        try:
            with open(fp, "rb") as fh:
                d = json.loads(fh.read())
        except Exception:
            stats["parse_errors"] += 1
            continue

        sd = d.get("stage_data")
        if isinstance(sd, str):
            try:
                sd = json.loads(sd)
            except Exception:
                stats["stage_data_errors"] += 1
                continue
        if not isinstance(sd, list) or len(sd) < 2:
            stats["too_short"] += 1
            continue

        ow_mid = str(d.get("match_id") or uuid)
        srv = str(d.get("server") or "UNKNOWN")
        dt = int(d.get("datetime")) if isinstance(d.get("datetime"), (int, float)) else 0
        portal = str(d.get("portal") or "")
        stats[f"portal_{portal or 'NONE'}"] += 1
        real_placement = extract_final_placement(d, sd)
        if real_placement is not None:
            stats[f"placement_{real_placement}"] += 1
        else:
            stats["placement_none"] += 1

        roster_tuple: Optional[tuple[str, ...]] = None
        for s in sd:
            if not isinstance(s, dict):
                continue
            for fld in ("round_start_health", "roster"):
                ps = (s.get(fld) or {}).get("player_status")
                if isinstance(ps, dict) and len(ps) >= 6:
                    roster_tuple = tuple(
                        sorted(f"{k}#{(v or {}).get('tag_line', '')}" for k, v in ps.items())
                    )
                    break
            if roster_tuple:
                break

        traj_rounds: dict[str, dict[str, Any]] = {}
        for s in sd:
            if not isinstance(s, dict):
                continue
            mi = s.get("match_info") or {}
            rt = mi.get("round_type") or {}
            if rt.get("type") != "PVP":
                continue
            sr = rt.get("stage")
            if not sr or "-" not in str(sr):
                continue
            sr_str = str(sr)
            try:
                stage = int(sr_str.split("-")[0])
            except ValueError:
                continue
            if stage < 2:
                continue

            me = s.get("me") or {}
            lvl_hint: Optional[int] = None
            gold_hint: Optional[int] = None
            try:
                xp_lvl = (me.get("xp") or {}).get("level")
                if xp_lvl is not None:
                    lvl_hint = int(xp_lvl)
            except (TypeError, ValueError):
                pass
            try:
                g_val = me.get("gold")
                if g_val not in (None, ""):
                    gold_hint = int(g_val)
            except (TypeError, ValueError):
                pass

            bd = s.get("board") or {}
            bench_dict = (s.get("bench") or {}).get("bench_pieces")
            self_snap, st1 = _extract_board_snapshot(
                bd.get("board_pieces"),
                stage,
                lvl_hint,
                gold_hint,
                tables,
                bench_pieces=bench_dict,
            )
            stats.update(st1)
            if self_snap is not None:
                traj_rounds[sr_str] = self_snap
                stats["self_boards_kept"] += 1

        has_traj = len(traj_rounds) >= min_traj_rounds
        if has_traj:
            stats["trajectories_kept"] += 1
        else:
            stats["trajectories_too_short"] += 1

        rows.append(
            {
                "fp": fp,
                "uuid": uuid,
                "ow_mid": ow_mid,
                "srv": srv,
                "dt": dt,
                "tier": tier,
                "split_key": split_key,
                "portal": portal,
                "real_placement": real_placement,
                "roster_tuple": roster_tuple,
                "rounds": traj_rounds if has_traj else None,
            }
        )

    return rows, stats


def _cluster_riot_lobbies(rows: list[dict[str, Any]]) -> None:
    """In-place union-find assigning `riot_lobby_id` & `split` over `(server, >=6 shared roster players, 35min)`."""
    n = len(rows)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roster_sets = [set(r["roster_tuple"]) if r["roster_tuple"] else set() for r in rows]
    by_player_srv: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        srv = r["srv"]
        for p in roster_sets[idx]:
            by_player_srv[(srv, p)].append(idx)

    window_ms = 35 * 60 * 1000
    for idxs in by_player_srv.values():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda i: rows[i]["dt"])
        for a_pos, ia in enumerate(idxs):
            dta = rows[ia]["dt"]
            sa = roster_sets[ia]
            for b_pos in range(a_pos + 1, len(idxs)):
                ib = idxs[b_pos]
                if rows[ib]["dt"] - dta > window_ms:
                    break
                if find(ia) == find(ib):
                    continue
                if len(sa & roster_sets[ib]) >= 6:
                    union(ia, ib)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_map[find(idx)].append(idx)

    for grp_idxs in comp_map.values():
        grp_idxs.sort(key=lambda i: (rows[i]["dt"], rows[i]["uuid"]))
        r0 = rows[grp_idxs[0]]
        rp = r0["roster_tuple"]
        if rp:
            h = hashlib.sha256(f"{r0['srv']}|{'|'.join(rp)}|{r0['dt'] // 1800000}".encode("utf-8")).hexdigest()[:20]
            lid = f"lobby_{h}"
        else:
            h = hashlib.sha256(f"single|{r0['ow_mid']}".encode("utf-8")).hexdigest()[:20]
            lid = f"single_{h}"
        sp = assign_lobby_split_v2(lid)
        for i in grp_idxs:
            rows[i]["riot_lobby_id"] = lid
            rows[i]["split"] = sp


def _build_stratified_trajs(raw_trajs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Builds a rank-balanced (`1..8` equal 1/8 weight, mean placement = `4.5000`) stratified trajectory list."""
    by_rank: dict[int, list[dict[str, Any]]] = {p: [] for p in range(1, 9)}
    for tr in raw_trajs:
        pl = tr.get("real_placement")
        if isinstance(pl, int) and 1 <= pl <= 8:
            by_rank[pl].append(tr)

    out: list[dict[str, Any]] = []
    rank_counts: dict[str, int] = {}
    for p in range(1, 9):
        grp = by_rank[p]
        rank_counts[str(p)] = len(grp)
        if not grp:
            continue
        raw_sum = sum(float(t["weight"]) for t in grp)
        scale = (1.0 / 8.0) / max(1e-9, raw_sum)
        for t in grp:
            tc = dict(t)
            # Scale into clean ~1.0 range while keeping exact 1/8 weight share per rank 1..8
            tc["weight"] = round(max(0.01, float(t["weight"]) * scale * len(raw_trajs)), 6)
            out.append(tc)

    out.sort(key=lambda x: x["id"])
    w_tot = sum(float(t["weight"]) for t in out)
    w_mean_place = (
        sum(float(t["weight"]) * int(t["real_placement"]) for t in out) / max(1e-9, w_tot)
        if out
        else 0.0
    )
    unw_places = [int(t["real_placement"]) for t in raw_trajs if isinstance(t.get("real_placement"), int)]
    raw_unweighted_mean = sum(unw_places) / max(1, len(unw_places)) if unw_places else 0.0
    raw_w_pairs = [(float(t["weight"]), int(t["real_placement"])) for t in raw_trajs if isinstance(t.get("real_placement"), int)]
    raw_weighted_mean = (
        sum(w * p for w, p in raw_w_pairs) / max(1e-9, sum(w for w, _ in raw_w_pairs))
        if raw_w_pairs
        else 0.0
    )
    return out, {
        "count": len(out),
        "rank_counts": rank_counts,
        "stratified_weighted_mean_placement": round(w_mean_place, 4),
        "expected_7peer_lobby_quota": "{1-2 x2, 3-4 x2, 5-6 x2, 7-8 x1}",
        "raw_unweighted_mean_placement": round(raw_unweighted_mean, 4),
        "raw_tier_weighted_mean_placement": round(raw_weighted_mean, 4),
    }


def build_v5_dual_track_peer_pools(
    raw_dir: str | Path,
    pack_dir: str | Path,
    out_dir: str | Path,
    *,
    state_dir: Optional[str | Path] = None,
    include_emerald_from_dplus_players: bool = True,
    min_traj_rounds: int = 6,
    num_workers: int = 12,
    max_files: Optional[int] = None,
) -> dict[str, Any]:
    """Builds `peer_pools_v5/` with strict `riot_lobby_id` split isolation, zero `round_fallback`
    zombie resurrection, `Stratified-0xFE` (`stratified_diamond_plus_{train,val,holdout}_pool.json`),
    `Raw-MetaTFT-0xFE` (`raw_diamond_plus_{train,val,holdout}_pool.json`), and `lobby_split_index_v5.json`."""
    t0 = time.perf_counter()
    raw_path = Path(raw_dir)
    pack_path = Path(pack_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tables = _load_pack_tables(pack_path)
    eligible, dstats = discover_eligible_replay_files(
        raw_path,
        state_dir=state_dir,
        include_emerald_from_dplus_players=include_emerald_from_dplus_players,
        num_workers=num_workers,
        max_files=max_files,
    )

    workers = max(1, min(int(num_workers), os.cpu_count() or 1, max(1, len(eligible))))
    chunks = [eligible[i::workers] for i in range(workers)]
    agg_stats: Counter = Counter()
    all_rows: list[dict[str, Any]] = []

    if eligible:
        if workers == 1:
            results = [_process_file_chunk_v5((chunks[0], tables, int(min_traj_rounds)))]
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(
                    ex.map(
                        _process_file_chunk_v5,
                        [(c, tables, int(min_traj_rounds)) for c in chunks],
                    )
                )
        for rows_c, st_c in results:
            all_rows.extend(rows_c)
            agg_stats.update(st_c)

    _cluster_riot_lobbies(all_rows)

    lobbies_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "holdout_test": set()}
    raw_trajs_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "holdout_test": []}
    lobby_index_records: dict[str, dict[str, Any]] = {}

    for r in all_rows:
        sp = r["split"]
        lid = r["riot_lobby_id"]
        lobbies_by_split[sp].add(lid)
        lobby_index_records[r["fp"]] = {
            "uuid": r["uuid"],
            "riot_lobby_id": lid,
            "split": sp,
            "tier": r["tier"],
            "real_placement": r["real_placement"],
        }
        if r["rounds"] is not None:
            raw_trajs_by_split[sp].append(
                {
                    "id": r["uuid"],
                    "tier": r["tier"],
                    "weight": float(TIER_WEIGHTS.get(r["tier"], 1.0)),
                    "portal": r["portal"],
                    "real_placement": r["real_placement"],
                    "riot_lobby_id": lid,
                    "rounds": r["rounds"],
                }
            )

    # Hard cryptographic verification of ZERO lobby overlap across train / val / holdout_test!
    assert len(lobbies_by_split["train"] & lobbies_by_split["val"]) == 0
    assert len(lobbies_by_split["train"] & lobbies_by_split["holdout_test"]) == 0
    assert len(lobbies_by_split["val"] & lobbies_by_split["holdout_test"]) == 0

    tiers_included = sorted(DIAMOND_PLUS_TIERS)
    if include_emerald_from_dplus_players:
        tiers_included = ["EMERALD_DPLUS"] + tiers_included

    def _make_v5_payload(split_name: str, trajs: list[dict[str, Any]], stratified: bool) -> dict[str, Any]:
        return {
            "schema_version": 3,
            "split": split_name,
            "stratified": bool(stratified),
            "anti_zombie_no_round_fallback": True,
            "set_id": tables["set_id"],
            "patch": tables["patch"],
            "tiers_included": tiers_included,
            "includes_bench": True,
            "includes_portal": True,
            "includes_real_placement": True,
            "includes_riot_lobby_id": True,
            "champions": tables["champ_ids"],
            "items": tables["item_ids"],
            "trajectories": sorted(trajs, key=lambda x: x["id"]),
            "round_fallback": {},
        }

    split_summaries: dict[str, Any] = {}
    file_map = {
        "train": ("stratified_diamond_plus_train_pool.json", "raw_diamond_plus_train_pool.json"),
        "val": ("stratified_diamond_plus_val_pool.json", "raw_diamond_plus_val_pool.json"),
        "holdout_test": ("stratified_diamond_plus_holdout_pool.json", "raw_diamond_plus_holdout_pool.json"),
    }

    for sp, (strat_fn, raw_fn) in file_map.items():
        r_list = raw_trajs_by_split[sp]
        s_list, st_meta = _build_stratified_trajs(r_list)
        strat_path = out_path / strat_fn
        raw_path_out = out_path / raw_fn
        strat_path.write_text(
            json.dumps(_make_v5_payload(f"{sp}_stratified", s_list, True), separators=(",", ":")),
            encoding="utf-8",
        )
        raw_path_out.write_text(
            json.dumps(_make_v5_payload(f"{sp}_raw", r_list, False), separators=(",", ":")),
            encoding="utf-8",
        )
        split_summaries[sp] = {
            "distinct_riot_lobbies": len(lobbies_by_split[sp]),
            "raw_trajectories": len(r_list),
            "stratified_trajectories": len(s_list),
            "stratified_pool_path": str(strat_path),
            "raw_pool_path": str(raw_path_out),
            **st_meta,
        }

    lobby_index_path = out_path / "lobby_split_index_v5.json"
    lobby_index_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "hash_rule": "sha256('tft_s19_lobby_split_v2:' + riot_lobby_id) % 10000 -> train [0,6700), val [6700,8350), holdout_test [8350,10000)",
                "zero_lobby_overlap_verified": True,
                "files": lobby_index_records,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    summary = {
        "schema_version": 3,
        "raw_dir": str(raw_path),
        "pack_dir": str(pack_path),
        "set_id": tables["set_id"],
        "patch": tables["patch"],
        "eligible_files": len(eligible),
        "parsed_files": len(all_rows),
        "zero_lobby_overlap_verified": True,
        "lobby_index_path": str(lobby_index_path),
        "splits": split_summaries,
        "units_exact": int(agg_stats["units_exact"]),
        "units_proxy": int(agg_stats["units_proxy"]),
        "units_unmapped": int(agg_stats["units_unmapped"]),
        "items_mapped": int(agg_stats["items_mapped"]),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_path / "peer_pools_v5_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def is_val_split_key(split_key: str, val_fraction: float) -> bool:
    if val_fraction <= 0.0:
        return False
    h = int(hashlib.sha256(split_key.encode("utf-8")).hexdigest()[:8], 16)
    return (h / float(0xFFFFFFFF)) < float(val_fraction)


def build_diamond_plus_peer_pools(
    raw_dir: str | Path,
    pack_dir: str | Path,
    out_dir: str | Path,
    *,
    state_dir: Optional[str | Path] = None,
    include_emerald_from_dplus_players: bool = True,
    val_fraction: float = 0.05,
    min_traj_rounds: int = 6,
    max_fallback_per_round: int = 600,
    num_workers: int = 12,
    max_files: Optional[int] = None,
) -> dict[str, Any]:
    """Builds compact train & held-out validation Diamond+ (+ Emerald-by-D+) human peer board pools
    including board units, stars, hex positions, items, level, gold, bench, and portal."""
    t0 = time.perf_counter()
    raw_path = Path(raw_dir)
    pack_path = Path(pack_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tables = _load_pack_tables(pack_path)
    eligible, dstats = discover_eligible_replay_files(
        raw_path,
        state_dir=state_dir,
        include_emerald_from_dplus_players=include_emerald_from_dplus_players,
        num_workers=num_workers,
        max_files=max_files,
    )

    workers = max(1, min(int(num_workers), os.cpu_count() or 1, max(1, len(eligible))))
    chunks = [eligible[i::workers] for i in range(workers)]
    fb_cap_chunk = max(32, (int(max_fallback_per_round) // workers) + 16)

    train_trajs: list[dict[str, Any]] = []
    val_trajs: list[dict[str, Any]] = []
    train_fb: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_fb: dict[str, list[dict[str, Any]]] = defaultdict(list)
    agg_stats: Counter = Counter()

    if not eligible:
        results = []
    elif workers == 1:
        results = [_process_file_chunk((chunks[0], tables, int(min_traj_rounds), fb_cap_chunk))]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(
                ex.map(
                    _process_file_chunk,
                    [(c, tables, int(min_traj_rounds), fb_cap_chunk) for c in chunks],
                )
            )

    for trajs_c, fb_c, st_c in results:
        agg_stats.update(st_c)
        for tr, split_key in trajs_c:
            if is_val_split_key(split_key, val_fraction):
                val_trajs.append(tr)
            else:
                train_trajs.append(tr)
        for sr, b_list in fb_c.items():
            for idx, b in enumerate(b_list):
                if val_fraction > 0.0 and (idx % max(2, int(round(1.0 / val_fraction))) == 0):
                    if len(val_fb[sr]) < max(64, int(max_fallback_per_round) // 4):
                        val_fb[sr].append(b)
                else:
                    if len(train_fb[sr]) < int(max_fallback_per_round):
                        train_fb[sr].append(b)

    # Also ensure every stage_round present in trajectories has fallback entries
    for trajs, fb_map, cap in (
        (train_trajs, train_fb, int(max_fallback_per_round)),
        (val_trajs, val_fb, max(64, int(max_fallback_per_round) // 4)),
    ):
        for tr in trajs:
            for sr, snap in tr["rounds"].items():
                if len(fb_map[sr]) < cap:
                    fb_map[sr].append(snap)

    train_trajs.sort(key=lambda x: x["id"])
    val_trajs.sort(key=lambda x: x["id"])

    tiers_included = sorted(DIAMOND_PLUS_TIERS)
    if include_emerald_from_dplus_players:
        tiers_included = ["EMERALD_DPLUS"] + tiers_included

    def _make_payload(split_name: str, trajs: list[dict[str, Any]], fb: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "split": split_name,
            "set_id": tables["set_id"],
            "patch": tables["patch"],
            "tiers_included": tiers_included,
            "includes_bench": True,
            "includes_portal": True,
            "champions": tables["champ_ids"],
            "items": tables["item_ids"],
            "trajectories": trajs,
            "round_fallback": {k: fb[k] for k in sorted(fb.keys())},
        }

    train_pool_path = out_path / "diamond_plus_peer_train_pool.json"
    val_pool_path = out_path / "diamond_plus_peer_val_pool.json"
    summary_path = out_path / "diamond_plus_peer_pool_summary.json"

    train_payload = _make_payload("train", train_trajs, train_fb)
    val_payload = _make_payload("val", val_trajs, val_fb)

    train_pool_path.write_text(json.dumps(train_payload, separators=(",", ":")), encoding="utf-8")
    val_pool_path.write_text(json.dumps(val_payload, separators=(",", ":")), encoding="utf-8")

    # Compute rich per-round summary stats (including bench & portal)
    round_counts: Counter = Counter()
    round_unit_sum: Counter = Counter()
    round_bench_sum: Counter = Counter()
    round_star_sum: Counter = Counter()
    round_item_sum: Counter = Counter()
    portal_counts: Counter = Counter()
    for tr in train_trajs + val_trajs:
        portal_counts[tr.get("portal") or "NONE"] += 1
    for tr in train_trajs:
        for sr, snap in tr["rounds"].items():
            round_counts[sr] += 1
            us = snap["units"]
            bs = snap.get("bench") or []
            round_unit_sum[sr] += len(us)
            round_bench_sum[sr] += len(bs)
            round_star_sum[sr] += sum(u[1] for u in us)
            round_item_sum[sr] += sum(len(u[3]) for u in us)

    per_round_summary = {
        sr: {
            "train_traj_boards": round_counts[sr],
            "fallback_boards": len(train_fb.get(sr, [])),
            "mean_units": round(round_unit_sum[sr] / max(1, round_counts[sr]), 2),
            "mean_bench": round(round_bench_sum[sr] / max(1, round_counts[sr]), 2),
            "mean_star": round(round_star_sum[sr] / max(1, round_unit_sum[sr]), 3),
            "mean_items": round(round_item_sum[sr] / max(1, round_counts[sr]), 2),
        }
        for sr in sorted(round_counts.keys())
    }

    summary = {
        "schema_version": 2,
        "raw_dir": str(raw_path),
        "pack_dir": str(pack_path),
        "include_emerald_from_dplus_players": bool(include_emerald_from_dplus_players),
        "total_raw_files_scanned": int(dstats.get("total_raw_files_scanned", 0)),
        "total_s19_files": int(dstats.get("total_s19_files", 0)),
        "eligible_files": len(eligible),
        "direct_dplus_files": int(dstats.get("direct_dplus_files", 0)),
        "emerald_dplus_files": int(dstats.get("emerald_dplus_files", 0)),
        "train_pool_path": str(train_pool_path),
        "train_pool_bytes": train_pool_path.stat().st_size,
        "val_pool_path": str(val_pool_path),
        "val_pool_bytes": val_pool_path.stat().st_size,
        "train_trajectories": len(train_trajs),
        "val_trajectories": len(val_trajs),
        "tier_counts": {t: int(agg_stats.get(f"tier_{t}", 0)) for t in tiers_included},
        "portal_counts": dict(portal_counts.most_common(20)),
        "units_exact": int(agg_stats["units_exact"]),
        "units_proxy": int(agg_stats["units_proxy"]),
        "units_summon_skipped": int(agg_stats["units_summon_skipped"]),
        "units_unmapped": int(agg_stats["units_unmapped"]),
        "items_mapped": int(agg_stats["items_mapped"]),
        "bench_units_mapped": int(agg_stats["bench_units_mapped"]),
        "bench_items_mapped": int(agg_stats["bench_items_mapped"]),
        "rounds_with_bench": int(agg_stats["rounds_with_bench"]),
        "self_boards_kept": int(agg_stats["self_boards_kept"]),
        "opp_boards_kept": int(agg_stats["opp_boards_kept"]),
        "boards_too_small_dropped": int(agg_stats["boards_too_small_dropped"]),
        "per_round_summary": per_round_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build Diamond+ (& Emerald-by-D+) human peer board pools for VecMacroEnv.")
    ap.add_argument("--raw-dir", default=r"E:\TFT\data\metatft_positions\raw")
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--pack-dir", default=r"E:\TFT\data\s19_live_v5")
    ap.add_argument(
        "--out-dir",
        default=r"E:\TFT\data\m5_artifacts\gpu_train\runs\s19_28m_live_v5\peer_pools_v5",
    )
    ap.add_argument("--v5-dual-track", action="store_true", help="Build riot_lobby_id-isolated Stratified-0xFE & Raw-MetaTFT-0xFE v5 pools.")
    ap.add_argument("--no-emerald-dplus", action="store_true")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.v5_dual_track:
        res = build_v5_dual_track_peer_pools(
            args.raw_dir,
            args.pack_dir,
            args.out_dir,
            state_dir=args.state_dir,
            include_emerald_from_dplus_players=not args.no_emerald_dplus,
            num_workers=args.workers,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        res = build_diamond_plus_peer_pools(
            args.raw_dir,
            args.pack_dir,
            args.out_dir,
            state_dir=args.state_dir,
            include_emerald_from_dplus_players=not args.no_emerald_dplus,
            val_fraction=args.val_fraction,
            num_workers=args.workers,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "per_round_summary"}, indent=2))
        print("\nKey rounds:")
        for sr in ("2-1", "2-5", "3-2", "3-5", "4-1", "4-2", "4-5", "5-1", "5-5", "6-1", "6-5"):
            if sr in res["per_round_summary"]:
                print(f"  {sr}: {res['per_round_summary'][sr]}")
