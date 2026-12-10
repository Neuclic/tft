/* ==========================================================================
   TFT S19 AI Live Full-Game Spectator — Frontend Engine & High-DPI Canvas
   Zero external dependencies (pure ES2020 + HTML5 Canvas2D).
   Exact odd-r 8x7 hex geometry matching crates/tft-board/src/lib.rs.
   ========================================================================== */
(() => {
  'use strict';

  // =========================================================================
  // 1. EXACT HEX GEOMETRY & S19 CONSTANTS
  // =========================================================================
  const BOARD_ROWS = 8;
  const BOARD_COLS = 7;
  const BOARD_TILES = 56;
  const SQRT3 = Math.sqrt(3);
  const SQRT3_OVER_2 = 0.8660254;
  const HEX_R_UNIT = 1.0 / SQRT3;

  // Canonical 1920x1080 carousel & orb anchors from autotft_bridge/layout_1080p.py
  const CAROUSEL_CX = 950;
  const CAROUSEL_CY = 440;
  const CAROUSEL_R = 240;

  const XP_TABLE = { 1: 2, 2: 2, 3: 6, 4: 10, 5: 20, 6: 36, 7: 48, 8: 76, 9: 84 };
  const CHALLENGER_LP = [35, 25, 18, 10, -12, -25, -45, -80];
  const CANVAS_FONT_UI = '"PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';

  const COST_COLORS = {
    1: '#94a3b8',
    2: '#22c55e',
    3: '#38bdf8',
    4: '#c084fc',
    5: '#fbbf24',
  };

  const ORB_COLORS = {
    gray: { fill: '#cbd5e1', glow: 'rgba(203, 213, 225, 0.55)', label: '灰球' },
    blue: { fill: '#38bdf8', glow: 'rgba(56, 189, 248, 0.65)', label: '蓝球' },
    gold: { fill: '#fbbf24', glow: 'rgba(251, 191, 36, 0.72)', label: '金球' },
    prismatic: { fill: '#e879f9', glow: 'rgba(232, 121, 249, 0.8)', label: '彩球' },
  };

  function tileRow(tid) { return Math.floor(tid / BOARD_COLS); }
  function tileCol(tid) { return tid % BOARD_COLS; }
  function tileCenterXY(tid) {
    const r = tileRow(tid);
    const c = tileCol(tid);
    return {
      x: c + ((r & 1) ? 0.5 : 0.0),
      y: r * SQRT3_OVER_2,
    };
  }
  function rcCenterXY(r, c) {
    return {
      x: c + ((r & 1) ? 0.5 : 0.0),
      y: r * SQRT3_OVER_2,
    };
  }

  // =========================================================================
  // 2. CHINESE LOCALIZATION FALLBACK MAPS (S19)
  // =========================================================================
  const ZH_CHAMPIONS = {
    TFT19_Kennen: '凯南', TFT19_Lillia: '莉莉娅', TFT19_Olaf: '奥拉夫', TFT19_Elise: '伊莉丝',
    TFT19_Ziggs: '吉格斯', TFT19_Kobuko: '可酷伯', TFT19_Varus: '韦鲁斯', TFT19_Katarina: '卡特琳娜',
    TFT19_Taric: '塔里克', TFT19_Gnar: '纳尔', TFT19_Neeko: '妮蔻', TFT19_Sett: '瑟提',
    TFT19_Zoe: '佐伊', TFT19_Annie: '安妮', TFT19_Ashe: '艾希', TFT19_Samira: '莎弥拉',
    TFT19_Lulu: '璐璐', TFT19_Tristana: '崔丝塔娜', TFT19_Seraphine: '萨勒芬妮', TFT19_Jax: '贾克斯',
    TFT19_Gragas: '古拉加斯', TFT19_Illaoi: '俄洛伊', TFT19_Renekton: '雷克顿', TFT19_Qiyana: '奇亚娜',
    TFT19_Lux: '拉克丝', TFT19_Ezreal: '伊泽瑞尔', TFT19_Ekko: '艾克', TFT19_Evelynn: '伊芙琳',
    TFT19_Tibbers: '提伯斯', TFT19_Amumu: '阿木木', TFT19_KaiSa: '卡莎', TFT19_Viego: '佛耶戈',
    TFT19_Bard: '巴德', TFT19_Braum: '布隆', TFT19_Draven: '德莱文', TFT19_Senna: '赛娜',
    TFT19_Swain: '斯维因', TFT19_Malzahar: '玛尔扎哈', TFT19_KSante: '奎桑提', TFT19_Ahri: '阿狸',
    TFT19_Jinx: '金克丝', TFT19_Kayle: '凯尔', TFT19_Alune: '拉露恩', TFT19_Alistar: '阿利斯塔',
    TFT19_Thresh: '锤石', TFT19_Vayne: '薇恩', TFT19_Wukong: '孙悟空', TFT19_Garen: '盖伦',
    TFT19_Mordekaiser: '莫德凯撒', TFT19_MissFortune: '厄运小姐', TFT19_Zed: '劫', TFT19_Pyke: '派克',
    TFT19_AkaliKDA: '阿卡丽(KDA)', TFT19_AkaliTD: '阿卡丽(真伤)', TFT19_Karthus: '卡尔萨斯',
    TFT19_Xayah: '霞', TFT19_Kayn: '凯隐', TFT19_Sona: '娑娜', TFT19_Rakan: '洛',
    TFT19_Smeech: '史密奇', TFT19_Jhin: '烬', TFT19_Yorick: '约里克',
    TFT19_Darius: '德莱厄斯', TFT19_Shen: '慎', TFT19_Sejuani: '瑟庄妮', TFT19_Yasuo: '亚索',
  };

  const ZH_ITEMS = {
    TFT_Item_BFSword: '大剑', TFT_Item_RecurveBow: '反曲弓', TFT_Item_NeedlesslyLargeRod: '大棒',
    TFT_Item_TearOfTheGoddess: '眼泪', TFT_Item_ChainVest: '锁子甲', TFT_Item_NegatronCloak: '斗篷',
    TFT_Item_GiantsBelt: '腰带', TFT_Item_SparringGloves: '拳套', TFT_Item_Spatula: '金铲铲',
    TFT_Item_Deathblade: '死亡之刃', TFT_Item_GiantSlayer: '巨人杀手', TFT_Item_HextechGunblade: '科技枪',
    TFT_Item_SpearOfShojin: '青龙刀', TFT_Item_EdgeOfNight: '夜之锋刃', TFT_Item_Bloodthirster: '饮血剑',
    TFT_Item_SteraksGage: '血手', TFT_Item_InfinityEdge: '无尽之刃', TFT_Item_RedBuff: '红霸符',
    TFT_Item_GuinsoosRageblade: '羊刀', TFT_Item_StatikkShiv: '电刀', TFT_Item_TitansResolve: '泰坦',
    TFT_Item_RunaansHurricane: '飓风', TFT_Item_NashorsTooth: '纳什之牙', TFT_Item_LastWhisper: '轻语',
    TFT_Item_RabadonsDeathcap: '帽子', TFT_Item_ArchangelsStaff: '大天使', TFT_Item_Crownguard: '冕卫',
    TFT_Item_IonicSpark: '离子火花', TFT_Item_Morellonomicon: '鬼书', TFT_Item_JeweledGauntlet: '法爆',
    TFT_Item_BlueBuff: '蓝霸符', TFT_Item_ProtectorsVow: '圣盾誓约', TFT_Item_AdaptiveHelm: '适应头盔',
    TFT_Item_Redemption: '救赎', TFT_Item_HandOfJustice: '正义之手', TFT_Item_BrambleVest: '反甲',
    TFT_Item_GargoyleStoneplate: '板甲', TFT_Item_SunfireCape: '日炎', TFT_Item_SteadfastHeart: '坚定之心',
    TFT_Item_DragonsClaw: '龙牙', TFT_Item_Evenshroud: '薄暮法袍', TFT_Item_Quicksilver: '水银',
    TFT_Item_WarmogsArmor: '狂徒', TFT_Item_Guardbreaker: '破防者', TFT_Item_ThiefsGloves: '窃贼手套',
    TFT_Item_ForceOfNature: '金铲冠冕',
    TFT_Consumable_ItemRemover: '拆卸器', TFT_Consumable_ItemReforger: '重铸器',
    TFT_Consumable_ChampionDuplicator: '妮蔻复制器', TFT_Consumable_LesserChampionDuplicator: '小复制器',
    TFT_Consumable_ChampionDuplicator_I: '微复制器',
    TFT_Item_MagneticRemover: '拆卸器', TFT_Item_Reforger: '重铸器',
    TFT_Item_ChampionDuplicator: '妮蔻复制器', TFT_Item_LesserChampionDuplicator: '小复制器',
    DA_Consumable_ItemRemover: '拆卸器', DA_Consumable_GoldenItemRemover: '金拆卸器',
    DA_Reforger: '重铸器',
    DA_Consumable_ChampionDuplicator: '妮蔻复制器', DA_Consumable_LesserChampionDuplicator: '小复制器',
    DA_ThiefsGloves: '窃贼手套', DA_ThiefsGlovesRadiant: '光明·窃贼手套',
    TFT19_Item_KDAEmblemItem: 'K/DA纹章', TFT19_Item_PentakillEmblemItem: '五杀纹章',
    TFT19_Item_TrueDamageEmblemItem: '真伤纹章', TFT19_Item_HeartsteelEmblemItem: '心之钢纹章',
    TFT_Item_Radiant_RabadonsDeathcap: '光明·帽子', TFT_Item_Radiant_Deathblade: '光明·死刃',
    TFT_Item_Radiant_Crownguard: '光明·冕卫', TFT_Item_Radiant_Bloodthirster: '光明·饮血',
    TFT_Item_Radiant_SunfireCape: '光明·日炎',
    TFT_Item_Artifact_BlightedJewel: '神器·枯萎', TFT_Item_Artifact_DeathsDefiance: '神器·死蔑',
    TFT_Item_Artifact_SilvermereDawn: '神器·银黎', TFT_Item_Artifact_ZhonyasParadox: '神器·中娅',
    TFT_Item_Artifact_Hullcrusher: '神器·破舰', TFT_Item_DeathsDefiance: '神器·死蔑',
  };

  const ZH_TRAITS = {
    KDA: 'K/DA', Pentakill: '五杀摇滚', TrueDamage: '真实伤害', Heartsteel: '心之钢',
    IonicSpark: '电音火花', Illbeats: '触手电音', Hyperpop: '高能流行', BeachPop: '海滩流行',
    Classical: '古典乐派', GuFeng: '国风雅韵', Jazz: '爵士乐', Country: '乡村乐',
    Rock: '硬核摇滚', EDM: '电子舞曲', EightBit: '8比特', Disco: '迪斯科',
    Bodyguard: '保镖', Frontman: '主唱先锋', Juggernaut: '主宰', Slayer: '裁决使',
    Swiftstriker: '迅捷射手', Arcanist: '法师', Trickshot: '巧手射手', Renegade: '叛逆者',
    Prodigy: '天才', Hitmaker: '金曲制作人', Encore: '返场大师', Choreographer: '编舞师',
    BigShot: '大腕射手', Sentinel: '秘术护卫', Guardian: '护卫', Bruiser: '格斗家',
    CrowdDiver: '音浪刺客', Dazzler: '耀光使', Edgelord: '刀锋领主', Executioner: '裁决使',
    Mosher: '舞者', Rapidfire: '疾射枪手', Spellweaver: '法师', Superfan: '超级粉丝',
    Punk: '朋克', Emo: 'EMO', Wildcard: '外卡', Mixmaster: 'DJ娑娜', Maestro: '戏命师',
  };

  const ZH_ROLE_CHAR = {
    Tank: '坦', Fighter: '战', Assassin: '刺',
    Marksman: '射', Caster: '法', Specialist: '专',
  };

  const EVENT_ICONS = {
    round_start: '🚩',
    modal_offer: '✨',
    action: '⚡',
    auto_scout: '🔭',
    search_plan: '🧠',
    carousel_tick: '🎡',
    carousel_pick: '🎯',
    combat_start: '⚔️',
    combat_end: '🏆',
    game_over: '👑',
  };

  const FALLBACK_POLICIES = [
    {
      id: 'heuristic',
      label: 'HeuristicS19Bot (M4 规则启发式)',
      short_label: 'HeuristicS19Bot',
      kind: 'heuristic',
      model_id: 'HeuristicS19Bot',
      checkpoint_path: null,
      available: true,
      default: true,
      description: 'M4 规则启发式策略基线',
    },
  ];

  // =========================================================================
  // 3. GLOBAL APPLICATION STATE
  // =========================================================================
  const app = {
    metadata: { set_id: 'S19', patch: '19.1b', champions: {}, items: {}, traits: {}, augments: {}, policies: [], default_policy: 'heuristic' },
    policies: [],
    policyById: new Map(),
    defaultPolicy: 'heuristic',
    selectedPolicy: 'heuristic',
    activeSessionPolicy: null,

    sessionId: null,
    seed: 2026,
    useOnlineSearch: true,
    sessionStatus: null,
    sessionFinished: false,
    sessionError: null,

    events: [],
    neuralCumulativeCalls: [], // cumulative neural action count up to event idx
    roundMarkers: [], // [{ idx, stage_round }]
    currentIdx: -1,

    playing: true,
    speed: 1,
    logFilter: 'all',
    inspectedSeat: 0, // 0 = self (Seat 0 AI), 1..7 = opponent
    showGhostPreview: true,
    showTileIds: false,
    gameOverDismissed: false,

    // Active combat playback state
    combatCache: new Map(), // `${sessionId}:${combat_idx}` -> parsed ReplayRecording
    activeCombat: null,     // { eventIdx, combatIdx, detail, replay, simTime, done, holdUntil, loading, floatingTexts }

    // Polling & animation loop handles
    pollTimer: null,
    pollInFlight: false,
    nextEventAdvanceAt: 0,
    lastRafTs: 0,

    // Canvas interaction hitboxes
    hitTargets: [], // [{ kind, sx, sy, r, data }]
    hoveredTarget: null,
    mouseCanvasXY: null,
    scrubberDragging: false,

    // Portrait image cache
    portraits: new Map(), // champion_id -> { status: 'loading'|'ok'|'err', img }

    // Action flash timers
    flashXpUntil: 0,
    flashRollUntil: 0,

    // Cache last rendered log count to avoid unnecessary full DOM rebuilds
    renderedLogCount: 0,
    renderedLogFilter: 'all',
    renderedActiveSeq: -1,
  };

  // =========================================================================
  // 4. DOM REFERENCES
  // =========================================================================
  const $ = (id) => document.getElementById(id);
  const dom = {
    patchLabel: $('patch-label'),
    stageRoundText: $('stage-round-text'),
    phaseBadge: $('phase-badge'),
    policyGroup: $('policy-group'),
    policyDot: $('policy-dot'),
    selectPolicy: $('select-policy'),
    inputSeed: $('input-seed'),
    btnRandomSeed: $('btn-random-seed'),
    btnToggleSearch: $('btn-toggle-search'),
    searchToggleState: $('search-toggle-state'),
    btnNewSession: $('btn-new-session'),
    btnPrev: $('btn-prev'),
    btnPlay: $('btn-play'),
    playIcon: $('play-icon'),
    playLabel: $('play-label'),
    btnNext: $('btn-next'),
    btnNextRound: $('btn-next-round'),
    speedGroup: $('speed-group'),

    liveIndicator: $('live-indicator'),
    liveText: $('live-text'),
    seqCounter: $('seq-counter'),
    scrubberWrap: $('scrubber-wrap'),
    scrubberCanvas: $('scrubber-canvas'),
    timelineHeadline: $('timeline-headline'),

    traitsPanelTitle: $('traits-panel-title'),
    traitsScoutBadge: $('traits-scout-badge'),
    traitsCount: $('traits-count'),
    traitsList: $('traits-list'),
    augmentsList: $('augments-list'),

    neuralCard: $('neural-card'),
    nbModelTag: $('nb-model-tag'),
    nbParamPill: $('nb-param-pill'),
    nbSlaPill: $('nb-sla-pill'),
    nbNeuralBody: $('nb-neural-body'),
    nbHeuristicBody: $('nb-heuristic-body'),
    nbValue: $('nb-value'),
    nbWinrate: $('nb-winrate'),
    nbWrFill: $('nb-wr-fill'),
    nbLatDetail: $('nb-lat-detail'),
    nbEntropy: $('nb-entropy'),
    nbCalls: $('nb-calls'),

    searchCard: $('search-card'),
    searchRiskBadge: $('search-risk-badge'),
    searchStatePill: $('search-state-pill'),
    srBaseWr: $('sr-base-wr'),
    srBestWr: $('sr-best-wr'),
    srGain: $('sr-gain'),
    srBarBase: $('sr-bar-base'),
    srBarGain: $('sr-bar-gain'),
    srMs: $('sr-ms'),
    srCombats: $('sr-combats'),
    srCands: $('sr-cands'),
    srPlanList: $('sr-plan-list'),

    logFilters: $('log-filters'),
    eventLog: $('event-log'),

    viewPill: $('view-pill'),
    btnReturnSelf: $('btn-return-self'),
    popPill: $('pop-pill'),
    combatHudStrip: $('combat-hud-strip'),
    combatBlueLabel: $('combat-blue-label'),
    combatBlueHp: $('combat-blue-hp'),
    combatTugBlue: $('combat-tug-blue'),
    combatTugRed: $('combat-tug-red'),
    combatRedHp: $('combat-red-hp'),
    combatRedLabel: $('combat-red-label'),
    combatClock: $('combat-clock'),
    prepStatusStrip: $('prep-status-strip'),
    prepTimerPill: $('prep-timer-pill'),
    candidatePreviewTag: $('candidate-preview-tag'),
    btnToggleGhost: $('btn-toggle-ghost'),
    btnToggleTiles: $('btn-toggle-tiles'),
    btnSkipCombat: $('btn-skip-combat'),
    btnOpenGameOver: $('btn-open-gameover'),

    canvasWrap: $('canvas-wrap'),
    arenaCanvas: $('arena-canvas'),
    overtimeBanner: $('overtime-banner'),
    overtimeDetail: $('overtime-detail'),
    combatDpsPanel: $('combat-dps-panel'),
    dpsSurvivors: $('dps-survivors'),
    combatDpsList: $('combat-dps-list'),
    combatResultBanner: $('combat-result-banner'),
    crTitle: $('cr-title'),
    crSub: $('cr-sub'),
    combatProgressBar: $('combat-progress-bar'),
    combatProgressFill: $('combat-progress-fill'),
    combatProgressTime: $('combat-progress-time'),

    modalOverlay: $('modal-overlay'),
    modalKindBadge: $('modal-kind-badge'),
    modalTitleText: $('modal-title-text'),
    modalCards: $('modal-cards'),

    gameoverOverlay: $('gameover-overlay'),
    goCrown: $('go-crown'),
    goPlacement: $('go-placement'),
    goSub: $('go-sub'),
    goLp: $('go-lp'),
    goPolicyBadge: $('go-policy-badge'),
    goPvpWr: $('go-pvp-wr'),
    goRounds: $('go-rounds'),
    goModelVal: $('go-model-val'),
    goLatencyVal: $('go-latency-val'),
    goSearchCalls: $('go-search-calls'),
    goSwaps: $('go-swaps'),
    goMetaLine: $('go-meta-line'),
    btnComparePolicy: $('btn-compare-policy'),
    btnCompareSearch: $('btn-compare-search'),
    btnGoNewRandom: $('btn-go-new-random'),
    btnGoClose: $('btn-go-close'),

    canvasToast: $('canvas-toast'),
    canvasTooltip: $('canvas-tooltip'),

    benchCount: $('bench-count'),
    benchGrid: $('bench-grid'),
    itemsCount: $('items-count'),
    itemsGrid: $('items-grid'),

    hudHp: $('hud-hp'),
    hudGold: $('hud-gold'),
    interestPips: $('interest-pips'),
    hudStreak: $('hud-streak'),
    hudStreakText: $('hud-streak-text'),
    hudLevel: $('hud-level'),
    hudXpText: $('hud-xp-text'),
    hudXpFill: $('hud-xp-fill'),
    indBuyXp: $('ind-buy-xp'),
    indRefresh: $('ind-refresh'),
    hudFreeRolls: $('hud-free-rolls'),
    indShopLock: $('ind-shop-lock'),
    shopGrid: $('shop-grid'),

    aliveCount: $('alive-count'),
    standingsList: $('standings-list'),
    sessionFooter: $('session-footer'),
  };

  // =========================================================================
  // 5. METADATA & LOCALIZATION HELPERS
  // =========================================================================
  function escHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function champMeta(cid) {
    return (cid && app.metadata.champions && app.metadata.champions[cid]) || null;
  }

  function champName(cid) {
    if (!cid) return '未知';
    if (ZH_CHAMPIONS[cid]) return ZH_CHAMPIONS[cid];
    const m = champMeta(cid);
    if (m) {
      if (m.zh_name && m.zh_name !== m.name) return m.zh_name;
      return m.name || cid;
    }
    return cid.replace(/^TFT\d+_/, '');
  }

  function champShort(cid) {
    const n = champName(cid);
    return n.length > 5 ? n.slice(0, 5) : n;
  }

  function champCost(cid) {
    const m = champMeta(cid);
    return m ? Math.max(1, Math.min(5, Number(m.cost || 1))) : 1;
  }

  function champPortraitUrl(cid) {
    if (!cid) return null;
    const m = champMeta(cid);
    if (m && 'portrait_url' in m) return m.portrait_url;
    return `/portraits/${encodeURIComponent(cid)}.png`;
  }

  function getPortraitImage(cid) {
    if (!cid) return null;
    let entry = app.portraits.get(cid);
    if (entry) return entry;
    const url = champPortraitUrl(cid);
    if (!url) {
      entry = { status: 'err', img: null };
      app.portraits.set(cid, entry);
      return entry;
    }
    const img = new Image();
    entry = { status: 'loading', img };
    app.portraits.set(cid, entry);
    img.onload = () => { entry.status = 'ok'; };
    img.onerror = () => { entry.status = 'err'; };
    img.src = url;
    return entry;
  }

  function itemName(iid) {
    if (!iid) return '未知装备';
    if (ZH_ITEMS[iid]) return ZH_ITEMS[iid];
    const m = app.metadata.items && app.metadata.items[iid];
    if (m && m.name) return m.name;
    return iid.replace(/^(TFT\d*_Item_|TFT_Consumable_|DA_Consumable_|DA_)/, '');
  }

  function itemShort(iid) {
    const n = itemName(iid).replace(/^(光明|神器)·/, '');
    return n.length > 3 ? n.slice(0, 3) : n;
  }

  function itemCategoryClass(iid) {
    const m = app.metadata.items && app.metadata.items[iid];
    const cat = (m && m.category) ? String(m.category).toLowerCase() : '';
    if (cat.includes('radiant') || String(iid).includes('Radiant')) return 'cat-radiant';
    if (cat.includes('artifact') || String(iid).includes('Artifact')) return 'cat-artifact';
    if (cat.includes('emblem') || String(iid).includes('Emblem')) return 'cat-emblem';
    if (cat.includes('consumable') || (m && m.is_consumable)) return 'cat-consumable';
    if (cat.includes('completed') || (m && Array.isArray(m.recipe) && m.recipe.length >= 2)) return 'cat-completed';
    return 'cat-component';
  }

  function traitName(tid) {
    if (!tid) return '';
    if (ZH_TRAITS[tid]) return ZH_TRAITS[tid];
    const m = app.metadata.traits && app.metadata.traits[tid];
    return (m && m.name) ? m.name : tid;
  }

  function traitBreakpoints(tid) {
    const m = app.metadata.traits && app.metadata.traits[tid];
    if (m && Array.isArray(m.breakpoints) && m.breakpoints.length > 0) {
      return m.breakpoints;
    }
    return [2, 4, 6];
  }

  function traitTierInfo(tid, count) {
    const bps = traitBreakpoints(tid);
    let tierIdx = -1;
    for (let i = 0; i < bps.length; i++) {
      if (count >= bps[i]) tierIdx = i;
    }
    let tierClass = 'inactive';
    if (tierIdx >= 0) {
      if (bps.length === 1) tierClass = 'tier-gold';
      else if (tierIdx === bps.length - 1 && bps.length >= 3) tierClass = 'tier-prismatic';
      else if (tierIdx === bps.length - 1) tierClass = 'tier-gold';
      else if (tierIdx === 0) tierClass = 'tier-bronze';
      else if (tierIdx === 1) tierClass = 'tier-silver';
      else tierClass = 'tier-gold';
    }
    const nextBp = bps.find((b) => b > count) || bps[bps.length - 1];
    return { tierIdx, tierClass, bps, nextBp, active: tierIdx >= 0 };
  }

  function augmentInfo(aid) {
    const m = app.metadata.augments && app.metadata.augments[aid];
    if (m) {
      return {
        name: m.name || aid,
        tier: String(m.tier || 'Gold'),
        kind: String(m.kind || 'Combat'),
      };
    }
    let tier = 'Gold';
    if (/Prismatic|III/i.test(aid)) tier = 'Prismatic';
    else if (/Silver|I(?!I)/i.test(aid)) tier = 'Silver';
    return {
      name: String(aid).replace(/^TFT\d*_Augment_/, ''),
      tier,
      kind: 'Augment',
    };
  }

  function formatTileLabel(tid) {
    const r = tileRow(tid);
    const c = tileCol(tid);
    if (r >= 4) return `格${tid} (R${r - 3}C${c + 1})`;
    return `格${tid}`;
  }

  function showToast(msg, durationMs = 2400) {
    dom.canvasToast.textContent = msg;
    dom.canvasToast.classList.remove('hidden');
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => dom.canvasToast.classList.add('hidden'), durationMs);
  }

  // =========================================================================
  // 5B. DUAL-BRAIN POLICY & NEURAL TELEMETRY HELPERS
  // =========================================================================
  function getEventNeural(ev) {
    if (!ev) return null;
    if (ev.neural && typeof ev.neural === 'object') return ev.neural;
    if (ev.detail && ev.detail.neural && typeof ev.detail.neural === 'object') return ev.detail.neural;
    return null;
  }

  function getPolicyMeta(policyId) {
    if (!policyId) return null;
    return app.policyById.get(String(policyId)) || null;
  }

  function formatParamCount(n) {
    if (n === null || n === undefined || !Number.isFinite(Number(n))) return '';
    const v = Number(n);
    if (v <= 0) return '';
    if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2).replace(/\.?0+$/, '')}M params`;
    if (v >= 1_000) return `${Math.round(v / 1_000)}K params`;
    return `${Math.round(v)} params`;
  }

  function formatSignedValue(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return '—';
    const n = Number(v);
    return `${n >= 0 ? '+' : ''}${n.toFixed(2)}`;
  }

  function normalizeWinratePct(wr) {
    if (wr === null || wr === undefined || !Number.isFinite(Number(wr))) return null;
    let pct = Number(wr);
    if (pct >= 0 && pct <= 1.0001) pct *= 100;
    pct = Math.max(0, Math.min(100, pct));
    const tier = pct >= 58 ? 'high' : (pct >= 42 ? 'mid' : 'low');
    return {
      pct,
      text: `${pct.toFixed(1)}%`,
      shortText: `${Math.round(pct)}%`,
      tier,
    };
  }

  function latencyTier(ms) {
    const v = Number(ms);
    if (!Number.isFinite(v)) return 'off';
    if (v < 30) return 'ok';
    if (v < 60) return 'warn';
    return 'hot';
  }

  function findPreferredNeuralPolicyId() {
    const a2 = getPolicyMeta('tft_a2');
    if (a2 && a2.available && a2.kind === 'neural') return a2.id;
    const found = app.policies.find((p) => p.kind === 'neural' && p.available);
    return found ? found.id : null;
  }

  function getActivePolicyContext(ev = null) {
    const st = app.sessionStatus || null;
    const sp = app.activeSessionPolicy || null;
    const evD = (ev && ev.detail) || null;

    const id = String(
      (st && st.policy) ||
      (sp && sp.policy) ||
      (ev && ev.policy) ||
      (evD && evD.policy) ||
      app.selectedPolicy ||
      'heuristic'
    );
    const meta = getPolicyMeta(id);

    const kindRaw =
      (st && st.policy_kind) ||
      (sp && sp.policy_kind) ||
      (ev && ev.policy_kind) ||
      (evD && evD.policy_kind) ||
      (meta && meta.kind) ||
      (id === 'heuristic' ? 'heuristic' : 'neural');
    const kind = String(kindRaw).toLowerCase() === 'neural' ? 'neural' : 'heuristic';
    const isNeural = kind === 'neural';

    const modelId = String(
      (st && st.model_id) ||
      (sp && sp.model_id) ||
      (ev && ev.model_id) ||
      (evD && evD.model_id) ||
      (meta && meta.model_id) ||
      (isNeural ? id.toUpperCase() : 'HeuristicS19Bot')
    );

    const label = String(
      (st && st.policy_label) ||
      (sp && sp.policy_label) ||
      (ev && ev.policy_label) ||
      (evD && evD.policy_label) ||
      (meta && meta.label) ||
      modelId
    );

    const shortLabel = String(
      (meta && meta.short_label) ||
      modelId ||
      (isNeural ? id.toUpperCase() : 'Heuristic')
    );

    const vocabHash = (st && st.vocab_hash) || (sp && sp.vocab_hash) || null;
    const neuralStats =
      (ev && ev.neural_stats) ||
      (evD && evD.neural_stats) ||
      (st && st.neural_stats) ||
      null;

    return {
      id,
      label,
      shortLabel,
      kind,
      isNeural,
      modelId,
      vocabHash,
      description: (meta && meta.description) || label,
      neuralStats,
    };
  }

  function populatePolicySelect() {
    const list = (Array.isArray(app.policies) && app.policies.length > 0) ? app.policies : FALLBACK_POLICIES;
    dom.selectPolicy.innerHTML = '';
    for (const p of list) {
      const opt = document.createElement('option');
      opt.value = p.id;
      const avail = p.available !== false;
      opt.disabled = !avail;
      opt.textContent = avail ? (p.label || p.id) : `${p.label || p.id} (不可用)`;
      if (p.description) opt.title = p.description;
      dom.selectPolicy.appendChild(opt);
    }
    if (app.policyById.has(app.selectedPolicy)) {
      dom.selectPolicy.value = app.selectedPolicy;
    }
    syncPolicySelectUI();
  }

  function syncPolicySelectUI() {
    const meta = getPolicyMeta(app.selectedPolicy);
    const isNeural = meta ? meta.kind === 'neural' : app.selectedPolicy !== 'heuristic';
    dom.policyGroup.classList.toggle('is-neural', isNeural);
    dom.policyGroup.classList.toggle('is-heuristic', !isNeural);
    const tip = meta ? `${meta.label}${meta.description ? ` — ${meta.description}` : ''}` : app.selectedPolicy;
    dom.policyGroup.title = tip;
    dom.selectPolicy.title = tip;
  }

  function updateBrandSubtitle(ev = null) {
    const ctx = getActivePolicyContext(ev);
    const setId = app.metadata.set_id || 'S19';
    const patch = app.metadata.patch || '19.1b';
    dom.patchLabel.classList.toggle('is-neural', ctx.isNeural);
    dom.patchLabel.classList.toggle('is-heuristic', !ctx.isNeural);
    if (ctx.isNeural) {
      dom.patchLabel.textContent = `${ctx.modelId || ctx.shortLabel} · Entity Transformer`;
    } else {
      dom.patchLabel.textContent = `HeuristicS19Bot · ${setId} ${patch}`;
    }
    const vh = ctx.vocabHash ? ` · vocab ${String(ctx.vocabHash).slice(0, 8)}` : '';
    dom.patchLabel.title = `${ctx.label} · ${setId} Patch ${patch}${vh}`;
  }

  function findLatestNeuralUpTo(idx) {
    if (idx < 0 || app.events.length === 0) return null;
    const start = Math.min(idx, app.events.length - 1);
    for (let i = start; i >= 0; i--) {
      const n = getEventNeural(app.events[i]);
      if (n) return { neural: n, eventIdx: i };
    }
    return null;
  }

  // =========================================================================
  // 6. BACKEND REST API & LIVE POLLING
  // =========================================================================
  async function fetchJson(url, options) {
    const res = await fetch(url, options);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        if (j && j.error) detail = j.error;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  async function loadMetadata() {
    try {
      const meta = await fetchJson('/api/metadata');
      app.metadata = meta || app.metadata;
    } catch (err) {
      console.warn('Metadata fetch failed:', err);
    }

    const rawPolicies = Array.isArray(app.metadata.policies) && app.metadata.policies.length > 0
      ? app.metadata.policies
      : FALLBACK_POLICIES;

    app.policies = rawPolicies.map((p) => ({
      id: String(p.id || 'heuristic'),
      label: String(p.label || p.id || 'HeuristicS19Bot'),
      short_label: String(p.short_label || p.model_id || p.id || 'Heuristic'),
      kind: String(p.kind || (p.id === 'heuristic' ? 'heuristic' : 'neural')).toLowerCase() === 'neural' ? 'neural' : 'heuristic',
      model_id: String(p.model_id || p.short_label || p.id || 'HeuristicS19Bot'),
      checkpoint_path: p.checkpoint_path ?? null,
      available: p.available !== false,
      default: Boolean(p.default),
      description: String(p.description || ''),
    }));

    app.policyById = new Map();
    for (const p of app.policies) app.policyById.set(p.id, p);

    const metaDef = app.metadata.default_policy ? getPolicyMeta(app.metadata.default_policy) : null;
    const flaggedDef = app.policies.find((p) => p.default && p.available);
    const firstAvail = app.policies.find((p) => p.available);
    const chosen = (metaDef && metaDef.available) ? metaDef : (flaggedDef || firstAvail || FALLBACK_POLICIES[0]);

    app.defaultPolicy = chosen.id;
    app.selectedPolicy = chosen.id;
    populatePolicySelect();
    updateBrandSubtitle();
  }

  async function startNewSession(seed, useOnlineSearch, policyOverride = null) {
    stopPolling();
    stopActiveCombat();

    if (policyOverride !== null && policyOverride !== undefined && String(policyOverride).length > 0) {
      app.selectedPolicy = String(policyOverride);
      if (dom.selectPolicy && app.policyById.has(app.selectedPolicy)) {
        dom.selectPolicy.value = app.selectedPolicy;
      }
      syncPolicySelectUI();
    }

    app.seed = Number.isFinite(Number(seed)) ? Math.max(0, Math.floor(Number(seed))) : 2026;
    app.useOnlineSearch = Boolean(useOnlineSearch);
    dom.inputSeed.value = String(app.seed);
    syncSearchToggleUI();

    const selMeta = getPolicyMeta(app.selectedPolicy);
    app.activeSessionPolicy = {
      policy: app.selectedPolicy,
      policy_label: selMeta ? selMeta.label : app.selectedPolicy,
      policy_kind: selMeta ? selMeta.kind : (app.selectedPolicy === 'heuristic' ? 'heuristic' : 'neural'),
      model_id: selMeta ? selMeta.model_id : app.selectedPolicy,
      vocab_hash: null,
    };

    app.sessionId = null;
    app.sessionStatus = null;
    app.sessionFinished = false;
    app.sessionError = null;
    app.events = [];
    app.neuralCumulativeCalls = [];
    app.roundMarkers = [];
    app.currentIdx = -1;
    app.inspectedSeat = 0;
    app.gameOverDismissed = false;
    app.renderedLogCount = 0;
    app.renderedActiveSeq = -1;
    app.playing = true;
    app.nextEventAdvanceAt = performance.now() + 250;

    dom.eventLog.innerHTML = '<div class="empty-hint">正在启动对局并同步实时事件流...</div>';
    dom.gameoverOverlay.classList.add('hidden');
    dom.btnOpenGameOver.classList.add('hidden');
    setLiveIndicator('streaming', '启动中');
    syncPlayButtonUI();
    updateBrandSubtitle();
    renderNeuralCard(null, -1);

    const modelName = selMeta ? (selMeta.model_id || selMeta.short_label) : app.selectedPolicy;
    showToast(`正在开启新局 (${modelName} · 种子 #${app.seed} · tft-search ${app.useOnlineSearch ? 'ON' : 'OFF'})`, 2200);

    try {
      const resp = await fetchJson('/api/session/new', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          seed: app.seed,
          use_online_search: app.useOnlineSearch,
          policy: app.selectedPolicy,
        }),
      });
      app.sessionId = resp.session_id;
      app.activeSessionPolicy = {
        policy: resp.policy || app.selectedPolicy,
        policy_label: resp.policy_label || (selMeta ? selMeta.label : app.selectedPolicy),
        policy_kind: resp.policy_kind || (selMeta ? selMeta.kind : (app.selectedPolicy === 'heuristic' ? 'heuristic' : 'neural')),
        model_id: resp.model_id || (selMeta ? selMeta.model_id : app.selectedPolicy),
        vocab_hash: resp.vocab_hash || null,
      };
      updateBrandSubtitle();
      renderNeuralCard(null, -1);
      setLiveIndicator('streaming', '实时同步');
      await pollOnce();
      startPolling();
    } catch (err) {
      app.sessionError = err.message;
      setLiveIndicator('error', '启动失败');
      showToast(`无法启动对局: ${err.message}`, 4500);
    }
  }

  function startPolling() {
    stopPolling();
    app.pollTimer = setInterval(pollOnce, 320);
  }

  function stopPolling() {
    if (app.pollTimer) {
      clearInterval(app.pollTimer);
      app.pollTimer = null;
    }
  }

  async function pollOnce() {
    if (!app.sessionId || app.pollInFlight) return;
    app.pollInFlight = true;
    const sid = app.sessionId;
    try {
      // Drain up to 400 new events per poll cycle
      const since = app.events.length;
      const [evResp, stResp] = await Promise.all([
        fetchJson(`/api/session/${encodeURIComponent(sid)}/events?since=${since}&limit=400`),
        fetchJson(`/api/session/${encodeURIComponent(sid)}/status`),
      ]);
      if (sid !== app.sessionId) return; // Stale session

      app.sessionStatus = stResp;
      app.sessionError = stResp.error || null;

      const incoming = Array.isArray(evResp.events) ? evResp.events : [];
      if (incoming.length > 0) {
        const startIdx = app.events.length;
        let runningNeuralCalls = startIdx > 0 ? app.neuralCumulativeCalls[startIdx - 1] : 0;
        for (let i = 0; i < incoming.length; i++) {
          const ev = incoming[i];
          const idx = startIdx + i;
          app.events.push(ev);
          if (getEventNeural(ev)) runningNeuralCalls += 1;
          app.neuralCumulativeCalls.push(runningNeuralCalls);
          if (ev.kind === 'round_start' || idx === 0) {
            const lastMk = app.roundMarkers[app.roundMarkers.length - 1];
            if (!lastMk || lastMk.stage_round !== ev.stage_round) {
              app.roundMarkers.push({ idx, stage_round: ev.stage_round || '' });
            }
          }
        }
        appendLogRows(startIdx);
        if (app.currentIdx < 0 && app.events.length > 0) {
          goToEvent(0, { fromUser: false });
        }
      }

      const fullyDrained = Boolean(evResp.finished) && app.events.length >= Number(evResp.total_events || 0);
      app.sessionFinished = fullyDrained;

      if (app.sessionError) {
        setLiveIndicator('error', '异常');
        showToast(`模拟异常: ${app.sessionError}`, 5000);
        stopPolling();
      } else if (fullyDrained) {
        setLiveIndicator('done', '对局完成');
        if (app.events.some((e) => e.kind === 'game_over')) {
          dom.btnOpenGameOver.classList.remove('hidden');
        }
        stopPolling();
      } else {
        setLiveIndicator('streaming', '实时推演');
      }

      const curEv = app.currentIdx >= 0 ? app.events[app.currentIdx] : null;
      updateBrandSubtitle(curEv);
      renderNeuralCard(curEv, app.currentIdx);
      if (curEv && curEv.kind === 'game_over' && !dom.gameoverOverlay.classList.contains('hidden')) {
        renderGameOverCard(curEv);
      }
      updateSessionFooter();
      updateSeqCounter();
    } catch (err) {
      console.warn('Poll error:', err);
    } finally {
      app.pollInFlight = false;
    }
  }

  function setLiveIndicator(mode, text) {
    dom.liveIndicator.className = `live-indicator ${mode}`;
    dom.liveText.textContent = text;
  }

  // =========================================================================
  // 7. REPLAY RECORDING PARSER & LIVE 2D COMBAT CONTROLLER
  // =========================================================================
  function parseReplayRecording(raw) {
    const metaById = new Map();
    for (const m of (Array.isArray(raw.units_meta) ? raw.units_meta : [])) {
      const uid = Number(m.unit_id);
      metaById.set(uid, {
        unit_id: uid,
        team: m.team || 'Blue',
        champion_id: m.champion_id || `Unit_${uid}`,
        name: m.name || champName(m.champion_id),
        star: Number(m.star || 1),
        role: m.role || 'Fighter',
        traits: Array.isArray(m.traits) ? m.traits : [],
        items: Array.isArray(m.items) ? m.items : [],
        max_mana: Number(m.max_mana || 100),
        range_hex: Number(m.range_hex || 1),
      });
    }

    const frames = (Array.isArray(raw.frames) ? raw.frames : []).map((f) => ({
      tick: Number(f.tick ?? 0),
      time_sec: Number(f.time_sec ?? 0),
      overtime_stacks: Number(f.overtime_stacks ?? 0),
      units: (Array.isArray(f.units) ? f.units : []).map((u) => {
        const id = Number(u.id);
        if (!metaById.has(id)) {
          metaById.set(id, {
            unit_id: id,
            team: (u.hitbox_tile ?? 28) >= 28 ? 'Blue' : 'Red',
            champion_id: `Unit_${id}`,
            name: `Unit ${id}`,
            star: 1,
            role: 'Fighter',
            traits: [],
            items: [],
            max_mana: Number(u.max_mana || 100),
            range_hex: 1,
          });
        }
        const shields = Array.isArray(u.shields)
          ? u.shields.map((s) => ({ amount: Number(s.amount || 0), remaining_sec: Number(s.remaining_sec || 0) }))
              .sort((a, b) => a.remaining_sec - b.remaining_sec)
          : [];
        const shieldTotal = u.shield_total !== undefined
          ? Number(u.shield_total)
          : shields.reduce((acc, s) => acc + s.amount, 0);
        const htid = Number(u.hitbox_tile ?? u.reserved_tile ?? 0);
        const hxy = tileCenterXY(Math.max(0, Math.min(55, htid)));
        return {
          id,
          alive: Boolean(u.alive),
          reserved_tile: Number(u.reserved_tile ?? htid),
          hitbox_tile: htid,
          pos_x: Number(u.pos_x ?? hxy.x),
          pos_y: Number(u.pos_y ?? hxy.y),
          hp: Number(u.hp ?? 0),
          max_hp: Math.max(1, Number(u.max_hp ?? 1000)),
          shield_total: shieldTotal,
          shields,
          mana: Number(u.mana ?? 0),
          max_mana: Math.max(1, Number(u.max_mana ?? metaById.get(id).max_mana ?? 100)),
          banked_mana: Number(u.banked_mana ?? 0),
          mana_lock_timer: Number(u.mana_lock_timer ?? 0),
          cc_timer: Number(u.cc_timer ?? 0),
          untargetable: String(u.untargetable || 'Targetable'),
          target: u.target === null || u.target === undefined ? null : Number(u.target),
          aa_phase: u.aa_phase || 'Idle',
          casting: Boolean(u.casting),
          burning: Boolean(u.burning),
          grievous_wounds: Boolean(u.grievous_wounds),
          damage_dealt: Number(u.damage_dealt ?? 0),
          damage_taken: Number(u.damage_taken ?? 0),
          healing_done: Number(u.healing_done ?? 0),
          kills: Number(u.kills ?? 0),
        };
      }),
      projectiles: (Array.isArray(f.projectiles) ? f.projectiles : []).map((p) => ({
        id: p.id,
        attacker_team: p.attacker_team || 'Blue',
        pos_x: Number(p.pos_x ?? 0),
        pos_y: Number(p.pos_y ?? 0),
        target_x: Number(p.target_x ?? 0),
        target_y: Number(p.target_y ?? 0),
        damage_type: p.damage_type || 'Physical',
        homing: Boolean(p.homing),
      })),
      zones: (Array.isArray(f.zones) ? f.zones : []).map((z) => ({
        id: z.id,
        team: z.team || 'Blue',
        center_x: Number(z.center_x ?? 0),
        center_y: Number(z.center_y ?? 0),
        radius_hex: Number(z.radius_hex ?? 1),
        remaining_sec: Number(z.remaining_sec ?? 0),
        damage_type: z.damage_type || 'Magic',
        is_friendly: Boolean(z.is_friendly),
      })),
    }));

    const events = (Array.isArray(raw.events) ? raw.events : []).map((e) => ({
      tick: Number(e.tick ?? 0),
      time_sec: Number(e.time_sec ?? 0),
      kind: String(e.kind ?? ''),
      source: e.source === null || e.source === undefined ? null : Number(e.source),
      target: e.target === null || e.target === undefined ? null : Number(e.target),
      amount: Number(e.amount ?? 0),
    }));

    const durationSec = frames.length > 0
      ? Math.max(0.1, frames[frames.length - 1].time_sec)
      : Number((raw.outcome && raw.outcome.duration_sec) || 0);

    return {
      metaById,
      frames,
      events,
      durationSec,
      outcome: raw.outcome || { winner: 'Unknown', duration_sec: durationSec, surviving_non_summon_count: [0, 0] },
    };
  }

  function stopActiveCombat() {
    app.activeCombat = null;
    dom.combatHudStrip.classList.add('hidden');
    dom.prepStatusStrip.classList.remove('hidden');
    dom.btnSkipCombat.classList.add('hidden');
    dom.overtimeBanner.classList.add('hidden');
    dom.combatDpsPanel.classList.add('hidden');
    dom.combatResultBanner.classList.add('hidden');
    dom.combatProgressBar.classList.add('hidden');
  }

  async function beginCombatPlayback(ev, eventIdx) {
    const detail = ev.detail || {};
    const combatIdx = detail.combat_idx;
    if (combatIdx === undefined || combatIdx === null || !app.sessionId) {
      stopActiveCombat();
      return;
    }

    const sid = app.sessionId;
    const cacheKey = `${sid}:${combatIdx}`;

    // Switch back to own perspective automatically when combat begins
    if (app.inspectedSeat !== 0) {
      app.inspectedSeat = 0;
      syncViewPerspectiveUI(ev.state);
    }

    const combatState = {
      sessionId: sid,
      eventIdx,
      combatIdx,
      detail,
      replay: null,
      simTime: 0,
      done: false,
      holdUntil: 0,
      loading: true,
      lastEventCursor: 0,
      floatingTexts: [],
    };
    app.activeCombat = combatState;

    const policyCtx = getActivePolicyContext(ev);
    dom.combatBlueLabel.textContent = policyCtx.isNeural ? `我方 ${policyCtx.modelId}` : '我方 AI';
    const oppLbl = detail.opponent_name || '对手';
    dom.combatRedLabel.textContent = oppLbl;
    dom.combatRedLabel.title = oppLbl;
    syncCombatOverlayVisibility();

    try {
      let replay = app.combatCache.get(cacheKey);
      if (!replay) {
        const raw = await fetchJson(`/api/session/${encodeURIComponent(sid)}/combat/${combatIdx}`);
        replay = parseReplayRecording(raw);
        app.combatCache.set(cacheKey, replay);
      }
      if (!app.activeCombat || app.activeCombat !== combatState || app.sessionId !== sid) return;

      combatState.replay = replay;
      combatState.loading = false;

      if (!replay.frames || replay.frames.length === 0) {
        // Fallback when combat had 0 frames (empty board): show outcome briefly then proceed
        finishCombatVisual(combatState);
        return;
      }

      syncCombatOverlayVisibility();
      updateCombatOverlays(combatState, replay.frames[0]);
    } catch (err) {
      if (app.activeCombat === combatState) {
        console.warn('Failed to fetch combat replay:', err);
        stopActiveCombat();
      }
    }
  }

  function finishCombatVisual(cs) {
    cs.done = true;
    cs.holdUntil = performance.now() + Math.max(260, 900 / Math.min(4, app.speed));
    const d = cs.detail || {};
    const win = d.winner === 'Blue';
    const draw = d.winner === 'Draw';
    dom.combatResultBanner.classList.remove('win', 'loss');
    dom.combatResultBanner.classList.add(win ? 'win' : 'loss');
    if (app.inspectedSeat === 0) {
      dom.combatResultBanner.classList.remove('hidden');
    } else {
      dom.combatResultBanner.classList.add('hidden');
    }
    dom.crTitle.textContent = win ? '⚔️ 战斗胜利' : (draw ? '⚖️ 势均力敌' : '💥 战斗惜败');
    if (d.is_pve) {
      dom.crSub.textContent = `击败 ${d.opponent_name || '野怪'} · 存活 ${d.blue_survivors ?? 0} 弈子`;
    } else if (win) {
      dom.crSub.textContent = `击败 ${d.opponent_name || '对手'} · 存活 ${d.blue_survivors ?? 0} 弈子 · ${(d.duration_sec || 0).toFixed(1)}s`;
    } else {
      dom.crSub.textContent = `负于 ${d.opponent_name || '对手'} · 生命 ${d.hp_delta ?? 0} · ${(d.duration_sec || 0).toFixed(1)}s`;
    }
  }

  function skipActiveCombat() {
    if (!app.activeCombat) return;
    const evIdx = app.activeCombat.eventIdx;
    stopActiveCombat();
    if (evIdx + 1 < app.events.length) {
      goToEvent(evIdx + 1, { fromUser: true });
    }
  }

  // Binary search & linear interpolation for buttery 60fps combat animation
  function sampleCombatFrame(replay, simTime) {
    const frames = replay.frames;
    const n = frames.length;
    if (n === 0) return { frame: null, prevFrame: null };
    if (n === 1 || simTime <= frames[0].time_sec) {
      return { frame: frames[0], prevFrame: frames[0] };
    }
    if (simTime >= frames[n - 1].time_sec) {
      return { frame: frames[n - 1], prevFrame: frames[Math.max(0, n - 2)] };
    }

    let lo = 0, hi = n - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].time_sec <= simTime) lo = mid;
      else hi = mid;
    }
    const f0 = frames[lo];
    const f1 = frames[hi];
    const span = Math.max(1e-5, f1.time_sec - f0.time_sec);
    const alpha = Math.max(0, Math.min(1, (simTime - f0.time_sec) / span));

    const u1Map = new Map();
    for (const u of f1.units) u1Map.set(u.id, u);

    const units = f0.units.map((u0) => {
      const u1 = u1Map.get(u0.id);
      if (!u1) return u0;
      // Avoid interpolating position across death/teleport jumps > 2.5 hexes
      const jump = Math.hypot(u1.pos_x - u0.pos_x, u1.pos_y - u0.pos_y);
      const lerpPos = u0.alive && u1.alive && jump < 2.5;
      return {
        ...u1,
        alive: alpha < 0.5 ? u0.alive : u1.alive,
        pos_x: lerpPos ? u0.pos_x + (u1.pos_x - u0.pos_x) * alpha : (alpha < 0.5 ? u0.pos_x : u1.pos_x),
        pos_y: lerpPos ? u0.pos_y + (u1.pos_y - u0.pos_y) * alpha : (alpha < 0.5 ? u0.pos_y : u1.pos_y),
        hp: u0.hp + (u1.hp - u0.hp) * alpha,
        shield_total: u0.shield_total + (u1.shield_total - u0.shield_total) * alpha,
        mana: u0.mana + (u1.mana - u0.mana) * alpha,
      };
    });

    const p1Map = new Map();
    for (const p of f1.projectiles) p1Map.set(p.id, p);
    const projectiles = f0.projectiles.map((p0) => {
      const p1 = p1Map.get(p0.id);
      if (!p1) return p0;
      return {
        ...p1,
        pos_x: p0.pos_x + (p1.pos_x - p0.pos_x) * alpha,
        pos_y: p0.pos_y + (p1.pos_y - p0.pos_y) * alpha,
      };
    });

    return {
      frame: {
        tick: f1.tick,
        time_sec: simTime,
        overtime_stacks: f1.overtime_stacks,
        units,
        projectiles,
        zones: f1.zones,
      },
      prevFrame: f0,
    };
  }

  function updateCombatOverlays(cs, frame) {
    if (!frame || !cs.replay) return;
    const metaById = cs.replay.metaById;

    let blueHp = 0, redHp = 0, blueAlive = 0, redAlive = 0;
    const dmgList = [];

    for (const u of frame.units) {
      const m = metaById.get(u.id);
      const isBlue = !m || m.team === 'Blue';
      if (u.alive) {
        if (isBlue) { blueHp += u.hp + u.shield_total; blueAlive++; }
        else { redHp += u.hp + u.shield_total; redAlive++; }
      }
      if (u.damage_dealt > 0) {
        dmgList.push({
          name: m ? champShort(m.champion_id) : `#${u.id}`,
          team: isBlue ? 'blue' : 'red',
          dmg: Math.round(u.damage_dealt),
        });
      }
    }

    const totalHp = Math.max(1, blueHp + redHp);
    const bluePct = Math.max(0, Math.min(100, (blueHp / totalHp) * 100));
    dom.combatBlueHp.textContent = Math.round(blueHp).toLocaleString();
    dom.combatRedHp.textContent = Math.round(redHp).toLocaleString();
    dom.combatTugBlue.style.width = `${bluePct.toFixed(1)}%`;
    dom.combatTugRed.style.width = `${(100 - bluePct).toFixed(1)}%`;
    dom.combatClock.textContent = `${frame.time_sec.toFixed(1)}s`;

    // Overtime banner
    if (frame.overtime_stacks > 0 && app.inspectedSeat === 0) {
      dom.overtimeBanner.classList.remove('hidden');
      dom.overtimeDetail.textContent = `+${frame.overtime_stacks} (攻速/伤害飙升)`;
    } else {
      dom.overtimeBanner.classList.add('hidden');
    }

    // Combat progress strip
    const pct = Math.min(100, (frame.time_sec / Math.max(0.1, cs.replay.durationSec)) * 100);
    dom.combatProgressFill.style.width = `${pct.toFixed(1)}%`;
    dom.combatProgressTime.textContent = `${frame.time_sec.toFixed(1)}s / ${cs.replay.durationSec.toFixed(1)}s`;

    // Top 5 live DPS bars
    dom.dpsSurvivors.textContent = `蓝 ${blueAlive} : ${redAlive} 红`;
    dmgList.sort((a, b) => b.dmg - a.dmg);
    const top = dmgList.slice(0, 5);
    const maxDmg = Math.max(1, top.length ? top[0].dmg : 1);
    dom.combatDpsList.innerHTML = top.map((row) => `
      <div class="dps-row">
        <div class="dps-row-top">
          <span class="dps-name ${row.team}">${escHtml(row.name)}</span>
          <span class="dps-val">${row.dmg.toLocaleString()}</span>
        </div>
        <div class="dps-track">
          <div class="dps-fill ${row.team}" style="width: ${Math.max(4, (row.dmg / maxDmg) * 100).toFixed(1)}%"></div>
        </div>
      </div>
    `).join('');
  }

  // =========================================================================
  // 8. PLAYBACK NAVIGATION & TIMING
  // =========================================================================
  function eventDurationMs(ev) {
    if (!ev) return 500;
    const d = ev.detail || {};
    let base = 420;
    switch (ev.kind) {
      case 'round_start': base = 780; break;
      case 'modal_offer': base = 1050; break;
      case 'auto_scout': base = 720; break;
      case 'search_plan': base = 1850; break;
      case 'carousel_tick': base = 125; break;
      case 'carousel_pick': base = 1050; break;
      case 'combat_start': base = 600; break; // Handled by real combat playback
      case 'combat_end': base = 650; break;
      case 'game_over': base = 999999; break;
      case 'action':
        if (d.action_type === 'PickModalChoice') base = 920;
        else if (d.from_online_search) base = 420;
        else if (d.star_up) base = 680;
        else base = 310;
        break;
      default: base = 400;
    }
    return Math.max(45, base / app.speed);
  }

  function goToEvent(idx, opts = {}) {
    if (app.events.length === 0) return;
    const clamped = Math.max(0, Math.min(app.events.length - 1, idx));
    const prevIdx = app.currentIdx;
    app.currentIdx = clamped;
    const ev = app.events[clamped];

    // Stop any running combat unless we just arrived at this same combat_start
    if (ev.kind !== 'combat_start' || !app.activeCombat || app.activeCombat.eventIdx !== clamped) {
      stopActiveCombat();
    }

    // Trigger HUD flashes on BuyXp / RefreshShop
    const now = performance.now();
    if (ev.kind === 'action' && ev.detail) {
      if (ev.detail.action_type === 'BuyXp') app.flashXpUntil = now + 520;
      if (ev.detail.action_type === 'RefreshShop') app.flashRollUntil = now + 520;
    }

    // Start live 2D combat replay if arriving at combat_start (and not suppressed by scrubber drag)
    if (ev.kind === 'combat_start' && !opts.skipCombatAnim) {
      beginCombatPlayback(ev, clamped);
    }

    // Game Over handling
    if (ev.kind === 'game_over') {
      dom.btnOpenGameOver.classList.remove('hidden');
      if (!opts.keepGameOverClosed && !app.gameOverDismissed) {
        renderGameOverCard(ev);
        dom.gameoverOverlay.classList.remove('hidden');
      }
      if (!opts.fromUser && app.playing) {
        app.playing = false;
        syncPlayButtonUI();
      }
    } else if (prevIdx !== clamped) {
      dom.gameoverOverlay.classList.add('hidden');
    }

    app.nextEventAdvanceAt = now + eventDurationMs(ev);
    renderAllPanels(ev, clamped);
    highlightActiveLogRow(ev.seq, !opts.fromUser);
  }

  function stepEvent(delta) {
    if (app.events.length === 0) return;
    app.playing = false;
    syncPlayButtonUI();
    stopActiveCombat();
    goToEvent(app.currentIdx + delta, { fromUser: true, skipCombatAnim: false });
  }

  function jumpToNextRound() {
    if (app.events.length === 0) return;
    stopActiveCombat();
    const curSr = app.events[app.currentIdx]?.stage_round;
    for (let i = app.currentIdx + 1; i < app.events.length; i++) {
      if (app.events[i].kind === 'round_start' || app.events[i].stage_round !== curSr) {
        goToEvent(i, { fromUser: true });
        return;
      }
    }
    goToEvent(app.events.length - 1, { fromUser: true });
  }

  function togglePlay() {
    if (app.events.length === 0) return;
    if (!app.playing && app.currentIdx >= app.events.length - 1 && app.sessionFinished) {
      // Restart from beginning if user hits Play at the very end
      app.gameOverDismissed = false;
      app.playing = true;
      syncPlayButtonUI();
      goToEvent(0, { fromUser: false });
      return;
    }
    app.playing = !app.playing;
    if (app.playing) {
      app.nextEventAdvanceAt = performance.now() + eventDurationMs(app.events[app.currentIdx]) * 0.5;
    }
    syncPlayButtonUI();
  }

  function syncPlayButtonUI() {
    dom.playIcon.textContent = app.playing ? '⏸' : '▶';
    dom.playLabel.textContent = app.playing ? '暂停' : '播放';
  }

  function syncSearchToggleUI() {
    dom.btnToggleSearch.classList.toggle('on', app.useOnlineSearch);
    dom.btnToggleSearch.classList.toggle('off', !app.useOnlineSearch);
    dom.searchToggleState.textContent = app.useOnlineSearch ? 'ON' : 'OFF';
  }

  // =========================================================================
  // 9. DOM PANEL RENDERING (TOPBAR, TRAITS, SEARCH, BENCH, ITEMS, HUD, RAIL)
  // =========================================================================
  function renderAllPanels(ev, idx) {
    if (!ev || !ev.state) return;
    const st = ev.state;

    // Topbar Stage & Phase Badge
    dom.stageRoundText.textContent = ev.stage_round || st.stage_round || '—';
    updatePhaseBadge(ev);
    updateBrandSubtitle(ev);
    dom.timelineHeadline.textContent = ev.headline || '';
    updateSeqCounter();

    // Arena Perspective & Population
    syncViewPerspectiveUI(st);
    const activeUnits = app.inspectedSeat === 0
      ? (st.board || [])
      : (findOpponent(st, app.inspectedSeat)?.units || []);
    const activeLvl = app.inspectedSeat === 0
      ? (st.level || 1)
      : (findOpponent(st, app.inspectedSeat)?.level || 1);
    dom.popPill.textContent = `${activeUnits.length} / ${activeLvl} 人口`;

    // Prep Timer & Candidate Ghost Preview Label
    if (st.phase === 'prep') {
      const rem = Number(st.prep_remaining_sec || 0);
      dom.prepTimerPill.textContent = rem > 0 ? `⏱ 备战 ${rem.toFixed(0)}s` : '⏱ 备战阶段';
    } else if (st.phase === 'carousel') {
      dom.prepTimerPill.textContent = '🎡 选秀争夺中';
    } else if (st.phase === 'gameover') {
      dom.prepTimerPill.textContent = '🏁 终局结算';
    } else {
      dom.prepTimerPill.textContent = `⚔️ ${ev.stage_round || ''}`;
    }

    const candPreview = pickTopCandidateOpponent(st);
    if (app.showGhostPreview && app.inspectedSeat === 0 && !app.activeCombat && st.phase === 'prep' && candPreview) {
      dom.candidatePreviewTag.textContent = `红方镜像: ${candPreview.name || `${candPreview.seat_idx + 1}号玩家`}`;
      dom.candidatePreviewTag.classList.remove('hidden');
    } else {
      dom.candidatePreviewTag.classList.add('hidden');
    }

    // Left Column
    renderTraitsAndAugments(st);
    renderNeuralCard(ev, idx);
    renderSearchCard(ev, idx);

    // Modal Overlay (Augment / Anvil choices)
    renderModalOverlay(ev, idx);

    // Bench & Item Rack
    renderBench(st, ev);
    renderItemRack(st, ev);

    // Bottom TFT HUD & 5 Shop Cards
    renderBottomHud(st, ev);

    // Right Column: 8-Player Standings
    renderStandings(st);
  }

  function updatePhaseBadge(ev) {
    const ph = ev.phase || ev.state?.phase || 'prep';
    let cls = 'phase-prep';
    let text = '备战';
    if (ev.kind === 'search_plan' || (ev.detail && ev.detail.from_online_search)) {
      cls = 'phase-search';
      text = 'CRN对位';
    } else if (ph === 'carousel' || ev.kind === 'carousel_tick' || ev.kind === 'carousel_pick') {
      cls = 'phase-carousel';
      text = '选秀';
    } else if (ph === 'combat' || ev.kind === 'combat_start' || ev.kind === 'combat_end') {
      cls = 'phase-combat';
      text = '战斗';
    } else if (ph === 'gameover' || ev.kind === 'game_over') {
      cls = 'phase-gameover';
      text = '终局';
    }
    dom.phaseBadge.className = `phase-badge ${cls}`;
    dom.phaseBadge.textContent = text;
  }

  function updateSeqCounter() {
    const cur = app.currentIdx >= 0 ? (app.events[app.currentIdx]?.seq ?? app.currentIdx + 1) : 0;
    const total = Math.max(app.events.length, Number(app.sessionStatus?.total_events || 0));
    dom.seqCounter.textContent = `${cur} / ${total}`;
  }

  function activeSessionUsesSearch() {
    if (app.sessionStatus && app.sessionStatus.use_online_search !== undefined) {
      return Boolean(app.sessionStatus.use_online_search);
    }
    return app.useOnlineSearch;
  }

  function syncCombatOverlayVisibility() {
    const isScouting = app.inspectedSeat !== 0;
    const cs = app.activeCombat;
    const showCombat = Boolean(cs && !isScouting);
    const hasFrames = Boolean(showCombat && cs.replay && cs.replay.frames && cs.replay.frames.length > 0);

    dom.btnToggleGhost.classList.toggle('hidden', isScouting);
    dom.combatHudStrip.classList.toggle('hidden', !showCombat);
    dom.prepStatusStrip.classList.toggle('hidden', showCombat || isScouting);
    dom.btnSkipCombat.classList.toggle('hidden', !showCombat);
    dom.combatDpsPanel.classList.toggle('hidden', !hasFrames);
    dom.combatProgressBar.classList.toggle('hidden', !hasFrames);
    if (!showCombat) {
      dom.overtimeBanner.classList.add('hidden');
      dom.combatResultBanner.classList.add('hidden');
    } else if (cs.done) {
      dom.combatResultBanner.classList.remove('hidden');
    }
  }

  function updateSessionFooter() {
    const st = app.sessionStatus;
    if (!st) return;
    const ctx = getActivePolicyContext();
    const modeTxt = st.use_online_search ? 'CRN ON' : 'CRN OFF';
    const pvpTxt = st.pvp_total > 0 ? `PvP ${st.pvp_wins}/${st.pvp_total}` : 'PvP —';
    const ns = ctx.neuralStats;
    const latTxt = (ctx.isNeural && ns && Number(ns.calls || 0) > 0 && Number.isFinite(Number(ns.mean_ms)))
      ? ` · ${Number(ns.mean_ms).toFixed(1)}ms`
      : '';
    const swTxt = st.use_online_search ? ` · ${st.total_swaps}换位` : '';
    const line = `#${st.seed} · ${ctx.shortLabel} · ${modeTxt} · ${pvpTxt}${latTxt}${swTxt}`;
    dom.sessionFooter.textContent = line;
    const fullLat = (ctx.isNeural && ns && Number(ns.calls || 0) > 0 && Number.isFinite(Number(ns.mean_ms)))
      ? ` · 神经推理均 ${Number(ns.mean_ms).toFixed(1)}ms / P95 ${Number(ns.p95_ms ?? ns.mean_ms).toFixed(1)}ms (${ns.calls}步)`
      : '';
    dom.sessionFooter.title = `模型 ${ctx.label} · 种子 #${st.seed} · Rust tft-search ${st.use_online_search ? 'ON' : 'OFF'} · ${pvpTxt}${fullLat}${swTxt}`;
  }

  function findOpponent(st, seatIdx) {
    if (!st || !Array.isArray(st.opponents)) return null;
    return st.opponents.find((o) => Number(o.seat_idx) === Number(seatIdx)) || null;
  }

  function pickTopCandidateOpponent(st) {
    if (!st || !Array.isArray(st.opponents)) return null;
    const mask = Number(st.candidate_opponents_mask || 0);
    const cands = st.opponents.filter((o) => o.alive && (o.is_candidate_opponent || ((mask >> o.seat_idx) & 1)) && Array.isArray(o.units) && o.units.length > 0);
    if (cands.length === 0) return null;
    cands.sort((a, b) => (b.hp - a.hp) || (a.seat_idx - b.seat_idx));
    return cands[0];
  }

  function syncViewPerspectiveUI(st) {
    if (app.inspectedSeat === 0) {
      const ctx = getActivePolicyContext();
      dom.viewPill.className = 'view-pill self';
      dom.viewPill.textContent = `我方视角 · Seat 0 (${ctx.shortLabel})`;
      dom.btnReturnSelf.classList.add('hidden');
      dom.traitsPanelTitle.textContent = '羁绊与海克斯';
      dom.traitsScoutBadge.classList.add('hidden');
    } else {
      const opp = findOpponent(st, app.inspectedSeat);
      const oName = opp ? (opp.name || `${opp.seat_idx + 1}号玩家`) : `${app.inspectedSeat + 1}号玩家`;
      const oHp = opp ? opp.hp : '?';
      const oLvl = opp ? opp.level : '?';
      dom.viewPill.className = 'view-pill scout';
      dom.viewPill.textContent = `侦察视角 · ${oName} (HP ${oHp} · Lv.${oLvl})`;
      dom.btnReturnSelf.classList.remove('hidden');
      dom.traitsPanelTitle.textContent = `${oName} 羁绊`;
      dom.traitsScoutBadge.classList.remove('hidden');
    }
    syncCombatOverlayVisibility();
  }

  function renderTraitsAndAugments(st) {
    const opp = app.inspectedSeat !== 0 ? findOpponent(st, app.inspectedSeat) : null;
    const rawTraits = opp ? (opp.active_traits || {}) : (st.active_traits || {});
    const rawAugs = opp ? (opp.augments || []) : (st.augments || []);

    const entries = Object.entries(rawTraits)
      .filter(([, cnt]) => Number(cnt) > 0)
      .map(([tid, cnt]) => {
        const count = Number(cnt);
        const info = traitTierInfo(tid, count);
        return { tid, count, ...info };
      })
      .sort((a, b) => (b.tierIdx - a.tierIdx) || (b.count - a.count) || a.tid.localeCompare(b.tid));

    const activeCount = entries.filter((e) => e.active).length;
    dom.traitsCount.textContent = `${activeCount} 激活`;

    if (entries.length === 0) {
      dom.traitsList.innerHTML = '<div class="empty-hint">暂无羁绊激活</div>';
    } else {
      dom.traitsList.innerHTML = entries.map((e) => {
        const bpStr = e.bps.join('/');
        return `
          <div class="trait-pill ${e.tierClass}" title="${escHtml(traitName(e.tid))} (${e.count}) 阶段: ${bpStr}">
            <span class="t-hex">${e.count}</span>
            <span class="t-name">${escHtml(traitName(e.tid))}</span>
            <span class="t-bp">${bpStr}</span>
          </div>
        `;
      }).join('');
    }

    // 3 Augment Slots
    const slotsHtml = [];
    for (let i = 0; i < 3; i++) {
      const aid = rawAugs[i];
      if (!aid) {
        slotsHtml.push('<div class="aug-slot empty">未解锁</div>');
      } else {
        const info = augmentInfo(aid);
        const tierCls = `tier-${info.tier.toLowerCase()}`;
        slotsHtml.push(
          `<div class="aug-slot ${tierCls}" title="${escHtml(info.name)} [${escHtml(info.tier)} · ${escHtml(info.kind)}]">${escHtml(info.name)}</div>`
        );
      }
    }
    dom.augmentsList.innerHTML = slotsHtml.join('');
  }

  function renderNeuralCard(ev, idx) {
    const ctx = getActivePolicyContext(ev);
    dom.nbModelTag.textContent = ctx.isNeural ? (ctx.modelId || ctx.shortLabel) : 'Heuristic';
    dom.nbModelTag.className = ctx.isNeural ? 'tech-tag neural-tag' : 'tech-tag heuristic-tag';
    dom.nbModelTag.title = ctx.label;

    if (!ctx.isNeural) {
      dom.neuralCard.classList.remove('lit');
      dom.neuralCard.classList.add('heuristic-mode');
      dom.nbParamPill.classList.add('hidden');
      dom.nbSlaPill.className = 'latency-pill mono off';
      dom.nbSlaPill.textContent = '规则模式';
      dom.nbSlaPill.title = 'HeuristicS19Bot 规则启发式策略（未启用神经网络）';
      dom.nbNeuralBody.classList.add('hidden');
      dom.nbHeuristicBody.classList.remove('hidden');
      return;
    }

    dom.neuralCard.classList.remove('heuristic-mode');
    dom.nbNeuralBody.classList.remove('hidden');
    dom.nbHeuristicBody.classList.add('hidden');

    const curNeural = getEventNeural(ev);
    const latestFound = curNeural ? { neural: curNeural, eventIdx: idx } : findLatestNeuralUpTo(idx);
    const latestNeural = latestFound ? latestFound.neural : null;
    dom.neuralCard.classList.toggle('lit', Boolean(curNeural));

    const ns = ctx.neuralStats || {};

    // Param count badge
    const paramTxt = formatParamCount(ns.param_count);
    if (paramTxt) {
      dom.nbParamPill.textContent = paramTxt;
      dom.nbParamPill.title = `Entity Transformer 可训练参数量: ${Number(ns.param_count).toLocaleString()}`;
      dom.nbParamPill.classList.remove('hidden');
    } else {
      dom.nbParamPill.classList.add('hidden');
    }

    // Call count (played up to cursor / session total)
    const playedCalls = (idx >= 0 && idx < app.neuralCumulativeCalls.length)
      ? app.neuralCumulativeCalls[idx]
      : 0;
    const totalCalls = Number.isFinite(Number(ns.calls)) ? Number(ns.calls) : playedCalls;
    if (playedCalls > 0 && totalCalls > playedCalls) {
      dom.nbCalls.textContent = `${playedCalls}/${totalCalls}`;
    } else {
      dom.nbCalls.textContent = String(Math.max(playedCalls, totalCalls));
    }

    // Latency SLA badge (<30ms green) & mean/p95 detail
    const hasSessionLat = totalCalls > 0 && Number.isFinite(Number(ns.mean_ms));
    const hasStepLat = latestNeural && Number.isFinite(Number(latestNeural.inference_ms));
    if (hasSessionLat || hasStepLat) {
      const meanMs = hasSessionLat ? Number(ns.mean_ms) : Number(latestNeural.inference_ms);
      const p95Ms = (hasSessionLat && Number.isFinite(Number(ns.p95_ms))) ? Number(ns.p95_ms) : meanMs;
      const maxMs = (hasSessionLat && Number.isFinite(Number(ns.max_ms))) ? Number(ns.max_ms) : p95Ms;
      const slaCheckMs = p95Ms;
      const tier = latencyTier(slaCheckMs);
      dom.nbSlaPill.className = `latency-pill mono ${tier}`;
      dom.nbSlaPill.textContent = slaCheckMs < 30 ? '<30ms ✓' : `${slaCheckMs.toFixed(0)}ms`;
      dom.nbSlaPill.title = `推理延迟: 均 ${meanMs.toFixed(2)}ms · P95 ${p95Ms.toFixed(2)}ms · 最大 ${maxMs.toFixed(2)}ms (硬 SLA <30ms)`;
      dom.nbLatDetail.textContent = hasSessionLat
        ? `${meanMs.toFixed(1)}/${p95Ms.toFixed(1)}ms`
        : `${meanMs.toFixed(1)}ms`;
    } else {
      dom.nbSlaPill.className = 'latency-pill mono';
      dom.nbSlaPill.textContent = '待命';
      dom.nbSlaPill.title = '等待首个神经网络决策步骤';
      dom.nbLatDetail.textContent = '—';
    }

    // Critic Value V(s)
    const valRaw = (latestNeural && latestNeural.value !== undefined && latestNeural.value !== null)
      ? latestNeural.value
      : ns.last_value;
    dom.nbValue.textContent = formatSignedValue(valRaw);
    const valNum = Number(valRaw);
    const valCls = Number.isFinite(valNum) && valRaw !== null && valRaw !== undefined
      ? (valNum > 0.02 ? 'pos' : (valNum < -0.02 ? 'neg' : ''))
      : '';
    dom.nbValue.className = `mono nb-val ${valCls}`;

    // Neural Winrate prediction + progress bar
    const wrRaw = (latestNeural && latestNeural.winrate_pred !== undefined && latestNeural.winrate_pred !== null)
      ? latestNeural.winrate_pred
      : ns.last_winrate_pred;
    const wrInfo = normalizeWinratePct(wrRaw);
    if (wrInfo) {
      dom.nbWinrate.textContent = wrInfo.text;
      dom.nbWinrate.className = `mono nb-wr ${wrInfo.tier}`;
      dom.nbWrFill.style.width = `${wrInfo.pct.toFixed(1)}%`;
      dom.nbWrFill.className = `nb-wr-fill ${wrInfo.tier}`;
    } else {
      dom.nbWinrate.textContent = '—';
      dom.nbWinrate.className = 'mono nb-wr';
      dom.nbWrFill.style.width = '0%';
      dom.nbWrFill.className = 'nb-wr-fill';
    }

    // Policy Entropy
    const entRaw = (latestNeural && latestNeural.entropy !== undefined && latestNeural.entropy !== null)
      ? latestNeural.entropy
      : ns.last_entropy;
    dom.nbEntropy.textContent = (entRaw !== null && entRaw !== undefined && Number.isFinite(Number(entRaw)))
      ? Number(entRaw).toFixed(2)
      : '—';
  }

  function findLatestRoundSearchPlan(idx) {
    const curEv = app.events[idx];
    if (!curEv) return null;
    if (curEv.kind === 'search_plan') return { ev: curEv, isDirect: true };
    const sr = curEv.stage_round;
    for (let i = idx - 1; i >= 0; i--) {
      if (app.events[i].stage_round !== sr) break;
      if (app.events[i].kind === 'search_plan') {
        return { ev: app.events[i], isDirect: false };
      }
    }
    return null;
  }

  function renderSearchCard(ev, idx) {
    const found = findLatestRoundSearchPlan(idx);
    const isDirect = Boolean(found && found.isDirect);
    const isSearchAction = Boolean(ev.detail && ev.detail.from_online_search);

    dom.searchCard.classList.toggle('lit', isDirect || isSearchAction);

    if (!activeSessionUsesSearch()) {
      dom.searchRiskBadge.classList.add('hidden');
      dom.searchStatePill.className = 'engine-state-pill off';
      dom.searchStatePill.textContent = '已关闭';
      dom.srBaseWr.textContent = '—';
      dom.srBestWr.textContent = '—';
      dom.srGain.textContent = 'OFF';
      dom.srGain.className = 'gain-pill mono zero';
      dom.srBarBase.style.width = '0%';
      dom.srBarGain.style.left = '0%';
      dom.srBarGain.style.width = '0%';
      dom.srMs.textContent = '—';
      dom.srCombats.textContent = '—';
      dom.srCands.textContent = '—';
      dom.srPlanList.innerHTML = '<div class="empty-hint">当前对局未开启 Rust tft-search 在线对位</div>';
      return;
    }

    if (!found) {
      dom.searchRiskBadge.classList.add('hidden');
      dom.searchStatePill.className = 'engine-state-pill';
      dom.searchStatePill.textContent = '备战待命';
      dom.srBaseWr.textContent = '—';
      dom.srBestWr.textContent = '—';
      dom.srGain.textContent = '+0.0%';
      dom.srGain.className = 'gain-pill mono zero';
      dom.srBarBase.style.width = '0%';
      dom.srBarGain.style.left = '0%';
      dom.srBarGain.style.width = '0%';
      dom.srMs.textContent = '—';
      dom.srCombats.textContent = '—';
      dom.srCands.textContent = '—';
      dom.srPlanList.innerHTML = '<div class="empty-hint">PvP 备战期自动侦察后触发 CRN 在线对位</div>';
      return;
    }

    const spEv = found.ev;
    const d = spEv.detail || {};
    const baseWr = Math.max(0, Math.min(1, Number(d.baseline_win_rate || 0)));
    const bestWr = Math.max(0, Math.min(1, Number(d.best_win_rate || 0)));
    const wrDiffPct = (bestWr - baseWr) * 100;
    const scoreGain = Number(d.score_gain ?? wrDiffPct);
    const riskMode = String(d.active_risk_mode || '');
    const isRisk = riskMode.toLowerCase().includes('minimax') || riskMode === 'true';

    dom.searchRiskBadge.classList.toggle('hidden', !isRisk);
    dom.searchStatePill.className = 'engine-state-pill active';
    dom.searchStatePill.textContent = isDirect ? 'CRN 规划中' : `本回合已应用`;

    dom.srBaseWr.textContent = `${(baseWr * 100).toFixed(1)}%`;
    dom.srBestWr.textContent = `${(bestWr * 100).toFixed(1)}%`;
    const gainText = scoreGain > 0 ? `+${scoreGain.toFixed(1)}分` : `${scoreGain.toFixed(1)}分`;
    dom.srGain.textContent = wrDiffPct >= 0.05 ? `+${wrDiffPct.toFixed(1)}%` : gainText;
    dom.srGain.className = `gain-pill mono ${wrDiffPct <= 0.01 && scoreGain <= 0.01 ? 'zero' : ''}`;

    const basePct = baseWr * 100;
    const extraPct = Math.max(0, (bestWr - baseWr) * 100);
    dom.srBarBase.style.width = `${basePct.toFixed(1)}%`;
    dom.srBarGain.style.left = `${basePct.toFixed(1)}%`;
    dom.srBarGain.style.width = `${extraPct.toFixed(1)}%`;

    dom.srMs.textContent = `${Number(d.elapsed_ms || 0).toFixed(0)}ms`;
    dom.srCombats.textContent = String(d.total_combats_run ?? '—');
    dom.srCands.textContent = String(d.candidates_evaluated ?? '—');

    // Render swap & equip plan instructions
    const boardMap = new Map();
    for (const u of (spEv.state?.board || [])) {
      boardMap.set(Number(u.tile_id), u);
    }

    const moves = Array.isArray(d.move_instructions) ? d.move_instructions : [];
    const equips = Array.isArray(d.equip_instructions) ? d.equip_instructions : [];
    const rows = [];

    for (const m of moves) {
      const su = boardMap.get(Number(m.src_tile_id));
      const du = boardMap.get(Number(m.dst_tile_id));
      const desc = su
        ? (du ? `${champShort(su.champion_id)} ⇄ ${champShort(du.champion_id)}` : `${champShort(su.champion_id)} 移位`)
        : '棋子换位';
      rows.push(`
        <div class="plan-item swap">
          <span class="plan-tag">换位</span>
          <span class="plan-desc">${escHtml(desc)}</span>
          <span class="plan-coord">格${m.src_tile_id} → 格${m.dst_tile_id}</span>
        </div>
      `);
    }

    for (const eq of equips) {
      const du = boardMap.get(Number(eq.dst_tile_id));
      const desc = `${itemName(eq.item_id)} → ${du ? champShort(du.champion_id) : `格${eq.dst_tile_id}`}`;
      rows.push(`
        <div class="plan-item equip">
          <span class="plan-tag">装备</span>
          <span class="plan-desc">${escHtml(desc)}</span>
          <span class="plan-coord">栏${Number(eq.item_slot) + 1} → 格${eq.dst_tile_id}</span>
        </div>
      `);
    }

    if (rows.length === 0) {
      dom.srPlanList.innerHTML = '<div class="empty-hint">当前站位已为最优，无需调整</div>';
    } else {
      dom.srPlanList.innerHTML = rows.join('');
    }
  }

  function renderModalOverlay(ev, idx) {
    const st = ev.state;
    let choices = Array.isArray(st.modal_choices) ? st.modal_choices.filter((c) => c.available !== false) : [];
    let pickedIndex = null;

    // If current event is PickModalChoice, display the cards from the preceding modal_offer with the chosen card highlighted!
    if (ev.kind === 'action' && ev.detail && ev.detail.action_type === 'PickModalChoice') {
      pickedIndex = Number(ev.detail.chosen_modal_index);
      if (choices.length === 0 && idx > 0) {
        for (let k = idx - 1; k >= Math.max(0, idx - 3); k--) {
          const prevChoices = app.events[k]?.state?.modal_choices;
          if (Array.isArray(prevChoices) && prevChoices.length > 0) {
            choices = prevChoices.filter((c) => c.available !== false);
            break;
          }
        }
      }
    } else if (choices.length > 0) {
      // Peek ahead 1-2 events to preview which option AI selects if already streamed
      for (let k = idx + 1; k <= Math.min(app.events.length - 1, idx + 2); k++) {
        const nxt = app.events[k];
        if (nxt && nxt.kind === 'action' && nxt.detail && nxt.detail.action_type === 'PickModalChoice') {
          pickedIndex = Number(nxt.detail.chosen_modal_index);
          break;
        }
      }
    }

    if (choices.length === 0 || app.activeCombat || app.inspectedSeat !== 0) {
      dom.modalOverlay.classList.add('hidden');
      return;
    }

    const firstKind = choices[0].kind || 'augment';
    const kindLabelMap = { augment: '海克斯强化三选一', anvil: '装备锻造器', encounter: '奇遇抉择', other: '战术抉择' };
    dom.modalKindBadge.textContent = kindLabelMap[firstKind] || '强化选择';
    dom.modalTitleText.textContent = (ev.detail && ev.detail.action_type === 'PickModalChoice')
      ? (ev.headline || 'AI 已锁定选择')
      : 'AI 正在评估最优强化选项...';

    dom.modalCards.innerHTML = choices.map((c) => {
      const isPicked = pickedIndex !== null && Number(c.index) === pickedIndex;
      const isDim = pickedIndex !== null && !isPicked;
      let name = c.title || c.choice_id;
      let tier = 'Gold';
      let sub = c.kind;
      if (c.kind === 'augment') {
        const info = augmentInfo(c.choice_id);
        name = info.name;
        tier = info.tier;
        sub = `${info.tier} · ${info.kind}`;
      } else if (c.kind === 'anvil') {
        name = itemName(c.choice_id);
        tier = 'Silver';
        sub = '装备锻造器';
      }
      const tierCls = `tier-${tier.toLowerCase()}`;
      return `
        <div class="modal-card ${tierCls} ${isPicked ? 'picked' : ''} ${isDim ? 'dimmed' : ''}">
          ${isPicked ? '<span class="mc-pick-tag">AI 选择 ✓</span>' : ''}
          <span class="mc-tier">${escHtml(tier)}</span>
          <div class="mc-name">${escHtml(name)}</div>
          <div class="mc-sub">${escHtml(sub)}</div>
        </div>
      `;
    }).join('');

    dom.modalOverlay.classList.remove('hidden');
  }

  function renderBench(st, ev) {
    const benchMap = new Map();
    for (const u of (st.bench || [])) {
      const slot = Number(u.bench_slot !== undefined ? u.bench_slot : u.col);
      if (slot >= 0 && slot < 9) benchMap.set(slot, u);
    }
    dom.benchCount.textContent = `${benchMap.size}/9`;

    // Determine highlighted bench slot from current action
    let activeSlot = -1;
    const d = ev.detail || {};
    if (ev.kind === 'action') {
      if (d.src_kind === 'bench') activeSlot = Number(d.src_idx);
      else if (d.dst_kind === 'bench') activeSlot = Number(d.dst_idx);
      else if (d.source_kind === 'bench') activeSlot = Number(d.index);
    }

    const html = [];
    for (let s = 0; s < 9; s++) {
      const u = benchMap.get(s);
      const isAct = s === activeSlot;
      if (!u) {
        html.push(`<div class="bench-slot ${isAct ? 'active-slot' : ''}"><span class="bench-slot-idx">${s + 1}</span></div>`);
        continue;
      }
      const cost = champCost(u.champion_id);
      const cname = champName(u.champion_id);
      const purl = champPortraitUrl(u.champion_id);
      const stars = '★'.repeat(Math.max(1, Math.min(3, Number(u.star || 1))));
      const items = Array.isArray(u.items) ? u.items : [];
      const itemTitle = items.length ? ` | 装备: ${items.map(itemName).join(', ')}` : '';
      const avatarHtml = purl
        ? `<img class="bench-avatar" src="${escHtml(purl)}" alt="${escHtml(cname)}" onerror="this.style.display='none';this.nextElementSibling.style.display='flex'" /><div class="bench-fallback" style="display:none">${escHtml(cname.slice(0, 2))}</div>`
        : `<div class="bench-fallback">${escHtml(cname.slice(0, 2))}</div>`;
      const dotsHtml = items.length
        ? `<div class="bench-item-dots">${items.map(() => '<span class="bench-item-dot"></span>').join('')}</div>`
        : '';

      html.push(`
        <div class="bench-slot occupied cost-${cost} ${isAct ? 'active-slot' : ''}" title="${escHtml(cname)} (${u.star}星 · ${cost}费)${escHtml(itemTitle)}">
          <span class="bench-slot-idx">${s + 1}</span>
          <span class="bench-stars">${stars}</span>
          ${avatarHtml}
          <span class="bench-name">${escHtml(champShort(u.champion_id))}</span>
          ${dotsHtml}
        </div>
      `);
    }
    dom.benchGrid.innerHTML = html.join('');
  }

  function renderItemRack(st, ev) {
    const itemMap = new Map();
    for (const it of (st.items || [])) {
      const slot = Number(it.slot);
      if (slot >= 0 && slot < 15) itemMap.set(slot, it);
    }
    dom.itemsCount.textContent = `${itemMap.size}/15`;

    const activeSlots = new Set();
    const d = ev.detail || {};
    if (ev.kind === 'action' && d.action_type === 'ApplyItemOrConsumable' && d.item_slot !== undefined) {
      activeSlots.add(Number(d.item_slot));
    } else if (ev.kind === 'search_plan' && Array.isArray(d.equip_instructions)) {
      for (const eq of d.equip_instructions) activeSlots.add(Number(eq.item_slot));
    }

    const html = [];
    for (let s = 0; s < 15; s++) {
      const it = itemMap.get(s);
      const isAct = activeSlots.has(s);
      if (!it) {
        html.push(`<div class="item-slot ${isAct ? 'active-slot' : ''}" title="空装备栏 #${s + 1}"></div>`);
        continue;
      }
      const full = itemName(it.item_id);
      const meta = app.metadata.items && app.metadata.items[it.item_id];
      const rec = (meta && Array.isArray(meta.recipe) && meta.recipe.length)
        ? ` (${meta.recipe.map(itemName).join(' + ')})`
        : '';
      const catCls = itemCategoryClass(it.item_id);
      html.push(`
        <div class="item-slot filled ${catCls} ${isAct ? 'active-slot' : ''}" title="装备栏 #${s + 1}: ${escHtml(full)}${escHtml(rec)}">
          ${escHtml(itemShort(it.item_id))}
        </div>
      `);
    }
    dom.itemsGrid.innerHTML = html.join('');
  }

  function renderBottomHud(st, ev) {
    dom.hudHp.textContent = String(st.hp ?? 0);
    dom.hudGold.textContent = String(st.gold ?? 0);

    const interest = Math.max(0, Math.min(5, Number(st.interest ?? Math.floor((st.gold || 0) / 10))));
    const pips = dom.interestPips.children;
    for (let i = 0; i < pips.length; i++) {
      pips[i].classList.toggle('on', i < interest);
    }

    const streak = Number(st.streak || 0);
    if (streak >= 2) {
      dom.hudStreak.className = 'vital-chip streak-chip win';
      dom.hudStreakText.textContent = `🔥 ${streak}连胜`;
    } else if (streak <= -2) {
      dom.hudStreak.className = 'vital-chip streak-chip loss';
      dom.hudStreakText.textContent = `❄️ ${Math.abs(streak)}连败`;
    } else if (streak === 1) {
      dom.hudStreak.className = 'vital-chip streak-chip win';
      dom.hudStreakText.textContent = '🔥 1胜';
    } else if (streak === -1) {
      dom.hudStreak.className = 'vital-chip streak-chip loss';
      dom.hudStreakText.textContent = '❄️ 1败';
    } else {
      dom.hudStreak.className = 'vital-chip streak-chip neutral';
      dom.hudStreakText.textContent = '平稳';
    }

    const lvl = Number(st.level || 1);
    const xpNeeded = XP_TABLE[lvl] || 0;
    const xpRem = Number(st.xp_to_next || 0);
    dom.hudLevel.textContent = `Lv. ${lvl}`;
    if (xpNeeded <= 0 || lvl >= 10) {
      dom.hudXpText.textContent = 'MAX';
      dom.hudXpFill.style.width = '100%';
    } else {
      const curXp = Math.max(0, xpNeeded - xpRem);
      dom.hudXpText.textContent = `${curXp} / ${xpNeeded} XP`;
      dom.hudXpFill.style.width = `${Math.max(0, Math.min(100, (curXp / xpNeeded) * 100)).toFixed(1)}%`;
    }

    const freeRolls = Number(st.free_rerolls || 0);
    if (freeRolls > 0) {
      dom.hudFreeRolls.textContent = `免${freeRolls}`;
      dom.hudFreeRolls.classList.remove('hidden');
    } else {
      dom.hudFreeRolls.classList.add('hidden');
    }

    dom.indShopLock.textContent = st.shop_locked ? '🔒' : '🔓';
    dom.indShopLock.classList.toggle('locked', Boolean(st.shop_locked));

    const now = performance.now();
    dom.indBuyXp.classList.toggle('flash', now < app.flashXpUntil);
    dom.indRefresh.classList.toggle('flash-gold', now < app.flashRollUntil);

    // 5 Shop Cards
    const d = ev.detail || {};
    const boughtSlot = (ev.kind === 'action' && d.action_type === 'BuyShop') ? Number(d.slot) : -1;
    const shopBySlot = new Map();
    for (const s of (st.shop || [])) shopBySlot.set(Number(s.slot), s);

    const cardsHtml = [];
    for (let i = 0; i < 5; i++) {
      const sv = shopBySlot.get(i);
      const justBought = i === boughtSlot;
      if (!sv || !sv.champion_id) {
        if (sv && sv.purchased) {
          cardsHtml.push(`
            <div class="shop-card empty purchased ${justBought ? 'just-bought' : ''}">
              <div class="purchased-stamp"><span>已购买</span></div>
            </div>
          `);
        } else {
          cardsHtml.push('<div class="shop-card empty">空槽位</div>');
        }
        continue;
      }
      const cid = sv.champion_id;
      const cost = Math.max(1, Math.min(5, Number(sv.cost || champCost(cid))));
      const cname = champName(cid);
      const purl = champPortraitUrl(cid);
      const traits = (champMeta(cid)?.traits || []).slice(0, 2).map(traitName);
      const avHtml = purl
        ? `<img class="shop-avatar" src="${escHtml(purl)}" alt="${escHtml(cname)}" onerror="this.style.display='none';this.nextElementSibling.style.display='flex'" /><div class="shop-avatar-fallback" style="display:none">${escHtml(cname.slice(0, 2))}</div>`
        : `<div class="shop-avatar-fallback">${escHtml(cname.slice(0, 2))}</div>`;

      cardsHtml.push(`
        <div class="shop-card cost-${cost} ${sv.purchased ? 'purchased' : ''} ${justBought ? 'just-bought' : ''}" title="${escHtml(cname)} (${cost}费) · ${escHtml(traits.join(' / '))}">
          <div class="shop-top">
            ${avHtml}
            <div class="shop-traits">
              ${traits.map((t) => `<span class="shop-trait-chip">${escHtml(t)}</span>`).join('')}
            </div>
          </div>
          <div class="shop-bottom">
            <span class="shop-name">${escHtml(cname)}</span>
            <span class="shop-cost">🪙${cost}</span>
          </div>
          ${sv.purchased ? '<div class="purchased-stamp"><span>已购买</span></div>' : ''}
        </div>
      `);
    }
    dom.shopGrid.innerHTML = cardsHtml.join('');
  }

  function renderStandings(st) {
    const mask = Number(st.candidate_opponents_mask || 0);
    const selfAlive = (st.hp ?? 0) > 0 && st.phase !== 'gameover'
      ? true
      : (st.placement === 1 || (st.hp ?? 0) > 0);

    const policyCtx = getActivePolicyContext();
    const seats = [
      {
        seat_idx: 0,
        name: `我方 · ${policyCtx.shortLabel}`,
        hp: Number(st.hp ?? 0),
        alive: selfAlive,
        level: Number(st.level ?? 1),
        gold_tier: Number(st.interest ?? Math.min(5, Math.floor((st.gold || 0) / 10))),
        active_traits: st.active_traits || {},
        units_count: (st.board || []).length,
        is_self: true,
        is_candidate: false,
      },
    ];

    for (const o of (st.opponents || [])) {
      const sidx = Number(o.seat_idx);
      const isCand = Boolean(o.alive && (o.is_candidate_opponent || ((mask >> sidx) & 1)));
      seats.push({
        seat_idx: sidx,
        name: o.name || `${sidx + 1}号玩家`,
        hp: Number(o.hp ?? 0),
        alive: Boolean(o.alive),
        level: Number(o.level ?? 1),
        gold_tier: Number(o.gold_tier ?? 0),
        active_traits: o.active_traits || {},
        units_count: Array.isArray(o.units) ? o.units.length : 0,
        is_self: false,
        is_candidate: isCand,
      });
    }

    seats.sort((a, b) => {
      if (a.alive !== b.alive) return a.alive ? -1 : 1;
      if (b.hp !== a.hp) return b.hp - a.hp;
      return a.seat_idx - b.seat_idx;
    });

    const aliveN = seats.filter((s) => s.alive).length;
    dom.aliveCount.textContent = `${aliveN}/8 存活`;

    dom.standingsList.innerHTML = seats.map((s, rankIdx) => {
      const rank = rankIdx + 1;
      const rankCls = rank <= 3 ? `r${rank}` : '';
      const hpPct = Math.max(0, Math.min(100, s.hp));
      const hpCls = s.hp >= 60 ? 'high' : (s.hp >= 30 ? 'mid' : 'low');
      const isInspected = Number(app.inspectedSeat) === s.seat_idx;

      // Top trait preview
      const topTrait = Object.entries(s.active_traits || {})
        .filter(([, c]) => Number(c) > 0)
        .sort((a, b) => Number(b[1]) - Number(a[1]))[0];
      const traitTxt = topTrait ? `${traitName(topTrait[0])} ${topTrait[1]}` : `${s.units_count} 弈子`;

      const badgeHtml = !s.alive
        ? '<span class="dead-badge">已淘汰</span>'
        : (s.is_candidate ? '<span class="cand-badge">候选对手</span>' : '');

      return `
        <div class="seat-card ${s.is_self ? 'is-self' : ''} ${s.is_candidate ? 'is-candidate' : ''} ${isInspected ? 'is-inspected' : ''} ${!s.alive ? 'dead' : ''}" data-seat="${s.seat_idx}">
          <div class="seat-top">
            <div class="seat-id-wrap">
              <span class="seat-rank ${rankCls}">#${rank}</span>
              <span class="seat-name">${escHtml(s.name)}</span>
            </div>
            ${badgeHtml}
          </div>
          <div class="seat-hp-row">
            <div class="seat-hp-track">
              <div class="seat-hp-fill ${hpCls}" style="width: ${hpPct}%"></div>
            </div>
            <span class="seat-hp-num">${s.hp}</span>
          </div>
          <div class="seat-meta">
            <div class="seat-meta-left">
              <span class="seat-lvl">Lv.${s.level}</span>
              <span class="mono" title="利息档位">${'$'.repeat(Math.max(0, Math.min(5, s.gold_tier))) || '·'}</span>
            </div>
            <span class="seat-trait-preview">${escHtml(traitTxt)}</span>
          </div>
        </div>
      `;
    }).join('');
  }

  function renderGameOverCard(ev) {
    const d = (ev && ev.detail) || {};
    const st = app.sessionStatus || {};
    const ctx = getActivePolicyContext(ev);
    const ns = (ev && ev.neural_stats) || d.neural_stats || ctx.neuralStats || null;

    const place = Number(d.placement ?? st.placement ?? ev?.state?.placement ?? 8);
    const lp = Number(d.challenger_lp ?? st.challenger_lp ?? CHALLENGER_LP[Math.max(0, Math.min(7, place - 1))]);
    const pvpWins = Number(d.pvp_wins ?? st.pvp_wins ?? 0);
    const pvpTotal = Number(d.pvp_total ?? st.pvp_total ?? 0);
    const wrPct = pvpTotal > 0 ? ((pvpWins / pvpTotal) * 100).toFixed(1) : '0.0';
    const rounds = Number(d.rounds_played ?? st.total_rounds ?? app.roundMarkers.length);
    const sCalls = Number(d.search_calls ?? st.search_calls ?? 0);
    const swaps = Number(d.total_swaps ?? st.total_swaps ?? 0);

    const card = dom.gameoverOverlay.querySelector('.gameover-card');
    card.classList.remove('top4', 'bot4');
    if (place === 1) {
      dom.goCrown.textContent = '👑';
    } else if (place <= 4) {
      dom.goCrown.textContent = '🏆';
      card.classList.add('top4');
    } else {
      dom.goCrown.textContent = '⚔️';
      card.classList.add('bot4');
    }

    dom.goPlacement.textContent = `第 ${place} 名`;
    dom.goSub.textContent = place === 1 ? '登顶吃鸡! S19 完整对局完赛' : (place <= 4 ? '成功前四上分! S19 对局完赛' : 'S19 完整 8 人对局完赛');
    dom.goLp.textContent = `${lp >= 0 ? '+' : ''}${lp} LP (王者模拟)`;
    dom.goLp.classList.toggle('neg', lp < 0);

    dom.goPolicyBadge.className = `go-policy-badge mono ${ctx.isNeural ? 'is-neural' : 'is-heuristic'}`;
    dom.goPolicyBadge.textContent = ctx.isNeural ? `🧠 ${ctx.label}` : `⚙ ${ctx.label}`;

    dom.goPvpWr.textContent = `${pvpWins}/${pvpTotal} (${wrPct}%)`;
    dom.goRounds.textContent = `${rounds} 回合`;
    dom.goModelVal.textContent = ctx.modelId || ctx.shortLabel;
    dom.goModelVal.title = ctx.label;

    let latMetaStr = '规则启发式';
    if (ctx.isNeural && ns && Number(ns.calls || 0) > 0 && Number.isFinite(Number(ns.mean_ms))) {
      const meanMs = Number(ns.mean_ms);
      const p95Ms = Number(ns.p95_ms ?? meanMs);
      const maxMs = Number(ns.max_ms ?? p95Ms);
      dom.goLatencyVal.textContent = `${meanMs.toFixed(1)}ms`;
      dom.goLatencyVal.className = `mono ${meanMs < 30 ? 'lat-ok' : 'lat-warn'}`;
      dom.goLatencyVal.title = `平均 ${meanMs.toFixed(2)}ms · P95 ${p95Ms.toFixed(2)}ms · 最大 ${maxMs.toFixed(2)}ms · ${ns.calls} 步`;
      latMetaStr = `均耗时 ${meanMs.toFixed(1)}ms (P95 ${p95Ms.toFixed(1)}ms · ${ns.calls}步)`;
    } else if (ctx.isNeural) {
      dom.goLatencyVal.textContent = '0 步';
      dom.goLatencyVal.className = 'mono lat-muted';
      dom.goLatencyVal.title = '本局未记录神经网络推理步数';
      latMetaStr = '神经推理 0 步';
    } else {
      dom.goLatencyVal.textContent = '规则模式';
      dom.goLatencyVal.className = 'mono lat-muted';
      dom.goLatencyVal.title = 'HeuristicS19Bot 规则启发式策略（未启用神经网络）';
    }

    dom.goSearchCalls.textContent = `${sCalls} 次`;
    dom.goSwaps.textContent = `${swaps} 次`;
    const sessionSearchOn = activeSessionUsesSearch();
    const sessionSeed = st.seed !== undefined ? st.seed : app.seed;
    dom.goMetaLine.textContent = `模型 ${ctx.modelId || ctx.shortLabel} · 种子 #${sessionSeed} · ${latMetaStr} · Rust tft-search ${sessionSearchOn ? 'ON' : 'OFF'}`;

    // 1-click same-seed policy comparison button (Neural <-> Heuristic)
    if (ctx.isNeural) {
      const heurMeta = getPolicyMeta('heuristic');
      if (!heurMeta || heurMeta.available !== false) {
        dom.btnComparePolicy.dataset.targetPolicy = 'heuristic';
        dom.btnComparePolicy.textContent = '对比 HeuristicS19Bot (同一种子)';
        dom.btnComparePolicy.classList.remove('hidden');
      } else {
        dom.btnComparePolicy.classList.add('hidden');
      }
    } else {
      const neuralId = findPreferredNeuralPolicyId();
      if (neuralId) {
        const nm = getPolicyMeta(neuralId);
        dom.btnComparePolicy.dataset.targetPolicy = neuralId;
        dom.btnComparePolicy.textContent = `对比 ${nm ? (nm.model_id || nm.short_label) : neuralId} (同一种子)`;
        dom.btnComparePolicy.classList.remove('hidden');
      } else {
        dom.btnComparePolicy.classList.add('hidden');
      }
    }

    dom.btnCompareSearch.textContent = sessionSearchOn
      ? '对比关闭 tft-search (同一种子)'
      : '对比开启 tft-search (同一种子)';
  }

  // =========================================================================
  // 10. AI DECISION LOG (INCREMENTAL RENDER + CLICK TO SEEK)
  // =========================================================================
  function matchesLogFilter(ev, filter) {
    if (filter === 'all') return ev.kind !== 'carousel_tick'; // Keep log crisp by collapsing intermediate carousel frames
    if (filter === 'search') return ev.kind === 'search_plan' || ev.kind === 'auto_scout' || Boolean(ev.detail && ev.detail.from_online_search);
    if (filter === 'combat') return ev.kind === 'combat_start' || ev.kind === 'combat_end' || ev.kind === 'game_over';
    if (filter === 'action') return ev.kind === 'action' || ev.kind === 'modal_offer' || ev.kind === 'carousel_pick';
    return true;
  }

  function buildLogRowElement(ev, idx) {
    const row = document.createElement('div');
    const winCls = (ev.kind === 'combat_end' && ev.detail && ev.detail.winner === 'Blue') ? 'win' : '';
    const neural = getEventNeural(ev);
    row.className = `log-row kind-${ev.kind} ${winCls} ${neural ? 'has-neural' : ''}`;
    row.dataset.idx = String(idx);
    row.dataset.seq = String(ev.seq);

    let titleText = `[#${ev.seq} · ${ev.stage_round}] ${ev.headline}`;
    let neuralBadgeHtml = '';
    if (neural) {
      const ms = Number(neural.inference_ms);
      const msText = Number.isFinite(ms) ? `${ms.toFixed(1)}ms` : '—';
      const msTier = Number.isFinite(ms) ? latencyTier(ms) : 'ok';
      const vNum = Number(neural.value);
      const vText = formatSignedValue(neural.value);
      const vCls = Number.isFinite(vNum) ? (vNum >= 0 ? 'pos' : 'neg') : '';
      const wrInfo = normalizeWinratePct(neural.winrate_pred);
      const wrText = wrInfo ? wrInfo.shortText : '—';
      const wrCls = wrInfo ? wrInfo.tier : 'mid';
      neuralBadgeHtml = `
        <span class="log-neural-badge mono">
          <span class="lnb-lat ${msTier}">${escHtml(msText)}</span>
          <span class="lnb-sep">·</span>
          <span class="lnb-v ${vCls}">V ${escHtml(vText)}</span>
          <span class="lnb-sep">·</span>
          <span class="lnb-wr ${wrCls}">WR ${escHtml(wrText)}</span>
        </span>
      `;
      const ent = Number.isFinite(Number(neural.entropy)) ? Number(neural.entropy).toFixed(2) : '—';
      const lp = Number.isFinite(Number(neural.log_prob)) ? Number(neural.log_prob).toFixed(2) : '—';
      const reasonStr = (ev.detail && ev.detail.reason) ? ` | ${ev.detail.reason}` : '';
      titleText += ` | ${neural.model_id || 'Neural'}: ${msText} · V ${vText} · WR ${wrInfo ? wrInfo.text : '—'} · H ${ent} · logP ${lp}${reasonStr}`;
    }

    row.title = titleText;
    const ico = EVENT_ICONS[ev.kind] || '•';
    row.innerHTML = `
      <span class="log-round">${escHtml(ev.stage_round || '')}</span>
      <span class="log-ico">${ico}</span>
      <div class="log-main">
        <span class="log-text">${escHtml(ev.headline || ev.kind)}</span>
        ${neuralBadgeHtml}
      </div>
    `;
    return row;
  }

  function rebuildLogDom() {
    dom.eventLog.innerHTML = '';
    const frag = document.createDocumentFragment();
    let count = 0;
    for (let i = 0; i < app.events.length; i++) {
      const ev = app.events[i];
      if (!matchesLogFilter(ev, app.logFilter)) continue;
      frag.appendChild(buildLogRowElement(ev, i));
      count++;
    }
    if (count === 0) {
      dom.eventLog.innerHTML = '<div class="empty-hint">当前筛选下暂无事件</div>';
    } else {
      dom.eventLog.appendChild(frag);
    }
    app.renderedLogCount = app.events.length;
    app.renderedLogFilter = app.logFilter;
    const curEv = app.events[app.currentIdx];
    if (curEv) highlightActiveLogRow(curEv.seq, false);
  }

  function appendLogRows(fromIdx) {
    if (app.renderedLogFilter !== app.logFilter) {
      rebuildLogDom();
      return;
    }
    if (fromIdx === 0) dom.eventLog.innerHTML = '';
    const emptyEl = dom.eventLog.querySelector('.empty-hint');
    const frag = document.createDocumentFragment();
    let added = 0;
    for (let i = fromIdx; i < app.events.length; i++) {
      const ev = app.events[i];
      if (!matchesLogFilter(ev, app.logFilter)) continue;
      frag.appendChild(buildLogRowElement(ev, i));
      added++;
    }
    if (added > 0) {
      if (emptyEl) emptyEl.remove();
      dom.eventLog.appendChild(frag);
    }
    app.renderedLogCount = app.events.length;
  }

  function highlightActiveLogRow(activeSeq, autoScroll) {
    if (app.renderedActiveSeq === activeSeq) return;
    app.renderedActiveSeq = activeSeq;
    const children = dom.eventLog.children;
    let targetRow = null;
    for (let i = 0; i < children.length; i++) {
      const el = children[i];
      const seq = Number(el.dataset.seq || 0);
      if (!seq) continue;
      const isAct = seq === activeSeq;
      el.classList.toggle('active', isAct);
      el.classList.toggle('future', seq > activeSeq);
      if (isAct) targetRow = el;
    }
    if (autoScroll && targetRow) {
      targetRow.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  }

  // =========================================================================
  // 11. TIMELINE SCRUBBER CANVAS (WITH ROUND MARKERS)
  // =========================================================================
  function resizeCanvasHiDPI(canvas, container) {
    const rect = container.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const pw = Math.floor(w * dpr);
    const ph = Math.floor(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    return { w, h, dpr };
  }

  function renderScrubberCanvas() {
    const { w, h, dpr } = resizeCanvasHiDPI(dom.scrubberCanvas, dom.scrubberWrap);
    const ctx = dom.scrubberCanvas.getContext('2d');
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const n = app.events.length;
    if (n === 0) {
      ctx.fillStyle = 'rgba(148,163,184,0.28)';
      ctx.font = '600 10px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('等待事件流同步...', w * 0.5, h * 0.5);
      ctx.restore();
      return;
    }

    const pad = 8;
    const usableW = Math.max(10, w - pad * 2);
    const denom = Math.max(1, n - 1);
    const idxToX = (i) => pad + (i / denom) * usableW;

    // Base track
    ctx.fillStyle = 'rgba(30, 41, 59, 0.72)';
    ctx.fillRect(pad, h - 7, usableW, 4);

    // Event marker ticks (search_plan=cyan, combat=rose, carousel=gold, modal=violet)
    for (let i = 0; i < n; i++) {
      const k = app.events[i].kind;
      let col = null;
      if (k === 'search_plan') col = 'rgba(34, 211, 238, 0.85)';
      else if (k === 'combat_start') col = 'rgba(251, 113, 133, 0.85)';
      else if (k === 'carousel_pick') col = 'rgba(251, 191, 36, 0.85)';
      else if (k === 'modal_offer') col = 'rgba(192, 132, 252, 0.85)';
      else if (k === 'game_over') col = '#fde047';
      if (col) {
        const x = idxToX(i);
        ctx.fillStyle = col;
        ctx.fillRect(x - 1, h - 10, 2, 7);
      }
    }

    // Played progress fill
    const curX = idxToX(Math.max(0, app.currentIdx));
    const grad = ctx.createLinearGradient(pad, 0, curX, 0);
    grad.addColorStop(0, '#0284c7');
    grad.addColorStop(1, '#22d3ee');
    ctx.fillStyle = grad;
    ctx.fillRect(pad, h - 7, Math.max(0, curX - pad), 4);

    // Round marker ticks & non-overlapping labels
    ctx.font = '700 9px Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    let lastLabelX = -100;
    for (const mk of app.roundMarkers) {
      const x = idxToX(mk.idx);
      ctx.fillStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.fillRect(x, 0, 1, h - 4);
      if (x - lastLabelX >= 34 && x < w - 18) {
        ctx.fillStyle = 'rgba(203, 213, 225, 0.78)';
        ctx.fillText(mk.stage_round, x + 2, 2);
        lastLabelX = x;
      }
    }

    // Playhead needle & glowing knob
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(curX - 1, 0, 2, h);
    ctx.beginPath();
    ctx.arc(curX, h - 5, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = '#38bdf8';
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();

    ctx.restore();
  }

  function scrubToClientX(clientX) {
    if (app.events.length === 0) return;
    const rect = dom.scrubberWrap.getBoundingClientRect();
    const pad = 8;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left - pad) / Math.max(1, rect.width - pad * 2)));
    const targetIdx = Math.round(ratio * (app.events.length - 1));
    stopActiveCombat();
    goToEvent(targetIdx, { fromUser: true, skipCombatAnim: app.scrubberDragging });
  }

  // =========================================================================
  // 12. HIGH-DPI ARENA CANVAS RENDERER (PREP / SCOUT / SEARCH / CAROUSEL / COMBAT)
  // =========================================================================
  function drawHexPath(ctx, cx, cy, r) {
    ctx.beginPath();
    for (let i = 0; i < 6; i++) {
      const ang = (Math.PI / 180) * (60 * i - 30); // pointy-top hex
      const px = cx + r * Math.cos(ang);
      const py = cy + r * Math.sin(ang);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  }

  function drawCurvedArrow(ctx, x1, y1, x2, y2, color, glowColor, dashOffset, lineW = 3) {
    const mx = (x1 + x2) * 0.5;
    const my = (y1 + y2) * 0.5;
    const dx = x2 - x1;
    const dy = y2 - y1;
    const dist = Math.max(1, Math.hypot(dx, dy));
    // Gentle perpendicular arc
    const bend = Math.min(28, dist * 0.18);
    const cx = mx - (dy / dist) * bend;
    const cy = my + (dx / dist) * bend;

    ctx.save();
    ctx.shadowColor = glowColor;
    ctx.shadowBlur = 12;
    ctx.strokeStyle = color;
    ctx.lineWidth = lineW;
    ctx.lineCap = 'round';
    ctx.setLineDash([8, 6]);
    ctx.lineDashOffset = -dashOffset;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.quadraticCurveTo(cx, cy, x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Tangent at endpoint for crisp arrowhead
    const tx = x2 - cx;
    const ty = y2 - cy;
    const ang = Math.atan2(ty, tx);
    const headLen = 10;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - headLen * Math.cos(ang - 0.42), y2 - headLen * Math.sin(ang - 0.42));
    ctx.lineTo(x2 - headLen * Math.cos(ang + 0.42), y2 - headLen * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();

    // Animated traveling energy pulse dot along curve
    const t = ((dashOffset * 0.012) % 1 + 1) % 1;
    const omt = 1 - t;
    const px = omt * omt * x1 + 2 * omt * t * cx + t * t * x2;
    const py = omt * omt * y1 + 2 * omt * t * cy + t * t * y2;
    ctx.beginPath();
    ctx.arc(px, py, 3.6, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();

    ctx.restore();
  }

  function computeBoardProjection(w, h) {
    const worldMinX = -0.75;
    const worldMaxX = 7.25;
    const worldMinY = -0.82;
    const worldMaxY = 7 * SQRT3_OVER_2 + 0.85;
    const worldW = worldMaxX - worldMinX;
    const worldH = worldMaxY - worldMinY;
    const padX = 28;
    const padTop = 18;
    const padBot = 24;
    const scale = Math.max(10, Math.min((w - padX * 2) / worldW, (h - padTop - padBot) / worldH));
    const offsetX = (w - worldW * scale) * 0.5 - worldMinX * scale;
    const offsetY = padTop + (h - padTop - padBot - worldH * scale) * 0.5 - worldMinY * scale;
    const toScreen = (wx, wy) => ({ sx: offsetX + wx * scale, sy: offsetY + wy * scale });
    const hexR = HEX_R_UNIT * scale * 0.94;
    return { scale, offsetX, offsetY, toScreen, hexR };
  }

  function drawBaseHexGrid(ctx, proj, opts = {}) {
    const { toScreen, hexR, scale } = proj;
    const { scoutMode = false, highlightTiles = null } = opts;

    for (let tid = 0; tid < BOARD_TILES; tid++) {
      const r = tileRow(tid);
      const xy = tileCenterXY(tid);
      const { sx, sy } = toScreen(xy.x, xy.y);
      const isRedSide = r < 4;

      drawHexPath(ctx, sx, sy, hexR);
      if (scoutMode) {
        ctx.fillStyle = isRedSide ? 'rgba(148, 163, 184, 0.03)' : 'rgba(251, 146, 60, 0.06)';
        ctx.strokeStyle = isRedSide ? 'rgba(148, 163, 184, 0.14)' : 'rgba(251, 146, 60, 0.28)';
      } else {
        ctx.fillStyle = isRedSide ? 'rgba(244, 63, 94, 0.045)' : 'rgba(56, 189, 248, 0.055)';
        ctx.strokeStyle = isRedSide ? 'rgba(251, 113, 133, 0.18)' : 'rgba(56, 189, 248, 0.22)';
      }
      ctx.fill();
      ctx.lineWidth = 1.15;
      ctx.stroke();

      if (highlightTiles && highlightTiles.has(tid)) {
        const hl = highlightTiles.get(tid);
        drawHexPath(ctx, sx, sy, hexR * 0.96);
        ctx.fillStyle = hl.fill;
        ctx.fill();
        ctx.lineWidth = 2.0;
        ctx.strokeStyle = hl.stroke;
        ctx.stroke();
      }

      if (app.showTileIds) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.45)';
        ctx.font = `600 ${Math.max(8, Math.min(11, scale * 0.16))}px Consolas, monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(tid), sx, sy + hexR * 0.54);
      }
    }

    // Center midline between Red (row 3) and Blue (row 4)
    const midY = toScreen(0, 3.5 * SQRT3_OVER_2).sy;
    const leftX = toScreen(-0.5, 0).sx;
    const rightX = toScreen(7.0, 0).sx;
    ctx.save();
    ctx.setLineDash([6, 6]);
    ctx.strokeStyle = scoutMode ? 'rgba(251, 146, 60, 0.28)' : 'rgba(148, 163, 184, 0.24)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(leftX, midY);
    ctx.lineTo(rightX, midY);
    ctx.stroke();
    ctx.restore();
  }

  function drawUnitToken(ctx, sx, sy, uR, info, opts = {}) {
    const {
      ringColor = '#38bdf8',
      alpha = 1.0,
      isGhost = false,
      showVitals = false,
      vitals = null,
      pulse = 0,
      highlightGlow = null,
    } = opts;

    const cid = info.champion_id;
    const star = Math.max(1, Math.min(3, Number(info.star || 1)));
    const items = Array.isArray(info.items) ? info.items : [];
    const nameLbl = champShort(cid);
    const pEntry = getPortraitImage(cid);
    const hasImg = Boolean(pEntry && pEntry.status === 'ok' && pEntry.img && pEntry.img.naturalWidth > 0);

    ctx.save();
    ctx.globalAlpha = alpha;

    if (highlightGlow) {
      ctx.beginPath();
      ctx.arc(sx, sy, uR + 5 + pulse * 2.5, 0, Math.PI * 2);
      ctx.strokeStyle = highlightGlow;
      ctx.lineWidth = 2.6;
      ctx.stroke();
    }

    // Casting / Untargetable halos during combat
    if (vitals && vitals.casting) {
      ctx.beginPath();
      ctx.arc(sx, sy, uR + 5 + 2.2 * pulse, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(34, 211, 238, ${0.55 + 0.35 * pulse})`;
      ctx.lineWidth = 2.4;
      ctx.stroke();
    }
    if (vitals && vitals.untargetable && vitals.untargetable !== 'Targetable') {
      ctx.save();
      ctx.beginPath();
      ctx.arc(sx, sy, uR + 4, 0, Math.PI * 2);
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = '#c084fc';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }

    // Portrait or tactical initials disc
    if (hasImg) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(sx, sy, uR - 1, 0, Math.PI * 2);
      ctx.clip();
      ctx.drawImage(pEntry.img, sx - uR, sy - uR, uR * 2, uR * 2);
      const vig = ctx.createRadialGradient(sx, sy, uR * 0.45, sx, sy, uR);
      vig.addColorStop(0, 'rgba(7,11,20,0)');
      vig.addColorStop(1, 'rgba(7,11,20,0.45)');
      ctx.fillStyle = vig;
      ctx.fillRect(sx - uR, sy - uR, uR * 2, uR * 2);
      ctx.restore();
    } else {
      const grad = ctx.createRadialGradient(sx - uR * 0.3, sy - uR * 0.3, uR * 0.1, sx, sy, uR);
      grad.addColorStop(0, '#1e3254');
      grad.addColorStop(1, '#0b1220');
      ctx.beginPath();
      ctx.arc(sx, sy, uR, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.fillStyle = '#f8fafc';
      ctx.font = `800 ${Math.max(9, uR * 0.48)}px "PingFang SC", "Microsoft YaHei", "Segoe UI", "Microsoft YaHei", sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(nameLbl.slice(0, 2), sx, sy);
    }

    // Outer cost or team ring
    ctx.beginPath();
    ctx.arc(sx, sy, uR, 0, Math.PI * 2);
    ctx.lineWidth = isGhost ? 2.0 : 2.8;
    if (isGhost) ctx.setLineDash([4, 3]);
    ctx.strokeStyle = ringColor;
    ctx.stroke();
    ctx.setLineDash([]);

    // Name pill along bottom edge of portrait
    const fz = Math.max(8, Math.min(10.5, uR * 0.4));
    ctx.font = `700 ${fz}px "PingFang SC", "Microsoft YaHei", "Segoe UI", "Microsoft YaHei", sans-serif`;
    const lblW = Math.min(uR * 2.55, ctx.measureText(nameLbl).width + 8);
    const lblH = fz + 4;
    const lblY = sy + uR - lblH * 0.56;
    ctx.fillStyle = 'rgba(7, 11, 20, 0.88)';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(sx - lblW * 0.5, lblY, lblW, lblH, 3.5);
    else ctx.rect(sx - lblW * 0.5, lblY, lblW, lblH);
    ctx.fill();
    ctx.strokeStyle = ringColor;
    ctx.lineWidth = 0.9;
    ctx.stroke();
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(nameLbl, sx, lblY + lblH * 0.5 + 0.3);

    // Role mini-badge top-right
    const role = champMeta(cid)?.role || info.role || 'Fighter';
    const rChar = ZH_ROLE_CHAR[role] || '战';
    const rbx = sx + uR * 0.76;
    const rby = sy - uR * 0.64;
    ctx.beginPath();
    ctx.arc(rbx, rby, Math.max(5.5, uR * 0.28), 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(7, 11, 20, 0.92)';
    ctx.fill();
    ctx.strokeStyle = ringColor;
    ctx.lineWidth = 1.1;
    ctx.stroke();
    ctx.fillStyle = '#e2e8f0';
    ctx.font = `800 ${Math.max(7, uR * 0.32)}px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(rChar, rbx, rby + 0.4);

    // Equipped Item Mini-Pills (up to 3, right under name pill or left rim)
    if (items.length > 0 && !showVitals) {
      const iw = Math.max(18, Math.min(26, uR * 0.92));
      const ih = 11;
      const gap = 2;
      const totalW = items.length * iw + (items.length - 1) * gap;
      let ix = sx - totalW * 0.5;
      const iy = lblY + lblH + 2;
      ctx.font = '700 7.5px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
      for (let k = 0; k < Math.min(3, items.length); k++) {
        const iid = items[k];
        const catCls = itemCategoryClass(iid);
        let bg = '#334155', bd = '#94a3b8';
        if (catCls === 'cat-completed') { bg = '#78350f'; bd = '#fbbf24'; }
        else if (catCls === 'cat-radiant') { bg = '#164e63'; bd = '#67e8f9'; }
        else if (catCls === 'cat-artifact') { bg = '#581c87'; bd = '#c084fc'; }
        else if (catCls === 'cat-emblem') { bg = '#14532d'; bd = '#4ade80'; }
        ctx.fillStyle = bg;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(ix, iy, iw, ih, 2.5);
        else ctx.rect(ix, iy, iw, ih);
        ctx.fill();
        ctx.strokeStyle = bd;
        ctx.lineWidth = 0.9;
        ctx.stroke();
        ctx.fillStyle = '#fefce8';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(itemShort(iid).slice(0, 2), ix + iw * 0.5, iy + ih * 0.5 + 0.3);
        ix += iw + gap;
      }
    } else if (items.length > 0 && showVitals) {
      // Compact gold item pips on left edge during combat
      for (let k = 0; k < Math.min(3, items.length); k++) {
        const py = sy - uR * 0.45 + k * 7;
        const px = sx - uR - 3.5;
        ctx.beginPath();
        ctx.arc(px, py, 2.8, 0, Math.PI * 2);
        ctx.fillStyle = '#fbbf24';
        ctx.fill();
        ctx.strokeStyle = '#070b14';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    // Star Pips (above unit or above HP bar)
    const stars = '★'.repeat(star);
    const starColor = star >= 3 ? '#fde047' : (star === 2 ? '#fbbf24' : '#cbd5e1');

    if (showVitals && vitals) {
      const barW = Math.max(38, Math.min(68, uR * 2.5));
      const hpH = 6.5;
      const manaH = 4.0;
      const barX = sx - barW * 0.5;
      const manaY = sy - uR - manaH - 4;
      const hpY = manaY - hpH - 1.2;

      ctx.font = `700 ${Math.max(8.5, Math.min(11, uR * 0.44))}px sans-serif`;
      ctx.fillStyle = starColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(stars, sx, hpY - 1);

      // HP + Segmented Shields
      ctx.fillStyle = 'rgba(5, 8, 15, 0.92)';
      ctx.fillRect(barX - 1, hpY - 1, barW + 2, hpH + 2);
      const effMax = Math.max(vitals.max_hp, vitals.hp + vitals.shield_total, 1);
      const hpW = Math.max(0, (vitals.hp / effMax) * barW);
      ctx.fillStyle = vitals.isBlue ? '#22c55e' : '#f43f5e';
      ctx.fillRect(barX, hpY, hpW, hpH);

      let shX = barX + hpW;
      if (vitals.shields && vitals.shields.length > 0) {
        for (let si = 0; si < vitals.shields.length; si++) {
          const sw = (vitals.shields[si].amount / effMax) * barW;
          if (sw <= 0.3) continue;
          ctx.fillStyle = si % 2 === 0 ? '#fef9c3' : '#fde047';
          ctx.fillRect(shX, hpY, sw, hpH);
          if (si > 0) {
            ctx.fillStyle = '#0f172a';
            ctx.fillRect(shX, hpY, 1, hpH);
          }
          shX += sw;
        }
      } else if (vitals.shield_total > 0.5) {
        const sw = (vitals.shield_total / effMax) * barW;
        ctx.fillStyle = '#fef08a';
        ctx.fillRect(shX, hpY, sw, hpH);
      }

      // 1000-HP tick marks
      ctx.fillStyle = 'rgba(7, 11, 20, 0.48)';
      for (let notch = 1000; notch < effMax; notch += 1000) {
        ctx.fillRect(barX + (notch / effMax) * barW, hpY, 0.9, hpH * 0.65);
      }

      // Mana bar + banked mana + lock
      ctx.fillStyle = 'rgba(5, 8, 15, 0.92)';
      ctx.fillRect(barX - 1, manaY - 1, barW + 2, manaH + 2);
      const manaW = Math.min(barW, Math.max(0, (vitals.mana / Math.max(1, vitals.max_mana)) * barW));
      ctx.fillStyle = vitals.mana_lock_timer > 0 ? '#64748b' : '#38bdf8';
      ctx.fillRect(barX, manaY, manaW, manaH);
      if (vitals.banked_mana > 0.1) {
        const bw = Math.max(4, Math.min(barW * 0.32, (vitals.banked_mana / Math.max(1, vitals.max_mana)) * barW));
        ctx.fillStyle = '#c084fc';
        ctx.fillRect(barX + barW - bw, manaY, bw, manaH);
      }

      // Status pills below name pill
      const pills = [];
      if (vitals.cc_timer > 0) pills.push({ txt: '晕', bg: '#ca8a04' });
      if (vitals.casting) pills.push({ txt: '技', bg: '#0891b2' });
      if (vitals.burning) pills.push({ txt: '灼', bg: '#c2410c' });
      if (vitals.grievous_wounds) pills.push({ txt: '重', bg: '#4d7c0f' });
      if (pills.length > 0) {
        const pw = 14, ph = 11, gap = 2;
        let px = sx - (pills.length * pw + (pills.length - 1) * gap) * 0.5;
        const py = lblY + lblH + 2;
        ctx.font = '800 8px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
        for (const p of pills) {
          ctx.fillStyle = p.bg;
          ctx.fillRect(px, py, pw, ph);
          ctx.fillStyle = '#ffffff';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(p.txt, px + pw * 0.5, py + ph * 0.5 + 0.3);
          px += pw + gap;
        }
      }
    } else {
      ctx.font = `800 ${Math.max(9.5, Math.min(12.5, uR * 0.48))}px sans-serif`;
      ctx.fillStyle = starColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.shadowColor = 'rgba(0,0,0,0.85)';
      ctx.shadowBlur = 4;
      ctx.fillText(stars, sx, sy - uR - 2);
    }

    ctx.restore();
  }

  function renderCarouselCanvas(ctx, w, h, ev, nowTs) {
    const st = ev.state;
    const entities = Array.isArray(st.carousel_entities) ? st.carousel_entities : [];
    const ll = st.little_legend_xy;
    const d = ev.detail || {};

    const minDim = Math.min(w, h);
    const ringR = Math.max(70, minDim * 0.31);
    const cx = w * 0.5;
    const cy = h * 0.5;
    const pxScale = ringR / CAROUSEL_R;
    const mapXY = (px, py) => ({
      sx: cx + (px - CAROUSEL_CX) * pxScale,
      sy: cy + (py - CAROUSEL_CY) * pxScale,
    });

    // Radiant golden arena floor glow
    const bgGrad = ctx.createRadialGradient(cx, cy, ringR * 0.12, cx, cy, ringR * 1.48);
    bgGrad.addColorStop(0, 'rgba(245, 158, 11, 0.16)');
    bgGrad.addColorStop(0.55, 'rgba(30, 58, 138, 0.12)');
    bgGrad.addColorStop(1, 'rgba(7, 11, 20, 0)');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Outer & inner golden carousel rings (rotating dashed arcs)
    const rot = (nowTs * 0.00055) % (Math.PI * 2);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, ringR + 24, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.22)';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.62)';
    ctx.lineWidth = 3;
    ctx.setLineDash([14, 10]);
    ctx.lineDashOffset = -nowTs * 0.03;
    ctx.stroke();
    ctx.setLineDash([]);

    // Inner medallion
    ctx.beginPath();
    ctx.arc(cx, cy, ringR * 0.34, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(15, 24, 42, 0.85)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.52)';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Subtle spokes
    for (let i = 0; i < 6; i++) {
      const a = rot + (i * Math.PI) / 3;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * ringR * 0.36, cy + Math.sin(a) * ringR * 0.36);
      ctx.lineTo(cx + Math.cos(a) * (ringR - 8), cy + Math.sin(a) * (ringR - 8));
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.1)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    ctx.fillStyle = '#fde68a';
    ctx.font = '800 13px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`阶段 ${ev.stage_round || '1-1'}`, cx, cy - 8);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 10.5px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
    ctx.fillText(ev.kind === 'carousel_pick' ? '抢获成功!' : '共享选秀', cx, cy + 10);
    ctx.restore();

    const hitTargets = [];
    const uR = Math.max(16, Math.min(24, ringR * 0.145));
    const targetSlot = d.target_slot !== undefined ? Number(d.target_slot) : -1;
    const pulse = 0.5 + 0.5 * Math.sin(nowTs * 0.008);

    // Orbiting Champion + Item Tokens
    for (const ent of entities) {
      const pos = mapXY(ent.x, ent.y);
      const isTarget = ent.slot_idx === targetSlot;
      const costCol = COST_COLORS[champCost(ent.champion_id)] || '#fbbf24';
      drawUnitToken(
        ctx,
        pos.sx,
        pos.sy,
        uR,
        { champion_id: ent.champion_id, star: 1, items: ent.item_id ? [ent.item_id] : [] },
        {
          ringColor: isTarget ? '#4ade80' : costCol,
          alpha: ent.available ? 1.0 : 0.25,
          pulse,
          highlightGlow: isTarget ? 'rgba(74, 222, 128, 0.85)' : null,
        }
      );
      hitTargets.push({
        kind: 'carousel',
        sx: pos.sx,
        sy: pos.sy,
        r: uR + 6,
        data: ent,
      });
    }

    // Little Legend emerald marker + Aim / Lead-Intercept Vector
    if (Array.isArray(ll) && ll.length >= 2) {
      const lp = mapXY(ll[0], ll[1]);

      // Intercept aim vector
      let aimPt = null;
      if (Array.isArray(d.aim_xy) && d.aim_xy.length >= 2) {
        aimPt = mapXY(d.aim_xy[0], d.aim_xy[1]);
      } else if (targetSlot >= 0) {
        const tgt = entities.find((e) => e.slot_idx === targetSlot && e.available);
        if (tgt) aimPt = mapXY(tgt.x, tgt.y);
      }

      if (aimPt) {
        drawCurvedArrow(
          ctx,
          lp.sx,
          lp.sy,
          aimPt.sx,
          aimPt.sy,
          d.retargeted ? '#fbbf24' : '#4ade80',
          d.retargeted ? 'rgba(251, 191, 36, 0.7)' : 'rgba(74, 222, 128, 0.7)',
          nowTs * 0.06,
          2.6
        );
        // Intercept reticle
        ctx.save();
        ctx.beginPath();
        ctx.arc(aimPt.sx, aimPt.sy, 10 + pulse * 3, 0, Math.PI * 2);
        ctx.strokeStyle = d.retargeted ? '#fbbf24' : '#4ade80';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();
      }

      // Glowing Emerald Little Legend marker
      ctx.save();
      ctx.shadowColor = '#22c55e';
      ctx.shadowBlur = 16;
      ctx.beginPath();
      ctx.arc(lp.sx, lp.sy, 13, 0, Math.PI * 2);
      ctx.fillStyle = '#22c55e';
      ctx.fill();
      ctx.lineWidth = 2.6;
      ctx.strokeStyle = '#dcfce7';
      ctx.stroke();
      ctx.fillStyle = '#052e16';
      ctx.font = '900 9.5px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('AI', lp.sx, lp.sy + 0.5);
      ctx.restore();
    }

    // Retarget alert pill
    if (d.retargeted) {
      ctx.save();
      ctx.fillStyle = 'rgba(245, 158, 11, 0.92)';
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(cx - 76, 14, 152, 24, 99);
      else ctx.rect(cx - 76, 14, 152, 24);
      ctx.fill();
      ctx.fillStyle = '#0b1220';
      ctx.font = '800 11px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('⚡ 目标被抢 · 毫秒切换', cx, 26);
      ctx.restore();
    }

    app.hitTargets = hitTargets;
  }

  function renderCombatCanvas(ctx, w, h, cs, nowTs) {
    const proj = computeBoardProjection(w, h);
    const { toScreen, scale } = proj;
    const { frame, prevFrame } = sampleCombatFrame(cs.replay, cs.simTime);
    if (!frame) return;

    updateCombatOverlays(cs, frame);

    // Overtime ambient crimson vignette
    if (frame.overtime_stacks > 0) {
      const grad = ctx.createRadialGradient(w * 0.5, h * 0.5, Math.min(w, h) * 0.25, w * 0.5, h * 0.5, Math.max(w, h) * 0.65);
      grad.addColorStop(0, 'rgba(0,0,0,0)');
      grad.addColorStop(1, 'rgba(220, 38, 38, 0.2)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
    }

    drawBaseHexGrid(ctx, proj, { scoutMode: false });

    const pulse = 0.5 + 0.5 * Math.sin(nowTs * 0.008);

    // Ground zones
    for (const z of frame.zones) {
      const zs = toScreen(z.center_x, z.center_y);
      const rPx = Math.max(8, z.radius_hex * scale);
      let rgb = '139, 92, 246';
      if (z.is_friendly) rgb = '16, 185, 129';
      else if (z.damage_type === 'Physical') rgb = '245, 158, 11';
      else if (z.damage_type === 'True') rgb = '226, 232, 240';
      else if (z.team === 'Red') rgb = '244, 63, 94';

      ctx.save();
      const grad = ctx.createRadialGradient(zs.sx, zs.sy, rPx * 0.1, zs.sx, zs.sy, rPx);
      grad.addColorStop(0, `rgba(${rgb}, ${0.09 + 0.08 * pulse})`);
      grad.addColorStop(0.78, `rgba(${rgb}, ${0.2 + 0.08 * pulse})`);
      grad.addColorStop(1, `rgba(${rgb}, 0.03)`);
      ctx.beginPath();
      ctx.arc(zs.sx, zs.sy, rPx, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = `rgba(${rgb}, ${0.55 + 0.28 * pulse})`;
      if (z.is_friendly) ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.restore();
    }

    // Spawn floating damage popups from replay events up to cs.simTime
    const evs = cs.replay.events;
    const unitPosMap = new Map();
    for (const u of frame.units) unitPosMap.set(u.id, u);
    while (cs.lastEventCursor < evs.length && evs[cs.lastEventCursor].time_sec <= cs.simTime) {
      const ce = evs[cs.lastEventCursor++];
      if ((ce.kind === 'DamageHit' || ce.kind === 'DamageKill') && ce.amount >= 45 && ce.target !== null) {
        const tu = unitPosMap.get(ce.target);
        if (tu) {
          const p = toScreen(tu.pos_x, tu.pos_y);
          cs.floatingTexts.push({
            sx: p.sx + (Math.random() - 0.5) * 18,
            sy: p.sy - 18,
            text: ce.kind === 'DamageKill' ? `💀 -${Math.round(ce.amount)}` : `-${Math.round(ce.amount)}`,
            color: ce.kind === 'DamageKill' ? '#fde047' : '#fda4af',
            born: nowTs,
            ttl: 650,
          });
        }
      }
    }
    if (cs.floatingTexts.length > 36) cs.floatingTexts.splice(0, cs.floatingTexts.length - 36);

    // Units (sorted back-to-front by Y, dead underneath)
    const uR = Math.max(13, Math.min(26, scale * 0.29));
    const sorted = frame.units.slice().sort((a, b) => (a.alive === b.alive ? a.pos_y - b.pos_y : (a.alive ? 1 : -1)));
    const hitTargets = [];

    for (const u of sorted) {
      const meta = cs.replay.metaById.get(u.id) || { champion_id: `Unit_${u.id}`, team: 'Blue', star: 1, items: [] };
      const isBlue = meta.team === 'Blue';
      const pos = toScreen(u.pos_x, u.pos_y);

      if (!u.alive) {
        ctx.save();
        ctx.globalAlpha = 0.28;
        ctx.beginPath();
        ctx.arc(pos.sx, pos.sy, uR * 0.65, 0, Math.PI * 2);
        ctx.fillStyle = '#0f172a';
        ctx.fill();
        ctx.strokeStyle = isBlue ? '#38bdf8' : '#fb7185';
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.fillStyle = '#94a3b8';
        ctx.font = `700 ${Math.max(9, uR * 0.5)}px sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('✕', pos.sx, pos.sy + 0.5);
        ctx.restore();
        continue;
      }

      drawUnitToken(ctx, pos.sx, pos.sy, uR, meta, {
        ringColor: isBlue ? '#38bdf8' : '#f43f5e',
        alpha: u.untargetable !== 'Targetable' ? 0.68 : 1.0,
        showVitals: true,
        vitals: { ...u, isBlue },
        pulse,
      });

      hitTargets.push({
        kind: 'combat_unit',
        sx: pos.sx,
        sy: pos.sy,
        r: uR + 5,
        data: { meta, unit: u },
      });
    }

    // Projectiles with trails
    const prevProjById = new Map();
    if (prevFrame && prevFrame.projectiles) {
      for (const pp of prevFrame.projectiles) prevProjById.set(pp.id, pp);
    }
    for (const p of frame.projectiles) {
      const cur = toScreen(p.pos_x, p.pos_y);
      const tgt = toScreen(p.target_x, p.target_y);
      let dx = tgt.sx - cur.sx;
      let dy = tgt.sy - cur.sy;
      let len = Math.hypot(dx, dy);
      if (len < 1 && prevProjById.has(p.id)) {
        const pp = toScreen(prevProjById.get(p.id).pos_x, prevProjById.get(p.id).pos_y);
        dx = cur.sx - pp.sx;
        dy = cur.sy - pp.sy;
        len = Math.hypot(dx, dy);
      }
      const ux = len > 0.01 ? dx / len : 1;
      const uy = len > 0.01 ? dy / len : 0;
      const tailLen = Math.min(scale * 0.52, 26);

      let color = '#f59e0b', core = '#fef3c7';
      if (p.damage_type === 'Magic') { color = '#818cf8'; core = '#e0f2fe'; }
      else if (p.damage_type === 'True') { color = '#f8fafc'; core = '#ffffff'; }

      ctx.save();
      const tGrad = ctx.createLinearGradient(cur.sx - ux * tailLen, cur.sy - uy * tailLen, cur.sx, cur.sy);
      tGrad.addColorStop(0, 'rgba(255,255,255,0)');
      tGrad.addColorStop(1, color);
      ctx.strokeStyle = tGrad;
      ctx.lineWidth = p.homing ? 3.0 : 4.0;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(cur.sx - ux * tailLen, cur.sy - uy * tailLen);
      ctx.lineTo(cur.sx, cur.sy);
      ctx.stroke();

      ctx.shadowColor = color;
      ctx.shadowBlur = 9;
      ctx.fillStyle = core;
      ctx.beginPath();
      ctx.arc(cur.sx, cur.sy, 4.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Floating combat damage popups
    const alivePopups = [];
    ctx.save();
    ctx.font = '800 10.5px Consolas, monospace';
    ctx.textAlign = 'center';
    for (const ft of cs.floatingTexts) {
      const age = nowTs - ft.born;
      if (age >= ft.ttl) continue;
      const prog = age / ft.ttl;
      ctx.globalAlpha = 1 - prog;
      ctx.fillStyle = ft.color;
      ctx.fillText(ft.text, ft.sx, ft.sy - prog * 24);
      alivePopups.push(ft);
    }
    ctx.restore();
    cs.floatingTexts = alivePopups;

    app.hitTargets = hitTargets;
  }

  function renderPrepOrScoutCanvas(ctx, w, h, ev, nowTs) {
    const st = ev.state;
    const proj = computeBoardProjection(w, h);
    const { toScreen, scale } = proj;
    const isScouting = app.inspectedSeat !== 0;
    const pulse = 0.5 + 0.5 * Math.sin(nowTs * 0.007);
    const d = ev.detail || {};

    // Tile highlight map for search_plan / move / equip actions
    const highlightTiles = new Map();
    if (!isScouting) {
      if (ev.kind === 'search_plan') {
        for (const mv of (d.move_instructions || [])) {
          highlightTiles.set(Number(mv.src_tile_id), { fill: 'rgba(34, 211, 238, 0.2)', stroke: '#22d3ee' });
          highlightTiles.set(Number(mv.dst_tile_id), { fill: 'rgba(251, 191, 36, 0.22)', stroke: '#fbbf24' });
        }
        for (const eq of (d.equip_instructions || [])) {
          highlightTiles.set(Number(eq.dst_tile_id), { fill: 'rgba(192, 132, 252, 0.24)', stroke: '#c084fc' });
        }
      } else if (ev.kind === 'action') {
        if (d.action_type === 'MoveOrSwapUnit') {
          if (d.src_kind === 'board') highlightTiles.set(Number(d.src_idx), { fill: 'rgba(34, 211, 238, 0.16)', stroke: 'rgba(34,211,238,0.65)' });
          if (d.dst_kind === 'board') highlightTiles.set(Number(d.dst_idx), { fill: 'rgba(251, 191, 36, 0.22)', stroke: '#fbbf24' });
        } else if (d.action_type === 'ApplyItemOrConsumable' && d.dst_kind === 'board') {
          highlightTiles.set(Number(d.dst_idx), { fill: 'rgba(192, 132, 252, 0.24)', stroke: '#c084fc' });
        }
      }
    }

    drawBaseHexGrid(ctx, proj, { scoutMode: isScouting, highlightTiles });

    const uR = Math.max(14, Math.min(28, scale * 0.305));
    const hitTargets = [];

    // 1) Candidate Opponent Ghost Preview on Red Half (rows 0..3, 180-deg mirrored!)
    if (!isScouting && app.showGhostPreview && st.phase === 'prep') {
      const cand = pickTopCandidateOpponent(st);
      if (cand && Array.isArray(cand.units)) {
        // Subtle header tag on Red half
        const tagPos = toScreen(3.15, -0.58);
        ctx.save();
        ctx.fillStyle = 'rgba(251, 113, 133, 0.65)';
        ctx.font = '700 10.5px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(`候选对手镜像 · ${cand.name || `${cand.seat_idx + 1}号玩家`} (Lv.${cand.level} · HP ${cand.hp})`, tagPos.sx, tagPos.sy);
        ctx.restore();

        for (const u of cand.units) {
          const lr = Math.max(0, Math.min(3, Number(u.local_row ?? (u.row >= 4 ? u.row - 4 : u.row))));
          const col = Math.max(0, Math.min(6, Number(u.col ?? 0)));
          // Exact 180-deg mirror matching tft-board::TileId::mirror()
          const redRow = 3 - lr;
          const redCol = 6 - col;
          const xy = rcCenterXY(redRow, redCol);
          const pos = toScreen(xy.x, xy.y);

          drawUnitToken(ctx, pos.sx, pos.sy, uR * 0.92, u, {
            ringColor: '#fb7185',
            alpha: ev.kind === 'search_plan' ? 0.68 : 0.48,
            isGhost: true,
            pulse,
          });
          hitTargets.push({
            kind: 'ghost_unit',
            sx: pos.sx,
            sy: pos.sy,
            r: uR,
            data: { ...u, ownerName: cand.name || `${cand.seat_idx + 1}号玩家` },
          });
        }
      }
    }

    // 2) Loot Orbs on Arena Floor (left & right of Blue half)
    if (!isScouting && Array.isArray(st.loot_orbs) && st.loot_orbs.length > 0) {
      for (let i = 0; i < st.loot_orbs.length; i++) {
        const orb = st.loot_orbs[i];
        const sideRight = orb.x > 960;
        const wx = sideRight ? 7.02 : -0.48;
        const wy = (4.25 + (i % 4) * 0.85) * SQRT3_OVER_2;
        const pos = toScreen(wx, wy);
        const bob = Math.sin(nowTs * 0.005 + i) * 3;
        const style = ORB_COLORS[orb.tier] || ORB_COLORS.gray;

        ctx.save();
        ctx.shadowColor = style.glow;
        ctx.shadowBlur = 14 + pulse * 6;
        const r = Math.max(8, Math.min(13, scale * 0.16));
        const g = ctx.createRadialGradient(pos.sx - 2, pos.sy + bob - 2, 1, pos.sx, pos.sy + bob, r);
        g.addColorStop(0, '#ffffff');
        g.addColorStop(0.5, style.fill);
        g.addColorStop(1, 'rgba(15,23,42,0.75)');
        ctx.beginPath();
        ctx.arc(pos.sx, pos.sy + bob, r, 0, Math.PI * 2);
        ctx.fillStyle = g;
        ctx.fill();
        ctx.restore();

        hitTargets.push({
          kind: 'orb',
          sx: pos.sx,
          sy: pos.sy + bob,
          r: r + 5,
          data: orb,
        });
      }
    }

    // 3) Main Units (Own Blue Board OR Scouted Opponent Board rendered cleanly on rows 4..7)
    let displayUnits = [];
    if (isScouting) {
      const opp = findOpponent(st, app.inspectedSeat);
      displayUnits = (opp && Array.isArray(opp.units)) ? opp.units : [];
      if (opp) {
        const tagPos = toScreen(3.15, 3.22 * SQRT3_OVER_2);
        ctx.save();
        ctx.fillStyle = 'rgba(251, 146, 60, 0.88)';
        ctx.font = '800 11.5px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(`正在侦察 ${opp.name || `${opp.seat_idx + 1}号玩家`} 的阵容 (点击右上角返回我方)`, tagPos.sx, tagPos.sy);
        ctx.restore();
      }
    } else {
      displayUnits = Array.isArray(st.board) ? st.board : [];
    }

    for (const u of displayUnits) {
      const lr = u.local_row !== undefined ? Number(u.local_row) : (Number(u.row) >= 4 ? Number(u.row) - 4 : Number(u.row));
      const row = 4 + Math.max(0, Math.min(3, lr));
      const col = Math.max(0, Math.min(6, Number(u.col ?? 0)));
      const tid = row * BOARD_COLS + col;
      const xy = tileCenterXY(tid);
      const pos = toScreen(xy.x, xy.y);
      const costCol = COST_COLORS[champCost(u.champion_id)] || '#38bdf8';

      let glow = null;
      if (!isScouting && ev.kind === 'action' && d.dst_kind === 'board' && Number(d.dst_idx) === tid) {
        glow = d.action_type === 'ApplyItemOrConsumable' ? '#c084fc' : '#22d3ee';
      }

      drawUnitToken(ctx, pos.sx, pos.sy, uR, u, {
        ringColor: isScouting ? '#fb923c' : costCol,
        alpha: 1.0,
        pulse,
        highlightGlow: glow,
      });

      hitTargets.push({
        kind: 'board_unit',
        sx: pos.sx,
        sy: pos.sy,
        r: uR + 5,
        data: { ...u, tile_id: tid, isScout: isScouting },
      });
    }

    // 4) Animated Glowing Cyan/Gold Swap & Equip Vectors on `search_plan` (and board move trail)
    if (!isScouting) {
      if (ev.kind === 'search_plan') {
        const moves = Array.isArray(d.move_instructions) ? d.move_instructions : [];
        for (let i = 0; i < moves.length; i++) {
          const mv = moves[i];
          const sTid = Number(mv.src_tile_id);
          const dTid = Number(mv.dst_tile_id);
          if (sTid < 0 || sTid >= 56 || dTid < 0 || dTid >= 56) continue;
          const p1 = toScreen(tileCenterXY(sTid).x, tileCenterXY(sTid).y);
          const p2 = toScreen(tileCenterXY(dTid).x, tileCenterXY(dTid).y);
          const col = i % 2 === 0 ? '#22d3ee' : '#fbbf24';
          const gCol = i % 2 === 0 ? 'rgba(34, 211, 238, 0.85)' : 'rgba(251, 191, 36, 0.85)';
          drawCurvedArrow(ctx, p1.sx, p1.sy, p2.sx, p2.sy, col, gCol, nowTs * 0.055, 3.2);
        }

        // Equip target halos
        for (const eq of (d.equip_instructions || [])) {
          const dTid = Number(eq.dst_tile_id);
          if (dTid < 0 || dTid >= 56) continue;
          const pt = toScreen(tileCenterXY(dTid).x, tileCenterXY(dTid).y);
          ctx.save();
          ctx.beginPath();
          ctx.arc(pt.sx, pt.sy, uR + 8 + pulse * 3, 0, Math.PI * 2);
          ctx.strokeStyle = '#c084fc';
          ctx.lineWidth = 2.4;
          ctx.setLineDash([5, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
          const tag = `+${itemShort(eq.item_id)}`;
          ctx.font = '800 9.5px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
          const tw = ctx.measureText(tag).width + 10;
          ctx.fillStyle = 'rgba(88, 28, 135, 0.92)';
          ctx.beginPath();
          if (ctx.roundRect) ctx.roundRect(pt.sx - tw * 0.5, pt.sy - uR - 22, tw, 15, 4);
          else ctx.rect(pt.sx - tw * 0.5, pt.sy - uR - 22, tw, 15);
          ctx.fill();
          ctx.fillStyle = '#f3e8ff';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(tag, pt.sx, pt.sy - uR - 14.5);
          ctx.restore();
        }
      } else if (
        ev.kind === 'action' &&
        d.action_type === 'MoveOrSwapUnit' &&
        d.src_kind === 'board' &&
        d.dst_kind === 'board'
      ) {
        const sTid = Number(d.src_idx);
        const dTid = Number(d.dst_idx);
        if (sTid >= 0 && sTid < 56 && dTid >= 0 && dTid < 56 && sTid !== dTid) {
          const p1 = toScreen(tileCenterXY(sTid).x, tileCenterXY(sTid).y);
          const p2 = toScreen(tileCenterXY(dTid).x, tileCenterXY(dTid).y);
          drawCurvedArrow(ctx, p1.sx, p1.sy, p2.sx, p2.sy, '#38bdf8', 'rgba(56, 189, 248, 0.7)', nowTs * 0.05, 2.6);
        }
      }
    }

    app.hitTargets = hitTargets;
  }

  function renderArenaCanvas(nowTs) {
    const { w, h, dpr } = resizeCanvasHiDPI(dom.arenaCanvas, dom.canvasWrap);
    const ctx = dom.arenaCanvas.getContext('2d');
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    if (app.currentIdx < 0 || app.currentIdx >= app.events.length) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.5)';
      ctx.font = '700 14px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('正在连接 S19 实时推演引擎...', w * 0.5, h * 0.5);
      ctx.restore();
      return;
    }

    const ev = app.events[app.currentIdx];

    if (app.activeCombat && app.activeCombat.replay && app.activeCombat.replay.frames.length > 0 && app.inspectedSeat === 0) {
      renderCombatCanvas(ctx, w, h, app.activeCombat, nowTs);
    } else if (
      app.inspectedSeat === 0 &&
      (ev.phase === 'carousel' || ev.kind === 'carousel_tick' || ev.kind === 'carousel_pick') &&
      Array.isArray(ev.state?.carousel_entities) &&
      ev.state.carousel_entities.length > 0
    ) {
      renderCarouselCanvas(ctx, w, h, ev, nowTs);
    } else {
      renderPrepOrScoutCanvas(ctx, w, h, ev, nowTs);
    }

    ctx.restore();
  }

  // =========================================================================
  // 13. CANVAS HOVER TOOLTIP
  // =========================================================================
  function updateCanvasHover() {
    if (!app.mouseCanvasXY || app.hitTargets.length === 0) {
      dom.canvasTooltip.classList.add('hidden');
      return;
    }
    const { x, y } = app.mouseCanvasXY;
    let best = null;
    let bestDist = Infinity;
    for (const t of app.hitTargets) {
      const dist = Math.hypot(x - t.sx, y - t.sy);
      if (dist <= t.r && dist < bestDist) {
        best = t;
        bestDist = dist;
      }
    }
    if (!best) {
      dom.canvasTooltip.classList.add('hidden');
      return;
    }

    let html = '';
    if (best.kind === 'orb') {
      const st = ORB_COLORS[best.data.tier] || ORB_COLORS.gray;
      html = `
        <div class="tt-hdr"><span class="tt-name">${escHtml(st.label)}战利品</span></div>
        <div class="tt-meta">品质: ${escHtml(best.data.tier)} · 待拾取</div>
      `;
    } else if (best.kind === 'carousel') {
      const cid = best.data.champion_id;
      html = `
        <div class="tt-hdr"><span class="tt-name">${escHtml(champName(cid))}</span><span class="mono" style="color:#fbbf24">${champCost(cid)}费</span></div>
        <div class="tt-meta">选秀槽 #${best.data.slot_idx + 1} · ${best.data.available ? '可抢夺' : '已被抢走'}</div>
        <div class="tt-items"><span class="tt-item-pill">${escHtml(itemName(best.data.item_id))}</span></div>
      `;
    } else if (best.kind === 'combat_unit') {
      const { meta, unit } = best.data;
      const stars = '★'.repeat(Math.max(1, Math.min(3, meta.star || 1)));
      const items = Array.isArray(meta.items) ? meta.items : [];
      html = `
        <div class="tt-hdr"><span class="tt-name">${escHtml(champName(meta.champion_id))}</span><span class="tt-stars">${stars}</span></div>
        <div class="tt-meta mono">HP ${Math.round(unit.hp)}/${Math.round(unit.max_hp)}${unit.shield_total > 1 ? ` (+${Math.round(unit.shield_total)}盾)` : ''}</div>
        <div class="tt-meta mono">法力 ${Math.round(unit.mana)}/${Math.round(unit.max_mana)} · 输出 ${Math.round(unit.damage_dealt)} · 击杀 ${unit.kills}</div>
        ${items.length ? `<div class="tt-items">${items.map((i) => `<span class="tt-item-pill">${escHtml(itemName(i))}</span>`).join('')}</div>` : ''}
      `;
    } else {
      const u = best.data;
      const cid = u.champion_id;
      const m = champMeta(cid);
      const stars = '★'.repeat(Math.max(1, Math.min(3, u.star || 1)));
      const traits = (m && Array.isArray(m.traits) ? m.traits : []).map(traitName).join(' / ');
      const items = Array.isArray(u.items) ? u.items : [];
      const tag = best.kind === 'ghost_unit'
        ? `候选对手镜像 (${u.ownerName})`
        : (u.isScout ? '对手棋盘' : formatTileLabel(u.tile_id));
      html = `
        <div class="tt-hdr"><span class="tt-name">${escHtml(champName(cid))}</span><span class="tt-stars">${stars}</span></div>
        <div class="tt-meta">${champCost(cid)}费 · ${escHtml(traits || '—')} · ${escHtml(tag)}</div>
        ${items.length ? `<div class="tt-items">${items.map((i) => `<span class="tt-item-pill">${escHtml(itemName(i))}</span>`).join('')}</div>` : ''}
      `;
    }

    dom.canvasTooltip.innerHTML = html;
    dom.canvasTooltip.classList.remove('hidden');

    const wrapRect = dom.canvasWrap.getBoundingClientRect();
    const ttW = dom.canvasTooltip.offsetWidth || 200;
    const ttH = dom.canvasTooltip.offsetHeight || 70;
    let left = x + 16;
    let top = y - 12;
    if (left + ttW > wrapRect.width - 8) left = x - ttW - 16;
    if (top + ttH > wrapRect.height - 8) top = wrapRect.height - ttH - 8;
    dom.canvasTooltip.style.left = `${Math.max(6, left)}px`;
    dom.canvasTooltip.style.top = `${Math.max(6, top)}px`;
  }

  // =========================================================================
  // 14. MAIN 60FPS ANIMATION & PLAYBACK TICK LOOP
  // =========================================================================
  function animationLoop(nowTs) {
    const dtSec = app.lastRafTs ? Math.min(0.1, (nowTs - app.lastRafTs) / 1000) : 0.016;
    app.lastRafTs = nowTs;

    // Clear BuyXp / Refresh flash cleanly once expired
    if (app.flashXpUntil > 0 && nowTs >= app.flashXpUntil) {
      app.flashXpUntil = 0;
      dom.indBuyXp.classList.remove('flash');
    }
    if (app.flashRollUntil > 0 && nowTs >= app.flashRollUntil) {
      app.flashRollUntil = 0;
      dom.indRefresh.classList.remove('flash-gold');
    }

    // Advance playback state
    if (app.playing && app.currentIdx >= 0) {
      const cs = app.activeCombat;
      if (cs) {
        if (!cs.loading && cs.replay) {
          if (!cs.done) {
            const combatSpeed = Math.min(8, app.speed);
            cs.simTime += dtSec * combatSpeed;
            if (cs.simTime >= cs.replay.durationSec) {
              cs.simTime = cs.replay.durationSec;
              finishCombatVisual(cs);
            }
          } else if (nowTs >= cs.holdUntil) {
            const nextIdx = cs.eventIdx + 1;
            if (nextIdx < app.events.length) {
              stopActiveCombat();
              goToEvent(nextIdx, { fromUser: false });
            }
          }
        }
      } else {
        const curEv = app.events[app.currentIdx];
        if (curEv && curEv.kind !== 'game_over' && nowTs >= app.nextEventAdvanceAt) {
          if (app.currentIdx + 1 < app.events.length) {
            goToEvent(app.currentIdx + 1, { fromUser: false });
          }
        }
      }
    }

    renderArenaCanvas(nowTs);
    renderScrubberCanvas();
    updateCanvasHover();

    requestAnimationFrame(animationLoop);
  }

  // =========================================================================
  // 15. EVENT BINDINGS & KEYBOARD SHORTCUTS
  // =========================================================================
  function bindEvents() {
    dom.selectPolicy.addEventListener('change', () => {
      app.selectedPolicy = dom.selectPolicy.value || app.defaultPolicy;
      syncPolicySelectUI();
      const meta = getPolicyMeta(app.selectedPolicy);
      showToast(`已选择模型 ${meta ? meta.label : app.selectedPolicy}，点击“开始新局”立即生效`, 2400);
    });

    dom.btnRandomSeed.addEventListener('click', () => {
      const rnd = Math.floor(1000 + Math.random() * 90000);
      dom.inputSeed.value = String(rnd);
      startNewSession(rnd, app.useOnlineSearch, app.selectedPolicy);
    });

    dom.btnToggleSearch.addEventListener('click', () => {
      app.useOnlineSearch = !app.useOnlineSearch;
      syncSearchToggleUI();
      showToast(`已切换 Rust tft-search 为 ${app.useOnlineSearch ? 'ON' : 'OFF'}，点击“开始新局”立即生效`, 2400);
    });

    dom.btnNewSession.addEventListener('click', () => {
      startNewSession(dom.inputSeed.value, app.useOnlineSearch, app.selectedPolicy);
    });

    dom.inputSeed.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') startNewSession(dom.inputSeed.value, app.useOnlineSearch, app.selectedPolicy);
    });

    dom.btnPlay.addEventListener('click', togglePlay);
    dom.btnPrev.addEventListener('click', () => stepEvent(-1));
    dom.btnNext.addEventListener('click', () => stepEvent(1));
    dom.btnNextRound.addEventListener('click', jumpToNextRound);

    dom.speedGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.seg-btn');
      if (!btn) return;
      app.speed = Number(btn.dataset.speed || 1);
      for (const b of dom.speedGroup.querySelectorAll('.seg-btn')) {
        b.classList.toggle('active', b === btn);
      }
    });

    // Scrubber pointer interaction
    dom.scrubberWrap.addEventListener('pointerdown', (e) => {
      app.scrubberDragging = true;
      dom.scrubberWrap.setPointerCapture(e.pointerId);
      app.playing = false;
      syncPlayButtonUI();
      scrubToClientX(e.clientX);
    });
    dom.scrubberWrap.addEventListener('pointermove', (e) => {
      if (!app.scrubberDragging) return;
      scrubToClientX(e.clientX);
    });
    dom.scrubberWrap.addEventListener('pointerup', (e) => {
      if (!app.scrubberDragging) return;
      app.scrubberDragging = false;
      dom.scrubberWrap.releasePointerCapture(e.pointerId);
      // If dropped directly on combat_start, trigger combat preview
      const ev = app.events[app.currentIdx];
      if (ev && ev.kind === 'combat_start') {
        beginCombatPlayback(ev, app.currentIdx);
      }
    });

    // Log filters & click-to-jump
    dom.logFilters.addEventListener('click', (e) => {
      const btn = e.target.closest('.filter-pill');
      if (!btn) return;
      app.logFilter = btn.dataset.filter || 'all';
      for (const b of dom.logFilters.querySelectorAll('.filter-pill')) {
        b.classList.toggle('active', b === btn);
      }
      rebuildLogDom();
    });

    dom.eventLog.addEventListener('click', (e) => {
      const row = e.target.closest('.log-row');
      if (!row) return;
      const idx = Number(row.dataset.idx);
      if (Number.isFinite(idx)) {
        app.playing = false;
        syncPlayButtonUI();
        goToEvent(idx, { fromUser: true });
      }
    });

    // Arena controls
    dom.btnReturnSelf.addEventListener('click', () => {
      app.inspectedSeat = 0;
      const ev = app.events[app.currentIdx];
      if (ev) renderAllPanels(ev, app.currentIdx);
    });

    dom.btnToggleGhost.addEventListener('click', () => {
      app.showGhostPreview = !app.showGhostPreview;
      dom.btnToggleGhost.classList.toggle('toggle-on', app.showGhostPreview);
      const ev = app.events[app.currentIdx];
      if (ev) renderAllPanels(ev, app.currentIdx);
    });

    dom.btnToggleTiles.addEventListener('click', () => {
      app.showTileIds = !app.showTileIds;
      dom.btnToggleTiles.classList.toggle('toggle-on', app.showTileIds);
    });

    dom.btnSkipCombat.addEventListener('click', skipActiveCombat);

    dom.combatProgressBar.addEventListener('click', (e) => {
      const cs = app.activeCombat;
      if (!cs || !cs.replay || cs.replay.durationSec <= 0) return;
      const track = dom.combatProgressBar.querySelector('.cp-track');
      if (!track) return;
      const rect = track.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      cs.simTime = ratio * cs.replay.durationSec;
      cs.done = false;
      cs.lastEventCursor = 0;
      cs.floatingTexts = [];
      dom.combatResultBanner.classList.add('hidden');
    });

    dom.btnOpenGameOver.addEventListener('click', () => {
      const goEv = app.events.find((e) => e.kind === 'game_over') || app.events[app.events.length - 1];
      if (goEv) {
        app.gameOverDismissed = false;
        renderGameOverCard(goEv);
        dom.gameoverOverlay.classList.remove('hidden');
      }
    });

    // Game Over Overlay actions
    dom.btnComparePolicy.addEventListener('click', () => {
      const targetPolicy = dom.btnComparePolicy.dataset.targetPolicy;
      if (!targetPolicy) return;
      const sessionSeed = (app.sessionStatus && app.sessionStatus.seed !== undefined) ? app.sessionStatus.seed : app.seed;
      startNewSession(sessionSeed, activeSessionUsesSearch(), targetPolicy);
    });
    dom.btnCompareSearch.addEventListener('click', () => {
      const sessionSeed = (app.sessionStatus && app.sessionStatus.seed !== undefined) ? app.sessionStatus.seed : app.seed;
      const activePol = getActivePolicyContext().id;
      startNewSession(sessionSeed, !activeSessionUsesSearch(), activePol);
    });
    dom.btnGoNewRandom.addEventListener('click', () => {
      const rnd = Math.floor(1000 + Math.random() * 90000);
      startNewSession(rnd, app.useOnlineSearch, app.selectedPolicy);
    });
    dom.btnGoClose.addEventListener('click', () => {
      app.gameOverDismissed = true;
      dom.gameoverOverlay.classList.add('hidden');
    });

    // Right Rail: click any seat to inspect opponent board
    dom.standingsList.addEventListener('click', (e) => {
      const card = e.target.closest('.seat-card');
      if (!card) return;
      const seat = Number(card.dataset.seat);
      if (!Number.isFinite(seat)) return;
      app.inspectedSeat = seat;
      const ev = app.events[app.currentIdx];
      if (ev) renderAllPanels(ev, app.currentIdx);
    });

    // Canvas mouse hover tracking for tooltips
    dom.arenaCanvas.addEventListener('mousemove', (e) => {
      const rect = dom.arenaCanvas.getBoundingClientRect();
      app.mouseCanvasXY = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    });
    dom.arenaCanvas.addEventListener('mouseleave', () => {
      app.mouseCanvasXY = null;
      dom.canvasTooltip.classList.add('hidden');
    });

    // Global Keyboard Shortcuts
    window.addEventListener('keydown', (e) => {
      const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;

      if (e.code === 'Space') {
        e.preventDefault();
        togglePlay();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepEvent(-1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepEvent(1);
      } else if (e.key === 'n' || e.key === 'N') {
        e.preventDefault();
        jumpToNextRound();
      } else if (e.key === 's' || e.key === 'S') {
        if (app.activeCombat) {
          e.preventDefault();
          skipActiveCombat();
        }
      } else if (e.key === 'Escape') {
        if (!dom.gameoverOverlay.classList.contains('hidden')) {
          app.gameOverDismissed = true;
          dom.gameoverOverlay.classList.add('hidden');
        } else if (app.inspectedSeat !== 0) {
          app.inspectedSeat = 0;
          const ev = app.events[app.currentIdx];
          if (ev) renderAllPanels(ev, app.currentIdx);
        }
      }
    });
  }

  // =========================================================================
  // 16. BOOTSTRAP (AUTO-START DEMO GAME seed=2026, use_online_search=true)
  // =========================================================================
  async function boot() {
    bindEvents();
    requestAnimationFrame(animationLoop);
    await loadMetadata();
    await startNewSession(2026, true, app.selectedPolicy);
  }

  boot();
})();
