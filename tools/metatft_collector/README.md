# MetaTFT App 站位 / 对战棋盘数据（metatft_positions）

采集 MetaTFT 桌面 App 录制的逐回合棋盘：录制者自己的棋盘 + 当前对手棋盘（含格子坐标、星级、装备），
以及每回合的 `battle_stats`（每个单位的伤害 / 承伤 / 护盾 / 治疗）。用于数据飞轮的 G5 / 对手先验纠偏。

数据来源只用 metatft.com 网站自己调用的公开、免登录接口：

| 步骤 | 接口 |
|---|---|
| 找用了 App 的玩家 | `https://api.metatft.com/tft-leaderboard/v2/{pro,kr,jp1,tw2,...}?offset=0&limit=1000`，取 `stats.appMatches == true` 的行 |
| 找这些玩家的 App 对局 | `https://api.metatft.com/public/profile/lookup_by_riotid/{region}/{name}/{tag}?source=full_profile` → `app_matches[].match_data_url` |
| 下载对局录像 | `https://matches3.metatft.com/{storage-uuid}.json` |

注意：文件名用的是 **storage uuid**（profile 里 `app_matches[].uuid`）。录像内部还有一个 `uuid` 字段和一个 `match_id`
（= profile 里的 `match_id_ow`），这两个都**不是**下载用的 key，拿它们去请求会返回 403 AccessDenied。

## 目录

```
metatft_positions/
  README.md                  本文件（schema）
  FLYWHEEL_INGEST.md         飞轮 / G5 怎么用这些数据
  index.jsonl                每个已存对局一行
  raw/<storage-uuid>.json    原始录像，原样保存
  derived/boards.jsonl       规范化后的逐回合棋盘（export_boards.py 生成）
  derived/combat_truth_corpus_metatft.json   combat_truth_corpus 格式（blue=录制者, red=对手）
  derived/export_summary.json
  state/players.json         已发现的 App 玩家及上次拉 profile 的时间
  state/matches.json         已发现的对局 uuid 及状态（pending / ok / missing / error）
  state/status.json          采集器心跳与计数
  state/collector.lock       单实例锁（pid）
  logs/collector.log         采集日志（滚动）
  logs/supervisor.log        守护脚本日志
  STOP                       存在时采集器与守护脚本退出
```

## index.jsonl 字段

| 字段 | 含义 |
|---|---|
| `uuid` | storage uuid（= 文件名） |
| `riot_id`, `region` | 录制者（第一个发现它的 profile） |
| `sources` | 所有列出这局的 profile（同一局可能出现在多个玩家的 app_matches 里） |
| `fetched_at` | 下载时间（UTC，ISO） |
| `has_boards` | 任一回合有 `board.board_pieces` / `opponent_board_pieces` / `matchup_boards` |
| `has_battle_stats` | 任一回合有 `match_info.battle_stats` |
| `set`, `server`, `match_datetime_ms` | 赛季、服务器、对局时间（毫秒） |
| `rounds`, `pvp_rounds` | 录像里的回合快照数 / PVP 回合数 |
| `rounds_with_self_board`, `rounds_with_opponent_board`, `rounds_with_battle_stats` | 覆盖回合数 |
| `ow_match_id` | 录像内部 `match_id`（Overwolf 对局 id） |
| `bytes`, `file` | 大小、相对路径 |

## 原始录像结构（raw/*.json）

顶层：`stage_data`（**JSON 字符串**，需要再 `json.loads` 一次，是按回合排列的快照列表）、
`uuid`、`match_id`、`summoner_name`、`tagline`、`server`、`set`、`datetime`、`summoner_tier`、`match_metrics` …

每个回合快照里关心的字段：

- `match_info.round_type`：`{stage: "3-2", name: "Combat"|"Augment"|..., type: "PVP"|"PVE"}`
- `match_info.opponent`：当前对手 `{name, tag_line}`
- `match_info.round_outcome`：各玩家本回合胜负（`victory` / `defeat`）
- `match_info.battle_stats`：**JSON 字符串**，`[{team:0, units:[{name,total_dmg,phy_dmg,mag_dmg,true_dmg,total_blocked,...,shielded,healed}]}, {team:1,...}]`。抽样 60 个 PVP 回合：team 0 的单位与录制者棋盘重合更多，即 team 0 = 录制者、team 1 = 对手。
- `board.board_pieces`：录制者棋盘，key 为 `cell_1`..`cell_28`，value `{name:"DA_Taric19", level:"2", item_1..item_3, traits:[...]}`
- `board.opponent_board_pieces`：当前对手棋盘，同样的 `cell_N`
- `matchup_boards`：`{player_board:[{unit,tier,items,loc:"D1"}], opponent_board:[{...,loc:"A_5"}]}`（另一套坐标写法）
- `bench.bench_pieces`、`me`（gold/health/level）、`roster`、`shops`、`repositions`、`rerolls` …

只有**录制者 + 当前对手**两方的棋盘，没有其余 6 人的棋盘。没有国服（CN）数据。

## 坐标

`cell_N`（1..28）是 4 行 × 7 列，按**该棋盘主人自己的视角**从后排开始编号，每行从左到右：

| cell | 字母行 | 含义（该方视角） |
|---|---|---|
| cell_1..7 | D | 后排 |
| cell_8..14 | C | |
| cell_15..21 | B | |
| cell_22..28 | A | 前排（靠近对手） |

校验：
- 录制者：`cell_1→D1, cell_7→D7, cell_25→A4, cell_28→A7`（与 `matchup_boards.player_board.loc` 完全一致）。
- 对手：`cell_N` 同样是对手自己视角的后排起编号，但 `matchup_boards.opponent_board.loc` 是镜像写法
  （对手 `cell_1→D_7`，对手 `cell_7→D_1`）。所以**用 `cell_N`，不要直接用对手的 `loc`**。
- 前后排判断：A 行（cell_22..28）上 Juggernaut / Frontman 等前排羁绊明显更多；飞轮 `combat_truth_corpus` 里 row 0 几乎全是 Tank/Fighter，row 3 几乎全是 Caster/Marksman。

转换成飞轮局部坐标（`opponent_calibration` / `combat_truth`：row 0 = 前排，row 3 = 后排，col 0..6 左→右）：

```
i   = N - 1
row = 3 - (i // 7)
col = i % 7
```

## 运行 / 续跑

工具目录：`E:\TFT\tools\metatft_collector\`

```powershell
# 后台启动（守护脚本会在采集器退出后 60s 自动重启）
powershell -ExecutionPolicy Bypass -File E:\TFT\tools\metatft_collector\start_collector.ps1

# 看状态
powershell -ExecutionPolicy Bypass -File E:\TFT\tools\metatft_collector\status_collector.ps1

# 优雅停止（当前请求结束后退出）
powershell -ExecutionPolicy Bypass -File E:\TFT\tools\metatft_collector\stop_collector.ps1

# 生成 derived/ 规范化数据
python E:\TFT\tools\metatft_collector\export_boards.py --data-dir E:\TFT\data\metatft_positions --pack-dir E:\TFT\data\s19_19.1b
```

续跑是自动的：已存在的 `raw/<uuid>.json` 会跳过，状态都在 `state/`。重启电脑后重新运行 `start_collector.ps1` 即可。

礼貌限速：api.metatft.com 请求间隔约 4s，matches3 下载间隔约 6s（带抖动）；遇到 429 按 `Retry-After`（默认 10 分钟）暂停，并把间隔逐步放大。
