# 把 MetaTFT 站位数据接进飞轮（G5 / 对手先验）

## 现有飞轮读取的输入

`E:\TFT\python\autotft_flywheel\opponent_calibration.py` 的
`calibrate_opponent_pool_from_trajectories(sources)` 会在给定目录里找：

- `game_*.jsonl`（GUI bridge 轨迹）
- `auto_scout_snapshots.jsonl`
- `combat_truth_corpus.json`（同目录或父目录）

其中 `combat_truth_corpus.json` 的 `combats[].matchup.red.units[]` 用
`{champion_id, star, row, col, items}`，局部坐标 row 0 = 前排、row 3 = 后排。
这些坐标被汇总成 `positioning_habits`：`frontline_row_rate`、`backline_corner_carry_rate`、
`solo_frontline_rate`、`clump_index`、`left_vs_right_bias`。

## 本目录提供的规范化产物

运行：

```powershell
python E:\TFT\tools\metatft_collector\export_boards.py --data-dir E:\TFT\data\metatft_positions --pack-dir E:\TFT\data\s19_19.1b
```

生成：

1. `derived/boards.jsonl`：每个 (对局, 回合, 方) 一行，`side` 为 `self`（录制者）或 `opponent`（当前对手）。
   每个单位：
   ```json
   {"champion_id": "TFT19_Olaf", "metatft_name": "DA_Olaf19", "star": 2,
    "row": 0, "col": 3, "cell": "cell_25", "row_letter": "A",
    "items": ["TFT_Item_..."], "metatft_items": ["DA_..."], "is_player_local_coords": true}
   ```
   行级字段：`uuid, riot_id, region, set, match_datetime_ms, stage_round, stage, round_type,
   recorder_round_outcome, opponent{name,tag_line}, recorder_level, recorder_hp, battle_stats`。

2. `derived/combat_truth_corpus_metatft.json`：`{"combats":[...]}`，形状对齐 `combat_truth_corpus.json`：
   `blue` = 录制者棋盘，`red` = 当前对手棋盘。只有双方都有棋盘的 PVP 回合才输出。

## 接入方式（建议，今晚没有改飞轮代码）

- **对手站位先验**：把 `derived/` 复制或链接出一个 `combat_truth_corpus.json`（内容即
  `combat_truth_corpus_metatft.json`），然后把 `derived/` 作为一个 source 传给
  `calibrate_opponent_pool_from_trajectories`。它只统计 `red`，也就是真实高分玩家的**对手**棋盘；
  如果也想统计录制者本人的棋盘，需要另外生成一份把 self 放到 red 的 corpus（目前导出脚本没有这个选项），或者直接读 `derived/boards.jsonl` 里 `side == "self"` 的行。
  注意不要覆盖 `data/m3_artifacts/combat_truth_corpus.json` 等已有文件。
- **G5 战斗校准**：`battle_stats` 给出每个单位整回合的伤害 / 承伤 / 护盾 / 治疗，可与 Rust 仿真同一站位的
  输出对比，作为真实战斗结果的参照。但它是回合汇总，不是逐帧，所以只能校准总量，不能校准首次施法时间之类的时序。
- **过滤建议**：
  - 只取 `round_type == "PVP"`（导出默认如此）。
  - `champion_id == null` 的单位是 S19 数据包里没有的（召唤物如 Tibbers 以外的 Bongos、训练假人、部分新英雄），
    统计站位前最好剔除或单独统计；`derived/export_summary.json` 列出了未映射名单。
  - 装备同理：未映射的多为纹章 / 神器，保留在 `metatft_items`。

## 已知限制

- 每局只有录制者 + 当前对手两方棋盘。
- 没有国服数据。
- `battle_stats`：抽样看 team 0 = 录制者、team 1 = 对手。
- `recorder_round_outcome` 是录像里记录的该回合结果，抽样看与血量变化一致，但没有逐局核对。
- 录制者多为 MetaTFT App 用户中的高分玩家（各服前 1000 + pro 榜），样本偏向会用第三方工具的玩家。
