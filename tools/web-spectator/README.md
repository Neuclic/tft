# AutoTFT Full-Game Live AI Web Spectator (`tools/web-spectator`)

实时观战 **AutoTFT M5 双脑神经网络 AI (`TFT-A2` / `TFT-A1` / `TFT-A0-BC`)** 与 **M4 启发式基线 (`HeuristicS19Bot`)** 从 **1-1 开局选秀** 打到 **终局吃鸡/结算** 的完整 8 人 S19 (`19.1b`) 对局：

- **M5 双脑实时架构驱动**：
  - **Brain-1 宏观神经网络**：`DualBrainAgent` + Rust `tft_py.EntityTransformer` (`164K` 参数、`<2ms` 推理、严格锁定 G2 `vocab_hash = 2dd7d2bc34c1accd` 与 `[2040]` 合法动作掩码)，支持在网页顶部直接切换 **`TFT-A2`（默认） / `TFT-A1` / `TFT-A0-BC` / `HeuristicS19Bot`** 同种子对比！
  - **Brain-2 在线战术对位**：`AutoScoutMacro` + `MatchmakingTracker` + **Rust `tft-search` (`OnlinePositioningSolver`)** 换位/装备微操。
  - **真实 GUI 闭环与 2D 战斗引擎**：`VirtualTftClient` + `AnchoredVisionParser` + `CarouselReflexController` + `ClosedLoopGuiFsm` + **Rust `tft-sim-core`** 逐帧 2D 战斗回放（实时审计零脱节 `desync_count == 0`）。
- **零外部 Python / 前端依赖**：纯 Python 3.11 标准库 (`ThreadingHTTPServer`) + 已编译的 `tft_py.pyd`，纯离线 HTML5 / CSS3 / Canvas / ES2020。

## 支持的内置 AI 策略

| Policy ID | 显示名称 | 类型 | 权重路径（默认 `data/m5_artifacts/checkpoints/`） |
| :--- | :--- | :--- | :--- |
| `tft_a2` *(默认)* | `TFT-A2 (M5 双脑神经网络)` | `neural` | `TFT-A2.ckpt.json` |
| `tft_a1` | `TFT-A1 (M5 联赛一代)` | `neural` | `TFT-A1.ckpt.json` |
| `tft_a0_bc` | `TFT-A0-BC (行为克隆冷启动)` | `neural` | `TFT-A0-BC.ckpt.json` |
| `heuristic` | `HeuristicS19Bot (M4 规则启发式)` | `heuristic` | *(纯规则，无需权重文件)* |

> 当本地不存在 `TFT-A2.ckpt.json` 时，服务自动回退 `default_policy` 为 `heuristic`。权重首次加载后全局缓存（`_POLICY_CACHE`），并发开局 `<1ms` 克隆隔离实例。

## 快速启动

```powershell
& "E:\OneDragon\.install\python\cpython-3.11.12-windows-x86_64-none\python.exe" E:\TFT\tools\web-spectator\server.py --host 127.0.0.1 --port 8765
```

然后在浏览器打开：**`http://127.0.0.1:8765/`**

### 常用启动参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | 监听地址 |
| `--port` | `8765` | 监听端口 |
| `--data-dir` | `data/s19_19.1b` | S19 数据包路径 |
| `--checkpoints-dir` | `data/m5_artifacts/checkpoints` | M5 `EntityTransformer` 权重目录 |
| `--max-sessions` | `8` | 内存中 LRU 保留的最近对局会话数 |
| `--quiet` | `false` | 关闭逐条 HTTP 访问日志 |

## REST API 契约

- `GET  /api/metadata` — 返回 S19 全部 62 弈子（含中英文名、费用、职业、羁绊、面板、`portrait_url`）、64 装备/消耗品、28 羁绊、28 海克斯元数据，以及 M5 可用策略列表 `policies` 与 `default_policy`。
- `POST /api/session/new` — 请求体 `{ "seed": 2026, "use_online_search": true, "policy": "tft_a2", "checkpoint_path": null }`（省略 `policy` 时默认启动 `tft_a2`；支持自定义 `checkpoint_path`；非法策略或缺失权重返回 HTTP `400`），返回 `{ session_id, seed, use_online_search, policy, policy_label, policy_kind, model_id, status, total_events, latest_seq }`。
- `GET  /api/session/{id}/status` — 返回对局实时进度、名次、Challenger LP、胜率、`tft-search` 调用/换位统计、`desync_count`，以及神经网络遥测字段 `policy` / `policy_label` / `policy_kind` / `model_id` / `vocab_hash` / `neural_stats`（`{ calls, mean_ms, p95_ms, max_ms, last_value, last_winrate_pred, last_entropy, last_log_prob, param_count }`；启发式模式为 `null`）。
- `GET  /api/session/{id}/events?since=N&limit=200` — 增量拉取 `SpectatorEvent` 时间轴事件（`round_start` / `modal_offer` / `action` / `auto_scout` / `search_plan` / `carousel_tick` / `carousel_pick` / `combat_start` / `combat_end` / `game_over`）。其中神经网络 `action` 事件附加 `neural` 与中文决策理由 `reason`，`round_start` 与 `game_over` 附加策略标识与终局 `neural_stats`。
- `GET  /api/session/{id}/combat/{combat_idx}` — 返回该场 PvP / PvE 战斗的权威 `tft-sim-core` `ReplayRecording` 逐帧回放 JSON。
- `GET  /portraits/<champion_id>.png` — 直接映射 `tools/web-replay/assets/portraits/` 下的 S19 弈子头像。

## 运行自动化测试

```powershell
& "E:\OneDragon\.install\python\cpython-3.11.12-windows-x86_64-none\python.exe" -m unittest E:\TFT\tools\web-spectator\test_spectator.py -v
```
