# 云顶之弈跨赛季模拟器、GUI 闭环飞轮与冲击前十 AI 研发实现计划 (v3.0 基线版)

- **基线定版说明（2026-12-08，Asia/Shanghai）**：
  1. **完整继承 v2.1 已拍定的全部战斗物理修正**：普通施法默认硬控期间继续走表（`CcInterruptPolicy::Continue`）；治疗护盾强度改乘在被施加目标（Recipient）；护盾取消物理/魔法类型优先级并按最短剩余时长优先抵消；饮血剑触发阈值 `50%`（`25%` 最大生命护盾 + 触发后额外 `15%` 全能吸血）；真伤与易损拆开（由 `true_takes_vulnerable` 与 `vuln_mode` 联合控制）；`manifest.json` 中 15.4 战士阶段攻速与 16.1 刺客非目标减伤保持 19.1b 默认值。
  2. **升级零分配战斗内核内存与空间契约**：将 `CombatSnapshot` 内部动态 `Vec` 升级为定长内联容器 / `SimArena` 连续内存布局以实现物理级零堆分配 `Clone`；拆分棋盘格**寻路占位预约（`reserved_tile`）**与**几何受击/射程判定坐标（`hitbox_tile` / `pos_xy`）**；新增 **`CombatOutcomeSummary`** 战果回写契约以反哺宏观经济、永久叠层与 S19 可解锁弈子任务进度。
  3. **引入 `AutoTavern`（`arXiv:2610.33845`）“Build, Don't Play” 登顶范式与 GUI 闭环飞轮**：在授权自动化测试环境中基于 **DXGI 视觉感知 + 闭环 GUI 键鼠控制** 打通端到端实战闭环（全程零内存读取/零注入）；构建 **全 Rust 8 人宏观运营环境（`tft-macro-env`）**、**`<30ms` 属性条件化 Entity Transformer + 备战末 5 秒 Rust CRN 在线对位搜索引擎**，以及受 **`G1–G5` 五道验证门禁** 保护的自主研发与实战数据飞轮，锚定**服务器排位赛前十名（Top 10 Challenger）**目标。

- **核心技术栈**：
  - **仿真与搜索底座**：Rust + Serde + PyO3 + Rayon（定长无 GC 扁平状态机，单机多核 `>= 100,000` 场战斗/秒，零拷贝张量 `BatchEnv`）
  - **决策与训练大脑**：PyTorch + Player-View Stat-Conditioned Entity Transformer（`~75 Tokens`，`<30ms`/步）+ 参数化精确掩码 PPO + 种群联赛（League Training）+ Rust CRN 在线对位求解器
  - **GUI 感知与执行桥**：Windows DXGI Desktop Duplication（`<5ms` 截屏）+ 定锚模板/轻量图标分类/OCR + 自动切屏侦察宏（Auto-Scout）+ 视觉回读确认键鼠状态机
  - **自主研发飞轮**：`AutoTFT` 多智能体研发管线 + `Typed Research Memory` + `G1–G5` 验证门禁 + `TFTBench`（1,000 道战术基准题库）
- **首发校准基线**：S19（19.1 / 19.1b 补丁，向下兼容 13.22 ~ 19.1 核心系统演进，支持 14 天补丁差分热更新）

---

## 1. 总体路线、核心范式与工程边界

本项目融合**高精度确定性物理底座**与 **`AutoTavern` 实战验证的“Build, Don't Play”闭环演进范式**，按螺旋并进的四层架构推进：

1. **物理与宏观双内核底座（Rust 仿真层）**：先建准与具体赛季彻底解耦的 1v1 逐帧战斗虚拟机（`tft-sim-core`），并在同一 Rust 内存空间内封装完整的 8 人宏观运营状态机（`tft-macro-env`，含共享卡池、S19 解锁任务、全量经济/战斗海克斯钩子、官方对战匹配轮转池追踪与零拷贝张量输出）。
2. **GUI 自动化感知与执行桥（客户端桥接层）**：在允许自动化闭环的测试环境中，通过极速屏幕视觉解析、自动切屏侦察宏与带视觉回读确认的 GUI 键鼠控制器连接游戏客户端，实现稳定、低延迟的自主完赛与实战轨迹采集。
3. **毫秒级双脑协同智能体（实战推理层）**：严格遵循 **“大模型造系统，小模型打比赛”** 原则——线上绝不直接调用慢速大模型推理，而是由 **`<30ms` 推理延迟的 Player-View Entity Transformer** 负责备战前 20 秒的宏观运营（D 牌、留牌、摇摆、升人口、选海克斯、合装），再由 **Rust 战斗引擎驱动的 CRN 在线对位求解器** 在备战最后 5 秒针对下一轮锁定的 `~3` 家候选对手完成百万级推演站位微调。
4. **受 `G1–G5` 门禁保护的双环数据飞轮（持续进化层）**：利用实战采集的真实轨迹，一面通过 **`G5` 实战偏差检测器** 自动比对客户端战果与模拟器重放分布（抓手录误差与现网隐藏 Bug），一面克隆真实天梯对手策略分布更新 **拟真对手池（Reality-Calibrated Opponents）**，驱动策略模型（`TFT-A1 -> TFT-An`）持续迭代冲击服务器前十。

**工程与合规红线**：
- **零内存触碰原则**：全程**不读取客户端进程内存、不注入 DLL、不拦截加密网络包**；在允许自动化闭环的测试环境中，仅通过操作系统级屏幕图像采集（DXGI）与标准 GUI 键鼠输入事件完成闭环交互。
- **全自研纯净内核**：底层对象生命周期可参考开源文献，但状态格式、赛季编译器、单帧因果虚拟机与 8 人宏观环境**全部用 Rust 自主编写，不整仓 Fork 外部项目**。
- **严格客户端可见视角（Player-View Only）**：训练与线上推理的特征编码严格限制为真实客户端玩家肉眼及正常切屏侦察可见的公开信息，**严禁在模拟器训练时泄露暗牌、牌库顶顺序或未发生的战斗随机种子**，确保 Sim-to-Real 零信息落差。
- **跨赛季纯净边界**：外层编译器（`SeasonCompiler`）负责把当赛季的职业非回蓝被动、本羁绊内自乘、装备词条及海克斯规则展开为通用 Buff 与事件钩子；内层虚拟机不含任何硬编码赛季名、英雄名或固定职业加成。

```mermaid
flowchart TB
    subgraph ENV["Layer 1: 全 Rust 零分配双层仿真底座 (对标 TavernGym)"]
        A1["赛季数据包 (JSON表)"] --> A2["SeasonCompiler (赛季降维编译器)"]
        A2 --> S1["tft-sim-core (五元位棋盘战斗内核 + Arena零分配 + 战果回写)"]
        A2 --> S2["tft-macro-env (8人卡池/商店/全海克斯钩子/匹配轮转池追踪/张量编码)"]
        S1 <-->|"CombatSnapshot / CombatOutcomeSummary"| S2
    end

    subgraph BRAIN["Layer 2: 毫秒级实战双脑智能体 (对标 TavernAgent)"]
        B1["Stat-Conditioned Entity Transformer (~75 Tokens, 参数化精确掩码, <30ms/步)"]
        B2["tft-search 在线求解器 (备战末 5s 对 3 家候选对手跑 CRN 真值推演对位)"]
        B3["Carousel Reflex Controller (按散件/弈子价值评分驱动选秀提前量走位)"]
    end

    subgraph GUI["Layer 3: 自动化测试环境 GUI 感知与执行桥 (Live Bridge)"]
        G1["DXGI 极速截屏 (<5ms) + 定锚 UI 视觉/OCR + 自动切屏侦察宏 (Auto-Scout)"]
        G2["闭环键鼠执行状态机 (操作后视觉回读校验，防吞点击与动画阻塞)"]
        CLIENT["云顶之弈自动化测试客户端"]
        CLIENT --> G1
        G2 --> CLIENT
    end

    subgraph LOOP["Layer 4: AutoTFT 自主研发与双环数据飞轮 (Typed Memory + G1~G5 门禁)"]
        F1["G5 实战偏差检测器 (客户端战果 vs 模拟器千次种子分布 -> 自动抓机制误差与现网Bug)"]
        F2["Reality-Calibrated 对手池校准 (从实战侦察轨迹克隆真实同行阵容与D牌/升人口节奏)"]
        F3["TFTBench (1000道战术基准题) + G1~G4 强制验证门禁 + CDragon 补丁差分同步"]
    end

    S2 <-->|"零拷贝 BatchEnv + 种群联赛 + 前十非对称LP奖励"| B1
    G1 -->|"Player-View 实时观测张量"| B1
    G1 -->|"下一轮 3 家候选对手最新盘面"| B2
    S1 -.->|"10万场/秒本地极速推演"| B2
    B1 & B2 & B3 -->|"离散指令 / 拖拽坐标 / 走位向量"| G2
    G1 -->|"回流实战轨迹与战斗关键帧真值"| F1 & F2
    F1 -->|"热修 JSON / Hook / SimConfig"| ENV
    F2 -->|"更新联赛对手 Bot 分布"| S2
    F3 -->|"版本门禁准出 (TFT-A1 -> TFT-An)"| BRAIN
```

---

## 2. 仓库拓扑与全栈模块划分

工程采用单一多语言协同仓库（Rust Cargo Workspace 核心底座 + Python 训练/GUI/飞轮工作流 + 零依赖 Web 回放器），严守“算、训、连、看”四层解耦：

| 模块路径 | 核心产物 | v3.0 职责边界与关键约束 |
| :--- | :--- | :--- |
| `crates/tft-schema` | 强类型数据契约 | 定义五张战斗 JSON 表与宏观海克斯/解锁规则表的 `serde` 类型、`AbilityStep` 技能字节码、6 类 `StackingPolicy`、`CombatOutcomeSummary`、`TFTBench` 考题 Schema 与 `fidelity` 审计位。 |
| `crates/tft-compiler` | 赛季降维编译器 | 预乘本羁绊内自乘系数后入加算桶；将当赛季职业非回蓝被动（如 15.4 阶段攻速、16.1 非目标减伤）编译为开战固有 Buff；编译宏观海克斯触发器；完成红蓝坐标镜像。 |
| `crates/tft-board` | 静态位棋盘几何库 | 编译期 `const` 生成 56 格邻接表、步数距离表、圆心欧氏射程位掩码 `[[u64; 56]; 10]`、连续六边形中心浮点坐标表与基于 `u64` 位图的无分配纳秒级 BFS。 |
| `crates/tft-sim-core` | 五元零分配战斗内核 | 基于定长内联容器维护五元扁平状态机，拆分寻路预约格与受击几何坐标，执行 6 层属性管线、因果事件栈、单位级无状态计数器 RNG、渐进加时赛，输出 `CombatOutcomeSummary` 或逐帧 `Trace`。 |
| `crates/tft-hooks` | 特殊机制脚本注册表 | 承接约 10% 极端复杂的战斗专属机制（`InvokeCombatHook`）与特殊宏观规则篡改型海克斯/奇遇（`InvokeMacroHook`），所有平衡性数值仍统一从 JSON `vars` 读取。 |
| `crates/tft-macro-env` | 8 人宏观运营环境 | 全 Rust 实现 8 人共享卡池与 S19 可解锁弈子机制、商店/利息/连胜经济、选秀/锻造器、**官方对战匹配轮转排除池追踪**、100% 精确合法动作掩码（Action Mask）与零拷贝 Player-View 张量编码。 |
| `crates/tft-search` | 在线实时对位求解器 | 面向备战期最后 5 秒的并行搜索引擎：利用共同随机数（CRN）对下一轮 `~3` 家候选对手批量推演候选站位模板、镜像换边与散件分配，按最小化最大遗憾（Minimax Regret）输出最优微调指令。 |
| `crates/tft-py` | Python 零拷贝绑定 | 基于 `PyO3` + `Rayon` 暴露多线程批量战斗接口 `simulate_batch`、向量化强化学习环境 `VecMacroEnv`（直写连续 NumPy/PyTorch 缓冲区）及在线对位搜索接口 `solve_positioning`。 |
| `python/autotft_rl` | 强化学习与联赛训练 | 实现属性条件化 `Entity Transformer`（`~75 Tokens`）、自回归双步参数化动作头、高分段非对称 LP 风险奖励塑形、人类行为克隆（BC）冷启动与 AlphaStar 式种群联赛 PPO 训练器。 |
| `python/autotft_bridge` | GUI 感知与执行桥 | Windows DXGI 极速截屏、定锚 UI 模板匹配/图标分类/OCR、自动切屏侦察宏（`Auto-Scout`）、带视觉回读确认的闭环键鼠执行状态机（FSM）以及选秀圆环提前量走位控制器。 |
| `python/autotft_flywheel` | 自主研发与门禁飞轮 | 实现 `AutoTFT` 六角色研发 Agent 编排、`Typed Research Memory` 版本化记忆库、`G1–G5` 自动化验证门禁、`G5` 实战分布偏差报警器、拟真对手池提取器与 `TFTBench` 评测套件。 |
| `tools/web-replay` | 2D 六边形回放画板 | 零依赖单页 HTML/Canvas 调试播放器，支持拖入模拟器 `Trace` 战报与 GUI 实战视觉重建战报进行同屏双轨逐帧对比。 |
| `tools/cdragon-sync` | 补丁提取与差分同步 | 从 CDragon 提取弈子前摇帧占比、弹道速度、射程骨架及新补丁数值 Diff，结合 LLM Agent 自动生成/热更新 JSON 数据表草稿并标记待核验项。 |

---

## 3. 五元零分配战斗内核与状态机规范 (`tft-sim-core`)

### 3.1 定长零堆分配 `CombatSnapshot`、`AbilityExecution` 与 `CombatOutcomeSummary`

为消除高频树搜索 `Clone` 与 Rayon 32/64 核并发推演时的堆内存分配器锁争用，`CombatSnapshot` 摒弃散落堆上的动态 `Vec`，统一采用编译期定长栈内联容器 `FixedVec<T, CAP>`（底层为 `[MaybeUninit<T>; CAP] + len: u16`，使整个 `CombatSnapshot` 成为单块连续紧凑内存，物理级零堆分配即可 `Clone`）。

数值精度统一采用确定性 IEEE-754 `f32`（编译期禁用跨平台不一致的隐式 FMA 融合乘加，关键计数器与时间步 tick 用 `u32`/`u64` 整数驱动），在节省一半 L1/L2 缓存带宽的同时确保跨机器分布式采样比特级一致：

```rust
pub const MAX_UNITS: usize = 32;              // 双方登场棋子 + 召唤物硬上限
pub const MAX_PROJECTILES: usize = 64;        // 同屏在飞弹道硬上限
pub const MAX_ZONES: usize = 24;              // 地面持续区域硬上限
pub const MAX_BUFFS: usize = 160;             // 全场活跃 Buff 与护盾实例硬上限
pub const MAX_EXECUTIONS: usize = 32;         // 并发多帧技能协程帧硬上限
pub const MAX_ICD_ENTRIES: usize = 128;       // 三元组内部冷却表硬上限

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub dt: f32,                              // 默认 1.0 / 30.0 (可调积分步长，非硬绑服务器帧率)
    pub overtime_start_sec: f32,              // 默认 30.0s 进入渐进加时赛
    pub hard_timeout_sec: f32,                // 默认 45.0s 强制平局终止防死锁
    pub base_crit_mult: f32,                  // 默认 1.40
    pub excess_crit_to_dmg_ratio: f32,        // 默认 0.50 (溢出暴击率 2:1 转暴伤)
    pub extra_spell_crit_bonus: f32,          // 默认 0.10 (多余技能暴击源转 +10% 暴伤)
    pub default_as_cap: f32,                  // 默认 5.0 (无 0.2 假下限，仅保底 > 0.0 防除零)
    pub grievous_wounds_ratio: f32,           // 默认 0.33 (重伤固定 33% 不叠加)
    pub tank_pre_mit_mana: f32,               // 默认 0.01 (坦克 1% 折前受伤回蓝)
    pub tank_post_mit_mana: f32,              // 默认 0.03 (坦克 3% 折后受伤回蓝，含外部/装备盾)
    pub enable_mana_banking: bool,            // 默认 true (主动回蓝单次满蓝溢出暂存，锁蓝结束后补发)
    pub stat_amp_scope: StatAmpScope,         // 19.1 大帽/死亡之刃放大基数开关 (BonusOnly / TotalIncludingBase)
    pub range_metric: RangeMetric,            // 默认 EuclideanCircle (备选 HexSteps)
    pub vuln_mode: VulnerabilityMode,         // 默认 IndependentMultiplier (备选 AdditiveWithDmgAmp)
    pub true_takes_vulnerable: bool,          // 默认 true (真伤跳过抗性/减伤后，仍走 vuln_mode)
    pub hitbox_tile_switch_progress: f32,     // 默认 0.50 (迈步插值过半时切换离散受击/射程判定格)
    pub max_causal_depth: u8,                 // 默认 16 (因果栈最大递归深度)
    pub max_events_per_tick: u32,             // 默认 1024 (单帧最大事件预算，耗尽显式报错)
    pub trace_mode: bool,                     // false = 零分配静默推演，true = 导出逐帧因果链 JSON
}

#[derive(Clone, Debug)]
pub struct CombatSnapshot {
    pub time_sec: f32,
    pub tick: u32,
    pub match_seed: u64,
    pub reserved_mask: u64,                   // 56 格寻路占位预约位图 (迈步首帧即锁目标格并腾出原格)
    pub hitbox_grid: [Option<UnitId>; 56],    // 56 格受击与离散射程判定表 (迈步进度达阈值后切换)
    pub units: FixedVec<UnitState, MAX_UNITS>,
    pub projectiles: FixedVec<Projectile, MAX_PROJECTILES>,
    pub zones: FixedVec<Zone, MAX_ZONES>,
    pub buffs: FixedVec<BuffInstance, MAX_BUFFS>,
    pub executions: FixedVec<AbilityExecution, MAX_EXECUTIONS>,
    pub icd_table: FixedVec<IcdEntry, MAX_ICD_ENTRIES>,
}

#[derive(Clone, Debug)]
pub struct AbilityExecution {
    pub program_id: AbilityProgramId,
    pub caster: UnitId,
    pub star_idx: u8,
    pub pc: u16,                              // 当前执行的 AbilityStep 指令下标
    pub wait_timer: f32,                      // 当前阻塞步剩余等待秒数
    pub lock_move: bool,                      // 细粒度移动锁（支持盖伦转圈等可移动施法）
    pub lock_attack: bool,                    // 细粒度普攻锁
    pub cc_policy: CcInterruptPolicy,         // Continue / PauseWindup / AbortChannel
    pub loop_counters: [u8; 2],               // 循环计数器（如连击 3 次）
    pub unit_regs: [Option<UnitId>; 4],       // 局部目标寄存器
    pub num_regs: [f32; 4],                   // 局部数值寄存器（如本次施法累计击杀数、累计伤害）
    pub dash_state: Option<DashState>,        // 冲刺插值状态与沿途已碰撞敌军位图 (u64)
}

/// 战斗内核回写 8 人宏观状态机的定长结果契约
#[derive(Clone, Debug)]
pub struct CombatOutcomeSummary {
    pub winner: CombatWinner,                 // Blue / Red / Draw
    pub duration_sec: f32,
    pub surviving_NonSummon_count: [u8; 2],   // 双方存活非召唤物棋子数（用于计算小小英雄扣血）
    pub unit_deltas: FixedVec<UnitPostCombatDelta, MAX_UNITS>, // 永久叠层增量、伤害/承伤/治疗统计
    pub economy_events: FixedVec<CombatLootEvent, 16>,         // 战中打钱、爆法球/装备组件触发记录
    pub quest_counters: FixedVec<UnlockQuestDelta, 16>,        // S19 可解锁弈子战中任务进度增量
}
```

- **细粒度控制打断策略（`CcInterruptPolicy`）**：晕眩与击飞阻止新的普攻和新的施法，但**默认不取消、不暂停已经开始的技能**（官方 13.4：「维克托的施法动画不再被晕眩暂停」；可打断引导是技能例外而非全局规则）：
  1. `Continue`（普通施法默认）：已开始的技能在硬控期间继续走表并完成后续指令；光环、变身、护盾、脱手区域等持续性效果同样适用；
  2. `PauseWindup`：仅个别技能显式配置——抬手前摇期间受硬控则暂停计时，硬控结束后继续完成抬手放出技能；
  3. `AbortChannel`：仅大眼激光、女枪扫射等显式站桩引导技能，在自身无“不可阻挡（`Unstoppable`）”时受晕眩/击飞当场终止后续指令，且不退还已消耗的法力。
- **普攻与弹道生命周期**：
  - 普攻前摇与后摇均存 `[0.0, 1.0)` 归一化完成度，攻速变动当帧按比例缩放剩余进度；前摇中途目标阵亡或不可选中时立即取消出手回 `Idle` 重索敌，不进后摇惩罚。
  - 待机或后摇期间满蓝立即打断后摇开大；前摇期间挨打满蓝则先砍完当前半刀再开大。
  - 弹道在出手帧（`OnAttackFire` / `OnSpellSpawn`）打包攻方面板、暴击结果、增伤与穿透；发射者半途阵亡后在飞弹道照常飞行结算伤害（但不给已阵亡的发射者结算吸血）；锁头追踪弹道遇目标死亡或进入 `UntargetableAll` 则空中落空销毁，地面区域弹道认地不认人照常落地爆炸。

### 3.2 事务型因果事件调度器、读取可见性契约与四重防环预算

1. **阶段快照与因果实时可见性边界**：
   - **Phase 4（出手资格判定）共享阶段初存活快照**：凡在 Phase 4 开始时存活且本帧动作进度到点的单位，均可生成根攻击或施法事件入队（保证残血镜像互 A 公平达成同归于尽，绝不因遍历下标先后吞掉后手方本帧已到点的攻击）。
   - **Phase 5（因果事件结算）采用深度优先因果栈 + 状态实时可见**：每个根事件派生的子事件立即改写护盾、属性与生命值，并对同一因果链后续子事件实时可见。生命值归零的单位当刻挂上 `PendingDeath` 标记并立即触发 `OnKill` 连斩链，但实体留至 Phase 6 帧末统一移除。
2. **四重防死循环机制与耗尽显式报错（Fail-Loud）**：
   - 组合启用：**① `(EffectId, CasterId, TargetId)` 三元组 ICD 冷却** + **② 同一因果链已触发 `(UnitId, TriggerId)` 去重掩码**（防反甲互弹自我重入） + **③ 最大因果深度上限（`16`）** + **④ 单帧总事件预算（`1024`）**。
   - 深度或事件预算或定长容量一旦耗尽，引擎立即返回 `Err(SimError::BudgetExceeded { dump })` 显式报错，**严禁静默丢弃事件并返回伪造的正常胜负**。

### 3.3 完整的 Buff 六类叠加语义与三元组 ICD 表

| 叠加策略枚举 (`StackingPolicy`) | 典型适用机制 | 运行时精确行为 |
| :--- | :--- | :--- |
| `StackCount { max, refresh }` | 羊刀、泰坦、击杀永久叠层 | 累加层数至上限，按配置刷新持续时间或持续至战斗结束。 |
| `ExclusiveStrongestActive` | 百分比击碎、普通(1%)与光明(2%)灼烧 | 后台保留所有未过期实例，求值或跳字时**仅取当前数值最强项生效**；强效实例到期后，尚未过期的弱效实例无缝接管。 |
| `RefreshDuration` | 同源重伤（33%）、同强度灼烧 | 数值不叠加，仅将剩余持续时间刷新为 `max(current_rem, new_dur)`。 |
| `IndependentShieldQueue` | 各类技能护盾、饮血剑/斯特拉克等护盾 | 独立实例共存；承伤扣盾时严格按**剩余持续时间最短优先**依次抵消。Set 19 无物理-only 或魔法-only 护盾，物理、魔法和真伤同等扣盾，不设类型优先级。 |
| `CrowdControlEnvelope` | 晕眩、击飞等硬控 | 新控制乘完加时赛减控系数后，硬控剩余时长更新为 `max(current_rem, effective_dur)`。 |
| `DynamicAura { predicate }` | 邻格空间光环、血线条件加成 | 不走倒计时，在单位坐标或生命比例跨阈值触发脏检查时动态激活或休眠。 |

特定装备或技能触发器的内部冷却（如 19.1 枯萎珠宝对持续魔法伤害按每个受击目标设 `0.5s` 冷却）独立存入 `icd_table`，不做任何全局持续伤害一刀切节流。

### 3.4 单位级无状态计数器 RNG（彻底根除跨单位蝴蝶效应）

废除多线程或多单位共享的可变随机流，改用基于 `SplitMix64` / `Philox` 的**纯函数计数器寻址随机数**：

$$\text{rand\_u64}(\text{match\_seed},\ \text{Channel},\ \text{StableUnitUid},\ \text{UnitLocalCounter})$$

- 每个单位独立维护自身的 `crit_counter`、`target_counter`、`effect_counter`；同帧多单位争抢同一空格子则用 `(\text{match\_seed}, \text{SPATIAL}, \text{tick}, \text{contested\_tile\_id})` 寻址。
- **核心收益**：给棋子 A 换位置或加攻速使其多砍一刀，仅推进 `(Unit_A, counter)`，棋子 B 第 1 次攻击读取的 `(Unit_B, 0)` 暴击签保持 100% 物理级不变，使备战末 5 秒共同随机数（CRN）在线对位与装备分配搜索的信噪比达到理论最优。

### 3.5 `u64` 位棋盘、双轨空间坐标与 `15.4` / `17.1` / `18.1` 索敌移动规则

- **静态预计算与双轨空间坐标（解决预约锁格与受击/射程提前量失真）**：
  - `8 × 7` 交错六边形棋盘统一编号为 `TileId(0..56)`，编译期生成 `NEIGHBORS: [[Option<TileId>; 6]; 56]`、`HEX_DIST: [[u8; 56]; 56]`、`HEX_CENTER_XY: [(f32, f32); 56]` 及**圆心欧氏距离射程位掩码** `ATTACK_RANGE_MASK: [[u64; 56]; 10]`。
  - 每个单位同时维护 **① `reserved_tile: TileId`（寻路占位预约格）** 与 **② `hitbox_tile: TileId` + `pos_xy: (f32, f32)`（几何受击与射程判定坐标）**：迈步首帧即在 `reserved_mask` 中锁死目标格并腾出原格（供后排近战跟进寻路），但连续坐标 `pos_xy` 按 `move_progress` 平滑插值用于非指向性弹道/冲刺/区域碰撞，`hitbox_tile` 在移动进度跨过 `hitbox_tile_switch_progress`（默认 `0.5`）时才切换至目标格，彻底杜绝远程敌人在近战刚迈步第 1 帧就提前 `0.45s` 隔空开火的物理失真。
- **`15.4` 远近程时序分离**：索敌与移动阶段严格拆为两拍——**`3a. 远程与当前射程内有目标的单位先完成索敌锁定` $\rightarrow$ `3b. 无目标或目标在射程外的单位再寻路迈步`**。
- **两档不可选中**：拆分为 `UntargetableByAttack`（仅无法被索敌与普攻锁定，仍吃地面/范围 AOE）和 `UntargetableAll`（追踪弹道直接落空且免疫范围选取，如夜之锋刃潜行脱落帧）。
- **`17.1` 与 `18.1` 仇恨切换准则**：
  1. 从硬控恢复后**绝不重新选目标**（18.1 规则），哪怕身边已有更近敌人；
  2. 当前目标阵亡或进入不可选中时，立即重选目标；
  3. 当前目标离开自身射程时（17.1 规则）：**先在当前射程内寻找其他可攻击目标（有则原地转火），仅当射程内无任何可打目标时，才朝原目标移动至多 1 格，并在落脚帧重新执行上述检查**；
  4. 若原目标已被 6 人围死导致无落脚点且自身够不着，立即转火次近可达目标（防逛街假赛）；
  5. 多个候选目标距离相等时，按 `manifest.json` 配置的 `target_priority`（15.1 官方基准：`坦克 > 战士/射手/术师/专家 > 刺客`）筛选，同档调用单位专属 `target_counter` 随机破平局。

### 3.6 战斗硬终止条件与 `13.22` 渐进式加时赛（Overtime）

- 战斗满 **`30.0s`** 进入加时赛，每秒叠加 1 层全局超时增益：每层提供 **`+10% 伤害增幅`、`+10% 攻击速度`、`10% 受到的治疗与护盾削减（70% 封顶）`、`10% 控制时长缩短（70% 封顶）`** 及固定移速加成。
- 战斗满 **`45.0s`** 硬上限仍未分出胜负时，引擎强制终止并判定平局（双败），彻底杜绝双回血坦克、永久不可选中或寻路死锁导致的死循环。

---

## 4. 属性求值拓扑与伤害/拦截/即时斩杀/回蓝闭环

### 4.1 单向无环 6 层属性求值管线

1. **手录/同步星级基础值**：1/2/3 星（及可选 4 星）生命与基础 AD 严格对齐官方补丁面板，禁用固定倍率推算；默认基础法强记 `100.0`。
2. **扁平加算层**：装备、羁绊、强化与 Buff 进入同一加算池；本羁绊内部自乘（如成员翻倍词条）在 `SeasonCompiler` 编译期先乘完再放入加算桶，不设全局羁绊乘数层。
3. **百分比加算层**：百分比最大生命加算、百分比攻速加算、增伤加算、法力增幅加算。
4. **全来源属性标量放大层**：承接 19.1 死亡之刃与灭世者的死亡之帽（额外提供 `15%` / 光明版 `30%` 来自所有来源的物理/法术加成），与治疗护盾发生时的结算层严格分开。
5. **单向转化层**：处理“额外攻速转 AD”“护甲转法强”等词条，规定转化产出属性**不再二次参与其他转化**。
6. **固定覆写与钳制层**：处理银白黎明等攻速锁死 `FixedOverride(0.5)`；攻速默认上限 `5.0`（可由特殊词条解禁），下限仅保底 `> 0.0` 防除零。

### 4.2 伤害、扣盾前分流拦截、即时斩杀与治疗吸血公式

1. **暴击与增伤折前伤害 $D_{\text{pre}}$**：
   基础暴伤 `1.40`，暴击率 $C > 1.0$ 的溢出部分按 `2:1` 转暴伤；技能默认不可暴击，需具备「技能暴击」源，第 2 个及以上的技能暴击源每个直接转 `+0.10` 暴伤（不进增伤层）。普攻与技能吃增伤，折前额外真伤仅经基础命中间接继承一次，灼烧不吃增伤：
   $$D_{\text{eff\_crit}} = D_{\text{crit}} + 0.5 \times \max(0.0,\ C - 1.0)$$
   $$D_{\text{pre}} = D_{\text{base}} \times M_{\text{crit}} \times \max\left(0.0,\ 1.0 + \sum \text{DmgAmp} - \sum \text{Weakness}\right)$$

2. **抗性、易损与折后伤害**（物理/魔法适用下方公式。真实伤害跳过抗性、百分比减伤与固定减伤，但**不默认跳过易损**：当 `true_takes_vulnerable = true` 时，真伤 $D_{\text{post}} = D_{\text{pre}} \times (1.0 + \sum \text{Vuln})$，并仍受 `vuln_mode` 约束）：
   $$R_{\text{eff}} = \max\left(0.0,\ R_{\text{panel}} - \sum R_{\text{flat\_red}}\right) \times \left(1.0 - \max_k \text{Shred}_k\right) \times (1.0 - \text{IgnoreRatio})$$
   $$D_{\text{post}} = \max\left(0.0,\ D_{\text{pre}} \times \frac{100.0}{100.0 + R_{\text{eff}}} \times \left(1.0 + \sum \text{Vuln}\right) \times \prod_i (1.0 - \text{DR}_i) - D_{\text{flat\_dr}}\right)$$

3. **扣盾前伤害分流插槽（`PreShieldInterceptor`）**：
   在算出 $D_{\text{post}}$ 后、正式扣减护盾前，执行固定分流钩子：统一处理**死亡之蔑**（拦截 `50%` 物理/魔法折后伤害转化为 4 秒无视护盾的延迟真伤流血池）与**护卫/灵魂连接伤害转嫁**（将 `X%` 伤害重定向至连接队友）。

4. **护盾扣减、锁血免死与扣血当刻即时斩杀（Execute）**：
   - 分流后的伤害（含真伤）按**最快到期优先**顺序扣减目标护盾池，护盾扣穿后的余量直接扣减当前生命值（经名刀/蛮王等 `MinHpClamp` 锁血钩子拦截），不再二次减伤。
   - **即时斩杀判定**：若该次伤害带处决阈值（如生命低于 `12%` / `15%` 斩杀），在**本次真血扣减完毕的当刻立即对比 `current_hp / max_hp < threshold`（严格无视头上剩余护盾）**；满足条件则直接将生命清零、挂 `PendingDeath` 并立即推进因果击杀链，绝不等到帧末。

5. **全能吸血与冕卫治疗护盾结算层**：
   - 全能吸血按实际折后总伤害（**护盾吸收量 + 实际扣血量**，仅在攻击方仍存活时生效）乘全能吸血比例。
   - 任何治疗或护盾生成时，先乘**被施加目标（Recipient）**的 `(1.0 + ∑HealShieldPower)`（承接 19.1 冕卫普通版 `20%` / 光明版 `50%` 治疗护盾放大；作用在受治疗/护盾方而非施放源），再乘同一目标的重伤系数 `(1.0 - 0.33)`（仅治疗生效，不减护盾）与加时赛减疗减盾系数 `(1.0 - OvertimeCut)`。灼烧固定为每秒 `1%`（光明版 `2%`）目标最大生命真伤。

6. **15.1 职业回蓝与 `18.7` 主动溢出暂存（Mana Banking）**：
   - `mana_lock_timer > 0` 期间（含坦克开启自套盾技能对应的锁蓝期）一切回蓝暂停作废；19.1b 法力增幅按加算 `raw_gain * (1.0 + ∑ManaAmp)`。
   - **受伤回蓝**（默认仅坦克拥有：`1% * D_pre + 3% * D_post`，外部队友护盾与装备护盾吸收的折后伤害正常计入 `D_post`）严格封顶在 `max_mana`，绝不溢出暂存。
   - **主动回蓝单次溢出暂存**：在 `mana_lock_timer == 0` 时，触发满蓝的那一下主动回蓝（如普攻 + 朔极之矛）若超过 `max_mana`，超出余量存入 `unit.banked_mana`，在该次施法的 `mana_lock_timer` 归零解锁帧自动补发；战斗结束时强制清零，绝不跨回合残留。

### 4.3 单帧 6 阶段确定性主循环

1. **时钟递减与周期跳字**：递减移动进度（同步插值 `pos_xy` 并在跨过 `0.5` 时切换 `hitbox_tile`）、施法锁、法力锁、区域、Buff 与加时赛计时器；清理到期护盾与 Buff；若法力锁刚在本帧归零则补发 `banked_mana`；将周期回蓝、灼烧/流血池跳字及地面区域周期判定推入本帧事件队列。
2. **脏面板统一重算**：对状态发生变动的单位按 6 层单向拓扑刷新缓存属性面板与动态条件光环。
3. **远近程分拍索敌与六边形位棋盘移动**：`3a` 远程及射程内有目标单位先锁定目标；`3b` 射程外单位按 `17.1` 规则与 `reserved_mask` 位图 BFS 收集迈步意向，同帧抢格用 `SPATIAL` 计数器公平抛硬币授权锁格。
4. **施法与普攻推进（读阶段初存活快照）**：推进活跃 `AbilityExecution` 协程帧；满足开大条件（待机或打断普攻后摇）的单位扣空法力启动技能协程与法力锁；其余单位推进普攻 `[0, 1)` 进度并在到点时打包出手快照生成弹道或即时命中事件。
5. **飞行弹道步进与因果事件栈统一结算**：推进所有在飞 `Projectile`（追踪弹道目标失效则落空）；所有命中与周期事件进入深度优先因果栈依次完成分流拦截、扣盾扣血、即时斩杀、坦克回蓝、吸血与衍生钩子（受四重防环预算保护）。
6. **帧末统一死亡清算与终局汇总**：移除所有 `PendingDeath` 单位并释放 `reserved_mask` 与 `hitbox_grid`；检查一方全灭或 `45.0s` 硬超时平局，终局时组装 `CombatOutcomeSummary` 返回。

---

## 5. 跨赛季数据表契约 (`tft-schema`)

每个版本数据包（如 `data/s19_19.1b/`）由五张战斗基础表 + 一张宏观运营规则扩展表（`macro_rules.json`）组成，所有星级数值一律使用显式数组 `[1星, 2星, 3星, (可选4星)]`，并携带 `fidelity: "exact" | "approx" | "todo"` 审计标记：

### 5.1 `manifest.json`（全局加时赛与全数据驱动职业表）

```json
{
  "set_id": "S19",
  "patch": "19.1b",
  "board": { "rows": 8, "cols": 7, "base_move_sec_per_hex": 0.45 },
  "overtime": {
    "start_sec": 30.0,
    "hard_draw_sec": 45.0,
    "per_sec_dmg_amp": 0.10,
    "per_sec_as_pct": 0.10,
    "per_sec_heal_shield_cut": 0.10,
    "per_sec_cc_cut": 0.10,
    "cut_cap": 0.70
  },
  "roles": {
    "Tank": {
      "mana_on_attack": 5.0, "mana_per_sec": 0.0,
      "pre_mit_mana": 0.01, "post_mit_mana": 0.03,
      "target_priority": 3, "combat_start_buffs": []
    },
    "Fighter": {
      "mana_on_attack": 10.0, "mana_per_sec": 0.0,
      "pre_mit_mana": 0.0, "post_mit_mana": 0.0,
      "target_priority": 2,
      "stage_scaling_as": { "2": 0.05, "3": 0.10, "4": 0.20, "5": 0.30, "6": 0.30 }
    },
    "Assassin": {
      "mana_on_attack": 10.0, "mana_per_sec": 0.0,
      "pre_mit_mana": 0.0, "post_mit_mana": 0.0,
      "target_priority": 1,
      "non_target_damage_reduction": 0.15
    },
    "Marksman":   { "mana_on_attack": 10.0, "mana_per_sec": 0.0, "pre_mit_mana": 0.0, "post_mit_mana": 0.0, "target_priority": 2 },
    "Caster":     { "mana_on_attack": 7.0,  "mana_per_sec": 2.0, "pre_mit_mana": 0.0, "post_mit_mana": 0.0, "target_priority": 2 },
    "Specialist": { "mana_on_attack": 0.0,  "mana_per_sec": 0.0, "pre_mit_mana": 0.0, "post_mit_mana": 0.0, "target_priority": 2 }
  }
}
```

### 5.2 `champions.json`（星级面板与声明式 `AbilityStep` 技能字节码）

```json
[
  {
    "id": "TFT19_ExampleSkirmisher",
    "name": "示例冲刺连斩战士",
    "cost": 4,
    "fidelity": "exact",
    "role": "Fighter",
    "traits": ["Pentakill", "Edgelord"],
    "unlock_condition": null,
    "stats": {
      "hp": [1000.0, 1800.0, 3240.0],
      "ad": [65.0, 98.0, 147.0],
      "base_ap": 100.0,
      "armor": 50.0,
      "mr": 50.0,
      "attack_speed": 0.85,
      "attack_windup_ratio": 0.25,
      "range_hex": 1,
      "aa_damage_type": "Physical",
      "aa_projectile_speed_hex": null,
      "crit_rate": 0.25,
      "start_mana": 30.0,
      "max_mana": 80.0
    },
    "spell": {
      "name": "破阵三连斩",
      "mana_lock_sec": 1.2,
      "lock_move": true,
      "lock_attack": true,
      "cc_policy": "Continue",
      "can_spell_crit": false,
      "vars": {
        "dash_pass_dmg": [120.0, 180.0, 500.0],
        "strike_ad_ratio": [1.65, 1.75, 4.50],
        "mana_per_kill": [20.0, 20.0, 60.0]
      },
      "steps": [
        { "op": "SetNumReg", "reg": 0, "value": 0.0 },
        {
          "op": "DashBehindTarget",
          "speed_hex_per_sec": 18.0,
          "on_pass_enemy": [
            {
              "op": "DealDamage",
              "damage_type": "Physical",
              "source_tag": "Spell",
              "formula": [{ "var": "dash_pass_dmg", "scale": "ApPct" }],
              "on_kill_inc_reg": 0
            }
          ]
        },
        {
          "op": "RepeatSteps",
          "times": 3,
          "interval_sec": 0.20,
          "body": [
            { "op": "SelectTarget", "selector": "NearestEnemy", "save_unit_reg": 0 },
            {
              "op": "DealDamage",
              "target": { "UnitReg": 0 },
              "damage_type": "Physical",
              "source_tag": "Spell",
              "formula": [{ "var": "strike_ad_ratio", "scale": "AdRatio" }],
              "on_kill_inc_reg": 0
            }
          ]
        },
        {
          "op": "GrantManaFromReg",
          "target": "Self",
          "reg": 0,
          "multiply_var": "mana_per_kill",
          "apply_mana_amp": true
        }
      ]
    }
  }
]
```

### 5.3 `items.json`、`traits_and_augments.json`、`macro_rules.json` 与 `matchup.json`

- **`items.json`**：静态面板写入 `modifiers`（大帽 `AllSourceApAmp: 0.15`、冕卫 `HealShieldPower: 0.20`），动态效果写入 `triggers`（饮血剑 `HpBelowRatio: 0.50`、护盾为最大生命 `25%` + 触发后额外 `15%` 全能吸血；斯特拉克 `HpBelowRatio: 0.60`；夜之锋刃与圣盾使誓约 `HpBelowRatio: 0.40`；枯萎珠宝挂载 `icd: { "for_periodic_only": true, "duration_sec": 0.5 }`；死亡之蔑挂载 `PreShieldInterceptor`）。同时声明散件合成配方矩阵 `recipe: [CompA, CompB]` 供宏观环境与动作掩码使用。
- **`traits_and_augments.json`**：统一承载羁绊、**战斗类海克斯**与**经济/规则篡改型海克斯**。本羁绊成员翻倍词条通过 `holder_multiplier` 在编译期预乘；多源「技能暴击」自动将 `max(0, count - 1) * 0.10` 合入暴伤；非战斗类海克斯（如潘朵拉的备战席、升级咯、高端购物、对冲基金、棱彩门票、变形重组器）通过声明式宏观触发器（`OnRoundStart`、`OnShopRoll`、`OnBuyXp`、`ModifyShopOdds`、`OnBenchEndTurn`）或 `InvokeMacroHook` 绑定至 `tft-macro-env`。
- **`macro_rules.json`**：定义当赛季共享卡池各费卡张数 `[30, 25, 18, 10, 9]`、1~10 级商店抽卡概率表、升级所需经验表、连胜/连败金币阶梯、阶段基础玩家扣血表、野怪/选秀/海克斯回合时间轴及 **S19 可解锁弈子解锁条件配置**。
- **`matchup.json`**：描述单场 1v1 离线校准或重放快照（`patch`、`seed`、`stage` 以及红蓝双方的 `augments`、`units`、`items` 与 `permanent_stacks`）。

---

## 6. 全 Rust 8 人宏观运营环境 (`tft-macro-env`) 与匹配轮转追踪

为避免 Python 层状态模拟拖垮强化学习采样吞吐，8 人完整对局从 `1-1` 到终局排名的全部规则 100% 在 Rust 内核闭环执行：

1. **官方对战匹配轮转排除池（Matchmaking Exclusion Pool Tracker）**：
   - 云顶之弈并非纯随机抽对手，而是按当前存活人数 $N$ 维护最近已交手排除窗口（例如 8 人存活时排除最近交手的 4 人，下一轮对手仅从剩余 **3 家候选人** 中产生；有人淘汰触发池重置或镜像规则）。
   - `tft-macro-env` 精确维护全部 8 名玩家的交手历史图，实时计算并向观测张量及在线搜索器输出 **`candidate_opponents_mask: u8`（下一轮潜在对手精确集合）**——这是 AI 学会针对性对位、预判能否保连胜/断对手连胜的核心高分段特征。
2. **共享卡池、S19 可解锁弈子与全类型海克斯执行器**：
   - 精确维护全局共享卡池引用计数（棋子阵亡淘汰回池、妮蔻/英雄复制器超抽边界、二星/三星自动合成腾格与装备弹出规则）。
   - 每个回合战斗结束后读取 `CombatOutcomeSummary` 自动推进 S19 可解锁弈子的任务进度并在达成时解锁其个人卡池权重，同时结算收菜类羁绊（执事/赏金/心之钢同系机制）的层数与战利品法球。
3. **零拷贝批量向量化接口（`VecMacroEnv`）**：
   - 单机用 Rayon 并行驱动 `256 ~ 1024` 个独立的 8 人房间实例；每次 `step_batch(actions)` 直接在预分配的连续内存缓冲区原地覆写 `observations`、`legal_action_masks`、`rewards` 与 `dones`，经 `PyO3` 零拷贝暴露为 PyTorch Tensor，消除序列化开销。

---

## 7. 毫秒级实战双脑智能体（Entity Transformer + 备战末 5s 在线搜索）

对标 `AutoTavern` 的 `TavernAgent`（`<30ms` 推理、91% 战术准确率）并针对 TFT 的二维棋盘与高频补丁迭代做专项增强：

### 7.1 属性条件化客户端视角网络（Player-View Stat-Conditioned Entity Transformer）

- **约 75 个结构化 Entity Tokens**（严格仅含客户端可见公开信息）：
  - `Global Token (×1)`：当前阶段回合、剩余备战时间预算、当前金币、等级、距升级差值、连胜/连败数、血量、免费刷新次数、海克斯重随状态；
  - `Self Board & Bench Tokens (×21)`：己方场上最多 12 个实体 + 备战席 9 槽位（含位置 `(row, col)`、星级、已穿戴 3 件装备、永久叠层）；
  - `Shop & Choice Tokens (×9)`：商店 5 张候选卡 + 当前激活的三选一/四选一模态槽（海克斯强化 / 装备锻造器 / 奇遇选项）；
  - `Item Inventory Tokens (×15)`：装备席散件、成装、消耗品（拆卸器、重铸器、复制器）；
  - `Opponent Scout Tokens (×7)`：其余 7 家玩家的公开状态摘要（血量、金币十位利息档、等级、已选海克斯、核心激活羁绊、主力 C 位与主坦方位特征、以及**是否为下一轮 `candidate_opponents_mask` 潜在对手标记**）；
  - `Shared Pool Beliefs Token (×1)`：基于全场明牌扣除后的各费核心卡池剩余密度特征。
- **跨补丁语义/属性条件化嵌入（借鉴 `CardsFormer`）**：
  每个棋子 Token 不仅拼接离散 `champion_id` Embedding，还直接拼入当前补丁 `champions.json` 中的**归一化基础面板（生命、AD、攻速、射程、法力上限、职业与核心技能倍率特征）**。当 14 天小补丁调整英雄数值时，无需重训整个网络即可直接感知强弱梯度变化，微调数小时即可收敛至新版本最优。

### 7.2 自回归双步参数化动作空间与 100% 精确合法动作掩码

为优雅覆盖二维 28 格换位与散件两两合装，避免扁平枚举导致数千维稀疏动作，采用 **两阶段自回归指针动作头（`<30ms` 单次前向完成）**：
1. **Step A — 动作原语头（`ActionType`，共 10 类，带顶层合法掩码）**：
   `BuyShop(0..5)` | `RefreshShop` | `BuyXp` | `PickModalChoice(0..4)` | `ToggleShopLock` | `SellSlot` | `MoveOrSwapUnit` | `ApplyItemOrConsumable` | `CollectLootOrb` | `EndPrepPhase`（进入最后 5 秒在线对位锁定阶段）。
2. **Step B — 源/目标指针头（`SourceToken -> TargetToken/Hex`，带条件精确掩码）**：
   - 若选 `MoveOrSwapUnit`：从己方棋子 Token 指向 `28` 个己方棋盘格或 `9` 个备战席槽位；
   - 若选 `ApplyItemOrConsumable`：从 `Item Inventory Token` 指向目标棋子（散件遇已有散件时实时按 `items.json` 校验合成合法性，屏蔽唯一装备冲突与非法消耗品目标）。

### 7.3 种群联赛训练（League Training）与王者前十非对称 LP 奖励函数

- **防生态坍缩种群混排**：训练房间由 **主力智能体（Main Agent）** + **历史检查点（Past Checkpoints）** + **针对性掠夺者（Main Exploiter，专门寻找主力阵容弱点如赌狗提速压血）** + **现实校准人类克隆体（Reality-Calibrated Opponent Bots，由实战天梯侦察数据拟合）** 按比例混排，彻底杜绝纯自博弈“全员默契划水空城上 9”的温室退化。
- **前十分段非对称 LP 奖励目标（Asymmetric Challenger LP + CVaR）**：
  在服务器前十（1500+ LP），排位收益极度右偏且老八惩罚剧烈（例如第 1 名 `+35 LP`、第 4 名 `+10 LP`、第 5 名 `-12 LP`、第 8 名 `-80 LP`）。终端奖励严禁使用对称线性名次 `4.5 - rank`，而直接采用**高分段真实期望 LP 增益映射 + 左尾风险惩罚（CVaR）**，辅以早期训练退火的稠密引导奖励（有效金币利用率、战斗净胜血差），塑造前十王者极强的“烂分保底韧性与上限吃鸡嗅觉”。

### 7.4 备战末 5 秒 Rust CRN 在线对位与装备微调求解器 (`tft-search`)

当 `Entity Transformer` 输出 `EndPrepPhase`（或备战倒计时剩余 `6.0s` 硬触发）时，控制权移交 `tft-search`：
1. 读取 `Auto-Scout` 刚抓取的 **`candidate_opponents_mask`（通常仅 3 家潜在对手）** 的最新真实盘面与装备快照。
2. 生成当前阵容的合法站位候选集（标准阵型库、左右镜像翻转、主 C 斜角切入、前排单顶/平铺、针对吹风/静止法衣/刺客的闪避位，以及未穿戴灵活成装的最后分配组合，约 `40 ~ 80` 个候选方案）。
3. 调用 `tft-sim-core` 以 **同一组 CRN 随机种子（如每家对手各 `32` 个固定种子：`80 × 3 × 32 = 7,680` 场战斗，在多核 Rust 引擎上仅耗时 `~80 毫秒`！）** 并行推演所有候选方案的期望胜率与期望净保血量。
4. 按 **风险加权期望净胜分（残血局采用 Minimax Regret 严防被一家满入带走）** 选出唯一最优盘面，生成最少交换步数的 GUI 拖拽指令序列立即执行。

---

## 8. 自动化测试环境 GUI 感知与执行闭环桥 (`autotft_bridge`)

针对云顶之弈无明文 `Power.log` 的特点，专门构建高可靠、抗动画延迟的视觉-动作闭环状态机，严守备战回合时间预算：

### 8.1 备战回合（约 28~30 秒）实时延迟预算分配

| 备战时间窗口 | 执行动作 | 单步耗时指标 | 累计预算 |
| :--- | :--- | :--- | :--- |
| **`T = 0.0s ~ 1.5s`** | 回合切换稳定检测、自动走位拾取场内战利品法球、海克斯/锻造器模态框识别 | `< 150ms` / 帧 | `1.5s` |
| **`T = 1.5s ~ 19.5s`** | `Entity Transformer` 循环执行宏观操作（D 牌、买牌、卖牌、升人口、合装，约 15~30 步） | 视觉 `<15ms` + 推理 `<25ms` + 点击回读 `<180ms` | `18.0s` |
| **`T = 19.5s ~ 21.0s`** | **终盘自动侦察宏（`Auto-Scout`）**：按切屏快捷键轮切 7 家对手棋盘并极速截屏解析最新站位 | `~90ms` / 家 × 7 | `1.5s` |
| **`T = 21.0s ~ 21.3s`** | **`tft-search` 在线 CRN 推演**：在本地跑 ~8,000~20,000 场真值战斗锁定针对 3 家候选对手的最优站位 | `< 200ms` | `0.3s` |
| **`T = 21.3s ~ 26.5s`** | 执行最终站位交换拖拽序列（通常 2~6 次棋子交换）并视觉回读确认落格 | `~400ms` / 拖拽 | `5.2s` |
| **`T = 26.5s ~ 30.0s`** | 安全冗余缓冲窗口（应对偶发极限换边或客户端卡顿重试） | — | `3.5s` |

### 8.2 极速定锚感知与闭环动作确认状态机（Closed-Loop GUI FSM）

1. **DXGI 零闪烁定锚解析**：固定测试客户端为无边框 `1920×1080` 标准分辨率，通过 Windows DXGI Desktop Duplication API 获取 GPU 帧缓冲（`<5ms`）。对商店 5 张卡槽、金币/血量/等级 ROI、右侧羁绊栏、左侧玩家血条列表采用像素级定锚裁剪 + 极轻量 ONNX 图标分类网络与数字模板匹配（全图单帧解析总耗时 `<15ms`）；海克斯文字与异常弹窗采用轻量本地 OCR 识别。
2. **操作后视觉回读确认（Post-Action Readback Verification）**：
   **严禁“盲点一串鼠标宏不看结果”**！每一个 GUI 原语（例如 `ClickShopSlot(2)` 或 `DragEquip(ItemSlot_0 -> Hex_24)`）执行后，状态机在 `50ms ~ 150ms` 窗口内持续回读目标 ROI：
   - 买牌后必须观测到该商店卡槽变为空槽且金币扣除、备战席/棋盘星级增加；
   - 拖拽换位/穿装备后必须观测到源槽腾空或目标棋子头顶装备图标更新；
   - 若因升级特效遮挡或帧率波动导致操作被吞，自动触发退避重试（最多 2 次）并刷新观测再送入策略网络下一步决策，保证内部状态与客户端画面 **100% 强一致**。
3. **选秀圆环走位反射控制器（`Carousel Reflex Controller`）**：
   选秀回合由 `Entity Transformer` 对圆环上的“散件 + 弈子”组合输出期望价值排序；控制器通过视觉实时跟踪小小英雄坐标与目标旋转棋子的角速度 $\omega$，计算圆环切线提前拦截点高频点击右键移动；若第一顺位目标被他人抢先触碰消失，`<50ms` 内立即无缝切换至次优顺位目标。

---

## 9. `AutoTFT` 自主研发与双环数据飞轮（对标 `AutoTavern` + `G1–G5` 门禁）

彻底告别纯人肉手抄补丁与肉眼看录像校准的手工作坊模式，建立由 **6 个专职研发 Agent + 强类型研发记忆库（`Typed Research Memory`）+ 五道强制门禁** 驱动的工业级进化闭环：

### 9.1 六大专职研发 Agent 角色分工

1. **`Research Lead`（主研调度 Agent）**：汇总每轮天梯测试分段曲线、`TFTBench` 分类得分与 `G5` 偏差报告，识别当前最大短板（是某几个新英雄模拟失真、后期转阵亏损还是防刺客对位失误），签发下一轮迭代工单。
2. **`Environment Agent`（模拟器构建与热修 Agent）**：运行 `cdragon-sync` 同步补丁数据，阅读 `G5` 偏差战报定位不一致的英雄技能或装备交互，编写/修复 `champions.json`、`AbilityStep` 字节码或 `tft-hooks` 并补齐确定性单元测试。
3. **`Opponent Agent`（拟真对手池校准 Agent）**：聚类分析实战 `Auto-Scout` 采集到的全部人类对手轨迹，统计天梯真实主流阵容登场率、各阶段平均面板战力曲线、D 牌启动回合与站位习惯，更新联赛训练中的 **现实校准对手库（Reality-Calibrated Opponents）**。
4. **`Training Agent`（训练配方与课程 Agent）**：调度 `autotft_rl` 的 PPO 超参、稠密奖励退火比例、联赛对手采样配比，以及针对实战高悔恨败局（High-Regret Turns）的离线反事实分支重采样。
5. **`Audit Agent`（评测与基准守门员）**：维护并扩充 **`TFTBench`（1,000 道标准战术考题，涵盖：胜率预测、最优站位对位、3-2/4-2 D牌或拉人口抉择、海克斯三选一、散件合成路由 5 大维度）**，独立执行 `G1–G5` 准出审计。
6. **`Deployment Agent`（GUI 桥接与值守 Agent）**：监控测试环境客户端运行健康度，维护 UI 锚点模板更新、异常弹窗恢复与实战日志结构化归档。

### 9.2 五道硬核验证门禁（`G1–G5` Verification Gates）

任何模拟器代码修改、JSON 数据更新或新训练出的策略模型（`TFT-Ak`）在合入主干并上场实测前，必须依次通过以下五道自动化硬门禁，防止“垃圾进、垃圾出”导致飞轮退化：

| 门禁编号 | 门禁名称 | 强制自动化通过标准 |
| :--- | :--- | :--- |
| **`G1`** | **Build & Determinism Gate** | `cargo test --release` 全量单测 100% 通过；跨线程同种子推演哈希 100% 一致；10 万场随机压力测试零 `BudgetExceeded` 死循环崩溃。 |
| **`G2`** | **Contract & Mask Gate** | 校验 `tft-macro-env`、`Entity Transformer` 权重输入 Schema 与 `autotft_bridge` 视觉编码器的特征维度、装备/英雄 ID 映射表及合法动作掩码 100% 版本锁死对齐。 |
| **`G3`** | **Fair Comparison Gate** | 新旧策略模型必须在**完全冻结的同一版本模拟器与同一拟真对手池**下跑满 `>= 2,000` 局对照赛，期望高分段 LP 收益显著优于上一代基线（$p < 0.05$）。 |
| **`G4`** | **Delivery & `TFTBench` Gate** | 在完全隔离的未见随机种子集及 `TFTBench` 1,000 道战术考题上总准确率不低于基线且单步 CPU/GPU 推理延迟严格 `< 30ms`。 |
| **`G5`** | **Reality Alignment Gate** | **双环飞轮核心**：抽取实战采集的真实战斗双方开战帧构造 `matchup.json`，在 Rust 引擎重放 `1,000` 个随机种子生成胜负与残血分布；核验客户端真实战果落在模拟分布置信区间内的一致率与首次开大时间偏差达标。凡触发显著偏离（Out-of-Distribution）的弈子/装备组合自动挂起生成 Bug 修复单（同时捕获我方手录误差与现网官方暗改 Bug）。 |

---

## 10. 物理工作假设与 `G5` 自动化对时校准开关表

为严格区分“官方补丁已明文钉死的规则”与“尚未公开源码细节的工作假设”，以下 9 项统一在 `SimConfig` 中暴露为可切换配置，由 `G5` 实战视觉战报对比管线自动寻优锁死（彻底替代纯人工肉眼逐帧数录像）：

| 配置开关 / 工作假设 | v3.0 默认工作值 | 备选策略与 `G5` 自动化实战校准方法 |
| :--- | :--- | :--- |
| `dt` 逻辑推进步长 | `1.0 / 30.0` 秒 | 对比 `60Hz` 检验帧敏感度，以 `G5` 实战批量战斗时长与胜率分布对数似然最高者为准。 |
| `hitbox_tile_switch_progress` | `0.50` (迈步过半切受击格) | 备选 `0.0`（首帧切）或 `1.0`（落脚切）；用远程打迎面走来近战的第一发弹道出手时间戳自动拟合锁死。 |
| `stat_amp_scope` (19.1 大帽/杀人剑) | `TotalIncludingBase` | 备选 `BonusOnly`；客户端穿戴单件大帽/死亡之刃直接 OCR 核对英雄详情面板数字一键锁死。 |
| `range_metric` (射程几何) | `EuclideanCircle` (圆心距离表) | 备选 `HexSteps`；采集底角 3/4 格远程对斜向边界格敌人的原地开火或迈步帧自动核定。 |
| 普攻缩放与满蓝抢招细节 | 当帧缩放；后摇秒断、前摇砍完；出手回蓝 | 通过羊刀叠层战斗录像的蓝条跳变与首次开大帧分布自动拟合误差最小策略。 |
| `enable_mana_banking` | `true` (主动回蓝单次溢出锁后补发) | 自动采集青龙刀法系主 C 在法力锁结束瞬间、下一刀出手前的起始蓝条像素比例核定。 |
| `vuln_mode` (易损乘区) | 独立乘子 `(1 + 易损) * Π(1 - 减伤)` | 备选归入增伤同层加算；对含易损与高减伤前排的对局残血误差做回归对比核定。 |
| `true_takes_vulnerable` (真伤是否吃易损) | 默认 `true`（跳过抗性/减伤后仍走 `vuln_mode`） | 备选 `false`（此时真伤 $D_{\text{post}} = D_{\text{pre}}$）；由纯真伤主 C 配合易损词条的实战击杀耗时自动核定。 |
| `DamageFlags` 边缘交互矩阵 | 表驱动布尔位配置 | 批量核验技能直出真伤/独立装备特效是否吃增伤、末语首击当次是否享破甲、晕眩期蓝锁走表。 |

---

## 11. 螺旋演进实施里程碑 (M1–M5) 与准出验收 Checklist

摒弃“全部手录完美才开始做环境与 AI”的慢速串行瀑布流，改为 **物理底座 $\rightarrow$ 数据与 GUI 闭环 $\rightarrow$ 宏观环境与基准题 $\rightarrow$ 双脑智能体与飞轮冲顶** 的螺旋演进节奏：

### M1：五元零分配战斗内核、双轨位棋盘与算术闭环单测
- [ ] 完成 `tft-board` 编译期 56 格邻接表、连续中心坐标表、圆形射程位掩码表与 `u64` 位图无分配 BFS。
- [ ] 完成 `tft-sim-core` 基于 `FixedVec` 定长连续内存的五元状态机、双轨空间坐标（`reserved_tile` vs `hitbox_tile`）、单位级无状态计数器 RNG 与 `CombatOutcomeSummary` 战果回写结构。
- [ ] 完成 6 层单向属性管线、伤害/分流拦截/护盾队列/无视残盾即时斩杀/回蓝 `banked_mana` 闭环公式。
- [ ] 完成深度优先因果事件栈与四重防环预算，验证超限显式返回 `BudgetExceeded` 错误。
- [ ] **准出验收（过 `G1` 门禁）**：单元测试 100% 覆盖同帧同归于尽、深度合法触发链、强弱破甲过期无缝接管、夜刃清仇恨、17.1 出射程追击、13.22 渐进加时赛，且 `CombatSnapshot::clone()` 全程零堆分配。

### M2：赛季编译器、CDragon 半自动同步、2D 网页回放与 S19 初版全量建表
- [ ] 完成 `tft-schema` 数据表契约校验与 `tft-compiler` 赛季降维编译器。
- [ ] 完成 `tools/cdragon-sync` 补丁骨架/数值提取工具，结合 LLM 研发脚本批量生成 S19（19.1b）初版全量英雄、装备与羁绊 JSON 表（核心高频机制优先标定 `exact`）。
- [ ] 完成 `tools/web-replay` 单页 HTML 六边形双轨逐帧可视化回放画板。
- [ ] **准出验收**：S19 全量阵容 `matchup.json` 可一键编译推演并在网页画板逐帧检视；`tft-py` 暴露 `simulate_batch` 单机多核吞吐达标 `>= 100,000` 场/秒。

### M3：自动化测试环境 GUI 感知-执行桥与 `G5` 自动实战对时校准
- [ ] 完成 `python/autotft_bridge`：DXGI `<5ms` 截屏、1080p 定锚商店/棋盘/金币/海克斯视觉解析器、`Auto-Scout` 7 家切屏侦察宏、带视觉回读确认的闭环键鼠 FSM 及选秀圆环走位控制器。
- [ ] 挂载轻量启发式规则基线 Bot 在测试环境自主跑通完整 8 人对局，实现零卡死连续完赛并自动采集实战结构化轨迹与战斗开战/结算真值库。
- [ ] 启动 **`G5` 实战偏差检测管线**，自动批量对比实战结果与模拟器千次种子分布，锁死第 10 节全部 9 项 `SimConfig` 工作假设开关并修复初版 JSON 偏差，使 S19 全表通过 `fidelity = "exact"` 审计。
- [ ] **准出验收（过 `G5` 门禁）**：GUI 桥连续自动完赛 50 局零状态错位崩溃；实战战斗胜负与模拟器置信区间吻合率、首次开大时间戳一致性达标。

### M4：全 Rust 8 人宏观环境 (`tft-macro-env`)、在线搜索器 (`tft-search`) 与 `TFTBench`
- [ ] 完成 `crates/tft-macro-env`：共享卡池、S19 可解锁弈子任务链、全量经济/规则型海克斯钩子、**官方对战匹配轮转排除池追踪**、100% 精确合法动作掩码与零拷贝 `VecMacroEnv` 张量输出。
- [ ] 完成 `crates/tft-search`：基于共同随机数（CRN）针对下一轮 `~3` 家候选对手的 `<200ms` 极速在线站位与装备微调求解器。
- [ ] 构建 **`TFTBench` 1,000 道标准战术评测题库**（涵盖战力预测、对位博弈、经济 D 牌抉择、海克斯选择、合装路由）并打通 `G1–G4` 自动化门禁流水线。
- [ ] **准出验收（过 `G2` 门禁）**：`VecMacroEnv` 观测张量与 `autotft_bridge` 线上视觉编码通过契约一致性校验；单靠启发式宏观策略 + `tft-search` 在线对位即可在测试服显著提升残局吃分率。

### M5：双脑智能体联赛训练、数据飞轮闭环迭代与冲击服务器前十
- [ ] 完成 `python/autotft_rl`：属性条件化 `Entity Transformer`（`~75 Tokens`，`<30ms` 推理）+ 双步自回归参数化动作头 + 高分段非对称 LP / CVaR 奖励塑形。
- [ ] 用测试环境采集的高水平轨迹完成行为克隆（BC）冷启动与初始拟真对手池建模，启动 AlphaStar 式种群联赛 PPO 训练，交付初代模型 `TFT-A1`。
- [ ] 启动 **`AutoTFT` 全自动数据飞轮（`TFT-A1 -> TFT-An` 持续迭代）**：GUI 实战上分 $\rightarrow$ 自动回流新分段同行对手分布与高悔恨败局 $\rightarrow$ `Environment / Opponent / Training Agent` 协同修补环境偏差、更新对手池与反事实采样精调 $\rightarrow$ 过 `G1–G5` 五道门禁准出上线；接入 14 天新补丁 `cdragon-sync` 差分热迁移。
- [ ] **最终准出验收**：智能体在自动化测试排位环境中实现全自主感知、运营、侦察、在线对位与选秀闭环，在 `TFTBench` 上准确率 `>= 90%`，并在排位赛积分榜稳定达到**服务器前十名（Top 10 Challenger）**水平。

---

## 12. 官方机制出处与前沿 AI 架构参考依据

- **云顶之弈官方机制补丁依据**：
  - [13.22 云顶之弈更新公告（30秒渐进式加时赛重做）](https://lol.qq.com/gicp/news/662/37038302.html)
  - [15.1 云顶之弈更新公告（职业回蓝与等距索敌权重）](https://lol.qq.com/gicp/news/662/37065941.html)
  - [15.4 云顶之弈更新公告（远程先索敌近战后移动、战士阶段成长攻速）](https://lol.qq.com/gicp/news/662/37068340.html)
  - [16.1 官方更新公告（刺客职业回归与非当前目标 15% 减伤）](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-16-1/)
  - [17.1 云顶之弈更新公告（目标出射程先找射程内敌人再至多追 1 格）](https://lol.qq.com/gicp/news/662/37082726.html)
  - [18.1 官方更新公告（受控恢复后不再重新选择目标）](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-18-1/)
  - [18.7 官方更新公告（Banked Mana 暂存法力不跨战斗残留）](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-18-7/)
  - [19.1 云顶之弈更新公告（大帽/死亡之刃全来源加成放大、冕卫、枯萎珠宝 0.5s ICD）](https://lol.qq.com/news/detail.shtml?docid=6323774165689066645)
  - [LoL Wiki - Shield（多护盾最快到期优先消耗与全能吸血交互）](https://leagueoflegends.fandom.com/wiki/Shield)
- **自走棋与卡牌博弈 AI 核心架构文献**：
  - **AutoTavern / TavernGym / TavernAgent**：Changlian Ma, Limin Wang (Nanjing University & Shanghai AI Lab), *"Build, Don't Play: Self-Improving LLM Research Agents Develop a Hearthstone Battlegrounds AI That Rivals Top Players"*, `arXiv:2610.33845` (2026) & [MCG-NJU/AutoTavern](https://github.com/MCG-NJU/AutoTavern)（8 人自走棋 Rust 确定性模拟器、`~15,000 MMR` 超越前十实战闭环、Entity Transformer、`Typed Research Memory` 与 `G1–G5` 验证门禁范式）
  - **CardsFormer**：*"Cardsformer: Grounding Language to Learn a Generalizable Policy in Hearthstone"*, ECAI 2023（跨补丁新卡属性与语义条件化特征泛化架构）
  - **AlphaStar 种群联赛训练**：Vinyals et al., *"Grandmaster level in StarCraft II using multi-agent reinforcement learning"*, Nature 2019（Main Agent + Exploiter + 人类模仿先验防自博弈生态坍缩）
- **开源工程与数据提取工具参考（仅参考数据结构与审计方法，不整仓 Fork）**：
  - [CommunityDragon/CDTB](https://github.com/CommunityDragon/CDTB) 与 [Hextechdocs 技能公式树解析](https://hextechdocs.dev/resolving-variables-in-spell-textsa/)
  - [LeagueSandbox/GameServer](https://github.com/LeagueSandbox/GameServer)
  - [MielPopsssssss/TFT_GOAT](https://github.com/MielPopsssssss/TFT_GOAT) 与 [silverlight6/TFTMuZeroAgent](https://github.com/silverlight6/TFTMuZeroAgent)
