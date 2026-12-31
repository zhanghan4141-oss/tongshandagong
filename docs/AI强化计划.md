# 通山打拱 AI 强化总计划

> 版本 v1 · 2026-12-29
> 范围：`js/ai.js`（知识）、`js/mc.js`（搜索）、新增 `js/infer.js` / `js/solver.js` / `js/ai-pool.js`、`ml/`（数据、评估、学习）、`server.js`（线上接入）
> 前提：已确认六条 ML 路线（DQN、BC、CPU/GPU 蒸馏 MLP、Transformer、全信息价值网）在本机算力下全部失败；现状 AI = 公平/神级启发式 + PIMC（16/32 样本）。
> 原则：**评测先行、搜索提纯、信息保真、知识驱动、数据校准、学习只做组件**。

---

## 1. 目标与成功标准

### 1.1 终极目标

在真实对局中，AI 对“最强人类玩家”（由用户指定 1–3 名长期强玩家）在统计上显著占优，且盲评中不存在系统性“傻点”。

**最低验收锚定用户本人**：AI 先打赢用户（用户是最强玩家之一，也是数据、盲评与对抗赛的直接来源）；在此之上“越强越好”，逐步逼近/超过更强玩家。

> 不完全信息 2v2 牌类没有可求解的博弈论最优；用“统计显著占优 + 盲评共识”逼近“人类最优水平”。

### 1.2 水平等级与判定

| 等级 | 定义 | 判定方法 |
|---|---|---|
| L0 现状 | 线上当前版本：MC(16/32 样本)+启发式，冻结为基线 B0 | 所有对比的基准 |
| L1 自测显著 | 对 B0 配对自对弈胜率 ≥ 58%（95%CI 下界 > 50%）且净番 ≥ +0.5/座 | `tests/ai-eval.js --full` |
| L2 人类基准 | 真人基准集上 AI 后悔度 < 强人类平均；A/B 盲评“不差于强玩家”≥ 70% | `ml/human-bench.js` + 用户盲评 |
| L3 打赢用户→最强 | 先对用户本人实打 ≥ 50 局（人机混合房/对抗赛）：AI 一方净番为正且胜率 > 55%；再延展到最强玩家，逐步“越强越好” | 对局记录统计 + 用户评审 |

**注意：L1 只是研发回归门槛，不是水平证明。真正的验收是 L2/L3。**

### 1.3 指标定义

- **番差（perSeat）**：`TS.settleRound(G).perSeat[seat]`，队内同号。
- **配对对局**：同一发牌种子打两局并交换庄/农角色（A 队 vs B 队）；报告 A 队每座平均净番 Δ、胜率 W、95% bootstrap CI、分角色（庄/农）拆解。
- **真人决策基准**：每条真人决策 h（局面 s，法候选集 C，人类选择 `c_h`），用冻结的强 Oracle（当前最佳 AI、高预算）算 `V(c)`；人类后悔度 `regret_h = max_c V(c) − V(c_h)`；AI 后悔度 `regret_AI = max_c V(c) − V(c_AI)`。指标：平均 regret（越低越好）、AI 优于人类的决策比例。
- **一致率（参考）**：只统计 human 与 AI 分歧且 `|ΔV| > ε` 的决策，避免大量等价手稀释。
- **盲评偏好率**：A/B 匿名对比两组出牌，用户/强玩家选优（含“相当”）。
- **时延**：线上决策 p50 / p95；离线评估每小时局数。

---

## 2. 现状诊断（计划依据）

| # | 问题 | 位置 | 影响 | 对应阶段 |
|---|---|---|---|---|
| 1 | 评测循环：只和自身启发式比；线上 `data/plays.jsonl` 为空 | `tests/*-bench.js` | 不知道对真人水平；改动盲改 | E0 / E4 |
| 2 | rollout 用 god 启发式：确定化后 `hasFullInfo=true`，**所有座全知** | `js/mc.js` `rollout()` | 策略融合、对手不真实 | E2 |
| 3 | 确定性化均匀随机：只按手数分配，不用任何行为信息 | `js/mc.js` `sampleHidden()` | 读牌为零，世界分布失真 | E1 / E5 |
| 4 | fair 模式泄露对家：`TS.teamOf` 不看 `G.revealed` | `js/ai.js` + `js/engine.js` | 不公平信息泄露、评测虚高、策略不保真 | E1 |
| 5 | 候选：五十K 只取 `byRank[r][0]` 不能凑同花；topK 按打分截断 | `js/ai.js` `genCandidates` / `js/mc.js` `buildCands` | 强牌型被系统性错过；关键炸弹在搜索前被截掉 | E1 / E2 |
| 6 | 无残局精确求解，全靠随机 rollout | `js/mc.js` | 残局（最需要精算处）最不准 | E2 |
| 7 | 搜索同步跑在 Node 主线程；真人每出一手还额外跑一次 `aiAlt` MC | `server.js` `serverAiChoose` / play 处理 | 卡所有房间、时延大、超时 | E2 / E4 / E6 |
| 8 | 启发式知识面窄：炸弹经济性、配合/信号、领出规划、算番/抓分 | `js/ai.js` | 搜索天花板低 | E3 |
| 9 | 无公开过牌历史：`G.played` 只记出牌，不记谁在什么牌面前过牌 | `js/engine.js` | 推断（粒子加权）无数据可用 | E1 |
| 10 | 难度 fair/god 只是样本数差异（16 vs 32） | `server.js` | 难度分档名不副实 | E6 |
| 11 | ML 全路线失败（一致性封顶 ~40%、全信息价值网 R²=−0.52） | `ml/` | 不能寄望端到端学习 | 总原则 / E5 |
| 12 | 明独（hard）无专项评测 | `tests/` | 1v3 模式水平未知 | E0 / E3 |

**关键认识**：搜索的上限 = rollout 策略的质量。样本数再翻倍也救不了启发式的系统性错误（8 vs 32 样本一致率仅 76.5%，模型离该天花板都还远）。所以顺序必须是：评测 → 保真 → 搜索（残局精确 / rollout 保真）→ 知识 → 数据校准。

---

## 3. 技术路线总原则

1. **强不完全信息牌类程序 = 推理（读牌/信念）+ 搜索（PIMC + 精确残局）+ 知识（牌理）+ 人类数据校准**。这与桥牌强程序（WBridge5/Jack 的 PIMC + 双明手残局 + 推断）同源，是当前环境可落地的“最优一类方法”。
2. **不做端到端 RL / 单步 Q 回归**（已证伪于本机预算）；学习只在 E5 作为搜索组件出现，且有硬门槛。
3. **每个改动**：固定种子可复现 → `eval:ai:quick` 方向检查 → 过门槛 → 才合入。坏改动 5 分钟内能发现。
4. **每条知识**：假设 → 场景单测 → 对照评测 → 保留/回退，不以“看起来有道理”合入。
5. **信息保真**：AI 在公平模式下只能用规则允许公开的信息；任何泄露都算 bug。

---

## 4. 目标架构与文件地图

```
                 ┌────────────── server.js（房间 / 异步 AI 服务）──────────────┐
                 │  js/ai-pool.js  →  worker_threads 池  js/ai-worker.js       │
                 └───────────────────────────┬─────────────────────────────────┘
                                             ▼
   ┌──────── 决策入口 MC.mcChoose / mcValues（js/mc.js）──────────────────────┐
   │ 1. 候选生成    js/ai.js genCandidates（全牌型，含同花五十K按花色）          │
   │ 2. 候选筛选    curateCandidates：多样性保留 + 打分排序，不丢关键类型        │
   │ 3. 确定性化    js/infer.js sampleWorlds(G, seat, k)  （硬约束 + 行为加权）  │
   │ 4. 求解        进入残局阈值 → js/solver.js 精确 αβ（TT/迭代加深/节点预算）  │
   │                否则 → rollout 到终局（rollout 策略 = fair-in-world）         │
   │ 5. 聚合        common random numbers + 选择性分配（sequential halving/UCB）│
   └────────────────────────────────────────────────────────────────────────────┘
        ▲ 知识层 js/ai.js（启发式/拆牌/记牌威胁/算番/配合信号）
   数据层：data/plays-v2.jsonl、data/bench/positions-v1*.jsonl、data/labels/、data/human/
   评测层：tests/ai-eval.js、ml/metrics.js、ml/human-bench.js、
           tools/ab-review.js、tools/explain-play.js、tools/label-spots.js
   学习层（E5，条件触发）：ml/*.py（PyTorch GPU）→ 小权重导出 → JS 推理（≤1ms）
```

| 文件 | 动作 | 职责 | 阶段 |
|---|---|---|---|
| `js/engine.js` | 改 | 新增公开行为历史 `G.hist`（出牌 + 过牌）；不动规则 | E1 |
| `js/infer.js` | 新 | 世界采样：硬约束 + 行为似然粒子加权 | E1 / E5 |
| `js/solver.js` | 新 | 残局精确求解（αβ + TT + 迭代加深 + 预算） | E2 |
| `js/mc.js` | 重构 | rollout 模式、候选扩展、选择性采样、solver 接入、诊断输出 | E1 / E2 |
| `js/ai.js` | 改 | 公平可见性 `knownMates`、炸弹经济、配合、领出规划、威胁/算番 | E1 / E3 |
| `js/ai-pool.js` / `js/ai-worker.js` | 新 | worker_threads 线程池，异步 `mcValues` | E2 / E6 |
| `server.js` | 改 | 异步 AI；移除热路径 `aiAlt`；playlog v2；难度分档映射 | E2 / E4 / E6 |
| `js/ai-config.js` | 新 | AI 版本/难度配置表 | E6 |
| `ml/playlog.js` | 改 v2 | 局级全量记录（含初始手牌、完整 hist、结算） | E4 |
| `ml/metrics.js` | 新 | 配对 Δ / 胜率 / CI / regret / agreement | E0 |
| `tests/ai-eval.js` | 新 | 配对自对弈评估器（多 worker、可配置策略、写 eval-log） | E0 |
| `tests/mc.test.js` / `tests/solver.test.js` / `tests/infer.test.js` / `tests/cands.test.js` / `tests/fair-info.test.js` / `tests/knowledge.test.js` | 新 | 各层单测 | E0–E3 |
| `data/bench/positions-v1.jsonl` + `-holdout.jsonl` | 新 | 固定局面基准（300 + 100） | E0 |
| `data/bench/spots-v1.jsonl` | 新 | 知识场景测试（用户标注） | E3 / E4 |
| `tools/explain-play.js` / `tools/ab-review.js` / `tools/label-spots.js` | 新 | 复盘定位 / 盲评 / 标注 | E4 |
| `ml/recompute-alt.js` / `ml/human-bench.js` | 新 | 离线 alt 计算 / 真人基准 | E4 |
| `ml/analyze-plays.js` | 改 | 真实对局分歧汇总报告 | E4 |
| `docs/ai-experiments.md` | 新 | 每次实验假设、设置、结果、结论 | 全程 |
| `docs/AI强化计划.md` | 新 | 本文档 | — |

---

## 5. 分阶段详细计划

### 阶段 0：评测地基（预计 2–3 工作日）

**目标**：让每次改动都能用同一把尺子量；冻结基线。

任务：

- **T0.1 冻结基线 B0**：当前线上行为固化为可调用配置 `{version:'b0', samples:16, topK:8, rollout:'god'}`；`tests/ai-eval.js --policyA/--policyB` 可指定任意版本/配置组合。
- **T0.2 `tests/ai-eval.js`**：
  - 配对对局（同种子双局换边），参数 `--sets N --jobs J --policyA ... --policyB ... --mode 2v2|hard`；
  - 并行（本机 10 物理核，默认 8 workers），`--quick`（约 40–60 配对局）与 `--full`（≥ 200 配对局）；
  - 输出 Δ番/座、胜率、bootstrap CI、分角色拆解、平均局长、时延；结果追加写 `ml/eval-log.jsonl`；
  - 同种子同结果（确定性），供回归。
- **T0.3 固定局面基准集**：`data/bench/positions-v1.jsonl`（300 条）+ `positions-v1-holdout.jsonl`（100 条，防过拟合）。来源：随机发牌 + 随机/启发式推进到不同 `playNo`（覆盖开局/中局/残局）。每条含完整 G 快照（供 oracle）、公平视角、候选枚举、meta。
- **T0.4 `ml/metrics.js`**：配对 Δ/胜率/CI、regret、agreement、bootstrap。
- **T0.5 scripts**：`package.json` 加 `eval:ai`、`eval:ai:quick`、`test:ai`（新增测试接入 `npm test`）。

**产出**：`tests/ai-eval.js`、`ml/metrics.js`、`data/bench/*`、脚本。
**验收**：`npm run eval:ai:quick` 3 分钟内跑完；同种子两次结果完全一致；能输出带 CI 的报告。

---

### 阶段 1：正确性、信息保真、候选完备（预计 3–4 工作日）

**目标**：消除信息泄露与候选缺陷；定义“公平视角”；记录公开历史供推断使用。

任务：

- **T1.1 公开行为历史 `G.hist`**：`doPlay` 追加 `{seat, cards:[ids], play:{type,val,top,fan,sz}, lead}`；`handlePass` 追加 `{seat, pass:true, onPlay: lastPlay 摘要}`。`cloneG` 同步；对客户端公开（若包体敏感，改成紧凑数组）。`tests/engine.test.js` 补覆盖。
- **T1.2 公平可见性 `knownMates(G, seat)`**：
  - hard 模式：`hardSeat` 公开，队伍 = hardSeat vs 其余；
  - 2v2 且 `G.revealed`：可用 `teamOf`；
  - 2v2 未 revealed：`seat==partner` 知道自己是对家（持有 called 牌）；`seat==landlord` 知道自己庄家、对家是三家之一；其余座位知道自己不是庄家、对家是除庄家与自己外两人之一；
  - fair 启发式只用 `knownMates`，不再直接调 `teamOf`；god/全信息评估/rollout 显式 `fullInfo:true` 才可用 `teamOf`；
  - `tests/fair-info.test.js`：未 revealed 时对隐藏对家身份做置换测试（交换两家手牌后 fair 决策不变，除自己被自己手牌决定的情形）。
- **T1.3 候选生成补全**：
  - 五十K 按花色选牌，同花（3 张同花）优先并标记 `tonghua`；
  - `tests/cands.test.js`：写测试用暴力枚举（按牌型枚举全部合法出法），随机抽样验证 `genCandidates` 覆盖 单/对/三、五十K（同花/非同花）、五十K笼、seqPair、飞机、同点炸、滚笼/连炸、王炸，无遗漏；
  - 新 `curateCandidates(cands, hand, fair, K)`（替代 `buildCands` 的打分截断）：**分类型/尺寸各保留若干 + 打分排序融合 + 强制保留：fair 首选、过牌项、炸弹类（保留最便宜的几个）、所有一手走完、所有同花五十K**；测试断言“不因截断丢失炸弹/同花五十K/whole-hand”。
- **T1.4 确定性化硬约束与测试**：`sampleHidden` 保持均匀先验，但补测试：各座手数正确、牌不重不漏、隐藏池不含自己手牌与已出牌；未 revealed 时 called 牌必在隐藏池（除非自己持有/已出）。这是 E1 加权采样的地基。
- **T1.5 回归**：`npm test` + `eval:ai:quick`（B0 vs E1 期望持平或略升；fair 泄露修复后公平数字可能略降属正常，记录在案）。

**产出**：`js/engine.js`（hist）、`js/infer.js`（采样）、`js/ai.js`（可见性）、`js/mc.js`（候选）、测试。
**验收**：新测试全绿；置换测试通过；候选完备性通过；`eval:ai:quick` 可复现。

---

### 阶段 2：搜索内核升级（预计 7–10 工作日，核心）

**目标**：把“随机 rollout 到终局的 PIMC”升级为“现实 rollout + 残局精确 + 选择性采样 + 异步多核”。

任务：

- **T2.0 验证 spike（半天，先做再铺）**：在 `data/bench/positions-v1` 上做两个廉价对照——(a) `rollout=god` vs `rollout=fair-in-world` 的根选择一致度与配对分；(b) 最小残局 αβ 对暴力 minimax 的数值一致性。**任一不显著占优即调整 E2 投入方向，不闷头铺满。** 结论写入 `docs/ai-experiments.md`。
- **T2.1 rollout 保真（`rolloutMode`）**：
  - `god`：现状（基线）；
  - `fair-in-world`：在世界 Gd 内，轮到座 s 时只用 s 自己手牌 + 公开信息（`G.hist`、played、手数、revealed 状态）做公平决策（不偷看别家手牌）→ 真实的对手/队友模型，去掉策略融合；
  - `strong-fair`：E3 升级后的公平启发式。
  - 在 positions-v1 上对比三种模式（根选择与高预算 oracle 一致度、配对分），选默认；`--rollout` 可配。
- **T2.2 残局精确求解器 `js/solver.js`**：
  - 输入全信息确定化世界，输出队伍视角精确 minimax 值（终局直接 `settleRound().perSeat`）；
  - 两队零和：根队走法取 max，对手取 min（队内共享同一效用）；
  - α-β + PVS + 置换表 + 走法排序 + 迭代加深 + 节点预算（超预算返回“未知”，调用方回退 rollout）；
  - 状态键必须包含所有影响结算的字段：各座手牌多重集（rank/suit/joker 计数）、turn、lastPlay、lastSeat、passes、out/outOrder、caught[4]、trickPoints、revealed、rollcages fan 累计、kings/kingPlayed、hardBombBonus；
  - 触发阈值 `endgameThreshold`（初值：活跃座最大手牌 ≤ 5 或剩余总牌数 ≤ 14，基准调参）与 `solverMaxNodes`；
  - `tests/solver.test.js`：小残局与暴力 minimax 全等；随机残局对 rollout 的偏差统计（solver 作金标准反向检验启发式）。
- **T2.3 搜索主干改造 `js/mc.js`**：
  - `mcValues` 新参数：`rolloutMode`, `solver:{on,maxNodes}`, `samples`, `seed`, `adaptive`, `topK`；
  - 相关采样：同一确定性化世界所有候选共享；进入残局阈值 → solver 精确值，否则 rollout；
  - **选择性分配**（sequential halving / UCB）：先每候选小样本（4），按上界保留一半，多轮加样本，把 16–32 固定样本的预算集中在 top 区分上（`adaptive:false` 可对比现状）；
  - 根候选池用 `curateCandidates`（K 可到 12–24，先小样本再 selective）；
  - `mcChoose` 返回诊断（候选均值/标准误/是否精确求解/节点数），供复盘工具；
  - `tests/mc.test.js`：固定种子确定性；`cloneG` 不污染原 G；非法候选不崩；out/confirming/空手边界；solver+rollout 混合不越界。
- **T2.4 性能工程**：
  - 热路径优化：`sampleHidden` 每次重建 deck → 模块级预计算 deck；轻量 clone；复用 assign；目标 rollout 吞吐 ≥ 2×（`npm run bench:mc` 记录）；
  - `js/ai-pool.js`：worker_threads 池，重活放 worker，主线程 `await`；池大小可配（线上 `min(4, cpus-1)`，本地 8–10）；保留同步入口供测试/回退；
  - `server.js`：`aiPlayTurn` 异步化 + 回合令牌（丢弃过期结果）+ 时延日志；移除真人出牌热路径的同步 `aiAlt` 计算（alt 改离线，见 E4）；
  - 预算：线上每步 p95 ≤ 500ms（VPS 实测）；超预算提前截断返回当前最优（anytime）。
- **T2.5 评估**：B0 vs E2 `eval:ai --full`（≥ 200 配对局）+ positions 基准；solver 命中率/节点成本、rollout 模式对比写入 `docs/ai-experiments.md`。

**产出**：`js/solver.js`、重构后的 `js/mc.js`、`js/ai-pool.js`、`js/ai-worker.js`、server 异步接入、测试与实验记录。
**验收**：测试全绿；solver 与暴力一致；`eval:ai --full` E2 对 B0 达标（≥400 配对局、Δ番/座的 CI 下界 >0）；线上时延 p95 ≤ 500ms；**M2 末用真人对局/盲评做外部现实检查（go/no-go：对真人无起色则重估范围，不一味闷头到 M6）**。未达标先在本阶段内调 rollout/阈值，达标才进 E3。

---

### 阶段 3：知识升级（预计 5–8 工作日，滚动迭代，只做确定有用项）

**目标**：提升启发式与 rollout 策略（搜索天花板），覆盖炸弹、配合、领出、记牌、算番；每条规则有测试 + 评测。

**范围收敛依据**：实测 fair 与 god（全信息 oracle）在这三个“傻”方向的分歧仅 0.3% / 0.0% / 0.0% / 1.5%，即启发式已贴自身天花板，真正的瓶颈在搜索（E2）而非牌理。故本阶段只投入最高确定收益的几项，不铺开全部。

任务：

- **T3.1 手数规划 `planHands(hand, cfg)`**：在现有 `decompose` 上升级：考虑王/百搭、同花五十K 优先、连对/飞机取舍、保留控制牌，输出“最少手数走完”的分解，供领出与启发式评估使用。
- **T3.2 领出规则集**：
  - 领出按 `planHands` 选“清牌代价最小”的一手：不破坏炸弹/大牌控制；优先长组合；次选小单/小对；除非收尾不领控制牌/王；
  - 队友明牌后“喂牌”（送对家顺牌/小单）与“挡牌”（对手下家手数少时顶大）；
  - 评估“回手能力”（还能拿回出牌权的大牌/炸弹数）→ 保证能走完或能压制；
  - 场景测试 ≥ 20 条（手工构造 + 用户标注同类）。
- **T3.3 跟牌规则集**：
  - 队友分支：明牌前基于行为推断的审慎处理（不抢队友小牌、不压队友最后一手）；明牌后按信号；队友快走完时让路/顶对手；
  - 对手分支：最小压制 → “控牌经济”：保留关键大牌/炸弹；对手手数 ≤ N 或即将走完（威胁评估）才动用；“该炸就炸”条件 = 对手要跑 / 我方即将跑 / 炸后能确保收分或翻番收益，否则不炸；
  - 过牌判断由 MC 在含过牌的候选池里决策，启发式只给 rollout 用；
  - 改进 `breakPenalty`：区分“拆炸”与“拆对/三”。
- **T3.4 记牌/威胁模块 `threatOfSeat`**：
  - 未出牌统计（点数/花色/王），估算各家炸弹/王炸存量与可能性、大牌数、最小手数；
  - `poolCanBeat` 升级为基于该估计的“被压/被控”概率；供领出/跟牌与启发式评估（含 rollout）。
- **T3.5 算番与抓分**：
  - 终局分 = 基础×半番 + Δ + 王/炸奖金 + 抓分 0 分翻倍；启发式显式处理保分/抓分/翻倍/被翻（优势时避炸降番、劣势时博番）；
  - 评分口径与 MC 的 `perSeat` 一致。
- **T3.6 明独（hard）专项**：1v3 的领出/跟牌/炸弹策略单独调，基准分开。
- **T3.7 知识回归集**：`data/bench/spots-v1.jsonl`（40–60 个用户/工具标注场景：局面 + 候选 + 期望行为类别）；`tests/knowledge.test.js` 断言命中率。

**产出**：`js/ai.js` 升级、场景单测、`spots-v1.jsonl`、实验记录。
**验收**：`eval:ai` E3 对 E2 ≥ 55%（或 positions 基准根选择显著改善）；30 例盲评“不差于强玩家”≥ 70%；对 B0 无回归。

---

### 阶段 4：人类数据闭环与用户协作（工具 2–3 工作日 + 持续并行）

**目标**：把“真人怎么打、强玩家怎么判断”变成可量化、可用的数据。

任务：

- **T4.1 playlog v2**（`ml/playlog.js` + `server.js`）：
  - 新文件 `data/plays-v2.jsonl`：局头 `{t:'h', gid, seed, mode, cfg, players:[{seat, type:'ai'|'human', aiVersion/level, label}], ...}`；每步 `{t:'a', gid, pn, seat, isHuman, act:{cards|pass}, ...}`；局末 `{t:'e', gid, settle, fen, initialHands:[4 家初始牌], ...}`；
  - **落库初始手牌**（局末才写）与完整 `hist` → 离线可完整重放任意局面、计算任意 AI 版本的 alt；
  - 删除热路径 `aiAlt` 计算。
- **T4.2 离线工具**：
  - `ml/recompute-alt.js`：由日志重放每步，用指定版本/预算计算 top 候选与值；
  - `ml/human-bench.js`：真人基准报告（regret / agreement / 按玩家标签分层）；
  - `tools/explain-play.js --gid G --pn N --seat S`：输出候选表（动作/类型/值/标准误/是否精确求解）、AI 选择与真人选择之差、预算对比（16 vs 64 样本、开/关残局求解）→ 指认“傻点”时立刻定位根因；
  - `ml/analyze-plays.js` 升级：每局分歧点列表、分类统计（领出/跟牌/炸弹/过牌）。
- **T4.3 人机对局登记**：
  - `data/human/sessions.json`：日期、gid 范围、参与者与水平标签、备注；
  - 拉取：`scp www.zhangyuning.xyz:/home/admin/tongshandagong/data/plays-v2.jsonl data/`；
  - VPS 按月滚动 `plays-v2-YYYYMM.jsonl`。
- **T4.4 标注与盲评工具**：
  - `tools/label-spots.js`：导出只含公平视角的待标注场景（自己手牌 + 公开信息 + 候选），用户逐条标 最佳/可接受/明显错误/说不清 → `data/labels/labels-v1.jsonl`；
  - `tools/ab-review.js`：对两版本或 AI vs 人类的分歧局面，输出 20–40 个匿名 A/B 出牌（不给版本名），用户/强玩家盲选；自动算偏好率 → `data/human/reviews.jsonl`。
- **T4.5 数据规范**：只用对局/牌局信息，不收集无关个人信息；玩家用昵称/标签标识。

**验收**：一条命令完成“拉取日志 → 重放 → 基准报告”；累计 ≥ 30 局真人局后出首份《真人基准报告》（regret / 一致率 / 分歧 top 案例 → 下一轮 E3 清单）。

---

### 阶段 5：学习组件（条件触发，5–10 工作日）

**触发条件**：E0–E4 完成，且真人数据达到阈值（≥ 30,000 条真人决策 / ≥ 200 局），且 E1–E3 的启发式+搜索已稳定。

**定位**：学习只做搜索的组件，**绝不替代搜索**：

- **方向 A 人类似然模型**（读牌）：`P(action | 公平视角, 手牌)` 小模型（GBDT / 小 Transformer），真人日志训练 → 供 `infer.js` 粒子加权；验收：加权版对均匀采样的 eval 提升 + 校准 log-loss。
- **方向 B 候选先验/重排器**：学“强人类会选哪个”作先验，用于候选截断或小预算排序；门槛：`human-bench` regret 下降且盲评提升，否则不用。
- **方向 C 搜索蒸馏加速**：先用 E2 强搜索（大样本 + 残局精确）生成 teacher 值，再蒸成小网当 rollout 先验/浅层叶评估，同等时延换更多样本；门槛：同等时延 eval 提升；不达标就放弃（全信息价值网 R²=−0.52 的前车之鉴）。
- **硬性门槛**：JS 可低成本推理（ONNX / 纯 JS 小网 ≤ 1ms）；过 `eval:ai` + `human-bench` 双门槛才上线；实验记录进 `docs/ai-experiments.md`。
- **明确不做**：端到端自对弈 RL、单步 Q 回归。

---

### 阶段 6：部署、监控与难度分档（初始 1–2 工作日 + 持续）

- **T6.1 线上异步化（E2 代码）灰度**：保留开关 `AI_ENGINE=v1|v2` 可回退 B0。
- **T6.2 难度分档重定义**（`js/ai-config.js`）：
  - 入门：fair 启发式（无 MC）；
  - 普通：MC 小预算 fair rollout；
  - 高手：MC 中预算 fair-in-world rollout + 残局；
  - 神级：MC 大预算 + 精确残局 + E3 知识（最强版本）。
- **T6.3 监控**：决策时延 p50/p95（按房/难度）、错误率、`plays-v2` 写入失败告警；线上回放排查“傻”的投诉。
- **T6.4 发布流程**：`npm test && npm run eval:ai` → commit/push → webhook 自动部署 → 验证进程、HTTP 200、时延日志。

---

## 6. 里程碑与排期

| 里程碑 | 内容 | 预计（工作日） | 依赖 | 退出标准 |
|---|---|---|---|---|
| M0 | E0 评测地基 | 2–3 | — | eval:ai 可复现；B0 冻结 |
| M1 | E1 保真与候选 | 3–4 | M0 | 新测试绿；公平泄露修复；候选完备 |
| M2 | E2 搜索内核（含 T2.0 spike） | 7–10 | M1 | E2 vs B0 达标（§7 统计口径）；时延 p95 ≤ 500ms；M2 末真人外部现实检查（go/no-go） |
| M3 | E3 知识升级（收敛版） | 5–8 | M2 | E3 vs E2 ≥ 55%；盲评 ≥ 70% |
| M4 | E4 数据闭环 | 工具 2–3 + 持续 | 并行 | 首份真人基准报告；E3 教训闭环 |
| M5 | E5 学习组件（按需） | 5–10（条件） | 数据阈值 | 双重门槛达标才上线 |
| M6 | L3 验收 | 持续 | M3+M4 | ≥ 50 局对最强玩家净番为正、胜率 > 55%、复盘认可 |

到 M3 约 4–6 周；真人数据积累并行推进 4–8 周。

---

## 7. 验收门槛（每次改动 / 每阶段）

- **单元**：`npm test`、`npm run test:ai` 全绿。
- **快测**：`npm run eval:ai:quick`（约 40–60 配对局，8 workers）对当前主力版本 Δ ≥ −0.2 番且不显著更差（筛掉坏改动）。
- **正式**：`npm run eval:ai:full` ≥ 400 配对局；报告 Δ番/座、胜率、95%CI；**认提升以“Δ番/座的 CI 下界 > 0”为准**（配对局同种子换边强相关，二项胜率 CI 偏窄，不再用 200 局撑 58% 胜率下界）；胜率与角色（庄/农）拆解一并报告。
- **真人基准**：每 10 局新数据跑一次 `ml/human-bench.js`，记录趋势。
- **盲评**：每阶段末 30 例，用户/强玩家结论为准。

---

## 8. 本机与线上资源预算

- **离线（本机）**：Windows 11、10 物理核 / 16 线程、64GB RAM、RTX 4050 Laptop 6GB；Node v24；Python 用 `py`（3.10.11，torch 2.6+cu124 已装；`python` 是 WindowsApps 存根不能用）；评估并行 8–10 workers；GPU 仅 E5 训练用（离线）。
- **线上（VPS）**：Node 主进程 + worker_threads 池（默认 `min(4, cpus-1)`）；每步 p95 ≤ 500ms，超出截断；预算配置表给（入门/普通/高手/神级）。
- **存储**：`data/plays-v2*.jsonl` 按月滚动；`data/bench`、`data/labels`、`data/human` 小文件可入 git，大数据 `.gitignore`。
- **时延估算**：现状 ~130ms/决策（本机 16 样本）；E2 后目标：本机同等预算 ≤ 65ms，或同等时延 2× 样本/残局精确。

---

## 9. 用户协作手册（怎么帮 AI 变强）

1. **真实对局（线上自动记录，价值最高）**
   - 房间正常打（人 + AI 混打、纯人皆可）；E4 上线后所有对局自动记录。
   - 每次打完拉取：`scp www.zhangyuning.xyz:/home/admin/tongshandagong/data/plays-v2.jsonl data/`。
   - 在 `data/human/sessions.json` 登记：日期、gid 范围、参与者与水平标签（标注“最强”玩家）、用了哪些 AI 座位/难度。
2. **对抗赛（最终验收）**：最强玩家与 AI 同房（人机混合 2v2），累计 ≥ 50 局；按 gid 统计净番/胜率。
3. **盲评（每阶段 20–40 例，5–10 分钟）**：`node tools/ab-review.js --n 30`，按提示对 A/B 两手给出选择（可写理由），自动入库。
4. **场景标注（每周 30–50 例，10–15 分钟）**：`node tools/label-spots.js --n 40`，标 最佳 / 可接受 / 错误 / 说不清，用于知识测试与启发式校准。
5. **指认傻点**：提供 gid + 第几手（或截图），我跑 `tools/explain-play.js` 输出该手候选值、搜索路径与预算对比，定位是知识缺失 / 采样噪声 / 搜索预算 / 信息模型问题，再定修复项。
6. **规则校验**：可疑牌型/结算先核对 `js/engine.js` 规则实现，把 UI/规则错误与 AI 错误分开处理。

---

## 10. 风险与回退

| 风险 | 征兆 | 对策 |
|---|---|---|
| PIMC 策略融合上限 | E2 后仍无提升 | rollout 保真 → 残局精度 →（研究）信息集搜索 / 信念校准；必要时加样本与深度 |
| 知识改动过拟合小基准 | 快测涨、正式不涨 | holdout 局面集；≥ 200 局正式才认；盲评 |
| 残局求解慢/爆内存 | 节点预算频繁触顶 | 迭代加深、TT 限制、阈值调参、仅残局内用 |
| 线上 VPS 性能不足 | p95 > 500ms | worker 数/预算按机器自适应；高难档降样本；异步不阻塞其他房 |
| 真人数据太少/偏 | 基准 CI 宽 | 用户协助生成（混打/标注/盲评）；分层报告，不把小样本当结论 |
| 学习组件再现失败 | 指标不过门槛 | 直接放弃该方向，不占线上 |
| 改动破坏线上 | 测试红 / 时延升 | 每次过 `npm test` + 快测；`AI_ENGINE` 开关回退 B0 |

---

## 11. 附录 A：关键算法要点

### A.1 PIMC 流程（现版 vs 新版）

- **现版**：候选（fair + topK8）→ M(16/32) 个均匀确定性化世界 → 每候选 `doPlay` → 全知 god 启发式 rollout 到终局 → 平均 `perSeat` → 取最大（含过牌）。
- **新版**：候选（`curateCandidates`，K 12–24）→ M 个**行为加权**确定性化世界（粒子重采样）→ 每世界：残局阈值内 `solver` 精确值，否则 `fair-in-world` rollout → 选择性分配样本（先小样本再按上界淘汰）→ 取最大并输出诊断。

### A.2 粒子加权（`js/infer.js`，E1 硬约束 → E5 学到的似然）

均匀先验：未见牌池按手数随机分配（已是正确先验，硬约束自动满足：called 牌在池里必归隐藏座某一家）。
加权：对世界 W，`w(W) = Π_{t=1..T} P(a_t | hand_W(actor_t), 公开状态)`，其中 `P` 用 fair-in-world 策略的 softmax（温度可调）近似；按权重系统重采样得到最终世界集。效果：玩家“能压不压/能出不出”的行为会改变谁手里可能有什么牌。

### A.3 选择性采样（sequential halving）

预算 B 次评估，候选 N 个：每轮对存活候选均匀分配预算，按“均值 + c·标准误”上界排序保留前一半，直到剩 1–2 个；残局精确世界不消耗 rollout 预算。相比固定均分，在同一预算下更准确地区分 top 候选（或同精度省一半预算）。

### A.4 残局精确求解（`js/solver.js`）

- 节点：全信息确定化 G；两队零和（根队 max / 对方 min，队内共享效用）。
- 终局：`settleRound(G).perSeat[teamSeat]`。
- α-β + PVS；TT 键 = 手牌多重集 + turn + lastPlay + lastSeat + passes + out + caught[4] + trickPoints + revealed + rollcages fan + kings/kingPlayed + hardBombBonus。
- 走法排序：小牌/组合优先，炸弹/大牌后置，pass 视节点；迭代加深；超节点预算 → 返回“未知”回退 rollout。

### A.5 指标公式

- 配对差：对种子 i 两局（A 队分别坐庄队/农队），Δ_i = A 队每座 `perSeat` 均值；报告 mean(Δ_i) 与 1000 次 bootstrap 的 95%CI。
- 胜率：A 队赢（`settleRound` 的 `winnerSeats` 含 A 队座位）的局数 / 总局数。
- regret：见 §1.3。

---

## 12. 附录 B：研究备选（非承诺）

- 信息集 MCTS（确定性化世界 + 公共信息集树）；
- CFR 风格求解器（仅残局）；
- 对手牌风建模（激进 / 保守）；
- 目标函数风险偏好调整（大番局的方差，重采样/对偶采样）；
- 难度自适应（按人类水平调整仿真强度）。

---

## 13. 执行顺序（立刻可做）

1. **M0**：写 `tests/ai-eval.js` + `ml/metrics.js` + `data/bench/positions-v1*.jsonl`，冻结 B0。
2. **M1**：`G.hist` → `knownMates` 修泄露 → 候选补同花五十K + `curateCandidates` → 测试。
3. **M2**：先跑 T2.0 spike 验证两个赌注 → `fair-in-world` rollout → `js/solver.js` → 选择性采样 → worker 池 + server 异步 → 评测 → 真人现实检查（go/no-go）。
4. **M3**：按 T3.1–T3.7 滚动做知识升级；期间用户开始标注/盲评。
5. **M4**：playlog v2 + 工具链；真人数据持续回流；此后按数据驱动迭代，E5 按门槛决定是否启动。
