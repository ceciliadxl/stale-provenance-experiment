# 实验实现说明（给导师审阅）

本文档说明 **Experiment A: Provenance Representation Capability Evaluation** 的实现方式、所用/未用技术、数据性质，以及如何理解实验结果（包括“看起来失败”的情况）。代码与英文 README 一致；数值结果以运行 `python main.py all` 后 `results/` 下 CSV 为准。

---

## 1. 实验在做什么（一句话）

**不训练联邦学习模型。** 用三段**人工构造但语义完整**的 stale-update 历史（ground truth），分别投影成 FLCSP-style、ORBITCHAIN-style、Proposed 三种 provenance 表示，再用**同一套**七个 tracing 查询检验：每种表示能否无歧义地回答“基于哪版模型、何时变 stale、哪次聚合、下游模型、链上证据”等问题。

测的是 **representation sufficiency（表示是否足够）**，不是 FLCSP/ORBITCHAIN 整系统的性能排名。

---

## 2. 技术栈：用了什么 /  deliberately 没用什么

| 类别 | 本实验使用 | 本实验**未**使用（有意排除） |
| --- | --- | --- |
| 语言 | Python **3.11+**（开发环境 3.12） | — |
| 深度学习 | **无** | PyTorch、TensorFlow、任何 FL 训练框架 |
| 数据 | **无真实数据集**；三段**合成** ground-truth JSON（`data/ground_truth/`） | 医疗/卫星等真实数据 |
| 图与查询 | **NetworkX** `MultiDiGraph` | Neo4j |
| 表格与报告 | **pandas**、CSV、自动 Markdown 报告 | — |
| 链 | **模拟** transaction/block 字段（字符串 ID） | 真实区块链、智能合约 |
| 分布式 | **无** | 多进程、网络通信 |
| 测试 | **pytest**（33 项） | — |
| 可选作图 | **matplotlib**（`query_coverage.png`；`tools/view_graph.py` 另生成图谱 PNG） | — |
| 依赖声明 | `requirements.txt`：`networkx`, `pandas`, `pytest`, `matplotlib` | — |

**结论给导师：** 这是 **provenance 建模 + 查询能力** 的仿真实验，不是“用 PyTorch 在某某数据集上跑 FL 再画 accuracy”。

---

## 3. “数据集”是什么

没有公开 benchmark。数据是 **representation-neutral ground truth**：

- 文件：`data/ground_truth/training_delay.json`、`network_delay.json`、`queue_delay.json`
- 定义代码：`src/scenarios.py`
- 模式：`src/schemas.py` 中的 `GroundTruth` dataclass

三段历史**外部结果相同**（U1 → 聚合 A4 → GM4 → GM5 → GM6），**仅 stale 形成阶段不同**：

| 场景 | stale 阶段 | 原因标签 |
| --- | --- | --- |
| training_delay | during_training | slow_local_training |
| network_delay | during_transmission | network_delay |
| queue_delay | after_acceptance_before_incorporation | aggregation_queue_delay |

时间用 **整数 tick** 模拟，不是真实时间戳。

---

## 4. 方法（implementation 对应代码）

```
Ground Truth（全事实）
    → Projection（三种表示，各丢不同信息）
        → Provenance Graph（NetworkX）
            → Query Engine（Q1–Q7，四态答案）
                → Indistinguishability + Ablation + Metrics
                    → results/*.csv, experiment_report.md
```

| 步骤 | 方法要点 | 代码位置 |
| --- | --- | --- |
| 真值 | 单一真值源；投影不能改历史 | `src/scenarios.py`, `src/schemas.py` |
| FLCSP-style 投影 | 训练 + 聚合 + 全局模型派生链；无生命周期状态/链 | `src/projections/flcsp_projection.py` |
| ORBITCHAIN-style 投影 | Commit→PartialAgg→GlobalAgg→Distribute；时间戳=commit 语义 | `src/projections/orbitchain_projection.py` |
| Proposed 投影 | 生成→提交→接收→接受→纳入 + 每阶段 ModelStateSnapshot + 跨轮 wasDerivedFrom + 事件–交易–区块 | `src/projections/proposed_projection.py` |
| 查询 | 只读图中节点/边/属性；不偷看真值决定状态 | `src/query_engine.py` |
| 答案四态 | DIRECT / INFERRED / AMBIGUOUS / UNAVAILABLE | `src/schemas.py` `QueryStatus` |
| 不可区分 | 规范化 JSON + SHA-256；图同构；查询能否分开两场景 | `src/indistinguishability.py` |
| 消融 A1–A6 | 在 Proposed 上删字段后重跑查询 | `proposed_projection.apply_ablation`, `src/evaluator.py` |
| 入口 | CLI | `main.py` |

论文假设集中在各 `*_projection.py` 顶部的 `ASSUMPTIONS` 列表，并写入 `results/experiment_report.md`。

---

## 5. 七个查询（与论文/trace 目标对齐）

| ID | 问题 |
| --- | --- |
| Q1 | U1 基于哪版全局模型训练？ |
| Q2 | 提交时当前全局模型？ |
| Q3 | 接受时当前全局模型？ |
| Q4 | 哪次聚合纳入 U1？ |
| Q5 | 在哪个生命周期阶段变 stale、原因？ |
| Q6 | U1 的即时/间接下游全局模型？ |
| Q7 | 提交/接受/纳入/聚合的 transaction 与 block 证据？ |

---

## 6. 如何复现（给导师跑一遍）

```bash
cd stale_provenance_experiment
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py all          # 生成 data/generated、results/*
python -m pytest -q         # 应 33 passed
```

主要产出：

- `results/query_results.csv` — 每场景×表示×查询一行  
- `results/query_coverage.csv` — 各表示 DIRECT/INFERRED/AMBIGUOUS/UNAVAILABLE 比例  
- `results/indistinguishable_pairs.csv` — 哪些不同历史在某种表示下不可分  
- `results/ablation_results.csv` — 删字段后查询是否退化  
- `results/experiment_report.md` — 自动报告（含局限说明）

可选看图：`python tools/view_graph.py --draw proposed queue_delay` → `results/graphs/`。

---

## 7. 当前一次完整运行的**摘要结果**（可随复跑更新）

三种表示 × 3 场景 × 7 查询 = 63 次查询：

| 表示 | DIRECT | INFERRED | AMBIGUOUS | UNAVAILABLE | 正确率（相对真值） |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLCSP-style | 9 | 0 | 3 | 9 | ~43% |
| ORBITCHAIN-style | 3 | 12 | 3 | 3 | ~57% |
| Proposed | 21 | 0 | 0 | 0 | 100% |

**不可区分（Q5）：** FLCSP 下 `network_delay` 与 `queue_delay` 投影哈希相同；ORBITCHAIN 下 `training_delay` 与 `network_delay` 相同；Proposed 三场景均可被 Q5 分开。

（精确数字以 CSV 为准。）

---

## 8. 如果实验 “fail” 了，怎么向导师解释

这里 “fail” 通常不是程序崩溃，而是 **hypothesis 或 Proposed 没赢**。分几种情况：

### 8.1 程序/测试 fail

- 运行 `pytest` 或 `main.py all` 报错 → **实现 bug**，需修代码。  
- 测试故意检查：投影是否缺字段、删 ablation 后 Q2/Q6/Q7 是否退化等。

### 8.2 科学上的 “负结果”（**仍然有价值，不是失败**）

本实验设计允许、且预期可能出现：

- 某 baseline 对 Q5 全是 **AMBIGUOUS/UNAVAILABLE** → 说明 **在该抽象下信息不够**，支持 H1/H2。  
- 两场景 **same_projection_hash** → 证明 **不同 stale 原因可映射为同一记录**（表示 insufficiency 的构造性例子）。  
- Proposed 某 ablation 后 Q5 变 AMBIGUOUS → 说明 **该字段对查询是必要的**（支持 H3 的“必要性”论证）。  
- Proposed 若在更多场景上 **不能** 100% DIRECT → 需要改模型或改查询定义，这是正常研究迭代。

**论文表述建议：** 我们评估的是 *query-oriented lifecycle tracing* 下的 **表示充分性**；`UNAVAILABLE` 表示**当前抽象未包含所需信息**，不表示原论文系统永远不能扩展。

### 8.3 若 Proposed 整体不如预期

可能原因（已在 `experiment_report.md` Limitations 中列出）：

- 只有 3 个场景、1 个 update；  
- baseline 是简化抽象，不是完整 FLCSP/ORBITCHAIN；  
- ORBITCHAIN 时间戳语义、FLCSP 是否共享时钟等**建模选择**会改变 INFERRED/AMBIGUOUS 比例。

下一步可以是：加场景、换假设、接真实 trace 日志（仍可不训练）。

### 8.4 与 “advanced 代码” 的关系

导师说的 **advanced** 在此项目中主要指：

1. **写清楚** 上述方法与边界（本文档 + README + 报告）；  
2. **结构清晰** 的模块划分、类型注解、测试、可复现 pipeline；  
3. 可选后续：更多场景、参数化、CI、真实 trace 导入层——**不是**先上 PyTorch。

---

## 9. 与两篇参考工作的关系（实现层面）

- **FLCSP-style：** PROV 式 Entity/Activity/Agent + 训练/聚合/模型派生；**未**实现完整 FLCSP 系统。  
- **ORBITCHAIN-style：** 链上 Commit / PartialAgg / GlobalAgg / Distribute + 交易/区块；**未**实现真实链或卫星 FL。  
- **Proposed：** 在两者之上增加 **lifecycle 事件链 + 各阶段 ModelStateSnapshot + 跨轮 wasDerivedFrom + 事件级链上绑定**。

命名统一为 “*-style representation”，避免声称等于原论文完整复现。

---

## 10. 仓库与文档索引

| 文档 | 用途 |
| --- | --- |
| `README.md` | 英文总览、安装、命令 |
| `docs/IMPLEMENTATION_CN.md` | 本文件（导师审实现） |
| `docs/GITHUB.md` | 推送到 GitHub 的步骤 |
| `results/experiment_report.md` | 自动生成的实验报告 |

---

## 11. 作者可补充给导师的口头说明（30 秒版）

> 我们做的是 stale update **事后溯源**的表示能力实验：用合成生命周期真值，对比 FLCSP 风格、ORBITCHAIN 风格和我们的 lifecycle+state 模型，看七个查询能否 DIRECT 回答。没用 PyTorch 和真实医疗数据，用的是 NetworkX + pandas。若 baseline 答不出或两场景不可分，那就是我们要展示的 **表示不足**；Proposed 全 DIRECT 且 ablation 会掉能力，说明字段有必要性。代码可 `main.py all` 一键复现。
