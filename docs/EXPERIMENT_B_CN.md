# Experiment B 通俗说明

## 它和 Experiment A 有什么不同

Experiment A 先写好一段历史，再测试不同图表示能不能回答 Q1-Q7。

Experiment B 会真正运行一个小型联邦学习过程：PyTorch 在 MNIST 上训练，
HospitalB/C 的模型更新通过 FedAvg 让 global model 前进，HospitalA 的 U1
通过本机 HTTP 发送给 coordinator。程序在训练、传输或聚合队列环节施加
可控干预，使 stale update 在运行过程中产生。

## 为什么 delay 不是“手写答案”

delay 是实验条件，不是答案。程序不会因为场景叫 `training_delay` 就把
答案填成 `during_training`。独立 execution log 会记录六个检查点当时的
global model：training start/end、submission、reception、acceptance 和
incorporation。第一个发生 model version 变化的相邻检查点决定 stale stage。

例如实际记录为：

```text
submission = GM1
reception = GM3
```

程序才会推导为 `during_transmission`。

## 自动记录与评分

同一运行事件被送到两个独立存储：

1. `execution_log.jsonl`：只用于最后建立评分真值；
2. `provenance_events.jsonl`：用于自动建立 proposed graph。

Q1-Q7 只读取 graph。回答完成后才与 execution log 推导出的真值比较。

## 区块链范围

每个关键生命周期事件会产生 transaction 和 block。区块保存 payload hash、
previous block hash 和自身 block hash，运行结束后自动验证整条链。这是一个
本地 hash-chained simulated ledger，不是假装已经部署 Hyperledger。以后可以
通过 ledger adapter 替换成真实区块链后端。

## 四种表示

Proposed graph 来自自动捕获的 runtime events。FLCSP、ORBITCHAIN 和 Bassa-ML
则把独立 runtime truth 按各自论文支持的信息进行 projection，然后运行同一套
Q1-Q7。它们是运行时历史上的表示对比，不代表三个原系统都被完整部署。

## 如何运行

```bash
python -m pip install -r requirements.txt
python runtime_main.py
python -m pytest -q
```

第一次运行会自动下载 MNIST。所有 Experiment B 文件都单独写入
`runtime_results/`，不会覆盖 Experiment A 的 `results/`。
