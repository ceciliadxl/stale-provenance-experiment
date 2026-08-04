# Experiment C：独立进程联邦学习实验

## 与 Experiment B 的关键区别

Experiment B 在一个 Python 程序中模拟多个客户端角色。Experiment C 将
HospitalA、HospitalB、HospitalC 和 Coordinator 分到独立操作系统进程。

- 每个 Hospital 进程只建立自己的 MNIST DataLoader 并执行本地 PyTorch 训练；
- Coordinator 代码没有 DataLoader，也不能调用客户端训练；
- 客户端通过 HTTP 下载 global model、登记 submission 并上传模型权重；
- Coordinator 只保存 global weights、pending updates，并执行 FedAvg；
- 每个进程分别写日志，运行结束后才按照 monotonic timestamp 合并。

每个场景会启动 4 种角色。HospitalB/C 每轮使用新的进程实例，因此一次完整
运行会出现 10 个不同 PID；这表示 10 个进程实例，不是 10 家医院。

## 运行

从大项目根目录执行：

```bash
.venv/bin/python -m experiment_c.distributed_main
```

全部文件只写入 `experiment_c/distributed_results/`。

## 主要结果

- 三个场景均从独立进程日志自动推导出预期 stale stage；
- 每个场景产生 6 个不同 global model checksum；
- Coordinator 无 client DataLoader；模型参数通过 HTTP 上传；
- ledger 三次均验证通过；
- Proposed 对 Q1-Q7 为 21/21 DIRECT 且正确；
- Bassa-ML、FLCSP、ORBITCHAIN 同样在 runtime-derived truth 上比较。

## 仍然存在的限制

这些进程运行在同一台电脑，HTTP 使用 localhost；network delay 是客户端提交
记录后、上传权重前的受控 transport hold，不是操作系统 `tc/netem` 数据包延迟。
账本仍是 hash-chained simulated ledger，不是 Hyperledger 共识网络。
