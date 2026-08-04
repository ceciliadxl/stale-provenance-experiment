# Experiment C：自由异步联邦学习

这个实验不指定哪个客户端必须产生 stale update，也不在训练或上传代码中使用
固定 `sleep`。四个客户端同时运行，完成训练后立即上传。服务器对所有客户端使用
同一规则：每收到两个更新就聚合一次。

第一阶段通过不同的本地数据量形成真实训练时长差异。运行结束以后，评价程序才根据
独立的服务器审计日志判断哪些更新 stale、落后多少版本以及在哪个阶段形成。

运行命令：

```bash
source .venv/bin/activate
python experiment_c_main.py
```

当前阶段仍在同一台 Mac 上运行。Docker 阶段会进一步加入容器级 CPU 限制和网络条件，
但不会改变“不得预先指定哪个更新 stale”的原则。

## Docker自由异步版本

Docker版本已完成。它运行四个客户端容器和一个协调器容器，对客户端设置不同的
CPU配额、数据量、网络延迟、抖动和带宽。客户端代码中没有用于制造stale update的
固定等待，也没有指定哪个更新或阶段必须stale。

```bash
docker compose -f experiment_c/docker-compose.yml build
docker compose -f experiment_c/docker-compose.yml up --force-recreate
python -m experiment_c.analyze_docker
python -m experiment_c.repeat_docker
```

十次运行的汇总结果位于`docker_trials/summary_report.md`和
`docker_trials/all_trials_updates.csv`。
