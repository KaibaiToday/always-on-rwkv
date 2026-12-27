# Always-On RWKV (`always_on/`)

> 基于 [ARCHITECTURE.md](../ARCHITECTURE.md)（v1.2）与 [ONLINE_LEARNING.md](../ONLINE_LEARNING.md)（v1.1）实现的持续思考型 RWKV 智能体运行时、仿真与评测套件。

## 目录结构

| 模块 | 职责 |
| :--- | :--- |
| `always_on/core/` | **纯函数零重型依赖内核**：`protocol.py`（10 标签与 I1–I8）、`assembler.py`（唯一 `StreamAssembler`）、`rwkv_tokenizer.py`（65k RWKV World Trie 分词）、`state.py`（环形快照/版本绑定/重建）、`replay.py`（反事实分支对比） |
| `always_on/runtime/` | `worker.py`（`ModelWorker` 契约与 `MockWorker`）、`ai00_worker.py`（`Ai00HttpWorker`）、`hf_worker.py` / `hf_loader.py`（CPU/CUDA `HFRwkv7Worker` + 完整性校验 + parity）、`live_server.py`（HTTP 控制面）、`budget.py`（1h 令牌预算节流）、`checkpoint_inspector.py`、`bus.py`、`parser.py`、`sampling.py`、`surprise.py`、`executive.py`、`session.py` |
| `always_on/perception/` | `TextAdapter`（流式分片）、`SensorAdapter`（迟滞去抖）、`EnvAggregator`（`<env>` 计数器）、`StreamMultiplexer` |
| `always_on/expression/` | `Outbox`（空段拦截、800 字截断、幂等、限流、相似度去重、JSONL 审计） |
| `always_on/memory/` | `EpisodicLog`（JSONL）、`RecallEngine`（BM25）、`HybridRecallEngine`（BM25+向量 RRF）、`ValueGate`、`MemoStore`、`Consolidator`、`SleepReplayer` |
| `always_on/immunity/` | `ImmunityMonitor`、`ImmunityLadder`（L0–L4）、`TelemetryLogger` |
| `always_on/sim/` & `eval/` | 离散事件仿真器、`ReactiveBench`（Track A–D）、20/50 场景套件（`library.py`）、记忆消融（`ablation.py`）、漂移探针（`drift_probe.py`）、§10.4 门禁（`thresholds.py`）与报告生成器 |
| `always_on/train/` | T1–T5 轨迹合成、I1–I8 校验、BFD packing、可验证奖励、S1–S5 离线干跑（`sft_trainer.py` / `grpo_trainer.py` / `raft_loop.py` / `curriculum.py`）、L3 夜间巩固护栏与云端 A100 启动清单 |

## 常用 CLI 命令（Windows PowerShell）

```powershell
# 1. 运行全量测试与仓库审计
.ai00-venv\Scripts\python.exe -m pytest -v
.ai00-venv\Scripts\python.exe -m scripts.audit_repo

# 2. 运行评测与消融基线（mini / full / 50）
.ai00-venv\Scripts\python.exe -m always_on.cli bench --suite 50 --md-out worklog/BENCHMARK_BASELINE.md
.ai00-venv\Scripts\python.exe -m always_on.cli ablation --md-out worklog/ABLATION_BASELINE.md
.ai00-venv\Scripts\python.exe -m always_on.cli gates

# 3. S0-S5 课程干跑与训练语料导出
.ai00-venv\Scripts\python.exe -m always_on.cli curriculum --train-config configs/train_lora_a100.yaml
.ai00-venv\Scripts\python.exe -m always_on.cli corpus --output-dir logs/corpus --samples-per-task 4

# 4. 运行会话、交互聊天与运维诊断
.ai00-venv\Scripts\python.exe -m always_on.cli run --config configs/local_dev.yaml --backend mock --steps 40
.ai00-venv\Scripts\python.exe -m always_on.cli chat --config configs/local_dev.yaml --backend mock --inputs "在吗" "/status" "/memo" "/quit"
.ai00-venv\Scripts\python.exe -m always_on.cli telemetry --path logs/telemetry.jsonl
.ai00-venv\Scripts\python.exe -m always_on.cli inspect-log --path logs/stream.jsonl
.ai00-venv\Scripts\python.exe -m always_on.cli inspect-state --dir logs/checkpoints

# 5. 本机 CPU/内存基线剖析与云端 GPU 脚本干跑校验
.ai00-venv\Scripts\python.exe -m scripts.profile_local_runtime --episodes 1000 --queries 50 --steps 5000
.ai00-venv\Scripts\python.exe -m scripts.verify_hf_checkpoint --dry-run
.ai00-venv\Scripts\python.exe -m scripts.cloud_sft_lora --stage S1 --dry-run
.ai00-venv\Scripts\python.exe -m scripts.cloud_grpo_rollout --dry-run
```

## 本机实测基线（Windows 12C / 15.9GB RAM）
* `RwkvWorldTokenizer`（65k）：加载 `704.89 ms`，吞吐 `422,606.9 tok/s`
* `RecallEngine`（1,000 条 BM25）：`55.823 ms/query`
* `Executive`（5,000 步）：`4,994.4 steps/s`，`tracemalloc` 峰值 `38.43 MB`，进程常驻内存 `process_rss_mb = 76.5 MB`
