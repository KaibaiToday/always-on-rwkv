# Always-On RWKV (`always_on/`)

> 基于 [ARCHITECTURE.md](../ARCHITECTURE.md)（v1.2）与 [ONLINE_LEARNING.md](../ONLINE_LEARNING.md)（v1.1）实现的持续思考型 RWKV 智能体运行时、仿真与评测套件。

## 目录结构

| 模块 | 职责 |
| :--- | :--- |
| `always_on/core/` | **纯函数零重型依赖内核**：`protocol.py`（10 标签与 I1–I8）、`assembler.py`（唯一 `StreamAssembler`）、`rwkv_tokenizer.py`（65k RWKV World Trie 分词）、`state.py`（环形快照/版本绑定/重建）、`replay.py`（反事实分支对比） |
| `always_on/runtime/` | `worker.py`（`ModelWorker` 契约与 `MockWorker`）、`ai00_worker.py`（`Ai00HttpWorker`）、`hf_worker.py`（CPU/CUDA `HFRwkv7Worker` + parity 校验）、`bus.py`、`parser.py`、`sampling.py`、`surprise.py`、`executive.py`、`session.py` |
| `always_on/perception/` | `TextAdapter`（流式分片）、`SensorAdapter`（迟滞去抖）、`EnvAggregator`（`<env>` 计数器） |
| `always_on/expression/` | `Outbox`（空段拦截、800 字截断、幂等、限流、相似度去重、JSONL 审计） |
| `always_on/memory/` | `EpisodicLog`（JSONL）、`RecallEngine`（BM25）、`HybridRecallEngine`（BM25+向量 RRF）、`ValueGate`、`MemoStore`、`Consolidator`、`SleepReplayer` |
| `always_on/immunity/` | `ImmunityMonitor`、`ImmunityLadder`（L0–L4）、`TelemetryLogger` |
| `always_on/sim/` & `eval/` | 离散事件仿真器、`ReactiveBench`（Track A–D）、20/50 场景套件、报告生成器与 O4 决策门控 |
| `always_on/train/` | T1–T5 轨迹合成、I1–I8 校验、BFD packing、可验证奖励、L3 夜间巩固护栏与云端 A100 启动清单 |

## 常用命令（Windows PowerShell）

```powershell
# 1. 运行全量测试
.ai00-venv\Scripts\python.exe -m pytest -v

# 2. 运行 mini-ReactiveBench（mini / full）并输出 Markdown 报告
.ai00-venv\Scripts\python.exe -m always_on.cli bench --suite full --md-out logs/bench_full.md

# 3. 运行脚本化会话 / 交互命令
.ai00-venv\Scripts\python.exe -m always_on.cli chat --config configs/local_dev.yaml --backend mock --inputs "在吗" "/status" "/memo" "/quit"

# 4. 本地校验云端 A100 训练包（无需 GPU/torch）
.ai00-venv\Scripts\python.exe -m scripts.cloud_sft_lora --stage S1 --dry-run

# 5. 运行本机 CPU/内存基线剖析
.ai00-venv\Scripts\python.exe -m scripts.profile_local_runtime --episodes 1000 --queries 50 --steps 5000
```

## 本机实测基线（Windows 12C / 15.9GB RAM）
* `RwkvWorldTokenizer`（65k）：加载 `590.5 ms`，吞吐 `539,609.4 tok/s`
* `RecallEngine`（1,000 条 BM25）：`76.023 ms/query`
* `Executive`（5,000 步）：`4,883.7 steps/s`，`tracemalloc` 峰值 `38.43 MB`
