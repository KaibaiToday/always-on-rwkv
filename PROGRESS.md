# PROGRESS.md — Always-On RWKV 开发进度看板

> 最后更新：2026-12-27 · 当前阶段：**Phase 0（工作环境与骨架搭建）**

---

## 1. 环境现状快照

* **OS / CPU / RAM**：Windows AMD64 · 12 核 · 15.9 GB RAM（空闲约 7.2 GB）
* **GPU**：无 NVIDIA/CUDA；支持 Vulkan / DX12
* **Python**：`.ai00-venv`（Python 3.12.15）+ `uv`
* **本地模型**：`assets/models/model.st`（ai00 RWKV-7 1.5B）、`assets/models/model.safetensors`（HF 1.5B，缺 config/modeling/tokenizer）

---

## 2. 阶段路线与任务清单

### Phase 0：工作流与基础骨架（本地）
- [x] 初始化 Git 仓库与 `.gitignore`
- [x] 建立 `AGENTS.md` 协作规范与 `PROGRESS.md` 进度看板
- [x] 配置 `pyproject.toml` 与 `.ai00-venv` 轻量开发依赖（`pytest`、`pyyaml`、`httpx`、`rank-bm25`）
- [x] 搭建 `always_on/` 目录骨架、`ModelWorker` 契约与 `MockWorker`
- [x] 创建 `configs/local_dev.yaml`（16GB 无 CUDA 裁剪版）与 `configs/cloud_gpu.yaml`
- [x] 跑通基础冒烟测试并提交基线 commit
- [ ] （可选）实测本机 `ai00-server.exe` 加载 `model.st` 的推理速率（tok/s）与内存占用

### Phase 1：纯逻辑内核 + Mock 闭环（本地，零 GPU）
- [ ] `core/protocol.py`：10 个标签常量、属性渲染、禁止串定义
- [ ] `core/assembler.py`：唯一 `StreamAssembler`（支持 `<env>` / `<input>` / `<recall>` / `<tool_result>`）
- [ ] `core/state.py`：快照数据结构、版本哈希绑定、环形缓冲（支持本地小容量）
- [ ] `runtime/parser.py`：流式容错 Parser（`OUTSIDE / THINK / TOOL / MEMO`）
- [ ] `runtime/bus.py` & `perception/`：优先级队列、去抖合并、EnvAggregator
- [ ] `expression/outbox.py`：限流、相似度去重、800 字截断、幂等键、审计日志
- [ ] `immunity/monitor.py` & `ladder.py`：`rep4` / `novelty` / `think_leak` / `surprise_z` 与 L0–L4 阶梯
- [ ] `runtime/executive.py`：主循环 + token 边界抢占打断 + `MockWorker` 端到端测试

### Phase 2：记忆层 L1/L2 与仿真/评测框架（本地，零 GPU）
- [ ] `runtime/surprise.py`：滑动窗口（512）z-score 计算与写入门控
- [ ] `memory/log.py` & `recall.py`：JSONL 情景日志 + 纯 CPU BM25 检索 + 256 token 原文裁剪
- [ ] `memory/gate.py` & `memo.py` & `consolidate.py`：价值门控、行式键值解析、固化与软重置
- [ ] `sim/`：离散事件仿真器（共用 `StreamAssembler` 与 `SurpriseGate`）
- [ ] `eval/`：mini-ReactiveBench Track A–D 评测与 checklist 判分器

### Phase 3：本地真实模型联调（本地折中）
- [ ] `Ai00HttpWorker`：对接本机 `ai00-server.exe`（Vulkan/DX12）做交互原型联调
- [ ] 补齐 HF `RWKV7-1.5B` 配置文件，实现 `CpuTorchWorker` 跑短序列（<500 tok）NLL / parity / 快照单测

### Phase 4：云端 GPU 接力（Colab / 单卡 GPU）
- [ ] `CudaTorchWorker`：全功能运行，完成 S0 零训练 1h→24h 基线
- [ ] T1–T5 数据流水线 + S1/S2 LoRA SFT + Track D 探针
- [ ] O4 决策点评估（记忆层 ≥ 85% 则止步 L1/L2，否则推进 O5 夜间 LoRA 巩固）

---

## 3. 下一会话起点

> 完成 Phase 0 基线提交后，下一会话直接从 **Phase 1 第一项：`core/protocol.py` + `core/assembler.py` 及其单元测试** 开始。

---

## 4. 决策与踩坑记录

* **2026-12-27**：确认本机无 NVIDIA/CUDA 驱动，内存 15.9GB；确立 `ModelWorker` 多后端可插拔架构，本地使用 `MockWorker` / `Ai00HttpWorker`，`state.ring_size` 默认裁剪为 `8`。
