# AGENTS.md — Always-On RWKV 开发与协作规范

本文件是所有 AI Agent 与人类开发者在本仓库工作的**常驻工作手册**。每次开启新会话，请先读本文件与 `PROGRESS.md`。

---

## 1. 权威文档与边界

| 文档 | 地位 | 说明 |
| :--- | :--- | :--- |
| `ARCHITECTURE.md` | **权威架构（v1.2）** | 协议、五层架构、L1 惊奇度/检索、评测与目录结构均以此为准 |
| `ONLINE_LEARNING.md` | **在线学习规范（v1.1）** | L0–L4 可行性分级、O4 决策点与 L3 护栏 |
| `PROGRESS.md` | **活进度看板** | 当前阶段、已完成项、下一步任务与验收命令 |
| `ALWAYS_ON_RWKV_DESIGN.md` | 已废弃草案 | 仅作早期背景参考，其中 2.9B / `<tick/>` / `remote_llm` / JSON 工具调用均作废 |

---

## 2. 本机环境约束（务必遵守）

* **硬件**：Windows 64-bit，12 逻辑核 CPU，**15.9 GB 总内存（可用约 7 GB）**。
* **GPU**：**无 NVIDIA / CUDA**（无 `nvcuda.dll` / `nvidia-smi`），支持 **Vulkan / DX12**。
* **Python 环境**：统一使用根目录 `.ai00-venv`（Python 3.12）与 `uv`，**不要**使用 `assets/scripts/.venv`（Python 3.15）。
* **核心策略**：
  * 本地绝不强行安装 CUDA 版 PyTorch，也不在本机跑长程 CPU 推理或大内存快照（`state.ring_size` 本地配置上限 `8–16`）。
  * 所有核心业务模块（`core/`、`perception/`、`expression/`、`memory/`、`immunity/`、`sim/`、`eval/`）必须**与推理后端解耦**，通过 `ModelWorker` 抽象接口在本地用 `MockWorker` 完整开发和测试。
  * 本地真实模型联调优先用 `Ai00HttpWorker`（对接 `ai00-server.exe` Vulkan/DX12）；全功能 `CudaTorchWorker`（含 NLL + 1Hz fp32 state 快照）与训练/24h 长程跑在云端 GPU。

---

## 3. 可持续 Agent 工作流（单会话标准闭环）

每次开发任务严格遵循 **小步垂直切片（Vertical Slice）** 原则，避免一次改动过大导致上下文失控：

1. **接手（Orient）**：读取 `PROGRESS.md` 确认当前 Phase 与下一条待办，不凭空猜测进度。
2. **定界（Scope）**：每次只认领 **1 个可独立验收的模块或特性**，明确输入/输出与不变式。
3. **实现（Build）**：
   * 保持 `always_on/core/` 为**纯函数、零重型依赖**，确保训练 / 仿真 / 线上共用同一份 `StreamAssembler`。
   * 任何新后端必须实现 `always_on/runtime/worker.py` 中的 `ModelWorker` 契约并声明 `WorkerCapabilities`。
4. **验证（Verify）**：
   * 在 `.ai00-venv` 中运行 `pytest`（至少覆盖新增逻辑与协议不变式 I1–I8）。
   * 绝不提交未通过测试的代码。
5. **交接（Handoff）**：
   * 更新 `PROGRESS.md`（勾选已完成项、记录实测数据或新发现的坑、写明下一会话起点）。
   * 执行小粒度 `git commit`，commit message 采用 `<phase>/<scope>: <summary>`（如 `p0/scaffold: init always_on package and worker contract`）。

---

## 4. 不可违背的工程红线

* **I1–I8 协议不变式**（见 `ARCHITECTURE.md` §3.2）：编排器专属标签（`<env` / `<input` / `<recall` / `<tool_result` / `<abort`）绝不允许由模型生成；`<tool>` 为自由纯文本（无 JSON）；`<recall>` 只能注入情景日志原文并带 `ids`。
* **免疫与认知解耦**：限流、去重、熔断、回滚全在编排器侧硬执行，不依赖模型自觉。
* **无 LLM Judge 主指标**：评测脚本一律使用可验证二元 checklist 或客观探针。
* **仓库清洁**：绝不把 `.safetensors` / `.st` / `.state` / `logs/` / `.ai00-venv/` 纳入 git 跟踪。

---

## 5. 常用命令（Windows PowerShell）

```powershell
# 运行全部测试
.ai00-venv\Scripts\python.exe -m pytest

# 运行单模块测试
.ai00-venv\Scripts\python.exe -m pytest tests/test_worker_contract.py -v

# 安装轻量开发依赖（如需联网）
uv pip install --python .ai00-venv\Scripts\python.exe -e ".[dev]"
```
