# AGENTS.md — Always-On RWKV 开发与协作规范

本文件是所有 AI Agent 与人类开发者在本仓库工作的**常驻工作手册**。每次开启新会话，**只需先读本文件与 `worklog/INDEX.md`**，其余文档按需查阅。

---

## 1. 权威文档与多文件记忆结构

| 路径 | 地位 | 读取策略 |
| :--- | :--- | :--- |
| `worklog/INDEX.md` | **会话极简入口** | 每次新会话必读（保持 ≤30 行） |
| `worklog/ROADMAP.md` | 阶段任务清单 | 认领新任务或勾选完成项时读取 |
| `worklog/DECISIONS.md` | 决策与踩坑记录 | 做架构/环境决策或遇到新坑时查阅/追加 |
| `worklog/sessions/*.md` | 单次会话日志 | 仅按需回溯，**不要**全量读取历史日志 |
| `ARCHITECTURE.md` | **权威架构（v1.2）** | 实现具体模块时按章节查阅 |
| `ONLINE_LEARNING.md` | **在线学习规范（v1.1）** | 涉及 L1/L2/L3 与 O4 决策点时查阅 |
| `ALWAYS_ON_RWKV_DESIGN.md` | 已废弃草案 | 仅作早期参考，其中 2.9B / `<tick/>` / `remote_llm` / JSON 工具调用均作废 |

---

## 2. 本机环境约束（务必遵守）

* **硬件**：Windows 64-bit，16 逻辑核 CPU，**15.9 GB 总内存**。
* **GPU**：**NVIDIA GeForce RTX 4060 Laptop GPU（8 GB VRAM，SM 8.9，原生支持 `bf16`，Driver 621.47 / CUDA 13.5 UMD）**，同时支持 Vulkan / DX12。
* **Python 环境**：统一使用根目录 `.ai00-venv`（Python 3.12，`torch 2.11.0+cu128` + `flash-linear-attention 0.6.2` + `triton-windows 3.9.0.post30`）与 `uv`，**不要**使用 `assets/scripts/.venv`（Python 3.15）。
* **核心策略**：
  * 本地 8 GB 显存与 16 GB 主机内存仍需受控：本地运行时配置使用 `configs/local_cuda.yaml`（`state.ring_size: 16`），轻量本地 LoRA SFT 使用 `configs/train_lora_4060.yaml`（`bf16` + gradient checkpointing + `max_length: 1024–2048`）；环境探针命令为 `.ai00-venv\Scripts\python.exe -m scripts.check_cuda_env --smoke-gpu`。
  * 所有核心业务模块（`core/`、`perception/`、`expression/`、`memory/`、`immunity/`、`sim/`、`eval/`）继续保持**与推理后端解耦**，日常单测与 CI 仍通过 `ModelWorker` 抽象接口与 `MockWorker` 快速完成。
  * 本地真实模型推理可用 `HFRwkv7Worker`（`cuda_torch`）或 `Ai00HttpWorker`（Vulkan/DX12）；大规模长序列训练与 24h 长程基准跑在云端 L4/A100 GPU。

---

## 3. 可持续 Agent 工作流（单会话标准闭环）

每次开发任务严格遵循 **小步垂直切片（Vertical Slice）** 原则，避免一次改动过大或上下文膨胀：

1. **接手（Orient）**：只读 `worklog/INDEX.md` 确认当前焦点；需要选任务时再读 `worklog/ROADMAP.md`。
2. **定界（Scope）**：每次只认领 **1 个可独立验收的模块或特性**，明确输入/输出与不变式。
3. **实现（Build）**：
   * 保持 `always_on/core/` 为**纯函数、零重型依赖**，确保训练 / 仿真 / 线上共用同一份 `StreamAssembler`。
   * 任何新后端必须实现 `always_on/runtime/worker.py` 中的 `ModelWorker` 契约并声明 `WorkerCapabilities`。
4. **验证（Verify）**：
   * 在 `.ai00-venv` 中运行 `pytest`（至少覆盖新增逻辑与协议不变式 I1–I8）。
   * 绝不提交未通过测试的代码。
5. **交接（Handoff）**：
   * 新建一条简短会话日志 `worklog/sessions/YYYY-MM-DD-NNN-<slug>.md`（10–20 行）。
   * 更新 `worklog/INDEX.md`（仅更新焦点、最近完成与下一步，保持极简）与 `worklog/ROADMAP.md` 勾选状态；如有新决策/踩坑则追加到 `worklog/DECISIONS.md`。
   * 执行小粒度 `git commit`，commit message 采用 `<phase>/<scope>: <summary>`（如 `p1/core: implement protocol and stream assembler`）。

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
