# DECISIONS.md — 架构决策与环境踩坑（追加式）

## D001 · 本机无 CUDA，采用多后端 ModelWorker 抽象（2026-12-27）
* **背景**：实测本机为 12 核 CPU、15.9GB RAM（可用 ~7.2GB），无 `nvcuda.dll` / `nvidia-smi`，仅支持 Vulkan / DX12。
* **决策**：所有上层逻辑只依赖 `ModelWorker` 抽象；本地开发与单测统一用 `MockWorker`，本地模型联调用 `Ai00HttpWorker`（降级关闭 NLL/快照），云端 GPU 用 `CudaTorchWorker`。本地 `state.ring_size` 默认裁剪为 `8`。

## D002 · 多文件日志替代单文件 PROGRESS.md（2026-12-27）
* **背景**：单文件持续追加进度与记录会导致后续会话加载过多无关上下文。
* **决策**：拆分为 `worklog/INDEX.md`（常驻极简入口）、`worklog/ROADMAP.md`（阶段清单）、`worklog/DECISIONS.md`（决策/踩坑）与 `worklog/sessions/YYYY-MM-DD-NNN-<slug>.md`（单次会话日志，按需检索）。

## D003 · 沙箱内 ai00-server.exe 端口探测超时，联调转由 MockTransport + 独立终端实跑（2026-12-27）
* **背景**：在沙箱内尝试启动 `ai00-server.exe` 并轮询 `127.0.0.1:65530` 时未在等待窗内就绪（沙箱限制本地端口绑定/Vulkan 设备枚举）。
* **决策**：`Ai00HttpWorker` 契约与逻辑通过 `httpx.MockTransport` 完整单测；真实 `ai00-server.exe` 实跑留待用户在非沙箱终端或显式放行后执行。
