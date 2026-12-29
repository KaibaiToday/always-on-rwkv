# ROADMAP.md — 阶段任务清单（按需读取）

## Phase 0：工作流与基础骨架（本地）
- [x] 初始化 Git 仓库与 `.gitignore`
- [x] 建立 `AGENTS.md` 与多文件 `worklog/` 协作体系
- [x] 配置 `pyproject.toml` 与 `.ai00-venv` 轻量开发依赖（`pytest`、`pyyaml`、`httpx`、`rank-bm25`）
- [x] 搭建 `always_on/` 目录骨架、`ModelWorker` 契约与 `MockWorker`
- [x] 创建 `configs/local_dev.yaml` 与 `configs/cloud_gpu.yaml`
- [x] 跑通基础冒烟测试并提交基线 commit
- [ ] （可选）实测本机 `ai00-server.exe` 加载 `model.st` 的推理速率（tok/s）与内存占用

## Phase 1：纯逻辑内核 + Mock 闭环（本地，零 GPU）
- [x] `core/protocol.py`：10 个标签常量、属性渲染、禁止串定义
- [x] `core/assembler.py`：唯一 `StreamAssembler`（支持 `<env>` / `<input>` / `<recall>` / `<tool_result>` 与 `content_span`）
- [x] `core/state.py`：快照数据结构、版本哈希绑定、环形缓冲（支持本地小容量）
- [x] `runtime/parser.py`：流式容错 Parser（`OUTSIDE / THINK / TOOL / MEMO`）
- [x] `runtime/bus.py` & `perception/`：优先级队列、去抖合并、EnvAggregator
- [x] `expression/outbox.py`：限流、相似度去重、800 字截断、幂等键、审计日志
- [x] `immunity/monitor.py` & `ladder.py`：`rep4` / `novelty` / `think_leak` / `surprise_z` 与 L0–L4 阶梯
- [x] `runtime/executive.py`：主循环 + token 边界抢占打断 + `MockWorker` 端到端测试

## Phase 2：记忆层 L1/L2 与仿真/评测框架（本地，零 GPU）
- [x] `runtime/surprise.py`：滑动窗口（512）z-score 计算与写入门控
- [x] `memory/log.py` & `recall.py`：JSONL 情景日志 + 纯 CPU BM25 检索 + 256 token 原文裁剪
- [x] `memory/gate.py` & `memo.py` & `consolidate.py`：价值门控、行式键值解析、固化与软重置
- [x] `memory/sleep.py` & `eval/scenarios.py`：离线睡眠重放与 20 场景全量评测套件
- [x] `sim/`：离散事件仿真器（共用 `StreamAssembler` 与 `SurpriseGate`）
- [x] `eval/`：mini-ReactiveBench Track A–D 评测与 checklist 判分器

## Phase 3：本地真实模型联调与运维可观测性（本地折中）
- [x] `core/rwkv_tokenizer.py` & `Ai00HttpWorker`：真实 RWKV World 分词器与 `ai00-server` 适配器
- [x] `app.py` & `cli.py`：配置驱动运行时工厂与 CLI（`bench` / `run` / `chat` / `ablation` / `corpus` / `telemetry` / `inspect-state`）
- [x] `runtime/hf_worker.py` & `hf_loader.py`：`HFRwkv7Worker`、`ForbiddenPhraseLogitsFilter`、完整性校验与 parity 工具
- [x] `runtime/live_server.py`、`budget.py`、`checkpoint_inspector.py` & `session.py`：HTTP 控制面、令牌预算控制器、快照诊断与交互会话
- [x] `memory/hybrid_recall.py` & `immunity/telemetry.py`：BM25+语义 RRF 混合检索与 JSONL 遥测聚合

## Phase 4：云端 GPU 接力（Colab / 单卡 GPU）
- [x] `train/synth.py` & `train/dataset.py`：T1–T5 轨迹合成、I1–I8 校验与 BFD packing
- [x] `train/rewards.py` & `consolidate_l3.py`：分类型可验证奖励与 L3 回归否决护栏
- [x] `train/sft_trainer.py`、`grpo_trainer.py`、`raft_loop.py` & `curriculum.py`：S1–S5 离线干跑与课程编排器
- [x] `eval/library.py`、`ablation.py`、`drift_probe.py`、`thresholds.py` & `scripts/cloud_*.py`：50 场景库、消融、漂移探针、§10.4 门禁与云端启动脚本（`--dry-run` 已验证）
- [x] `CudaTorchWorker`（`HFRwkv7Worker`）：云端 GPU 实跑 S0 零训练 1h→24h 加速基线（`s0_baseline_eval.json`）
- [x] 时间感因果对齐（`<env>` t/dt/idle）与 `<env>`/`<input>` 严格区分专项语料合成（`datasets/temporal_v2/`，含 System Prompt 语义显式化）+ 云端 T4 增量 LoRA 微调
- [x] S4 GRPO + S5 RAFT 实模闭环云端实跑（`scripts/cloud_grpo_rollout.py --live-model`，`s4_s5_lora_eval.json` 5/5 `pass_rate = 1.0`）
- [x] O4 决策点首次实模评估（`o4_gate_eval.json`：`o4_memory_score = 0.625 < 0.85` → `PROCEED_O5_L3`）
- [x] 修复 `</think>` 后惯性吐 `<tool>` 沉默问题（`forced_close=True` + `should_stop_generation` + 对称 GRPO Unlikelihood + `datasets/temporal_v3/`）
- [x] 使用 `datasets/temporal_v3/mixed_s3_train.jsonl` 跑足 `327` SFT 步收敛（`silence_correct_rate=1.0`）+ 2 轮定向 GRPO/RAFT（`o4_memory_score=0.875 -> STAY_L1_L2`）
- [x] 实现“沉默即低功耗”自适应节律、`--train-mode full` 全参数 Group-GRPO、官方 RWKV/HF 语料适配器并默认禁用 `<abort/>` 主动阻断
- [x] `v5` 日常对话去偏 + `lr=3e-6` 全参 Group-GRPO（封堵 `<memo>` 劫持与长 `<think>`）：`5-suite 1.0`、纯状态记忆 `3/4` 通过
- [ ] 增加 RL 用户原话复读（echo）惩罚并校准低功耗免疫阈值，冲刺 §10.4 上线门禁全绿
