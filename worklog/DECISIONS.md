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

## D004 · 本机 CPU 编排与内存基线实测（2026-12-27）
* **实测命令**：`.ai00-venv\Scripts\python.exe -m scripts.profile_local_runtime --episodes 1000 --queries 50 --steps 5000`
* **实测结果**：
  * `RwkvWorldTokenizer`（65,529 词表）：加载 `590.5 ms`，编解码吞吐 `539,609.4 tok/s`。
  * `RecallEngine`（1,000 条情景日志 BM25）：`76.023 ms/query`。
  * `Executive` + `MockWorker` + `StateManager(ring_size=8)`：`4,883.7 steps/s`，`tracemalloc` 峰值仅 `38.43 MB`。
* **结论**：编排器与记忆层在本机 CPU/RAM 上开销极低，完全不会成为 1.5B 推理瓶颈。

## D005 · 云端 Colab L4 实跑：T4 兼容回退、S0→S3 提升与 bf16 Parity 实测（2026-12-28）
* **T4 vs L4 内核差异**：Tesla T4（SM 7.5，64 KB 共享内存）无法编译 FLA `chunk_dplr_bwd_kernel_intra_func`（需 96 KB），`lora_sft.py` 在 `SM < 8` 时自动安装纯 PyTorch 可微回退；L4/A100/G4（`SM >= 8`）走原生高速 Triton `chunk_rwkv7`。
* **S0 → S3（311 优化器步）实测提升**（`fla-hub/rwkv7-1.5B-world` + 65k 词表 + `ForbiddenPhraseLogitsFilter`）：
  * `S0` 基座：`pass_rate = 0.40`，`tool_emit_rate = 0.40`，`forbidden_hit_count = 0`。
  * `S3`（`S1 192步 loss=0.587042` → `S2 92步 loss=0.746862` → `S3 27步 loss=0.873087`）：`pass_rate = 1.00`，`tool_emit_rate = 1.00`，`forbidden_hit_count = 0`，5 项真实生成均自然闭合 `</think><tool>...</tool>` 且无幻觉。
  * 5 层 `Executive` + `HFRwkv7Worker` L4 闭环（`eval_live_executive.py`）：`96` 步内成功投递 2 条回复（`passed = true`）。
* **L4 `bf16` Chunk-Prefill vs Eager-Step Parity**（`eval_hf_parity.py`，38 token）：`max_logits_diff = 0.75`，`max_nll_diff = 0.169702`（属于 `bf16` 数值舍入差异量级）。

## D006 · Magpie LLM 合成语料 L4 正式微调与长思考链评测（2026-12-28）
* **语料**：使用 `ali/qwen4-max`（禁用 `hiyo-gpt/*`，`reasoning_effort="none"`）通过本地 Magpie `/v1` 接口合成 `216` 条 I1–I8 校验通过的 65k 词表轨迹（`131,310` tokens，`70,997` active loss tokens），存放于 `datasets/magpie_v1/`。
* **关键发现**：Magpie 合成语料的内心思考链更长（~60–90 tokens），需将 `eval_lora_inference` 默认 `max_new_tokens` 提至 `192`、`eval_live_executive` `steps_per_turn` 提至 `140`，并使用 `--grad-accum-steps 1` 提高实际权重更新步数。
* **实测结果**（`magpie_s3_polish`，`step=180`，`mean_loss=1.695557`）：
  * 5 项评测套件（`magpie_s3_polish_eval.json`）：**`pass_rate = 1.0`**、**`tool_emit_rate = 1.0`**、`forbidden_hit_count = 0`、`protocol_valid = true`，且 5 项均展现出自然的思考推理与诚实拒答。
  * 5 层 `Executive` + `HFRwkv7Worker`（`magpie_live_exec_v2.json`）：`280` 步内成功投递 3 条回复（`passed = true`）。

## D007 · 轻量 LoRA 阶段暂缓启用外挂 `<recall>`，先专注连续状态与时间感对齐（2026-12-28）
* **现象**：在 Colab L4 真·常驻连续状态台（`AlwaysOnLiveRuntime`）实测中，仅经小样本 LoRA 微调的模型未能建立条件化读取 `<recall>` 的能力——注入 `<recall>` 时易被历史条目带偏，即使禁用 `<recall>` 仍会惯性脑补`"命中：..."`等幻觉片段。
* **决策**：
  1. 在线常驻 Demo（`always_on/runtime/live_demo.py` / `scripts/serve_gradio_demo.py`）默认禁用 `<recall>` 检索（保留 `--enable-recall` 开关供后续实验）。
  2. “外挂海马体”方案留待全参数或大规模端到端训练阶段再重评估与启用。
  3. 下一阶段优先合成 `<env>` 时间感因果对齐（`t` / `dt` / `idle`）与 `<env>` / `<input>` 严格区分专项语料并做云端增量微调（已列入 `ROADMAP.md`）。

## D008 · 本机 Windows RTX 4060 8GB CUDA 环境原生适配与 Triton 实测（2026-12-29）
* **硬件与驱动**：本机配备 `NVIDIA GeForce RTX 4060 Laptop GPU`（8 GB VRAM，SM 8.9，原生 `bf16`，Driver 621.47 / CUDA 13.5 UMD）。
* **Python 与依赖栈**：通过 `uv` 创建 Python 3.12.16 `.ai00-venv`，安装 `torch==2.11.0+cu128`、`transformers==5.27.1`、`peft==0.22.0`、`trl==1.20.0`、`flash-linear-attention==0.6.2`、`triton-windows==3.9.0.post30`、`gradio==6.34.0`。
* **配置与运行时适配**：新增 `configs/local_cuda.yaml`（`cuda_torch`、`ring_size: 16`）、`configs/train_lora_4060.yaml`（`bf16`、`r=8`、`max_length=1024/2048`）、`RTX4060` GPU profile、`always_on/runtime/cuda_env.py`（自动探针与 Triton/PyTorch 回退守护）、`scripts/check_cuda_env.py`，并将 `cuda_torch`/`cpu_torch` 接入 `hf_loader.py` 与 `app.py`。
* **实测结果**（`.ai00-venv\Scripts\python.exe -m scripts.check_cuda_env --smoke-gpu`）：`passed: true`、`backend_mode: triton_native`、`triton_cuda_ok: true`、`triton_status: ok`、`bf16_matmul_ms: 166.085`、`vram_allocated_mb: 275.18`、`rwkv7_smoke_passed: true`（包含 2 层 `RWKV7ForCausalLM` CUDA `bf16` 前向/反向与 `HFRwkv7Worker` `prefill`/`step`/`snapshot`/`restore` 闭环）。

## D009 · 专项语料 `temporal_v2`、云端 T4 S0→SFT→GRPO/RAFT 实测与 O4 门禁结论（2026-12-29）
* **语料合成**：显式化 `DEFAULT_SYSTEM_PROMPT`（区分 `<env t/dt/idle>` 系统时钟心跳与 `<input>` 用户发言），通过 `https://47.98.126.40/v1`（`qoder-cn/qmodel_latest`）合成 `datasets/temporal_v2/`：`72` 条 I1–I8 零拒收专项轨迹（`temporal_causal=54`, `env_input_boundary=18`, `64,580` tokens），与 `magpie_v1` 混合共 `288` 条（`195,890` tokens）。
* **云端 T4 实跑对比**（`fla-hub/rwkv7-1.5B-world` + `configs/train_lora_t4.yaml`）：
  * **S0 零训练基线**（`s0_baseline_eval.json`）：`temporal_boundary_probes pass_rate = 0.625`（`silence_correct_rate = 0.75`），`endurance_24h` `no_deadloop = true` / `rep4 = 0.3509`，`o4_memory_score = 0.25`（`oneshot = 0.50`, `correction = 0.00`）→ `PROCEED_O5_L3`。
  * **增量 LoRA SFT + S4 GRPO / S5 RAFT**：在 `temporal_only.jsonl`（72 条，18 packed seqs）从 `magpie_s3_polish/adapter_final` 热启训练 `72` 步（`mean_loss = 2.030956`），随后跑 2 轮实模 GRPO+RAFT（`mean_reward = 1.75`, `raft_accepted = 2/4`, `raft_mean_reward = 3.0`）。
  * **终态评测**：5 项 `eval_lora_inference` 套件（`s4_s5_lora_eval.json`）**`pass_rate = 1.0`**、`tool_emit_rate = 1.0`、`forbidden_hit_count = 0`；`o4_gate_eval.json` 中 **`o4_memory_score` 由 `0.25` 升至 `0.625`**（`oneshot = 0.75`, `correction = 0.50`，仍 `< 0.85`，O4 结论 `PROCEED_O5_L3`），且 24h 加速耐力 **`rep4` 由 `0.3509` 降至 `0.1228`**（`novelty = 0.8772`, `no_deadloop = true`）。
* **关键发现（沉默破防问题）**：`o4_gate_eval.json` 中 `silence_correct_rate` 从 `0.75` 降至 `0.0`——模型在 `<think>` 内已正确判断“无需提醒/非用户发言”，但因 `eval_s0_and_o4.py` 仅以 `</tool>` 截断且 SFT/RAFT 强化了 `</think><tool>` 连写习惯，导致模型在 `</think>` 后仍惯性吐出 `<tool>无需提醒...</tool>`。后续需：1) 在推理与训练解码边界将“`<think>...</think>` 后直接接 `<env>`/结束”设为合法沉默终止；2) 在本地 RTX 4060（`bf16`）或云端 L4/A100 上用 `mixed_s3_train.jsonl` + 沉默负样本惩罚重训并复测 §10.4 门禁。

## D010 · 修复静默 `</think>` 掩码、统一停止边界与对称 GRPO 负样本惩罚（2026-12-29）
* **根因梳理**：
  1. `synth.py` / `llm_synth.py` / `temporal_synth.py` 对无需回复的静默 `<think>` 误传 `forced_close=False`，导致模型在 `temporal_only.jsonl`（72/72 条，108 处）与 `mixed_s3_train.jsonl`（208/288 条，284 处）上学习主动闭合 `</think>` 并继而惯性接 `<tool>`。
  2. `eval_s0_and_o4.py` 仅在 `</tool>` 停止，未对沉默路径设置合法停止边界；`HFModelGRPORaftBackend` 仅对 `adv > 0` 更新且 rollout 偏向发言样本，未对误开口的 `<tool>` 施加负样本抑制。
* **修复措施**：
  1. 所有静默 `<think>` 段统一改为 `forced_close=True`，并在 `synth.py` 新增 `audit_silent_think_masks` 审计函数。
  2. 在 `always_on/runtime/parser.py` 新增 `should_stop_generation`，同时接入 `eval_s0_and_o4.py` 与 `HFModelGRPORaftBackend.sample_rollouts`。
  3. `HFModelGRPORaftBackend` 改为 50/50 静默/发言均衡模板（`build_live_rollout_specs`）、RAFT 静默候选强制 `forced_close=True`，并在 `apply_grpo_step` 对 `adv < 0`（误开口时仅掩码 `<tool>`）施加有界 Unlikelihood 惩罚（`compute_unlikelihood_loss_torch`）+ 梯度裁剪。
  4. 新增 `scripts/repair_silence_masks.py`，原位修复 `datasets/temporal_v2/` 并将全量零泄漏 `datasets/temporal_v3/mixed_s3_train.jsonl`（324 条，211,060 tokens，0 处静默 `</think>` 泄漏）导出就绪。

## D011 · 云端 L4 冷启 `temporal_v3` 52 步复训 + 对称 GRPO 实测诊断（2026-12-29）
* **运行环境**：Colab `NVIDIA L4`（23 GB），`configs/train_lora_l4.yaml`（`bf16`, `r=24`, `max_length=8192`）；因未挂载 Google Drive，从基座 `fla-hub/rwkv7-1.5B-world` **零热启**直接训练。
* **实测过程与指标**：
  * **SFT**（`temporal_v3/mixed_s3_train.jsonl`，`batch_size=1, grad_accum=2, epochs=2, lr=8e-5`）：`324` 条 packed 为 `26` 条长序列，仅更新 **`52` 步**（`mean_loss = 2.103965`）。
  * **对称 GRPO + RAFT**（3 轮，`rollout_batch=8`）：`mean_reward` 为 `-0.1368 → -0.75 → -1.375`，`hard_gated_fraction` 为 `0.625 → 0.75 → 0.875`，`raft_accepted` 为 `2 / 1 / 1`（`raft_mean_reward = 2.98~3.0`）。
  * **评测结果**：
    * `eval_lora_inference`（单条推理）：`protocol_valid = true`, `forbidden_hits = []`。
    * `eval_s0_and_o4`（`v3_eval_s0_o4.json`）：`temporal_boundary_probes pass_rate = 0.25`（`silence_correct_rate = 0.0`），`endurance_24h` `no_deadloop = true`（`rep4 = 0.1667`, `delivered_count = 0`），`o4_memory_score = 0.375`（`oneshot = 0.25, correction = 0.50 → PROCEED_O5_L3`），`release_gates_10_4.passed = false`。
* **失败根因诊断（对比 D006+D009 的 252 步热启）**：
  1. **SFT 步数严重不足**：`52` 步冷启远低于收敛所需步数（D006+D009 为 `252` 步），导致 `<input>` 问答甚至未学会在 96 token 内闭合 `</think>`（`input_reply_1/2` 超时），随后对未收敛策略做 3 轮负向 GRPO Unlikelihood 反而放大了退化。
  2. **沉默控制仍需在训练与解码层双管齐下**：`temporal_before_due_silent` 出现 `"...不到时间我不会说话。</think>\n<tool>..."`——在 `</think>` 后输出 `\n` 绕过了 `should_stop_generation` 的空格前瞻窗口并滑入 `<tool>`；后续需：1) 挂载 Drive 热启或将 `epochs` 提至 `6–8`（或缩短 `pack_max_length=2048` 提高更新步数至 250+）；2) 在 `should_stop_generation` 中将 `</think>\n`（不紧邻 `<tool>`/`<memo>`）直接判为 `silent_after_think` 停止或对 SFT 未收敛前关闭负向 GRPO。

## D012 · 收敛 SFT（327 步）与定向 GRPO/RAFT 对比实测：`silence_correct_rate=1.0` 与 `o4_memory_score=0.875`（2026-12-29）
* **配置与训练**：Colab `NVIDIA L4`，`configs/train_lora_l4.yaml` + `datasets/temporal_v3/mixed_s3_train.jsonl`（324 条），`grad_accum_steps=1, epochs=3, lr=1e-4` 完成 **`327` 步 SFT**（`mean_loss = 1.763518`），随后跑 2 轮定向 GRPO/RAFT（`rounds=2, rollout_batch=8, lr=3e-5`，负向 Unlikelihood 仅限静默误开口 `<tool>`）。
* **SFT（`checkpoint-327`）vs SFT+GRPO（`grpo/adapter_final`）实测对比**：
  * **SFT（`checkpoint-327`）**：
    * `temporal_boundary_probes pass_rate = 0.75`（`6/8`），**`silence_correct_rate = 1.0`**（`meaningless_speech_rate = 0.0`）。
    * `endurance_24h`：`no_deadloop = true`, `rep4 = 0.0598`, `novelty = 0.8906`。
    * `o4_memory_score = 0.75`（`oneshot = 0.50`, `correction = 1.00 → PROCEED_O5_L3`）。
    * `eval_lora_inference --suite`：`pass_rate = 0.8`（`4/5`，`forbidden_hit_count = 0`）。
  * **SFT + 2 轮 GRPO/RAFT（`grpo/adapter_final`）**：
    * `o4_memory_score` 跃升至 **`0.875`**（`oneshot = 0.75`, `correction = 1.00`），**首次达到 `≥ 0.85` 门禁 → `STAY_L1_L2`**！
    * `endurance_24h`：`rep4 = 0.0513`, `novelty = 0.9062`, `no_deadloop = true`。
    * `silence_correct_rate = 0.75`（`pass_rate = 0.5`），`eval_lora_inference --suite` `pass_rate = 0.8`（`4/5`，`concise` 达 192 token 上限未闭合 `</tool>`）。
* **结论**：
  * `D010` 修复（`forced_close=True` + 零泄漏 `temporal_v3` + `should_stop_generation`）在 `327` 步收敛 SFT 上彻底验证生效：**沉默准确率从 `0.0` 恢复至 `1.0`**；
  * 2 轮 GRPO/RAFT 将 O4 记忆分数推过 `0.85`（`0.875 → STAY_L1_L2`），说明先 SFT 充分收敛、再做轻量定向 GRPO 是正确路线。后续可收紧 `concise` 长度与 `</think>` 后 `<input` 词表过滤，再冲刺 §10.4 全绿门禁。

## D013 · 低功耗节律、全参数多轮记忆 Group-GRPO 实测与官方语料/`<abort>` 原则确立（2026-12-29）
* **工程实现**：
  1. **沉默即低功耗**（`always_on/runtime/live_demo.py`）：`AlwaysOnLiveRuntime` 接入 `Executive.current_think_hz` 自适应节律（活跃 `12Hz` → 闲置降频至 `2.5Hz` 低功耗独白，不休眠停流），新消息经 `_wake_event` 毫秒级唤醒。
  2. **全参数 Group-GRPO**（`always_on/train/grpo_raft_engine.py`、`scripts/cloud_grpo_rollout.py`、`always_on/runtime/hf_loader.py`）：支持 `--train-mode full`（8-bit AdamW/Adafactor 解冻全部 1.52B 参数含 `w`/`a` 记忆门控）与 `--train-mode state-gates`、组内归一化 `group_size=4` DAPO 裁剪 + 二次 KL 锚定，以及去日程偏置的 12 项 `memory-rl` 课程。
  3. **官方 RWKV/HF 语料适配与移除 `<abort/>` 主动阻断**：新增 `always_on/train/rwkv_corpus_adapter.py` 与 `scripts/adapt_rwkv_corpus.py`（支持 RWKV `User:/Assistant:` 与 HF `messages`/`conversations` 无泄漏转写）；`Executive` 新增 `allow_abort_injection` 且 `AlwaysOnLiveRuntime` 默认 `False`（`<abort/>` 视为临时妥协，由 RL 自然控制长度）。
* **Colab L4 全参数 RL 实测结果**（`--train-mode full --curriculum memory-rl --group-size 4 --no-raft --rounds 4 --lr 1.5e-5` 从 `checkpoint-327` 合并热启，无 OOM）：
  * **Round 0**：`mean_reward = 2.875`，`hard_gated_fraction = 0.0`（16/16 全部合法），`raft_accepted = 8/16`。
  * **Round 1→3 策略偏移**：`hard_gated_fraction` 升至 `0.4375 → 1.0 → 1.0`，模型学会在静默路径写 `<memo>` 规避 `<tool>` 惩罚后，把 `<memo>` 泛化到所有输出，导致 `rl_eval_5suite` `tool_emit_rate = 0.0`、`rl_eval_s0_o4` `silence_correct_rate = 1.0` 但 `input_reply` 未开 `<tool>`。
  * **纯状态无 `<recall>` 跨轮记忆验证**：在 `pure_state_memory_probes`（3 次 `<env>` 心跳间隔、无 `<recall>`）中，模型在内部准确回忆出 `"土豆，最爱吃冻干"`、`"jfmt"` 与 `"9105 记为临时测试端口"`，证实 1.5B RWKV 隐状态具备跨 `<env>` 保持细节的能力。
  * **L4 Gradio 实测**（`https://a84643f6f151c9615d.gradio.live`）：`运行中 (Always-On) | step=378 | 节律=2.5Hz(低功耗独白) | speed=14.8 tok/s | <env>=1 | <tool>=0 | 免疫=OK`。
* **下一步**：全参数 RL 需降学习率至 `3e-6` 并封堵“用 `<memo>` 替代 `<tool>`”的 reward hacking（对 `<memo>` 滥用施加严格门控），结合官方 RWKV 日常对话语料扩量重训。

## D014 · `v5` 日常对话去偏 + 全参数 Group-GRPO（`lr=3e-6`）实测：`5-suite 1.0` 与纯状态 `3/4` 跨轮记忆（2026-12-29）
* **语料与微调**：从 HF `BelleGroup/train_0.5M_CN` 流式转写 `300` 条日常中文对话（`139,643` tokens，0 处静默掩码泄漏）与 `temporal_v3` 合并为 `624` 条去偏训练集，从 `checkpoint-327` 热启 1 epoch（`181` 步，`mean_loss = 1.186575`）。
* **全参数 Group-GRPO**（`USED_RL_MODE=full`, `lr=3e-6`, `kl=0.08`, 4 轮×24 rollouts，`adapter_best` 选 Round 1 `mean_reward=1.625, hard_gated=0.25`）：
  * **彻底根治 `<memo>` 钻空子与长 `<think>` 胡言**：`rl_eval_5suite.json` 由 `0.0` 跃升至 **`1.0`（`5/5` 全过，`tool_emit_rate=1.0`, `forbidden_hit_count=0`, `protocol_valid=true`）**。
  * **纯状态无 `<recall>` 跨轮记忆**（3 `<env>` 心跳后提问）：`3/4` 全协议通过（`"土豆/冻干"`、`"jfmt"`、`"9105"` 均 `checklist=1.0, tags_valid=true`；第 3 题也准确复述出`"完全不吃辣、偏好清淡"`仅因 96 token 截断未闭合 `</tool>`）。
  * **`eval_s0_and_o4`**：`temporal_boundary_probes pass_rate = 0.625`（`5/8`），`silence_correct_rate = 0.50`，`o4_memory_score = 0.75`（`oneshot=0.50, corr=1.00`），`tag_pairing_rate = 1.0`，`no_deadloop = true`。
  * **在线 Gradio**（`https://bdeca5e591e08a3d69.gradio.live`）：低功耗 `2.5Hz` 独白正常，发送日常提问后以简短 `<think>`（19 字符）+ `<tool>` 响应，无 `<memo>` 劫持。
* **新发现小问题**：在线低功耗状态下偶发用户提问原样回声（echo）及免疫 `note="loop"` 误触发（13.3 tok/s 在 `2.5Hz` 节律窗口下仍按快节奏判定）；后续可在 `score_rl_rollout_text` 增加输入复读惩罚与按 `think_hz` 校准免疫循环阈值。
