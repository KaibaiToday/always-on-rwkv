# Session 2026-12-29-063 — 专项语料 `temporal_v2`、云端 T4 S0→SFT→GRPO/RAFT 与 O4 门禁实测

* **目标**：显式化 `DEFAULT_SYSTEM_PROMPT`，合成 `<env>` 时间感因果对齐与 `<env>`/`<input>` 区分专项语料，并在云端 GPU 实跑 S0 基线、增量 LoRA SFT、实模 S4 GRPO / S5 RAFT 与 O4 门禁评估。
* **完成内容**：
  1. 更新 `always_on/core/protocol.py` 中 `DEFAULT_SYSTEM_PROMPT`，明确 `<env t/dt/idle>` 为系统时钟心跳（非用户发言）及 `<input>` 为真实用户输入。
  2. 为 `always_on/train/llm_synth.py` 增加 `QuotaExhaustedError` 与 Bearer 鉴权，新增 `always_on/train/temporal_synth.py` 与 `scripts/synth_temporal_corpus.py`，通过 Magpie API（`qoder-cn/qmodel_latest`）合成 `datasets/temporal_v2/`（`72` 条 I1–I8 零拒收专项轨迹，与 `magpie_v1` 混合共 `288` 条）。
  3. 新增 `scripts/eval_s0_and_o4.py`（8 项时间/边界探针 + 24h 加速耐力 + O4 记忆门禁 + §10.4 门禁）及 `HFModelGRPORaftBackend`（`--live-model`），并导出 `always_on/immunity/monitor.py` 的 `compute_rep4`/`compute_think_leak`。
  4. 在 Colab Tesla T4（高 RAM）实跑完成：S0 基线（`o4_memory_score=0.25`, `rep4=0.3509`）→ `temporal_only` 增量 SFT（`72` 步, `mean_loss=2.030956`）→ S4/S5 实模 GRPO+RAFT（2 轮, `raft_mean_reward=3.0`）→ 终态评测（5 项套件 `pass_rate=1.0`，`o4_memory_score=0.625 -> PROCEED_O5_L3`，24h `rep4=0.1228`）。记录 `D009` 并更新 `ROADMAP.md`。
* **验证**：`scripts.audit_repo` 通过（`passed: true`）；`pytest -q` 全量通过（`145 passed`）。
* **下一步**：在推理终止条件与训练中修复 `</think>` 后惯性输出 `<tool>` 导致的沉默失败（`silence_correct_rate=0.0`），并在 RTX 4060 / L4 上用 `mixed_s3_train.jsonl` 复训与重测 §10.4 门禁。
