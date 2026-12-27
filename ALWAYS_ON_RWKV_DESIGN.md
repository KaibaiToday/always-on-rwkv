# 持续思考型 RWKV 智能体（Always-On RWKV Agent）方案设计

> ⚠️ **已被 `ARCHITECTURE.md` 取代（2026-12-09 决策更新）**
> 用户已确认：基座用本机 **RWKV-7 1.5B**（不是 2.9B）；**不限定场景**，当前只需能对话；**不接 remote_llm**；
> **时间感完全由外部 `<env>` 注入**（不做 tick / Δt 衰减改造）。
> 因此本文中关于 2.9B、`remote_llm`、`<tick/>`、连续时间改造的段落**均已作废**，请以 `ARCHITECTURE.md` 为准。
> 本文保留作为早期推导与外部证据（论文结论、训练路线、评测原则）的来源。

> v0.1 · 2026-12-09 · 面向 RWKV-7 2.9B / 本地 RTX 4060 8GB / 云端 Colab A100

---

## 0. 摘要（TL;DR）

**目标**：让 RWKV-7 2.9B 成为一个"常驻、持续思考、被动感知、主动输出"的智能体——启动后不停生成 `<think>` 内容；传感器 / 文本 / 工具结果以"观察"形式注入**同一条 token 流**并改变 state；只有当模型认为需要对外表达时，才通过 `<tools>` 调用对外输出。

**五条核心结论**

1. **可行，且不需要改架构。** 已有研究（*Never Stop Thinking*, arXiv:2609.17416）证明：一个约 200 行的"中断-恢复"编排器 + **不改权重**的文本模型，就能涌现"边听边想 / 边说边想"的连续时间认知，端到端延迟降低 19%（其目标场景降约 49%）。RWKV 的常数状态让这件事更便宜：无 KV cache、状态可快照 / 回滚 / 落盘 / 分支。
2. **编排器让行为"可能"，训练让行为"好"。** 同一篇论文最重要的教训：用 **LLM judge 训练会让模型"想得多、说得少"**，客观完成度反而下降；必须用**可验证目标**（checklist / 精确判分）+ **on-policy**（拒绝采样微调 / GRPO）+ **分类型 shaping 的奖励**。这直接决定本方案的训练路线与评测方式。
3. **RWKV 2.9B 的能力上限是首要风险。** 对策：收窄场景（专域常驻 agent）+ 全程可验证任务 + 允许把难题外包给远端大模型（`remote_llm` 工具）。
4. **本机现状需要先修正三处**（详见 §6）：工作区里的 `assets/models/model.safetensors` 实际是 24 层 / 2048 维的 **RWKV-7 1.5B**（HF 格式），不是 2.9B；`Config.toml` 中 `name = "model.st"` 与实际文件名不符；本机当前检测不到 `nvidia-smi`。
5. **8GB 显存跑 2.9B 常驻是可行的**：bf16 权重约 5.9GB + 状态约 22MB（fp32）+ 激活 <1GB；4060 级别实测 2.9B fp16 约 37–44 tok/s，8Hz 思考节拍只占约 20% 算力。

---

## 1. 目标定义与运行契约

### 1.1 三个能力

| 代号 | 能力 | 判定 |
|---|---|---|
| **A 连续性** | 无外部输入时也在推进（不是空转刷 token） | 长时间运行下思考内容有进展、不复读 |
| **B 中断恢复** | 任意 token 边界被观察打断后，能接上原思路并吸收新信息 | 打断后 3 个 token 内正确衔接、目标不丢 |
| **C 自主输出** | 输出时机由模型决定，且**只能**通过 `<tools>`；默认沉默 | 不该说时不说、该说时及时且正确 |

### 1.2 运行契约：编排器与模型的分工

- **编排器掌握时钟与 I/O**；模型只回答"下一个 token 是什么"。
- **观察（observation）四来源**：① 文本输入（可分片流式到达）；② 传感器事件；③ 异步工具结果；④ 心跳 tick（对应论文中 "TTS timeout" 的自省信号）。
- **打断规则**：只在 token 边界打断；`<tools>` 块内**不打断**（工具调用必须原子），输入排队到 `</tools>` 之后再注入；若工具块超长 / 畸形，编排器强制闭合 `</tools><abort/>` 并回一个错误结果。
- **输出节流**：每通道最小间隔、每分钟上限、`urgency` 分级；超限调用被拒绝并以 `<tool_result status="rejected">` 回流，让模型学会节制。

### 1.3 v1 非目标

原生多模态输入、多智能体并发、把长期知识存在 state 里（改用外部 `memory.*` 工具）、模型自改权重。

---

## 2. 为什么是 RWKV（以及代价）

| 维度 | RWKV-7 | Transformer |
|---|---|---|
| 常驻成本 | 状态固定：2.9B 约 540 万 float ≈ **11MB bf16 / 22MB fp32**；每 token 计算恒定 | KV cache 随时间线性增长，24h 常驻不现实 |
| 中断恢复 | 追加 token 即可，state 自动吸收历史 | 需 KV 续写（可行但缓存大） |
| 快照 / 回滚 / 分支 | 22MB 一份，可每秒存、可回滚、可做反事实分支 | 需复制整个 KV cache（GB 级） |
| 休眠 / 唤醒 | state 落盘即可 | 同上 |
| 训练 | 并行化训练；HF 集成支持 TRL SFT + LoRA；packing 边界即 state 边界 | 生态成熟 |
| 风险 | 长时漂移 / 复读、2.9B 能力弱、state 数值稳定性 | 上下文溢出 |

> 状态规模核算：32 层 × (40 头 × 64 × 64) = 5,242,880，加各层 shift 状态约 5.4M float。

---

## 3. 运行时架构

```
传感器 / 文本 / 工具结果 ──► Input Bus（优先级队列）──┐
                                                  ▼
          Tick Scheduler ──► Stream Assembler ──► Model Worker（RWKV + state）
                                                  │            │
                                  State Manager ◄─┘            ▼
                        （快照 / 回滚 / 落盘 / 软重置）    Parser + Grammar
                                                              │
                                                              ▼
                                                  Tool Router ──► 外部世界
                                                              │
                                                  <tool_result> 回流 Input Bus
```

| 组件 | 职责 |
|---|---|
| **Tick Scheduler** | 把真实时间离散化为 tick；自适应频率 |
| **Input Bus** | 优先级队列（user > tool_result > sensor > tick）；去重与合并（高频传感器事件合并为带统计的一条观察） |
| **Stream Assembler** | **唯一**的 token 组装器——数据生成、仿真器、线上运行时共用同一份代码，杜绝 train/serve skew |
| **Model Worker** | 逐步解码、持 state；支持强制注入 token、快照、恢复 |
| **Parser + Grammar** | 流式解析标签；进入 `<tools>` 后启用 JSON/BNF 约束解码 |
| **Tool Router** | 白名单 + 参数 schema 校验 + 沙箱执行 + 限流；结果异步回流 |
| **State Manager** | 快照环、回滚、落盘、软重置（consolidation） |
| **Monitor** | 漂移指标、复读检测、熔断 |

### 3.1 时间：tick 与自适应时钟

- 默认节拍 **8 Hz**（每 tick 产出 1 个 token）→ 约 28,800 token/小时、69 万 token/天。4060 上只占约 20% 算力。
- **自适应**：近期思考"信息增益"低（重复度高）→ 降到 2–4 Hz；事件密集 → 升到 12–16 Hz。信息增益可用 n-gram 新颖度近似。
- **tick 编码三选一（递进）**：
  - **A（先做）**：空闲拍注入 `<tick/>`，模型学会"没新信息就推进已有思路"。
  - **B（时间感知）**：注入带相对时间的 tick，如 `<tick dt="3.2s"/>`，或每 N 拍注入绝对时间 `<now>14:03:21</now>`。训练时对 dt 做**对数均匀采样**，推理时用真实 dt。
  - **C（研究项，Phase 4）**：连续时间 RWKV——把 Δt 作为额外输入加到 token embedding，或让衰减变为 `exp(-w·Δt)`，使 state 成为真正的连续时间动力系统（类似 LTC）。收益是"时间感"内生，风险是需要改 forward 并微调。

### 3.2 流协议（单一 token 流）

```
<|system|> 你是常驻智能体…可用工具: say, light.set, memory.write, remote_llm …
           对外输出只能通过 <tools>；没有必要时保持沉默。 </|system|>
<|goal|> 长期目标：看护客厅；异常时报告；无事时整理记忆。 </|goal|>
<tick/>
<think> 目标：看护客厅。当前无异常。先把"异常"的判定条件列一下：… </think>
<tick/><tick/>
<input src="user" id="7" pri="1">把客厅灯打开</input>
<think> 被打断。用户要开灯 → 调用 light.set。刚才正在列判定条件，稍后继续。 </think>
<tools>{"name":"light.set","args":{"room":"living","on":true}}</tools>
<tool_result id="7" status="ok">已打开</tool_result>
<tick/>
<think> 灯已开。继续列判定条件：温度 > 30℃ … </think>
```

要点：

- 打断时**强制闭合** `</think>`（若正处于思考块内）→ 注入观察 → 编排器重新打开 `<think>`。与论文的 interrupt-and-resume 一致；RWKV 无需担心 KV 保留，state 已含全部历史。
- 观察永远以 `</input>` / `</tool_result>` 完整边界结束。
- 标签先用**纯文本**（不改词表、不 resize embedding，LoRA 友好）；后续如需更强边界，再加 6–8 个 special token（必须同时扩 embedding 与 lm_head，且在 LoRA 之前做）。

### 3.3 输出通道与约束解码

- 唯一对外通道：`<tools>{json}</tools>`。
- **语法约束**：进入 `<tools>` 后用 JSON schema / BNF 约束解码（ai00 内置 `bnf_schema`；Python 侧可用 logits processor）。约束只保证"格式合法"，不保证"该说"——后者靠训练。
- 工具清单固定写在 system 段；Router 对错误调用返回 `<tool_result status="error">`，训练数据中包含这类**自我纠错轨迹**。
- 安全：白名单 + 参数 schema + 速率限制 + 危险动作 `confirm` 人工确认 + 沙箱执行。

### 3.4 状态管理（RWKV 的独门优势）

- 快照成本极低：22MB/份，每秒一份、保留 60 份环形缓冲仅约 1.3GB（放 CPU 内存或磁盘，**不占显存**）。
- 快照用途：① 复读 / 漂移时回滚；② **反事实分支**（同一前缀下"有事件 / 无事件"两条轨迹，用于训练与评测）；③ 休眠 / 唤醒（落盘）；④ 事故复盘。
- **软重置（consolidation）**：每 20–50k token 或每 30–60 分钟，让模型调用 `memory.write` 产出结构化摘要；编排器用 `system + goal + 摘要 + 最近 K 条观察` 重建 state，丢弃旧 state。这是抑制长时漂移的**主要**手段，必须在训练中显式教（"写得好、读得回"）。
- **监控指标**：各层 state 的 Frobenius 范数随时间曲线、logits 熵、rep-n 重复率、工具调用频率、`<tick>` 占比。阈值触发链：降温度 → 注入"内部提醒"观察（如 `<input src="system">你已重复同一想法 5 次，请换个角度或调用 memory.write</input>`）→ 回滚 → 软重置。

### 3.5 最小编排器骨架（伪代码）

```python
class AlwaysOnAgent:
    def __init__(self, model, tokenizer, tools, tick_hz=8):
        self.state = model.init_state()            # fp32 recurrent cache
        self.bus = PriorityQueue()                 # 观察队列
        self.snapshots = RingBuffer(maxlen=60)     # state 快照（CPU 侧）
        self.grammar = None                        # <tools> 内启用
        self.parser = StreamParser()

    async def run(self):
        while True:
            obs = self.bus.pop_ready()             # 高优先级观察优先
            if obs is not None:
                self.force_close_think()           # 强制闭合 </think>
                self.feed(obs.render())            # 注入 <input> / <tool_result>
                self.feed("<think>")               # 重新打开思考块
            else:
                self.feed("<tick/>")               # 心跳
            tok = self.model.step(self.state, grammar=self.grammar)
            self.parser.push(tok)
            if self.parser.in_tools():             # 工具块内：约束解码 + 不打断
                self.grammar = self.tools.schema
            if self.parser.tools_closed():
                call = self.parser.take_call()
                asyncio.create_task(self.router.exec(call))   # 异步，结果回流 bus
                self.grammar = None
            if self.monitor.alarm():
                self.state = self.snapshots.rollback()
            if self.clock.snapshot_due():
                self.snapshots.push(self.state.clone())
```

---

## 4. 训练方案

### 4.1 决定路线的外部证据

**来自 *Never Stop Thinking*（arXiv:2609.17416）**

1. 中断-恢复编排器（强制闭合 think → 注入观察 → 恢复解码）约 200 行，未改权重即可产生连续时间行为。
2. **LLM judge 训练会损害客观完成度**：judge 奖励"可见的推理"，模型把内容从"说"挪到"想"，客观 checklist 完成度下降；换成可验证目标后反转。
3. **coverage-preserving 原则**：听众听不到思考，所以重要内容必须出现在对外输出里 → 我们的对应版本：**重要内容必须出现在 `<tools>` 调用里**。
4. 轨迹级坏习惯（元推理外露、抢话、整条错误轨迹）只有**轨迹级拒绝采样**能修，token 级蒸馏修不了。
5. **奖励遗漏什么，优化就卖掉什么**：统一奖励"简洁"会侵蚀多跳工具链 → 奖励必须**分类型 shaping**。
6. 冲突子目标下 DPO 只能互相权衡；**on-policy GRPO + KL anchor** 能同时提升各维度（流式完成率 48% → 73±5%）。
7. 微调会带来**能力漂移**，需保守微调（混通用数据 / 降 lr / 信任域）并持续监控。

**来自 RWKV 社区 RLVR 实践（2026-10 研讨会）**

- bf16 直接写回权重可能把小幅更新**舍入掉** → 用 fp32 master weights，并**验证更新真的落地**（看参数差分，不只看 loss）。
- 模型对参数扰动敏感 → State-tuning / MiSS / NoRA / 单层更新 / 信任域都是可选稳定化手段。
- **复读 / 死循环是 RWKV 的典型退化**，Anti-Doom 类局部修复有效（配对评测中精确复读 63 → 0）。
- 异步 RLVR 必须管理**权重版本 + 递归状态失效**；训练（chunk-parallel）与推理（eager / TileLang）浮点顺序不同，需数值对齐。

### 4.2 训练数据（四类"长流"，不是单轮对话）

| 类型 | 目的 | 来源 | 规模建议 |
|---|---|---|---|
| **T1 格式与节拍** | 标签、tick、原子工具块、被打断后恢复 | 教师 LLM 按模板生成 + 规则校验 | 10–30M tokens |
| **T2 中断恢复** | 任意位置被打断后衔接 | 对完整轨迹**随机切点**注入观察，教师续写"衔接段" | 30–80M |
| **T3 输出决策** | 何时说 / 不说、提前说（anticipation）、不重复 | 仿真器 rollout + **可验证门控拒绝采样** | 50–200M（以 on-policy 为主） |
| **T4 长程与固化** | 跨数万 token 保持目标、写 / 读摘要、软重置后恢复 | 长流合成 + 真实 rollout | 20–50M |
| **T0 通用能力** | 防遗忘 | 开源 chat / reasoning 数据 | 占总量 20–30% |

**合成流水线**

1. 场景模板（看护、监控、助理、调度…）+ 工具清单 + **可验证目标（checklist）**。
2. 事件时间线：泊松过程生成事件（强度、优先级、分片到达）。
3. 教师**分段**生成：每段给定"当前摘要 + 事件 + 已有思考尾部"，产出下一段思考 / 工具调用；滑动摘要保证长程连贯（避免一次生成超长文本）。
4. 校验：标签闭合、JSON 合法、工具存在、无泄漏、重复率阈值、长度。
5. tokenize（**必须用模型自带的 `Rwkv7Tokenizer`**），打包 jsonl。

**Loss mask（关键）**

- 只对**模型自己生成**的 token 计 loss（think 正文、`<tools>` 内容等）；对编排器注入的 `<tick/>`、`<input>…</input>`、`<tool_result>…</tool_result>` 以及 `<think>` / `</think>` 开合标签**不计 loss 或降权**，避免模型学会"替用户说话 / 自己造观察"。
- 训练时随机化：中断位置（词中 / 句中 / 段中）、tick 密度、dt 跨度（对数均匀）、事件突发性。

### 4.3 阶段化训练（Curriculum）

| 阶段 | 内容 | 验收 |
|---|---|---|
| **S0 零训练基线** | G1l 2.9B + 协议提示 + 编排器，跑 1h→24h，量化"未训练能到什么程度"，收集失败模式 | 能持续生成、被打断不崩、`<tools>` 可解析 |
| **S1 格式 SFT（LoRA）** | T1 + T0；TRL `SFTTrainer`（`packing="bfd"`、`assistant_only_loss`、gradient checkpointing；**禁用 `wrapped` packing**，它会破坏 state 边界）；LoRA target `receptance/key/value/output`，r=16–64 | 格式合法率 > 95% |
| **S2 行为 SFT** | T2 + T3：教师数据冷启动 → 换成 on-policy 拒绝采样数据 | 中断恢复、沉默正确率显著优于基线 |
| **S3 长程** | chunked 训练 + recurrent-state 边界（packing 边界的 `position_ids` 重置即 state 边界），max_length 8k → 32k；加入 T4 与软重置样本 | 24h 无死循环、目标保持 ≥ 90% |
| **S4 on-policy RL** | 仿真器 rollout → 可验证奖励 → GRPO / DAPO（KL anchor + LoRA + 信任域） | 各维度同时提升 |
| **S5 迭代** | RAFT 式多轮拒绝采样微调，每轮从改进后的模型重新采样；监控通用能力漂移 | 收敛且无退化 |

**奖励设计（分类型，避免"统一简洁"陷阱）**

| 维度 | 奖励 | 说明 |
|---|---|---|
| 工具调用正确性 | 正确 +1 / 错误 −1 | 参数符合 schema 且与目标一致 |
| 时机（tool-lead） | 提前且正确 +；无必要提前 − | 早实体任务专用项 |
| 沉默 | 不该输出时输出 −；该输出时不输出 − | 直接对应"自主性" |
| 覆盖度 | checklist 覆盖率 | 重要内容必须进 `<tools>` |
| 复读 / 循环 | rep-n 惩罚 | RWKV 特有退化 |
| 格式 | 硬门控（非法直接判负） | 与约束解码配合 |
| 目标保持 | 探针问答（"你的目标是什么"） | 长程一致性 |
| 长度 | **仅**在"简洁免费"的任务上加 | 避免侵蚀多跳 |

### 4.4 训练配置（Colab A100 40GB 起步）

- **基座**：`RWKV/RWKV7-G1l-2.9B-20261031`（HF 格式，Apache-2.0；32 层 / 2560 维 / FFN 10240 / 40 头 × 64 / vocab 65536 / 训练上下文 34304）。源 `.pth`：`BlinkDL/rwkv7-g1/rwkv7-g1l-2.9b-20261031-ctx34304.pth`。
- **LoRA SFT**：bf16 前向 + **fp32 master weights**；r=32、α=64、lr 1e-4（全参 2e-5），warmup 3%、cosine；用梯度累积拼到 0.5–1M tokens/step；max_length 4096 起步 → 16384。
- **显存估算**：LoRA + grad checkpointing + 4096 ctx ≈ 15–22GB；全参 2.9B 需 8-bit Adam 或 ZeRO-2/3 + offload（bf16 权重 5.9 + 梯度 5.9 + 优化器 5.9~23.5GB）。
- **Rollout**：优先 vLLM（RWKV7 原生支持 2026-07 合入，含 state cache / batched prefill；社区另有 vllm-rwkv / Albatross 路线），批量采样 32–128 条轨迹；A100 上 2.9B 批量生成可达数千 tok/s。
- **数值对齐**：训练走 chunk-parallel WKV 路径、推理走 eager / TileLang，浮点顺序不同 → 上线前做 parity 校验；state 建议 fp32。
- **Colab 注意**：会话时长有限 → 每 200–500 step 存 checkpoint 到 Drive/GCS，数据分片、可断点续训；数据集与 tokenizer 缓存到持久盘。

---

## 5. 评测（必须客观、可验证）

- **不以 LLM judge 为主指标**（论文已证明它会奖励"可见推理"）。
- 自建 mini-ReactiveBench：
  - **Track A（交互）**：50–100 场景，事件脚本固定，**预注册**二元 checklist（只允许事实性条目，禁风格类）。
  - **Track B（可验证流式）**：算术 / 检索 / 早实体工具任务，精确判分；行为指标：tool-lead、覆盖率、沉默正确率。
  - **Track C（长程）**：24h 常驻，漂移曲线、复读率、目标保持探针、软重置后恢复质量。
- **回归**：通用指令 / 推理小集合，防能力漂移。
- **上线门槛建议**：格式合法率 ≥ 99%；无意义输出率 ≤ 5%；事件→输出延迟 P95 ≤ 2s；24h 无死循环；目标保持探针 ≥ 90%。

---

## 6. 硬件与部署分工

| 环节 | 环境 | 说明 |
|---|---|---|
| 编排器 / 仿真器 / 评测 | 本地 4060 8GB | Python asyncio；2.9B bf16 5.9GB + state 22MB + 激活 <1GB，可行；PyTorch 回退路径无需编译 kernel |
| 推理后端 | 本地 | 首选 HF `Rwkv7ForCausalLM`（`trust_remote_code`，recurrent cache 传回）；备选 ai00（Vulkan/DX12，支持 `bnf_schema` 约束解码与 `state` 文件） |
| 训练 | Colab A100 | LoRA SFT → 长程 → RL；vLLM 批量 rollout |
| 数据合成 | 云端 | 教师 API；合成结果本地 / 云端共用 |

**本机待修正项（开工前先处理）**

1. `assets/models/model.safetensors` 是 24 层 / 2048 维 → **1.5B**，不是 2.9B。需下载 G1l 2.9B（bf16 约 5.9GB）。
2. `assets/configs/Config.toml` 中 `name = "model.st"` 与实际文件名不符：ai00 期望 `.st` 格式，HF 格式需转换（或直接改用 Python 运行时）。
3. 本机当前**检测不到 `nvidia-smi`** → 需确认 4060 测试机是否就是本机。
4. ai00 的 state 只能加载**预置** state 文件（`admin/models/load`），**不支持运行中导出 / 回滚任意 state** → 常驻 agent 的快照 / 回滚要用 Python worker（或自行基于 web-rwkv 封装）。

---

## 7. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 2.9B 能力不足 | 工具调用 / 规划错误多 | 收窄场景；`remote_llm` 工具外包难题；云端用 7.2B 做对照，区分"能力问题"与"训练问题" |
| 长时漂移 / 复读 | 思考退化、输出垃圾 | tick 自适应 + rep penalty + 复读检测 + 内部提醒观察 + 快照回滚 + 定期软重置 + Anti-Doom 类修复 |
| 训练 / 推理不一致 | 上线行为崩坏 | 数据生成、仿真、线上**共用同一 Stream Assembler**；parity 校验；state fp32 |
| 奖励被钻空子 | 沉默到底 / 刷工具 | 分类型 shaping + 沉默正确率 + 覆盖率项；每轮人工抽检 |
| 数据合成成本 | 预算 / 时间 | 教师数据只做冷启动（10–30M tokens）；主力靠 on-policy 拒绝采样（可验证、便宜） |
| 工具安全 | 误动作 | 白名单 + schema + 限流 + 危险操作确认 + 沙箱 |
| 显存 / 会话时长 | 训练中断 | LoRA 优先；checkpoint 频繁；数据分片 |

---

## 8. 里程碑

| 里程碑 | 时间 | 交付 | 验收 |
|---|---|---|---|
| **M1** | 第 1 周 | 编排器 v0 + 仿真器 v0 + S0 零训练基线 | 本地跑通 1h→24h；产出失败模式清单 |
| **M2** | 第 2 周 | 数据流水线 v1（T1/T2，10–30M tokens）+ 评测 harness | 格式合法率 > 95% |
| **M3** | 第 3 周 | S1/S2 LoRA；零训练 vs SFT 对比；首轮拒绝采样 | 中断恢复、沉默正确率显著优于基线 |
| **M4** | 第 4–5 周 | 长程训练 + 软重置 + 漂移治理；S4 GRPO | 24h 无死循环、目标保持 ≥ 90% |
| **M5** | 第 6 周 | 接真实输入源（传感器 / 文本）与工具沙箱；监控面板 | 灰度常驻 |

---

## 9. 需要你确认的决策点

1. **基座**：直接用 G1l 2.9B（最新，2026-10-31）？还是先用现成的 1.5B 跑通全流程再换 2.9B？
2. **场景范围**：先做哪类常驻任务（看护 / 监控、桌面助理、聊天陪伴、调度）？决定工具清单与 checklist。
3. **词表**：是否允许新增 special token（需扩 embedding / lm_head，且必须在 LoRA 之前做）？
4. **难题外包**：是否接受 `remote_llm` 工具调用远端大模型？这会显著降低 2.9B 的能力压力。
5. **时间感知**：先做离散 tick（A/B），还是直接上连续时间 Δt 改造（C，研究风险高）？

---

## 附录 A：参考与出处

- *Never Stop Thinking: Continuous-Time Language Agents* — arXiv:2609.17416；代码 <https://github.com/19PINE-AI/never-stop-thinking>
- RWKV7-G1l-2.9B-20261031 模型卡（HF Transformers 格式、TRL SFT / LoRA 用法、recurrent cache）— <https://huggingface.co/RWKV/RWKV7-G1l-2.9B-20261031>
- RWKV-7 "Goose" 论文 — arXiv:2503.14456
- RWKV-7 RLVR 后训练与 RL 经验分享（数值精度、Anti-Doom、异步 RLVR、状态管理）— <https://www.rwkv.cn/news/read/23423443>
- Ai00 API 文档（`state` / `bnf_schema` / `bias` / `stop`）— <https://www.rwkv.cn/tutorials/intermediate/ai00/Ai00-API>
- vLLM 原生 RWKV7 支持（state cache / batched prefill）— <https://github.com/vllm-project/vllm/pull/49875>
- RWKV 推理性能数据（4060Ti 8GB：2.9B fp16 ≈ 37–44 TPS，5.5–5.9GB）— <https://www.rwkv.cn/docs/RWKV-Performance-Data/nvidia>
- RWKV-7 G1 系列模型说明 — <https://mp.weixin.qq.com/s/wkjp-tvOlsno5z5O_0cqmg>
