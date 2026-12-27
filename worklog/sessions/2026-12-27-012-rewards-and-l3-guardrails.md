# Session 012 · Phase 4.2 可验证奖励与 L3 夜间巩固护栏

* **日期**：2026-12-27
* **完成项**：
  * `always_on/train/rewards.py`：实现 `RewardOutcome` 与 `compute_verifiable_reward()`（标签硬门控、防全沉默/防刷屏/防 `think_leak`、`<recall>` 命中利用与噪声忽略奖励）。
  * `always_on/train/consolidate_l3.py`：实现 `L3ConsolidationPipeline`（过滤 `candidates.jsonl`、1:4 新旧交错重放、通用/协议/人格回归否决门控、版本化切换清单）。
  * `tests/test_rewards_and_l3.py`：新增 2 项单元测试。
* **验证**：`pytest -v` → 59 passed in 1.21s。
* **交接**：下一步进入 Slice F（`memory/sleep.py` 离线重放 + `eval/scenarios.py` 20 场景全量评测套件）。
