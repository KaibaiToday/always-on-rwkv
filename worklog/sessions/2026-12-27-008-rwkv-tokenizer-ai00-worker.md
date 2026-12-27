# Session 008 · Phase 3.1 RwkvWorldTokenizer 与 Ai00HttpWorker

* **日期**：2026-12-27
* **完成项**：
  * `always_on/core/rwkv_tokenizer.py`：纯 Python 字节级 Trie 最长匹配分词器，加载真实 65,529 词表 `rwkv_vocab_v20230424.json`（兼容 `str` 与 `list[int]` 字节条目）。
  * `always_on/runtime/ai00_worker.py`：实现 `Ai00HttpWorker`（对接 `/api/oai/v1/completions`、chunk 预取缓冲与抢占清空、声明降级 `WorkerCapabilities`）。
  * `tests/test_rwkv_tokenizer.py` & `tests/test_ai00_worker.py`：新增 4 项单元测试（含真实词表往返与 `httpx.MockTransport`）。
* **验证**：`pytest -v` → 49 passed（沙箱内 `ai00-server.exe` 端口探测超时，已记入 `DECISIONS.md` D003）。
