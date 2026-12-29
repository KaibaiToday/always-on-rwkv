"""Unit tests for ForbiddenPhraseLogitsFilter, NLL content_span math, and parity harness."""

import numpy as np
import pytest

from always_on.runtime.hf_worker import (
    ForbiddenPhraseLogitsFilter,
    check_prefill_eager_parity,
    compute_content_span_nll,
)


def test_forbidden_phrase_logits_filter_masks_orchestrator_completions() -> None:
    vocab = ["a", "<", "env", "v", "input", "tool", "b", " "]
    flt = ForbiddenPhraseLogitsFilter(vocab_decode_fn=lambda tid: vocab[tid], vocab_size=len(vocab))
    logits = np.zeros(len(vocab), dtype=np.float32)

    # Standalone '<' must remain allowed
    out_after_a = flt.apply_numpy(logits, recent_text="a ", in_tool=False)
    assert np.isfinite(out_after_a[1])  # '<'

    # Completing '<en' + 'v' must be masked to -inf
    out_after_en = flt.apply_numpy(logits, recent_text="<en", in_tool=False)
    assert np.isneginf(out_after_en[3])  # 'v'
    assert np.isfinite(out_after_en[0])  # 'a'

    # '<tool' is allowed outside <tool>, masked inside <tool>
    out_outside = flt.apply_numpy(logits, recent_text="<", in_tool=False)
    assert np.isfinite(out_outside[5])  # 'tool'
    out_inside = flt.apply_numpy(logits, recent_text="<", in_tool=True)
    assert np.isneginf(out_inside[5])  # 'tool'
    assert np.isneginf(out_inside[2])  # 'env'


def test_content_span_nll_and_parity_report() -> None:
    # 4 tokens, vocab=3. Construct logits where token 2 at idx 1 has high NLL
    logits_chunk = np.array(
        [
            [2.0, 0.0, 0.0],  # target 0 -> low NLL
            [0.0, 0.0, 5.0],  # target 1 -> high NLL (~5.01)
            [0.0, 5.0, 0.0],  # target 1 -> low NLL (~0.01)
            [2.0, 0.0, 0.0],  # target 0 -> low NLL
        ],
        dtype=np.float32,
    )
    tokens = [0, 1, 1, 0]
    mean_span, per_tok = compute_content_span_nll(logits_chunk, tokens, content_span=(1, 3))
    assert len(per_tok) == 4
    assert mean_span == pytest.approx((per_tok[1] + per_tok[2]) / 2.0)

    # Parity pass when within tol=1e-2
    logits_eager_ok = logits_chunk + 1e-4
    rep_ok = check_prefill_eager_parity(logits_chunk, logits_eager_ok, tokens, tol=1e-2)
    assert rep_ok.passed is True
    assert rep_ok.max_logits_diff < 1e-2

    # Parity fail when drift > tol
    logits_eager_bad = logits_chunk + 0.1
    rep_bad = check_prefill_eager_parity(logits_chunk, logits_eager_bad, tokens, tol=1e-2)
    assert rep_bad.passed is False


def test_forbidden_phrase_logits_filter_65k_fast_path_and_exactness() -> None:
    import time

    vocab = [f"tok_{i}" for i in range(65500)] + ["<env", "<", "e", "nv", "v", "in", "put", "tool", "<tool"]
    flt = ForbiddenPhraseLogitsFilter(vocab_decode_fn=lambda tid: vocab[tid], vocab_size=len(vocab))

    t0 = time.perf_counter()
    for _ in range(200):
        res = flt.blocked_token_ids("普通中文输出", in_tool=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0  # 200 calls across 65k vocab must stay well under 50ms
    assert vocab.index("<env") in res

    res_en = flt.blocked_token_ids("<e", in_tool=False)
    assert vocab.index("nv") in res_en
    assert vocab.index("e") not in res_en

    # Fast-path blocked_extra_token_ids matches blocked_token_ids minus always-blocked base set
    assert flt.blocked_extra_token_ids("普通中文输出", in_tool=False) == []
    extra_en = flt.blocked_extra_token_ids("<e", in_tool=False)
    assert vocab.index("nv") in extra_en
    assert vocab.index("<env") not in extra_en
    base_normal = set(flt._always_blocked_normal)
    assert sorted(base_normal | set(extra_en)) == res_en
