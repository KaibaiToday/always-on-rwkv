"""Unit tests for S5 RAFT rejection-sampling loop."""

from always_on.core.assembler import StreamAssembler, Utf8ByteTokenizer
from always_on.train.raft_loop import RaftCandidate, select_raft_round
from always_on.train.rewards import RewardOutcome
from always_on.train.synth import synthesize_trajectory


def test_raft_rejection_sampling_filters_invalid_and_low_reward() -> None:
    asm = StreamAssembler(tokenizer=Utf8ByteTokenizer())
    good_segs = synthesize_trajectory("T3", asm, seed=0)
    bad_segs = [asm.render_preamble("g"), asm.render_think_body("bad<env/>")]

    candidates = [
        RaftCandidate(
            sample_id="c_best",
            task_type="T3",
            segments=good_segs,
            outcome=RewardOutcome(tags_valid=True, checklist_score=1.0, recall_used_correctly=True),
        ),
        RaftCandidate(
            sample_id="c_mid",
            task_type="T3",
            segments=good_segs,
            outcome=RewardOutcome(tags_valid=True, checklist_score=0.6),
        ),
        RaftCandidate(
            sample_id="c_low",
            task_type="T3",
            segments=good_segs,
            outcome=RewardOutcome(tags_valid=True, checklist_score=0.0, silence_correct=False),
        ),
        RaftCandidate(
            sample_id="c_bad_proto",
            task_type="T3",
            segments=bad_segs,
            outcome=RewardOutcome(tags_valid=True, checklist_score=1.0),
        ),
    ]

    res = select_raft_round(candidates, max_length=2048, top_fraction=0.5, min_reward=0.0)
    assert len(res.accepted_samples) == 1
    assert res.accepted_samples[0].sample_id == "c_best"
    assert res.rejected_count == 3
    assert len(res.packed_sequences) == 1
    assert res.mean_accepted_reward > 2.0
