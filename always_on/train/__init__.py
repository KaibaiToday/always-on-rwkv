"""Offline training pipelines (synthesis, dataset packing, rewards, L3 guardrails)."""

from always_on.train.consolidate_l3 import (
    ConsolidationPlan,
    L3ConsolidationConfig,
    L3ConsolidationPipeline,
    RegressionReport,
)
from always_on.train.dataset import (
    PackedSequence,
    TrainingSample,
    build_training_sample,
    export_samples_jsonl,
    load_samples_jsonl,
    pack_bfd,
)
from always_on.train.rewards import RewardBreakdown, RewardOutcome, compute_verifiable_reward
from always_on.train.synth import (
    sample_log_uniform_dt,
    synthesize_trajectory,
    validate_trajectory,
)

__all__ = [
    "ConsolidationPlan",
    "L3ConsolidationConfig",
    "L3ConsolidationPipeline",
    "PackedSequence",
    "RegressionReport",
    "RewardBreakdown",
    "RewardOutcome",
    "TrainingSample",
    "build_training_sample",
    "compute_verifiable_reward",
    "export_samples_jsonl",
    "load_samples_jsonl",
    "pack_bfd",
    "sample_log_uniform_dt",
    "synthesize_trajectory",
    "validate_trajectory",
]
