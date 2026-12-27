"""Expression layer (outbox rate-limiting, deduplication, audit)."""

from always_on.expression.outbox import Outbox

__all__ = ["Outbox"]
