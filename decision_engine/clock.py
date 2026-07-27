"""Process-wide time source for the decision engine.

Every relative-duration gate in this service — signal debounce, ranking
interval, context staleness, earnings staleness, stale-signal and stale-state
eviction, tier cache TTL — compares *now* against a stored instant. Reading
that "now" from the wall clock makes the service impossible to replay: driving
five years of history past a 2026 wall clock means the debounce never
suppresses, no staleness gate ever fires, and the trade plan's validity window
is nonsense. See ``e2e-replay`` for what this enables.

Why a module-level accessor rather than constructor injection
------------------------------------------------------------
The time reads are spread across module-level functions
(``trade_planner._end_of_trading_day``) and dataclass methods
(``Position.add_shares``) that have no constructor to thread a clock through.
Threading one everywhere would be a large, risky diff across code that sizes
positions and sets stops. A single process-wide source keeps the change to
*where* time comes from, never *what* the logic does.

Naive vs aware
--------------
This module deliberately offers three accessors that are **exact drop-in
replacements** preserving the tz-awareness each call site already had:

===========================  ==========================  =================
Call site used               Replace with                 Returns
===========================  ==========================  =================
``datetime.utcnow()``        :func:`utcnow`               naive UTC
``datetime.now(timezone.utc)``  :func:`now`               aware UTC
``time.time()``              :func:`timestamp`            float epoch
===========================  ==========================  =================

Mixing these up raises ``TypeError: can't subtract offset-naive and
offset-aware datetimes`` at the comparison sites, so the mapping is not
cosmetic — it is what keeps the refactor behaviour-preserving.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from trading_commons.clock import Clock, SystemClock, from_env

logger = logging.getLogger(__name__)

_lock = threading.RLock()
_clock: Clock = SystemClock()


def get_clock() -> Clock:
    """Return the process-wide clock (the real system clock by default)."""
    with _lock:
        return _clock


def set_clock(clock: Clock) -> None:
    """Replace the process-wide clock.

    Intended for wiring and tests. Passing ``None`` is ignored rather than
    leaving the process without a clock.
    """
    global _clock
    if clock is None:
        return
    with _lock:
        _clock = clock


def reset() -> None:
    """Restore the real system clock. For tests."""
    global _clock
    with _lock:
        _clock = SystemClock()


def configure_from_env(redis_client: Any = None) -> Clock:
    """Install the clock selected by ``CLOCK_MODE``.

    Returns the real system clock unless ``CLOCK_MODE=replay``, in which case
    simulated time is read from Redis. Raises if replay is requested but
    simulated time cannot be read, so a misconfigured replay fails at startup
    instead of producing a whole run quietly stamped with today's date.
    """
    clock = from_env(redis_client)
    set_clock(clock)
    if not isinstance(clock, SystemClock):
        logger.warning(
            "CLOCK_MODE=replay — decision engine is running on SIMULATED time (%s). "
            "This must never be set in production.",
            clock.now().isoformat(),
        )
    return clock


# ---------------------------------------------------------------------------
# Drop-in accessors
# ---------------------------------------------------------------------------


def now() -> datetime:
    """Aware UTC now. Drop-in for ``datetime.now(timezone.utc)``."""
    return get_clock().now()


def utcnow() -> datetime:
    """Naive UTC now. Drop-in for ``datetime.utcnow()``.

    The naive form is preserved because the values it is compared against
    across this service (signal timestamps, state ``last_update``, position
    ``entry_date``) are themselves naive. Returning an aware datetime here
    would raise ``TypeError`` at every one of those comparisons.
    """
    return get_clock().now().replace(tzinfo=None)


def timestamp() -> float:
    """Epoch seconds. Drop-in for ``time.time()``."""
    return get_clock().now().timestamp()


def to_naive_utc(value: Optional[datetime]) -> Optional[datetime]:
    """Normalise an arbitrary datetime to naive UTC, or pass through ``None``."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)
