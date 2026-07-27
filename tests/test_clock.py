"""Tests for the decision engine's clock seam.

The point of these is not that the clock works — trading-py-commons covers
that — but that the *service* reads time through it, and that the naive/aware
distinction is preserved. Getting that wrong raises TypeError at the
comparison sites, or silently makes a gate compare against the wall.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from trading_commons.clock import ManualClock, SystemClock

from decision_engine import clock


SIMULATED = datetime(2021, 3, 1, 14, 30, tzinfo=UTC)


@pytest.fixture(autouse=True)
def restore_clock():
    """Never leak a simulated clock into another test."""
    yield
    clock.reset()


# --- accessors ---------------------------------------------------------------


def test_defaults_to_real_clock():
    assert isinstance(clock.get_clock(), SystemClock)
    assert abs((datetime.now(UTC) - clock.now()).total_seconds()) < 60


def test_now_is_aware_utcnow_is_naive():
    """The whole refactor hinges on this distinction."""
    clock.set_clock(ManualClock(SIMULATED))

    assert clock.now().tzinfo is not None, "now() must stay aware"
    assert clock.utcnow().tzinfo is None, "utcnow() must stay naive"
    assert clock.now() == SIMULATED
    assert clock.utcnow() == SIMULATED.replace(tzinfo=None)


def test_naive_and_aware_values_are_usable_in_their_own_comparisons():
    """A mismatch here is the TypeError the mapping exists to prevent."""
    clock.set_clock(ManualClock(SIMULATED))

    # naive vs naive (state_manager, service, ranker style)
    stored_naive = clock.utcnow() - timedelta(minutes=5)
    assert (clock.utcnow() - stored_naive).total_seconds() == 300

    # aware vs aware (trade_planner style)
    stored_aware = clock.now() - timedelta(hours=2)
    assert (clock.now() - stored_aware).total_seconds() == 7200


def test_timestamp_matches_the_simulated_instant():
    clock.set_clock(ManualClock(SIMULATED))

    assert clock.timestamp() == SIMULATED.timestamp()
    # If it had fallen through to the wall clock this would be ~now.
    assert datetime.now(UTC).timestamp() - clock.timestamp() > 365 * 24 * 3600


def test_set_clock_ignores_none():
    clock.set_clock(ManualClock(SIMULATED))
    clock.set_clock(None)

    assert clock.now() == SIMULATED


def test_reset_restores_real_clock():
    clock.set_clock(ManualClock(SIMULATED))
    clock.reset()

    assert isinstance(clock.get_clock(), SystemClock)


def test_to_naive_utc():
    assert clock.to_naive_utc(None) is None
    assert clock.to_naive_utc(SIMULATED) == SIMULATED.replace(tzinfo=None)
    naive = datetime(2021, 3, 1, 14, 30)
    assert clock.to_naive_utc(naive) == naive


# --- configure_from_env ------------------------------------------------------


def test_configure_from_env_defaults_to_real(monkeypatch):
    monkeypatch.delenv("CLOCK_MODE", raising=False)

    installed = clock.configure_from_env(None)

    assert isinstance(installed, SystemClock)
    assert isinstance(clock.get_clock(), SystemClock)


def test_configure_from_env_replay_installs_simulated_clock(monkeypatch):
    monkeypatch.setenv("CLOCK_MODE", "replay")

    class FakeRedis:
        def get(self, key):
            return "2021-03-01T14:30:00Z"

    installed = clock.configure_from_env(FakeRedis())

    assert not isinstance(installed, SystemClock)
    assert clock.now() == SIMULATED
    assert clock.utcnow() == SIMULATED.replace(tzinfo=None)


def test_configure_from_env_replay_raises_when_time_unavailable(monkeypatch):
    """A misconfigured replay must die at startup, not run on today's date."""
    monkeypatch.setenv("CLOCK_MODE", "replay")

    class EmptyRedis:
        def get(self, key):
            return None

    with pytest.raises(Exception, match="is not set"):
        clock.configure_from_env(EmptyRedis())


# --- the gates actually read it ---------------------------------------------


def test_stale_signal_eviction_uses_simulated_time():
    """The gate must age off simulated time, not the wall."""
    from decision_engine.state_manager import StateManager

    manual = ManualClock(SIMULATED)
    clock.set_clock(manual)
    sm = StateManager()
    sm.record_signal("AAPL", _signal())
    assert sm.get_state("AAPL").current_signal is not None

    # Advance simulated time past the staleness window. The wall clock has
    # barely moved, so this only passes if the gate reads the clock.
    manual.advance(hours=1)
    sm.clear_stale_signals(max_age_seconds=300)

    assert sm.get_state("AAPL").current_signal is None


def test_stale_signal_survives_when_simulated_time_has_not_advanced():
    """The mirror case: no simulated time passing means no eviction."""
    from decision_engine.state_manager import StateManager

    clock.set_clock(ManualClock(SIMULATED))
    sm = StateManager()
    sm.record_signal("AAPL", _signal())

    sm.clear_stale_signals(max_age_seconds=300)

    assert sm.get_state("AAPL").current_signal is not None


def test_position_entry_date_uses_simulated_time():
    from decision_engine.state_manager import StateManager

    clock.set_clock(ManualClock(SIMULATED))
    sm = StateManager()

    sm.open_position("AAPL", price=100.0, shares=10.0)

    pos = sm.get_position("AAPL")
    assert pos is not None
    assert pos.entry_date == SIMULATED.replace(tzinfo=None)
    assert pos.entry_date.tzinfo is None, "entry_date must stay naive"


def test_scale_in_date_uses_simulated_time():
    from decision_engine.state_manager import StateManager

    manual = ManualClock(SIMULATED)
    clock.set_clock(manual)
    sm = StateManager()
    sm.open_position("AAPL", price=100.0, shares=10.0)

    manual.advance(days=3)
    sm.add_to_position("AAPL", price=105.0, shares=5.0)

    pos = sm.get_position("AAPL")
    assert pos.last_scale_in_date == (SIMULATED + timedelta(days=3)).replace(tzinfo=None)


def _signal():
    """Minimal aggregated signal for state-manager tests."""
    from decision_engine.models.signals import AggregatedSignal, SignalType

    return AggregatedSignal(
        symbol="AAPL",
        signal_type=SignalType.BUY,
        aggregate_confidence=0.9,
        primary_reasoning="test",
        contributing_signals=[],
        timestamp=clock.utcnow(),
    )
