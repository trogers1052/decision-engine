"""Supplementary StateManager tests — signals, eviction, summary, scale-in."""

from datetime import datetime, timedelta, timezone

from decision_engine.state_manager import StateManager, SignalHistory, PositionInfo
from decision_engine.models.signals import Signal, AggregatedSignal
from decision_engine.rules.base import SignalType


def now():
    return datetime.now(timezone.utc)


def make_signal(rule="rsi_oversold", stype=SignalType.BUY, conf=0.7):
    return Signal(
        rule_name=rule, rule_description="desc", signal_type=stype,
        confidence=conf, reasoning="r", contributing_factors={}, timestamp=now(),
    )


def make_agg(symbol="AAPL", stype=SignalType.BUY, ts=None, signals=None):
    return AggregatedSignal(
        symbol=symbol, signal_type=stype, aggregate_confidence=0.7,
        primary_reasoning="r", contributing_signals=signals or [make_signal()],
        timestamp=ts or now(), rules_triggered=1, rules_evaluated=2,
    )


class TestSignalHistory:
    def test_add_and_get_last(self):
        h = SignalHistory(symbol="AAPL")
        s1 = make_signal(stype=SignalType.BUY)
        s2 = make_signal(stype=SignalType.SELL)
        h.add_signal(s1)
        h.add_signal(s2)
        assert h.get_last_signal() is s2
        assert h.get_last_signal(SignalType.BUY) is s1

    def test_get_last_none_when_empty(self):
        h = SignalHistory(symbol="AAPL")
        assert h.get_last_signal() is None

    def test_get_recent_signals(self):
        h = SignalHistory(symbol="AAPL")
        for _ in range(5):
            h.add_signal(make_signal())
        assert len(h.get_recent_signals(3)) == 3


class TestIndicatorsAndSignals:
    def test_update_indicators(self):
        sm = StateManager()
        ts = now()
        sm.update_indicators("AAPL", {"RSI_14": 30.0}, ts)
        state = sm.get_state("AAPL")
        assert state.last_indicators["RSI_14"] == 30.0
        assert state.last_update == ts

    def test_record_signal_updates_history(self):
        sm = StateManager()
        agg = make_agg("AAPL", signals=[make_signal(), make_signal()])
        sm.record_signal("AAPL", agg)
        state = sm.get_state("AAPL")
        assert state.current_signal is agg
        assert len(state.signal_history.get_recent_signals()) == 2

    def test_get_all_current_signals(self):
        sm = StateManager()
        sm.record_signal("AAPL", make_agg("AAPL"))
        sm.get_state("MSFT")  # no signal
        result = sm.get_all_current_signals()
        assert "AAPL" in result and "MSFT" not in result

    def test_get_symbols_with_signal(self):
        sm = StateManager()
        sm.record_signal("AAPL", make_agg("AAPL", SignalType.BUY))
        sm.record_signal("MSFT", make_agg("MSFT", SignalType.SELL))
        assert sm.get_symbols_with_signal(SignalType.BUY) == ["AAPL"]
        assert sm.get_symbols_with_signal(SignalType.SELL) == ["MSFT"]


class TestStaleClearing:
    def test_clear_stale_signals(self):
        sm = StateManager()
        # clear_stale_signals uses naive datetime.utcnow() internally
        old = make_agg("AAPL", ts=datetime.utcnow() - timedelta(seconds=600))
        sm.record_signal("AAPL", old)
        sm.clear_stale_signals(max_age_seconds=300)
        assert sm.get_state("AAPL").current_signal is None

    def test_clear_stale_keeps_fresh(self):
        sm = StateManager()
        fresh = make_agg("AAPL", ts=datetime.utcnow())
        sm.record_signal("AAPL", fresh)
        sm.clear_stale_signals(max_age_seconds=300)
        assert sm.get_state("AAPL").current_signal is fresh


class TestEviction:
    def test_no_eviction_below_threshold(self):
        sm = StateManager()
        sm.get_state("AAPL")
        sm.evict_stale_states()
        assert "AAPL" in sm.get_all_symbols()

    def test_evicts_stale_when_over_capacity(self):
        sm = StateManager()
        old_ts = datetime.utcnow() - timedelta(hours=24)
        threshold = int(sm.MAX_TRACKED_SYMBOLS * 0.8) + 5
        for i in range(threshold):
            sym = f"SYM{i}"
            sm.update_indicators(sym, {"RSI_14": 50.0}, old_ts)
        count_before = len(sm.get_all_symbols())
        sm.evict_stale_states(max_age_seconds=3600)
        assert len(sm.get_all_symbols()) < count_before

    def test_position_never_evicted(self):
        sm = StateManager()
        old_ts = datetime.utcnow() - timedelta(hours=24)
        threshold = int(sm.MAX_TRACKED_SYMBOLS * 0.8) + 5
        for i in range(threshold):
            sm.update_indicators(f"SYM{i}", {"RSI_14": 50.0}, old_ts)
        sm.open_position("SYM0", 100.0, 10)
        sm.update_indicators("SYM0", {"RSI_14": 50.0}, old_ts)
        sm.evict_stale_states(max_age_seconds=3600)
        assert "SYM0" in sm.get_all_symbols()


class TestSummary:
    def test_get_summary(self):
        sm = StateManager()
        sm.record_signal("AAPL", make_agg("AAPL", SignalType.BUY))
        sm.record_signal("MSFT", make_agg("MSFT", SignalType.SELL))
        sm.record_signal("GOOG", make_agg("GOOG", SignalType.WATCH))
        sm.open_position("AAPL", 100.0, 10)
        summary = sm.get_summary()
        assert summary["buy_signals"] == 1
        assert summary["sell_signals"] == 1
        assert summary["watch_signals"] == 1
        assert summary["open_positions"] == 1
        assert summary["total_symbols"] == 3


class TestPositions:
    def test_add_to_position_scale_in(self):
        sm = StateManager()
        sm.open_position("AAPL", 100.0, 10)
        info = sm.add_to_position("AAPL", 120.0, 10)
        assert info is not None
        assert info.total_shares == 20
        assert info.avg_cost_basis == 110.0
        assert info.scale_in_count == 1

    def test_add_to_position_no_existing(self):
        sm = StateManager()
        assert sm.add_to_position("AAPL", 100.0, 10) is None

    def test_close_position_no_position(self):
        sm = StateManager()
        sm.get_state("AAPL")
        assert sm.close_position("AAPL") is None

    def test_get_position_metadata(self):
        sm = StateManager()
        sm.open_position("AAPL", 100.0, 10)
        meta = sm.get_position_metadata("AAPL")
        assert meta["entry_price"] == 100.0
        assert meta["total_shares"] == 10

    def test_position_info_to_dict(self):
        pi = PositionInfo(entry_price=50.0, avg_cost_basis=50.0,
                          total_shares=5, total_cost=250.0)
        d = pi.to_dict()
        assert d["entry_price"] == 50.0
        assert d["scale_in_count"] == 0
