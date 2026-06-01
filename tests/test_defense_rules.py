"""Tests for defense sector rules (Budget Cycle, Mean Reversion, Momentum, Counter-Cyclical)."""

from datetime import datetime, timezone

from decision_engine.rules.base import SignalType, SymbolContext
from decision_engine.rules.defense_rules import (
    DefenseBudgetCycleRule,
    DefenseMeanReversionRule,
    DefenseMomentumRule,
    DefenseCounterCyclicalRule,
)


def ctx(symbol="LMT", month=2, position=None, **indicators):
    return SymbolContext(
        symbol=symbol,
        indicators=indicators,
        timestamp=datetime(2026, month, 15, 14, 30, tzinfo=timezone.utc),
        current_position=position,
    )


class TestDefenseBudgetCycleRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=50.0, SMA_20=101.0, SMA_50=100.0, SMA_200=95.0,
            close=100.0, volume=1200, volume_sma_20=1000,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("LMT", month=2, **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_defense_rejected(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_dual_use_rejected(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("BA", **self._base()))
        assert res.triggered is False
        assert "Dual-use" in res.reasoning

    def test_no_golden_cross(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("LMT", **self._base(SMA_50=94.0, SMA_200=95.0)))
        assert res.triggered is False

    def test_below_sma200(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("LMT", **self._base(close=90.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("LMT", **self._base(RSI_14=80.0)))
        assert res.triggered is False

    def test_rsi_extreme_oversold(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("LMT", **self._base(RSI_14=15.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("LMT", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False

    def test_weak_month_blocked(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("LMT", month=3, **self._base()))
        assert res.triggered is False

    def test_no_short_term_uptrend(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("LMT", **self._base(SMA_20=99.0, SMA_50=100.0)))
        assert res.triggered is False

    def test_spending_rush_month(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("LMT", month=8, **self._base()))
        assert res.triggered is True

    def test_etf_bonus(self):
        r = DefenseBudgetCycleRule()
        res = r.evaluate(ctx("ITA", month=2, **self._base()))
        assert res.triggered is True


class TestDefenseMeanReversionRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=38.0, SMA_20=101.0, SMA_50=100.0, SMA_200=98.0,
            close=99.0, BB_PERCENT=0.05, ADX_14=15.0,
            volume=1200, volume_sma_20=1000, Stochastic_K=15.0,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = DefenseMeanReversionRule()
        res = r.evaluate(ctx("LMT", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_defense_rejected(self):
        r = DefenseMeanReversionRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_defense_tech_rejected(self):
        r = DefenseMeanReversionRule()
        res = r.evaluate(ctx("AVAV", **self._base()))
        assert res.triggered is False
        assert "momentum" in res.reasoning

    def test_below_sma200(self):
        r = DefenseMeanReversionRule()
        res = r.evaluate(ctx("LMT", **self._base(close=90.0)))
        assert res.triggered is False

    def test_adx_trending(self):
        r = DefenseMeanReversionRule()
        res = r.evaluate(ctx("LMT", **self._base(ADX_14=30.0)))
        assert res.triggered is False

    def test_bb_not_oversold(self):
        r = DefenseMeanReversionRule()
        res = r.evaluate(ctx("LMT", **self._base(BB_PERCENT=0.5)))
        assert res.triggered is False

    def test_rsi_too_low(self):
        r = DefenseMeanReversionRule()
        res = r.evaluate(ctx("LMT", **self._base(RSI_14=15.0)))
        assert res.triggered is False

    def test_rsi_too_high(self):
        r = DefenseMeanReversionRule()
        res = r.evaluate(ctx("LMT", **self._base(RSI_14=48.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = DefenseMeanReversionRule()
        res = r.evaluate(ctx("LMT", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False


class TestDefenseMomentumRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=55.0, SMA_20=101.0, SMA_50=100.0, SMA_200=90.0,
            close=102.0, ADX_14=25.0, MACD_HIST=0.5,
            EMA_9=101.5, EMA_21=101.0, volume=1200, volume_sma_20=1000,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("AVAV", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_defense_rejected(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_dual_use_rejected(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("BA", **self._base()))
        assert res.triggered is False

    def test_no_golden_cross(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("AVAV", **self._base(SMA_50=89.0, SMA_200=90.0)))
        assert res.triggered is False

    def test_below_sma50(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("AVAV", **self._base(close=95.0)))
        assert res.triggered is False

    def test_adx_too_low(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("AVAV", **self._base(ADX_14=10.0)))
        assert res.triggered is False

    def test_macd_not_positive(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("AVAV", **self._base(MACD_HIST=-0.5)))
        assert res.triggered is False

    def test_rsi_too_weak(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("AVAV", **self._base(RSI_14=35.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("AVAV", **self._base(RSI_14=80.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = DefenseMomentumRule()
        res = r.evaluate(ctx("AVAV", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False


class TestDefenseCounterCyclicalRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=50.0, SMA_20=101.0, SMA_50=100.0, SMA_200=90.0,
            close=102.0, ADX_14=25.0, BB_PERCENT=0.5,
            volume=1200, volume_sma_20=1000,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = DefenseCounterCyclicalRule()
        res = r.evaluate(ctx("LMT", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_defense_rejected(self):
        r = DefenseCounterCyclicalRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_defense_tech_rejected(self):
        r = DefenseCounterCyclicalRule()
        res = r.evaluate(ctx("AVAV", **self._base()))
        assert res.triggered is False

    def test_dual_use_rejected(self):
        r = DefenseCounterCyclicalRule()
        res = r.evaluate(ctx("BA", **self._base()))
        assert res.triggered is False

    def test_below_sma50(self):
        r = DefenseCounterCyclicalRule()
        res = r.evaluate(ctx("LMT", **self._base(close=95.0)))
        assert res.triggered is False

    def test_no_short_term_uptrend(self):
        r = DefenseCounterCyclicalRule()
        res = r.evaluate(ctx("LMT", **self._base(SMA_20=99.0, SMA_50=100.0)))
        assert res.triggered is False

    def test_rsi_too_weak(self):
        r = DefenseCounterCyclicalRule()
        res = r.evaluate(ctx("LMT", **self._base(RSI_14=35.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = DefenseCounterCyclicalRule()
        res = r.evaluate(ctx("LMT", **self._base(RSI_14=75.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = DefenseCounterCyclicalRule()
        res = r.evaluate(ctx("LMT", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False
