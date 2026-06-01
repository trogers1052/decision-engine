"""Tests for tech sector rules (EMA Pullback, Mean Reversion, Semi Cycle, Seasonality)."""

from datetime import datetime, timezone

from decision_engine.rules.base import SignalType, SymbolContext
from decision_engine.rules.tech_rules import (
    TechEMAPullbackRule,
    TechMeanReversionRule,
    SemiCycleRule,
    TechSeasonalityRule,
)


def ctx(symbol="AMZN", month=4, position=None, **indicators):
    return SymbolContext(
        symbol=symbol,
        indicators=indicators,
        timestamp=datetime(2026, month, 15, 14, 30, tzinfo=timezone.utc),
        current_position=position,
    )


class TestTechEMAPullbackRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=50.0, EMA_21=100.0, SMA_50=95.0, SMA_200=80.0,
            close=100.5, volume=1200, volume_sma_20=1000,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = TechEMAPullbackRule()
        res = r.evaluate(ctx("AMZN", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_tech_rejected(self):
        r = TechEMAPullbackRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_ai_speculative_skipped(self):
        r = TechEMAPullbackRule()
        res = r.evaluate(ctx("ALAB", **self._base()))
        assert res.triggered is False
        assert "volatile" in res.reasoning

    def test_mas_not_stacked(self):
        r = TechEMAPullbackRule()
        res = r.evaluate(ctx("AMZN", **self._base(EMA_21=90.0, SMA_50=95.0)))
        assert res.triggered is False

    def test_too_far_above_ema(self):
        r = TechEMAPullbackRule()
        res = r.evaluate(ctx("AMZN", **self._base(close=110.0)))
        assert res.triggered is False

    def test_below_sma50(self):
        r = TechEMAPullbackRule()
        res = r.evaluate(ctx("AMZN", **self._base(close=94.0, EMA_21=95.5, SMA_50=95.0)))
        assert res.triggered is False

    def test_rsi_too_low(self):
        r = TechEMAPullbackRule()
        res = r.evaluate(ctx("AMZN", **self._base(RSI_14=30.0)))
        assert res.triggered is False

    def test_rsi_too_high(self):
        r = TechEMAPullbackRule()
        res = r.evaluate(ctx("AMZN", **self._base(RSI_14=70.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = TechEMAPullbackRule()
        res = r.evaluate(ctx("AMZN", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False


class TestTechMeanReversionRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=30.0, BB_PERCENT=0.05, STOCH_K=15.0, STOCH_D=10.0,
            SMA_50=100.0, SMA_200=98.0, MACD=1.0, MACD_SIGNAL=1.0,
            close=100.0,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = TechMeanReversionRule()
        res = r.evaluate(ctx("GOOGL", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_tech_rejected(self):
        r = TechMeanReversionRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_ai_speculative_skipped(self):
        r = TechMeanReversionRule()
        res = r.evaluate(ctx("ALAB", **self._base()))
        assert res.triggered is False

    def test_rsi_not_oversold(self):
        r = TechMeanReversionRule()
        res = r.evaluate(ctx("GOOGL", **self._base(RSI_14=50.0)))
        assert res.triggered is False

    def test_rsi_freefall(self):
        r = TechMeanReversionRule()
        res = r.evaluate(ctx("GOOGL", **self._base(RSI_14=15.0)))
        assert res.triggered is False
        assert "freefall" in res.reasoning

    def test_not_enough_oversold(self):
        r = TechMeanReversionRule()
        res = r.evaluate(ctx("GOOGL", **self._base(
            RSI_14=32.0, BB_PERCENT=0.5, STOCH_K=80.0)))
        assert res.triggered is False

    def test_not_near_support(self):
        r = TechMeanReversionRule()
        res = r.evaluate(ctx("GOOGL", **self._base(close=150.0)))
        assert res.triggered is False

    def test_no_reversal_evidence(self):
        r = TechMeanReversionRule()
        # 2/3 oversold (not triple), no stoch cross, macd far negative
        res = r.evaluate(ctx("GOOGL", **self._base(
            RSI_14=30.0, BB_PERCENT=0.05, STOCH_K=80.0, STOCH_D=85.0,
            MACD=0.0, MACD_SIGNAL=5.0)))
        assert res.triggered is False


class TestSemiCycleRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=33.0, EMA_21=100.0, SMA_50=100.0, SMA_200=90.0,
            close=100.0, volume=1200, volume_sma_20=1000, ADX_14=20.0,
            MACD=1.0, MACD_SIGNAL=1.0,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = SemiCycleRule()
        res = r.evaluate(ctx("AMAT", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_tech_rejected(self):
        r = SemiCycleRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_non_semi_rejected(self):
        r = SemiCycleRule()
        res = r.evaluate(ctx("AMZN", **self._base()))
        assert res.triggered is False
        assert "not a semiconductor" in res.reasoning

    def test_no_golden_cross(self):
        r = SemiCycleRule()
        res = r.evaluate(ctx("AMAT", **self._base(SMA_50=89.0, SMA_200=90.0)))
        assert res.triggered is False

    def test_adx_too_low(self):
        r = SemiCycleRule()
        res = r.evaluate(ctx("AMAT", **self._base(ADX_14=10.0)))
        assert res.triggered is False

    def test_not_near_support(self):
        r = SemiCycleRule()
        res = r.evaluate(ctx("AMAT", **self._base(close=110.0, EMA_21=100.0, SMA_50=100.0)))
        assert res.triggered is False

    def test_rsi_freefall(self):
        r = SemiCycleRule()
        res = r.evaluate(ctx("AMAT", **self._base(RSI_14=15.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = SemiCycleRule()
        res = r.evaluate(ctx("AMAT", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False

    def test_memory_subsector(self):
        r = SemiCycleRule()
        res = r.evaluate(ctx("MU", **self._base(RSI_14=28.0)))
        assert res.triggered is True
        assert res.contributing_factors["sub_sector"] == "memory"


class TestTechSeasonalityRule:
    def _base(self, **overrides):
        d = dict(RSI_14=50.0, SMA_20=101.0, SMA_50=100.0, close=100.0)
        d.update(overrides)
        return d

    def test_triggered_strong(self):
        r = TechSeasonalityRule()
        res = r.evaluate(ctx("AMZN", month=11, **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "STRONG"

    def test_non_tech_rejected(self):
        r = TechSeasonalityRule()
        res = r.evaluate(ctx("ZZZZ", month=11, **self._base()))
        assert res.triggered is False

    def test_no_uptrend(self):
        r = TechSeasonalityRule()
        res = r.evaluate(ctx("AMZN", month=11, **self._base(SMA_20=99.0, SMA_50=100.0)))
        assert res.triggered is False

    def test_rsi_out_of_range(self):
        r = TechSeasonalityRule()
        res = r.evaluate(ctx("AMZN", month=11, **self._base(RSI_14=20.0)))
        assert res.triggered is False

    def test_weak_month_blocked(self):
        r = TechSeasonalityRule()
        res = r.evaluate(ctx("AMZN", month=5, **self._base()))
        assert res.triggered is False

    def test_weak_month_with_position(self):
        r = TechSeasonalityRule()
        res = r.evaluate(ctx("AMZN", month=5, position="long", **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "WEAK"

    def test_neutral_month(self):
        r = TechSeasonalityRule()
        res = r.evaluate(ctx("AMZN", month=4, **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "NEUTRAL"
