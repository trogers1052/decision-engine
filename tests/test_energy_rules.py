"""Tests for energy sector rules (Momentum, Mean Reversion, Seasonality, Midstream Yield)."""

from datetime import datetime, timezone

from decision_engine.rules.base import SignalType, SymbolContext
from decision_engine.rules.energy_rules import (
    EnergyMomentumRule,
    EnergyMeanReversionRule,
    EnergySeasonalityRule,
    MidstreamYieldReversionRule,
)


def ctx(symbol="XOM", month=11, position=None, **indicators):
    return SymbolContext(
        symbol=symbol,
        indicators=indicators,
        timestamp=datetime(2026, month, 15, 14, 30, tzinfo=timezone.utc),
        current_position=position,
    )


class TestEnergyMomentumRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=55.0, SMA_20=101.0, SMA_50=100.0, SMA_200=90.0,
            close=102.0, ADX_14=30.0, MACD_HIST=0.5,
            EMA_9=101.5, EMA_21=101.0, volume=1200, volume_sma_20=1000,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("COP", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_energy_rejected(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False
        assert "not in energy sector" in res.reasoning

    def test_leveraged_etf_rejected(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("GUSH", **self._base()))
        assert res.triggered is False
        assert "Leveraged ETF" in res.reasoning

    def test_no_golden_cross(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("COP", **self._base(SMA_50=89.0, SMA_200=90.0)))
        assert res.triggered is False

    def test_below_sma50(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("COP", **self._base(close=95.0)))
        assert res.triggered is False

    def test_adx_too_low(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("COP", **self._base(ADX_14=10.0)))
        assert res.triggered is False

    def test_macd_not_positive(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("COP", **self._base(MACD_HIST=-0.5)))
        assert res.triggered is False

    def test_rsi_too_weak(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("COP", **self._base(RSI_14=40.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("COP", **self._base(RSI_14=80.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("COP", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False

    def test_high_confidence_strong_trend(self):
        r = EnergyMomentumRule()
        res = r.evaluate(ctx("COP", **self._base(ADX_14=40.0, volume=2000, RSI_14=58.0)))
        assert res.triggered is True
        assert res.confidence > 0.6


class TestEnergyMeanReversionRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=28.0, SMA_20=100.0, SMA_50=101.0, SMA_200=100.0,
            close=100.0, BB_PERCENT=0.05, Stochastic_K=15.0, Stochastic_D=12.0,
            ADX_14=20.0, MACD_HIST=0.0, volume=1500, volume_sma_20=1000,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("XOM", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY
        assert res.contributing_factors["oversold_count"] >= 2

    def test_non_energy_rejected(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_leveraged_etf_rejected(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("GUSH", **self._base()))
        assert res.triggered is False

    def test_support_broken(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("XOM", **self._base(close=90.0)))
        assert res.triggered is False
        assert "support broken" in res.reasoning

    def test_rsi_extreme_floor(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("XOM", **self._base(RSI_14=10.0)))
        assert res.triggered is False
        assert "structural break" in res.reasoning

    def test_not_enough_oversold(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("XOM", **self._base(
            RSI_14=50.0, BB_PERCENT=0.5, Stochastic_K=80.0, Stochastic_D=80.0)))
        assert res.triggered is False
        assert "oversold signals" in res.reasoning

    def test_strong_downtrend_rejected(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("XOM", **self._base(
            ADX_14=35.0, close=99.0, SMA_50=101.0, MACD_HIST=-1.0,
            Stochastic_K=12.0, Stochastic_D=15.0)))
        assert res.triggered is False

    def test_no_reversal_evidence(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("XOM", **self._base(
            Stochastic_K=10.0, Stochastic_D=15.0, MACD_HIST=-1.0)))
        assert res.triggered is False
        assert "reversal" in res.reasoning.lower()

    def test_volume_too_low(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("XOM", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False

    def test_triple_oversold_high_confidence(self):
        r = EnergyMeanReversionRule()
        res = r.evaluate(ctx("EPD", **self._base(
            RSI_14=20.0, BB_PERCENT=0.0, Stochastic_K=10.0, Stochastic_D=8.0,
            volume=2000)))
        assert res.triggered is True
        assert res.contributing_factors["oversold_count"] == 3


class TestEnergySeasonalityRule:
    def _base(self, **overrides):
        d = dict(RSI_14=50.0, SMA_20=101.0, SMA_50=100.0, close=100.0)
        d.update(overrides)
        return d

    def test_triggered_strong_month(self):
        r = EnergySeasonalityRule()
        res = r.evaluate(ctx("XOM", month=7, **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "STRONG"

    def test_non_energy_rejected(self):
        r = EnergySeasonalityRule()
        res = r.evaluate(ctx("ZZZZ", month=7, **self._base()))
        assert res.triggered is False

    def test_leveraged_etf_rejected(self):
        r = EnergySeasonalityRule()
        res = r.evaluate(ctx("GUSH", month=1, **self._base()))
        assert res.triggered is False

    def test_no_uptrend(self):
        r = EnergySeasonalityRule()
        res = r.evaluate(ctx("XOM", month=7, **self._base(SMA_20=99.0, SMA_50=100.0)))
        assert res.triggered is False

    def test_rsi_oversold(self):
        r = EnergySeasonalityRule()
        res = r.evaluate(ctx("XOM", month=7, **self._base(RSI_14=20.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = EnergySeasonalityRule()
        res = r.evaluate(ctx("XOM", month=7, **self._base(RSI_14=80.0)))
        assert res.triggered is False

    def test_weak_month_blocked(self):
        r = EnergySeasonalityRule()
        res = r.evaluate(ctx("XOM", month=3, **self._base()))
        assert res.triggered is False
        assert "Avoid new entries" in res.reasoning

    def test_weak_month_with_position(self):
        r = EnergySeasonalityRule()
        res = r.evaluate(ctx("XOM", month=3, position="long", **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "WEAK"

    def test_driving_season_bonus(self):
        r = EnergySeasonalityRule()
        res = r.evaluate(ctx("XOM", month=6, **self._base(SMA_20=103.0, SMA_50=100.0)))
        assert res.triggered is True


class TestMidstreamYieldReversionRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=30.0, SMA_20=92.0, SMA_50=100.0, SMA_200=100.0,
            close=92.0, BB_PERCENT=0.10, ADX_14=20.0, ATR_14=2.0,
            volume=1500, volume_sma_20=1000,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = MidstreamYieldReversionRule()
        res = r.evaluate(ctx("EPD", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_energy_rejected(self):
        r = MidstreamYieldReversionRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_non_yield_subsector_rejected(self):
        r = MidstreamYieldReversionRule()
        res = r.evaluate(ctx("COP", **self._base()))
        assert res.triggered is False
        assert "not yield-driven" in res.reasoning

    def test_discount_too_small(self):
        r = MidstreamYieldReversionRule()
        res = r.evaluate(ctx("EPD", **self._base(close=99.0, SMA_20=99.0)))
        assert res.triggered is False
        assert "yield expansion" in res.reasoning

    def test_not_oversold(self):
        r = MidstreamYieldReversionRule()
        res = r.evaluate(ctx("EPD", **self._base(RSI_14=50.0, BB_PERCENT=0.5)))
        assert res.triggered is False

    def test_freefall_rejected(self):
        r = MidstreamYieldReversionRule()
        res = r.evaluate(ctx("EPD", **self._base(ADX_14=35.0, close=92.0, SMA_50=100.0)))
        assert res.triggered is False
        assert "freefall" in res.reasoning

    def test_not_stabilized(self):
        r = MidstreamYieldReversionRule()
        res = r.evaluate(ctx("EPD", **self._base(SMA_20=110.0)))
        assert res.triggered is False
        assert "not stabilized" in res.reasoning

    def test_volume_too_low(self):
        r = MidstreamYieldReversionRule()
        res = r.evaluate(ctx("EPD", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False

    def test_deep_discount_high_confidence(self):
        r = MidstreamYieldReversionRule()
        res = r.evaluate(ctx("EPD", month=11, **self._base(
            close=88.0, SMA_20=88.0, RSI_14=22.0, BB_PERCENT=0.05, volume=2000)))
        assert res.triggered is True
        assert res.contributing_factors["discount_pct"] >= 10.0
