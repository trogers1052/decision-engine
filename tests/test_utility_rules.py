"""Tests for utility sector rules (Mean Reversion, Rate Reversion, Nuclear Momentum, Seasonality)."""

from datetime import datetime, timezone

from decision_engine.rules.base import SignalType, SymbolContext
from decision_engine.rules.utility_rules import (
    UtilityMeanReversionRule,
    UtilityRateReversionRule,
    NuclearPowerMomentumRule,
    UtilitySeasonalityRule,
)


def ctx(symbol="SO", month=4, position=None, **indicators):
    return SymbolContext(
        symbol=symbol,
        indicators=indicators,
        timestamp=datetime(2026, month, 15, 14, 30, tzinfo=timezone.utc),
        current_position=position,
    )


class TestUtilityMeanReversionRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=36.0, SMA_20=101.0, SMA_50=100.0, SMA_200=98.0,
            close=99.0, BB_PERCENT=0.05, ADX_14=15.0,
            volume=1200, volume_sma_20=1000, Stochastic_K=15.0,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("SO", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY
        assert res.contributing_factors["sub_sector"] == "regulated"

    def test_non_utility_rejected(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_nuclear_power_rejected(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("CEG", **self._base()))
        assert res.triggered is False
        assert "nuclear_power" in res.reasoning

    def test_below_sma200(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("SO", **self._base(close=90.0)))
        assert res.triggered is False

    def test_no_golden_cross(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("SO", **self._base(SMA_50=97.0, SMA_200=98.0)))
        assert res.triggered is False

    def test_adx_trending(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("SO", **self._base(ADX_14=30.0)))
        assert res.triggered is False

    def test_bb_not_oversold(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("SO", **self._base(BB_PERCENT=0.5)))
        assert res.triggered is False

    def test_rsi_too_low(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("SO", **self._base(RSI_14=20.0)))
        assert res.triggered is False

    def test_rsi_too_high(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("SO", **self._base(RSI_14=44.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("SO", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False

    def test_water_subsector(self):
        r = UtilityMeanReversionRule()
        res = r.evaluate(ctx("AWK", **self._base(RSI_14=40.0)))
        assert res.triggered is True
        assert res.contributing_factors["sub_sector"] == "water"


class TestUtilityRateReversionRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=40.0, SMA_20=101.0, SMA_50=100.0, SMA_200=95.0,
            close=100.5, MACD_HISTOGRAM=0.05, ADX_14=15.0, BB_PERCENT=0.2,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = UtilityRateReversionRule()
        res = r.evaluate(ctx("SO", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_utility_rejected(self):
        r = UtilityRateReversionRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_nuclear_rejected(self):
        r = UtilityRateReversionRule()
        res = r.evaluate(ctx("CEG", **self._base()))
        assert res.triggered is False

    def test_no_golden_cross(self):
        r = UtilityRateReversionRule()
        res = r.evaluate(ctx("SO", **self._base(SMA_50=94.0, SMA_200=95.0)))
        assert res.triggered is False

    def test_too_far_above(self):
        r = UtilityRateReversionRule()
        res = r.evaluate(ctx("SO", **self._base(close=120.0)))
        assert res.triggered is False

    def test_broken_support(self):
        r = UtilityRateReversionRule()
        res = r.evaluate(ctx("SO", **self._base(close=95.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = UtilityRateReversionRule()
        res = r.evaluate(ctx("SO", **self._base(RSI_14=50.0)))
        assert res.triggered is False

    def test_macd_declining(self):
        r = UtilityRateReversionRule()
        res = r.evaluate(ctx("SO", **self._base(MACD_HISTOGRAM=-2.0)))
        assert res.triggered is False


class TestNuclearPowerMomentumRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=50.0, EMA_21=100.0, SMA_50=95.0, SMA_200=80.0,
            close=101.0, volume=1200, volume_sma_20=1000, ADX_14=25.0,
            MACD=1.0, MACD_SIGNAL=0.5,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("CEG", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_utility_rejected(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_non_nuclear_rejected(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("SO", **self._base()))
        assert res.triggered is False
        assert "not nuclear_power" in res.reasoning

    def test_mas_not_stacked(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("CEG", **self._base(EMA_21=90.0, SMA_50=95.0)))
        assert res.triggered is False

    def test_adx_too_low(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("CEG", **self._base(ADX_14=10.0)))
        assert res.triggered is False

    def test_too_extended(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("CEG", **self._base(close=110.0)))
        assert res.triggered is False

    def test_below_sma50(self):
        r = NuclearPowerMomentumRule()
        # within pullback band of ema21 but below sma50
        res = r.evaluate(ctx("CEG", **self._base(EMA_21=100.0, close=94.0, SMA_50=95.0)))
        assert res.triggered is False

    def test_rsi_broken(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("CEG", **self._base(RSI_14=25.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("CEG", **self._base(RSI_14=75.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("CEG", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False

    def test_macd_negative(self):
        r = NuclearPowerMomentumRule()
        res = r.evaluate(ctx("CEG", **self._base(MACD=0.0, MACD_SIGNAL=1.0)))
        assert res.triggered is False


class TestUtilitySeasonalityRule:
    def _base(self, **overrides):
        d = dict(RSI_14=50.0, SMA_20=101.0, SMA_50=100.0, close=100.0)
        d.update(overrides)
        return d

    def test_triggered_strong(self):
        r = UtilitySeasonalityRule()
        res = r.evaluate(ctx("SO", month=3, **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "STRONG"

    def test_non_utility_rejected(self):
        r = UtilitySeasonalityRule()
        res = r.evaluate(ctx("ZZZZ", month=3, **self._base()))
        assert res.triggered is False

    def test_no_uptrend(self):
        r = UtilitySeasonalityRule()
        res = r.evaluate(ctx("SO", month=3, **self._base(SMA_20=99.0, SMA_50=100.0)))
        assert res.triggered is False

    def test_rsi_oversold(self):
        r = UtilitySeasonalityRule()
        res = r.evaluate(ctx("SO", month=3, **self._base(RSI_14=20.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = UtilitySeasonalityRule()
        res = r.evaluate(ctx("SO", month=3, **self._base(RSI_14=70.0)))
        assert res.triggered is False

    def test_weak_month_blocked(self):
        r = UtilitySeasonalityRule()
        res = r.evaluate(ctx("SO", month=2, **self._base()))
        assert res.triggered is False

    def test_weak_month_with_position(self):
        r = UtilitySeasonalityRule()
        res = r.evaluate(ctx("SO", month=2, position="long", **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "WEAK"

    def test_neutral_month(self):
        r = UtilitySeasonalityRule()
        res = r.evaluate(ctx("SO", month=4, **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "NEUTRAL"
