"""Tests for healthcare sector rules (Mean Reversion, Pullback, Seasonality)."""

from datetime import datetime, timezone

from decision_engine.rules.base import SignalType, SymbolContext
from decision_engine.rules.healthcare_rules import (
    HealthcareMeanReversionRule,
    HealthcarePullbackRule,
    HealthcareSeasonalityRule,
)


def ctx(symbol="ABBV", month=6, position=None, **indicators):
    return SymbolContext(
        symbol=symbol,
        indicators=indicators,
        timestamp=datetime(2026, month, 15, 14, 30, tzinfo=timezone.utc),
        current_position=position,
    )


class TestHealthcareMeanReversionRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=36.0, SMA_20=101.0, SMA_50=100.0, SMA_200=98.0,
            close=99.0, BB_PERCENT=0.05, ADX_14=15.0,
            volume=1200, volume_sma_20=1000, Stochastic_K=15.0,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("ABBV", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_healthcare_rejected(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_clinical_biotech_excluded(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("RXRX", **self._base()))
        assert res.triggered is False
        assert "clinical_biotech" in res.reasoning

    def test_med_devices_excluded(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("SYK", **self._base()))
        assert res.triggered is False
        assert "momentum rules" in res.reasoning

    def test_below_sma200(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("ABBV", **self._base(close=90.0)))
        assert res.triggered is False

    def test_no_golden_cross(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("ABBV", **self._base(SMA_50=97.0, SMA_200=98.0)))
        assert res.triggered is False

    def test_adx_trending(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("ABBV", **self._base(ADX_14=30.0)))
        assert res.triggered is False

    def test_bb_not_oversold(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("ABBV", **self._base(BB_PERCENT=0.5)))
        assert res.triggered is False

    def test_rsi_too_low(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("ABBV", **self._base(RSI_14=18.0)))
        assert res.triggered is False

    def test_rsi_too_high(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("ABBV", **self._base(RSI_14=46.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("ABBV", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False

    def test_managed_care(self):
        r = HealthcareMeanReversionRule()
        res = r.evaluate(ctx("UNH", **self._base(RSI_14=30.0)))
        assert res.triggered is True


class TestHealthcarePullbackRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=38.0, SMA_20=101.0, SMA_50=100.0, SMA_200=95.0,
            close=100.5, MACD_HISTOGRAM=0.1, ADX_14=15.0, BB_PERCENT=0.2,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = HealthcarePullbackRule()
        res = r.evaluate(ctx("ABBV", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_non_healthcare_rejected(self):
        r = HealthcarePullbackRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_clinical_biotech_excluded(self):
        r = HealthcarePullbackRule()
        res = r.evaluate(ctx("VKTX", **self._base()))
        assert res.triggered is False

    def test_med_growth_excluded(self):
        r = HealthcarePullbackRule()
        res = r.evaluate(ctx("TMDX", **self._base()))
        assert res.triggered is False

    def test_no_golden_cross(self):
        r = HealthcarePullbackRule()
        res = r.evaluate(ctx("ABBV", **self._base(SMA_50=94.0, SMA_200=95.0)))
        assert res.triggered is False

    def test_too_far_above(self):
        r = HealthcarePullbackRule()
        res = r.evaluate(ctx("ABBV", **self._base(close=120.0)))
        assert res.triggered is False

    def test_broken_support(self):
        r = HealthcarePullbackRule()
        res = r.evaluate(ctx("ABBV", **self._base(close=95.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = HealthcarePullbackRule()
        res = r.evaluate(ctx("ABBV", **self._base(RSI_14=50.0)))
        assert res.triggered is False

    def test_macd_declining(self):
        r = HealthcarePullbackRule()
        res = r.evaluate(ctx("ABBV", **self._base(MACD_HISTOGRAM=-2.0)))
        assert res.triggered is False


class TestHealthcareSeasonalityRule:
    def _base(self, **overrides):
        d = dict(RSI_14=50.0, SMA_20=101.0, SMA_50=100.0, close=100.0)
        d.update(overrides)
        return d

    def test_triggered_strong(self):
        r = HealthcareSeasonalityRule()
        res = r.evaluate(ctx("ABBV", month=11, **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "STRONG"

    def test_non_healthcare_rejected(self):
        r = HealthcareSeasonalityRule()
        res = r.evaluate(ctx("ZZZZ", month=11, **self._base()))
        assert res.triggered is False

    def test_clinical_biotech_excluded(self):
        r = HealthcareSeasonalityRule()
        res = r.evaluate(ctx("RXRX", month=11, **self._base()))
        assert res.triggered is False

    def test_no_uptrend(self):
        r = HealthcareSeasonalityRule()
        res = r.evaluate(ctx("ABBV", month=11, **self._base(SMA_20=99.0, SMA_50=100.0)))
        assert res.triggered is False

    def test_rsi_oversold(self):
        r = HealthcareSeasonalityRule()
        res = r.evaluate(ctx("ABBV", month=11, **self._base(RSI_14=18.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = HealthcareSeasonalityRule()
        res = r.evaluate(ctx("ABBV", month=11, **self._base(RSI_14=70.0)))
        assert res.triggered is False

    def test_weak_month_blocked(self):
        r = HealthcareSeasonalityRule()
        res = r.evaluate(ctx("ABBV", month=8, **self._base()))
        assert res.triggered is False

    def test_weak_month_with_position(self):
        r = HealthcareSeasonalityRule()
        res = r.evaluate(ctx("ABBV", month=8, position="long", **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "WEAK"

    def test_neutral_month(self):
        r = HealthcareSeasonalityRule()
        res = r.evaluate(ctx("ABBV", month=6, **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "NEUTRAL"
