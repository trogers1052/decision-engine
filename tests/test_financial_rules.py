"""Tests for financial sector rules (Mean Reversion, Pullback, Seasonality)."""

from datetime import datetime, timezone

from decision_engine.rules.base import SignalType, SymbolContext
from decision_engine.rules.financial_rules import (
    FinancialMeanReversionRule,
    FinancialPullbackRule,
    FinancialSeasonalityRule,
)


def ctx(symbol="JPM", month=4, position=None, **indicators):
    return SymbolContext(
        symbol=symbol,
        indicators=indicators,
        timestamp=datetime(2026, month, 15, 14, 30, tzinfo=timezone.utc),
        current_position=position,
    )


class TestFinancialMeanReversionRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=34.0, SMA_20=101.0, SMA_50=100.0, SMA_200=98.0,
            close=99.0, BB_PERCENT=0.02, ADX_14=18.0,
            volume=1200, volume_sma_20=1000,
        )
        d.update(overrides)
        return d

    def test_triggered(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("JPM", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY
        assert res.contributing_factors["sub_sector"] == "bank"

    def test_non_financial_rejected(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False
        assert "not in financial sector" in res.reasoning

    def test_no_golden_cross(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("JPM", **self._base(SMA_50=97.0, SMA_200=98.0)))
        assert res.triggered is False
        assert "golden cross" in res.reasoning.lower()

    def test_support_broken(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("JPM", **self._base(close=90.0)))
        assert res.triggered is False
        assert "support broken" in res.reasoning

    def test_adx_trending(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("JPM", **self._base(ADX_14=40.0)))
        assert res.triggered is False
        assert "trending" in res.reasoning

    def test_bb_not_oversold(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("JPM", **self._base(BB_PERCENT=0.5)))
        assert res.triggered is False
        assert "not oversold" in res.reasoning

    def test_rsi_too_low(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("JPM", **self._base(RSI_14=20.0)))
        assert res.triggered is False

    def test_rsi_too_high(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("JPM", **self._base(RSI_14=50.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("JPM", **self._base(volume=100, volume_sma_20=1000)))
        assert res.triggered is False

    def test_extreme_oversold_high_confidence(self):
        r = FinancialMeanReversionRule()
        res = r.evaluate(ctx("JPM", month=1, **self._base(
            BB_PERCENT=-0.05, RSI_14=30.0, ADX_14=10.0, volume=1500)))
        assert res.triggered is True
        assert res.confidence > 0.6


class TestFinancialPullbackRule:
    def _base(self, **overrides):
        d = dict(
            RSI_14=45.0, EMA_21=100.0, SMA_20=101.0, SMA_50=100.0,
            SMA_200=95.0, close=100.5, volume=1200, volume_sma_20=1000,
            MACD_HISTOGRAM=0.1,
        )
        d.update(overrides)
        return d

    def test_triggered_bank(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("JPM", **self._base()))
        assert res.triggered is True
        assert res.signal == SignalType.BUY

    def test_triggered_payments_uses_ema(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("V", **self._base(close=101.0)))
        assert res.triggered is True
        assert res.contributing_factors["support_level"] == "EMA_21"

    def test_non_financial_rejected(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("ZZZZ", **self._base()))
        assert res.triggered is False

    def test_fintech_skipped(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("SOFI", **self._base()))
        assert res.triggered is False
        assert "fintech" in res.reasoning

    def test_no_golden_cross(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("JPM", **self._base(SMA_50=94.0, SMA_200=95.0)))
        assert res.triggered is False

    def test_too_far_above_support(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("JPM", **self._base(close=120.0)))
        assert res.triggered is False

    def test_below_sma200(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("JPM", **self._base(close=94.0, SMA_50=100.0)))
        assert res.triggered is False

    def test_rsi_too_low(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("JPM", **self._base(RSI_14=25.0)))
        assert res.triggered is False

    def test_rsi_too_high(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("JPM", **self._base(RSI_14=70.0)))
        assert res.triggered is False

    def test_macd_declining(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("JPM", **self._base(MACD_HISTOGRAM=-2.0)))
        assert res.triggered is False

    def test_volume_too_low(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("JPM", **self._base(volume=10, volume_sma_20=1000)))
        assert res.triggered is False

    def test_investment_bank_wider_tolerance(self):
        r = FinancialPullbackRule()
        res = r.evaluate(ctx("GS", **self._base()))
        assert res.triggered is True


class TestFinancialSeasonalityRule:
    def _base(self, **overrides):
        d = dict(RSI_14=50.0, SMA_20=101.0, SMA_50=100.0, close=100.0)
        d.update(overrides)
        return d

    def test_triggered_strong_month(self):
        r = FinancialSeasonalityRule()
        res = r.evaluate(ctx("JPM", month=1, **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "STRONG"

    def test_non_financial_rejected(self):
        r = FinancialSeasonalityRule()
        res = r.evaluate(ctx("ZZZZ", month=1, **self._base()))
        assert res.triggered is False

    def test_no_uptrend(self):
        r = FinancialSeasonalityRule()
        res = r.evaluate(ctx("JPM", month=1, **self._base(SMA_20=99.0, SMA_50=100.0)))
        assert res.triggered is False
        assert "uptrend" in res.reasoning.lower()

    def test_rsi_oversold(self):
        r = FinancialSeasonalityRule()
        res = r.evaluate(ctx("JPM", month=1, **self._base(RSI_14=25.0)))
        assert res.triggered is False

    def test_rsi_overbought(self):
        r = FinancialSeasonalityRule()
        res = r.evaluate(ctx("JPM", month=1, **self._base(RSI_14=70.0)))
        assert res.triggered is False

    def test_weak_month_no_position_blocked(self):
        r = FinancialSeasonalityRule()
        res = r.evaluate(ctx("JPM", month=5, **self._base()))
        assert res.triggered is False
        assert "Avoid new entries" in res.reasoning

    def test_weak_month_with_position_triggers(self):
        r = FinancialSeasonalityRule()
        res = r.evaluate(ctx("JPM", month=5, position="long", **self._base()))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "WEAK"

    def test_neutral_month(self):
        r = FinancialSeasonalityRule()
        res = r.evaluate(ctx("JPM", month=4, **self._base(SMA_20=103.0, SMA_50=100.0)))
        assert res.triggered is True
        assert res.contributing_factors["seasonal_status"] == "NEUTRAL"
