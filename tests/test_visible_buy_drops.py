"""
BUYs stopped after rule evaluation must be visible, not silently dropped.

Three paths used to drop a BUY without any alert:
  1. the regime multiplier pushed confidence under the publish threshold;
  2. a checklist-BLOCKED BUY was filtered by the same post-regime threshold,
     defeating the "publish blocked signals marked" hard gate;
  3. a later gate (portfolio, sector, risk engine) set should_publish=False.

Now each publishes a NON-ACTIONABLE alert (checklist status BLOCKED plus
reasons), which alert-service renders as "DO NOT TRADE" under its cooldown.
HARD_GATE_ENABLED=false keeps the old silent behaviour. Weak setups that are
below the threshold even before the regime cut are still dropped.
"""

import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from decision_engine.checklist import ChecklistResult
from decision_engine.config import Settings
from decision_engine.models.signals import AggregatedSignal
from decision_engine.rules.base import SignalType
from decision_engine.service import DecisionEngineService


def _event(symbol: str = "RTX") -> dict:
    return {
        "event_type": "INDICATOR_UPDATE",
        "data": {
            "symbol": symbol,
            "indicators": {"RSI_14": 45.0, "close": 50.0},
            "time": "2026-12-17T15:00:00Z",
        },
    }


def _buy(confidence: float, regime_multiplier: float = 1.0,
         regime: str = "BULL", symbol: str = "RTX") -> AggregatedSignal:
    return AggregatedSignal(
        symbol=symbol,
        signal_type=SignalType.BUY,
        aggregate_confidence=confidence,
        primary_reasoning="test buy",
        contributing_signals=[],
        timestamp=datetime.now(timezone.utc),
        regime_id=regime,
        regime_multiplier=regime_multiplier,
    )


def _service(signal: AggregatedSignal, checklist: ChecklistResult,
             hard_gate_enabled: bool = True) -> DecisionEngineService:
    settings = MagicMock(spec=Settings)
    settings.hard_gate_enabled = hard_gate_enabled
    settings.min_publish_confidence = 0.5
    settings.debounce_seconds = 300
    svc = DecisionEngineService(settings)
    svc._config = {"active_tickers_only": False, "active_tickers": {}}
    svc.state_manager = MagicMock()
    svc.tier_reader = None
    svc.daily_loss_monitor = None
    svc.market_context_reader = None
    svc.portfolio_risk_reader = None
    svc._evaluate_rules = MagicMock(return_value=signal)
    svc.trade_plan_engine = MagicMock()
    svc.trade_plan_engine.generate.return_value = MagicMock(
        rr_warning=None, warnings=[], plan_valid=True
    )
    svc.checklist_evaluator = MagicMock()
    svc.checklist_evaluator.evaluate.return_value = checklist
    svc.risk_adapter = MagicMock()
    svc.risk_adapter.check_risk.return_value = MagicMock(passes=True)
    svc.producer = MagicMock()
    svc._maybe_publish_rankings = MagicMock()
    return svc


def _go() -> ChecklistResult:
    return ChecklistResult(status="GO", all_checks_passed=True)


def _published_checklist(svc) -> ChecklistResult:
    svc.producer.publish_decision.assert_called_once()
    return svc.producer.publish_decision.call_args.kwargs["checklist_result"]


class TestPreRegimeConfidence(unittest.TestCase):
    def test_undoes_the_regime_multiplier(self):
        self.assertAlmostEqual(_buy(0.35, 0.5).pre_regime_confidence, 0.70)

    def test_no_multiplier_is_identity(self):
        self.assertAlmostEqual(_buy(0.6).pre_regime_confidence, 0.6)

    def test_capped_at_one(self):
        self.assertEqual(_buy(0.9, 0.5).pre_regime_confidence, 1.0)


class TestRegimeSuppressedBuy(unittest.TestCase):
    def test_good_setup_cut_by_regime_is_published_marked(self):
        # 0.70 before the UNKNOWN ×0.5 cut, 0.35 after: below the 0.5 bar.
        svc = _service(_buy(0.35, 0.5, regime="UNKNOWN"), _go())
        svc.handle_indicator_event(_event())

        cl = _published_checklist(svc)
        self.assertEqual(cl.status, "BLOCKED")
        self.assertTrue(any("UNKNOWN regime" in r and "0.35" in r for r in cl.block_reasons))
        svc.risk_adapter.check_risk.assert_not_called()  # non-actionable: no risk gate

    def test_weak_setup_is_still_dropped(self):
        # 0.40 before the cut: below the bar regardless of regime.
        svc = _service(_buy(0.20, 0.5, regime="UNKNOWN"), _go())
        svc.handle_indicator_event(_event())
        svc.producer.publish_decision.assert_not_called()

    def test_silent_when_hard_gate_disabled(self):
        svc = _service(_buy(0.35, 0.5, regime="UNKNOWN"), _go(), hard_gate_enabled=False)
        svc.handle_indicator_event(_event())
        svc.producer.publish_decision.assert_not_called()

    def test_debounced_after_first_alert(self):
        svc = _service(_buy(0.35, 0.5, regime="UNKNOWN"), _go())
        svc.handle_indicator_event(_event())
        svc.handle_indicator_event(_event())
        svc.producer.publish_decision.assert_called_once()


class TestChecklistBlockedUsesPreRegimeConfidence(unittest.TestCase):
    def test_wrong_regime_block_is_not_lost_to_the_regime_cut(self):
        blocked = ChecklistResult(status="BLOCKED", block_reasons=["regime SIDEWAYS not in ['BULL']"])
        svc = _service(_buy(0.42, 0.7, regime="SIDEWAYS", symbol="UUUU"), blocked)
        svc.handle_indicator_event(_event("UUUU"))

        cl = _published_checklist(svc)
        self.assertEqual(cl.status, "BLOCKED")
        self.assertIn("regime SIDEWAYS not in ['BULL']", cl.block_reasons)


class TestLateGateBlocks(unittest.TestCase):
    def test_risk_engine_error_is_published_marked(self):
        svc = _service(_buy(0.8), _go())
        svc.risk_adapter.check_risk.side_effect = TypeError("float / Decimal")
        svc.handle_indicator_event(_event())

        cl = _published_checklist(svc)  # exactly once: marked, never actionable
        self.assertEqual(cl.status, "BLOCKED")
        self.assertIn("risk check failed (error)", cl.block_reasons)

    def test_risk_rejection_reason_is_shown(self):
        svc = _service(_buy(0.8), _go())
        svc.risk_adapter.check_risk.return_value = MagicMock(
            passes=False, reason="volume below 50% of average"
        )
        svc.handle_indicator_event(_event())

        cl = _published_checklist(svc)
        self.assertEqual(cl.status, "BLOCKED")
        self.assertIn("risk check: volume below 50% of average", cl.block_reasons)

    def test_sector_limit_is_published_marked(self):
        svc = _service(_buy(0.8, symbol="WPM"), _go())
        svc._config["max_sector_positions"] = 2
        svc._get_sector_for_symbol = MagicMock(return_value="precious_metals")
        svc.portfolio_risk_reader = MagicMock()
        svc.portfolio_risk_reader.get_state.return_value = MagicMock(
            halted=False,
            stops_hit_today=0,
            actual_portfolio_heat=0.0,
            sector_heat={"precious_metals": 0.01},
            position_risks={
                "SLV": {"sector": "precious_metals"},
                "IAUM": {"sector": "precious_metals"},
            },
        )
        svc.handle_indicator_event(_event("WPM"))

        cl = _published_checklist(svc)
        self.assertEqual(cl.status, "BLOCKED")
        self.assertTrue(any("precious_metals already has 2 positions" in r for r in cl.block_reasons))

    def test_gate_block_silent_when_hard_gate_disabled(self):
        svc = _service(_buy(0.8), _go(), hard_gate_enabled=False)
        svc.risk_adapter.check_risk.side_effect = TypeError("boom")
        svc.handle_indicator_event(_event())
        svc.producer.publish_decision.assert_not_called()

    def test_passing_buy_is_still_actionable(self):
        svc = _service(_buy(0.8), _go())
        svc.handle_indicator_event(_event())

        cl = _published_checklist(svc)
        self.assertEqual(cl.status, "GO")


if __name__ == "__main__":
    unittest.main()
