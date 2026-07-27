"""
Tests for the pre-trade hard gate at the emit path.

A BLOCKED checklist means a hard rule failed (no stop plan, earnings imminent,
risk too high, wrong regime). With hard_gate_enabled=True the signal is PUBLISHED
marked BLOCKED (non-actionable, so the trader sees why it was filtered); with
hard_gate_enabled=False it is silently suppressed.
"""

import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from decision_engine.service import DecisionEngineService
from decision_engine.config import Settings
from decision_engine.checklist import ChecklistResult
from decision_engine.rules.base import SignalType
from decision_engine.models.signals import AggregatedSignal


def _make_event(symbol: str = "CCJ") -> dict:
    return {
        "event_type": "INDICATOR_UPDATE",
        "data": {
            "symbol": symbol,
            "indicators": {"RSI_14": 45.0, "close": 50.0},
            "time": "2026-02-25T15:00:00Z",
        },
    }


def _buy_signal(symbol: str = "CCJ") -> AggregatedSignal:
    return AggregatedSignal(
        symbol=symbol,
        signal_type=SignalType.BUY,
        aggregate_confidence=0.9,
        primary_reasoning="test buy",
        contributing_signals=[],
        timestamp=datetime.now(timezone.utc),
        regime_id="BULL",
    )


def _blocked_checklist() -> ChecklistResult:
    return ChecklistResult(
        stop_loss_defined=False,
        status="BLOCKED",
        block_reasons=["no stop plan"],
    )


class TestHardGateEmit(unittest.TestCase):
    def _build_service(self, hard_gate_enabled: bool) -> DecisionEngineService:
        settings = MagicMock(spec=Settings)
        settings.hard_gate_enabled = hard_gate_enabled
        svc = DecisionEngineService(settings)
        svc._config = {"active_tickers_only": False, "active_tickers": {}}
        svc.state_manager = MagicMock()
        svc.tier_reader = None
        # A BUY signal reaches the trade-plan + checklist path.
        svc._evaluate_rules = MagicMock(return_value=_buy_signal())
        svc.trade_plan_engine = MagicMock()
        svc.trade_plan_engine.generate.return_value = MagicMock(
            rr_warning=None, warnings=[], plan_valid=True
        )
        svc.checklist_evaluator = MagicMock()
        svc.checklist_evaluator.evaluate.return_value = _blocked_checklist()
        svc._should_publish = MagicMock(return_value=True)
        svc.producer = MagicMock()
        return svc

    def test_blocked_buy_is_published_when_enabled(self):
        svc = self._build_service(hard_gate_enabled=True)
        svc.handle_indicator_event(_make_event("CCJ"))

        svc.producer.publish_decision.assert_called_once()
        # It is published with the BLOCKED checklist so alert-service can mark it.
        kwargs = svc.producer.publish_decision.call_args.kwargs
        self.assertEqual(kwargs["checklist_result"].status, "BLOCKED")
        self.assertIn("no stop plan", kwargs["checklist_result"].block_reasons)

    def test_blocked_buy_is_suppressed_when_disabled(self):
        svc = self._build_service(hard_gate_enabled=False)
        svc.handle_indicator_event(_make_event("CCJ"))

        svc.producer.publish_decision.assert_not_called()

    def test_blocked_buy_respects_debounce(self):
        """Even enabled, a debounced (already-published) symbol is not re-sent."""
        svc = self._build_service(hard_gate_enabled=True)
        svc._should_publish = MagicMock(return_value=False)
        svc.handle_indicator_event(_make_event("CCJ"))
        svc.producer.publish_decision.assert_not_called()


if __name__ == "__main__":
    unittest.main()
