"""
Tests for capital-temperature position-size scaling.

_apply_capital_temperature folds the composite capital-temperature (0..1) into the
tier position-size multiplier: temp_mult = 1 - temp*max_reduction, combined =
tier*temp_mult. It ALWAYS logs the would-be effect but only APPLIES it when
capital_temperature_sizing_enabled is True (shadow otherwise).
"""

import unittest
from unittest.mock import MagicMock

from decision_engine.service import DecisionEngineService
from decision_engine.config import Settings


def _svc(enabled: bool, temp: float, max_reduction: float = 0.50) -> DecisionEngineService:
    settings = MagicMock(spec=Settings)
    settings.capital_temperature_sizing_enabled = enabled
    settings.capital_temperature_max_reduction = max_reduction
    svc = DecisionEngineService(settings)
    svc.market_context_reader = MagicMock()
    svc.market_context_reader.get_capital_temperature.return_value = temp
    return svc


class TestCapitalTemperatureSizing(unittest.TestCase):
    def test_shadow_does_not_change_multiplier(self):
        # Flag off: full stress, but the multiplier is unchanged (log-only).
        svc = _svc(enabled=False, temp=1.0)
        self.assertEqual(svc._apply_capital_temperature("AAPL", 1.0), 1.0)

    def test_enabled_applies_reduction(self):
        # Full stress → 1 - 1.0*0.50 = 0.50.
        svc = _svc(enabled=True, temp=1.0)
        self.assertAlmostEqual(svc._apply_capital_temperature("AAPL", 1.0), 0.50)

    def test_enabled_combines_with_tier(self):
        # temp 0.5 → temp_mult 0.75; tier 1.15 → combined.
        svc = _svc(enabled=True, temp=0.5)
        self.assertAlmostEqual(svc._apply_capital_temperature("X", 1.15), 1.15 * 0.75)

    def test_zero_temperature_is_noop(self):
        svc = _svc(enabled=True, temp=0.0)
        self.assertEqual(svc._apply_capital_temperature("X", 1.15), 1.15)

    def test_max_reduction_respected(self):
        svc = _svc(enabled=True, temp=1.0, max_reduction=0.30)
        self.assertAlmostEqual(svc._apply_capital_temperature("X", 1.0), 0.70)

    def test_no_reader_is_noop(self):
        settings = MagicMock(spec=Settings)
        settings.capital_temperature_sizing_enabled = True
        svc = DecisionEngineService(settings)
        svc.market_context_reader = None
        self.assertEqual(svc._apply_capital_temperature("X", 1.0), 1.0)


if __name__ == "__main__":
    unittest.main()
