"""
Cross-repo contract tests: validate the REAL producer output against the shared
JSON Schemas published by ``trading-event-schemas`` (the single source of truth
that Go consumers such as alert-service also validate against).

Unlike ``test_kafka_producer.py`` (which pins the envelope shape with local
assertions), these tests exercise the exact production serialization path —
``DecisionProducer.publish_decision`` / ``publish_ranking`` with
``KafkaProducer.send`` mocked — capture the dict actually handed to Kafka, and
feed it to ``trading_event_schemas.validate``. This catches drift between what
decision-engine emits and what downstream contracts require.

These tests require schema v0.1.1, which fixed
``TradePlan.support_level_used`` (number → string). The real producer emits a
string there (e.g. ``"SMA_50 $43.25"``), so v0.1.0 rejected populated plans.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

from trading_event_schemas import validate

from decision_engine.checklist import ChecklistEvaluator
from decision_engine.kafka_producer import DecisionProducer
from decision_engine.models.signals import AggregatedSignal, Signal
from decision_engine.models.trade_plan import SetupType, TradePlan
from decision_engine.ranker import RankedSymbol, RankingCriteria, RankingResult
from decision_engine.rules.base import SignalType

from risk_engine.models.risk_result import RiskCheckResult

TS = datetime(2026, 2, 20, 14, 30, tzinfo=timezone.utc)


def _make_producer():
    """Build a DecisionProducer wired to a mocked KafkaProducer.

    Returns (producer, sent) where ``sent`` captures the (topic, kwargs) of
    each underlying ``send()`` call — i.e. the exact value the real serializer
    would JSON-encode and ship to Kafka.
    """
    producer = DecisionProducer(
        brokers=["localhost:9092"],
        decision_topic="trading.decisions",
        ranking_topic="trading.rankings",
    )

    sent = []

    def fake_send(topic, **kwargs):
        sent.append((topic, kwargs))
        future = MagicMock()
        record_metadata = MagicMock()
        record_metadata.topic = topic
        record_metadata.partition = 0
        future.get.return_value = record_metadata
        return future

    mock_kafka = MagicMock()
    mock_kafka.send.side_effect = fake_send
    producer._producer = mock_kafka

    return producer, sent


def _make_aggregated_signal(**overrides):
    contributing = [
        Signal(
            rule_name="MomentumReversalRule",
            rule_description="RSI oversold reversal",
            signal_type=SignalType.BUY,
            confidence=0.82,
            reasoning="RSI crossed above 30",
            contributing_factors={"RSI_14": 28.4, "spread_20_50": 1.2},
            timestamp=TS,
        ),
        Signal(
            rule_name="VolumeConfirmationRule",
            rule_description="Above-average volume",
            signal_type=SignalType.BUY,
            confidence=0.71,
            reasoning="Volume 1.8x 20-day average",
            contributing_factors={"trend_quality": "strong"},
            timestamp=TS,
        ),
    ]
    kwargs = dict(
        symbol="WPM",
        signal_type=SignalType.BUY,
        aggregate_confidence=0.85,
        primary_reasoning="Deep dip in strong uptrend",
        contributing_signals=contributing,
        timestamp=TS,
        rules_triggered=2,
        rules_evaluated=8,
        regime_id="BULL",
        regime_confidence=0.75,
    )
    kwargs.update(overrides)
    return AggregatedSignal(**kwargs)


def _make_trade_plan():
    """A fully populated, realistic TradePlan.

    ``support_level_used`` is a string built exactly as production does
    (``f"{name} ${price:.2f}"``), which is what v0.1.1 fixed the schema to
    accept.
    """
    name, price = "SMA_50", 43.25
    return TradePlan(
        setup_type=SetupType.OVERSOLD_BOUNCE,
        rules_contributed=["MomentumReversalRule", "VolumeConfirmationRule"],
        entry_price=45.10,
        entry_zone_low=44.80,
        entry_zone_high=45.40,
        valid_until=TS + timedelta(days=3),
        stop_price=43.00,
        stop_method="support_sma_50",
        stop_pct=4.66,
        support_level_used=f"{name} ${price:.2f}",
        target_1=49.30,
        target_2=51.40,
        symbol_target_pct=9.3,
        resistance_note="BB_UPPER $50.10 may resist",
        target_1_probability=0.62,
        target_1_est_days=6,
        target_2_probability=0.38,
        target_2_est_days=11,
        price_context="Mid-range — room to run",
        risk_reward_ratio=2.0,
        shares=4,
        dollar_risk=8.40,
        risk_pct=1.6,
        position_value=180.40,
        goal_years=27.5,
        expected_annual_return=18.9,
        invalidation_price=42.50,
        plan_valid=True,
        rr_warning=None,
        warnings=[],
    )


def test_decision_event_minimal_validates():
    """The minimal real producer output (no plan/checklist/risk) conforms."""
    producer, sent = _make_producer()
    signal = _make_aggregated_signal()

    ok = producer.publish_decision(
        signal=signal,
        indicators_snapshot={"rsi_14": 28.4, "macd": -0.15},
    )
    assert ok is True

    topic, kwargs = sent[0]
    assert topic == "trading.decisions"
    payload = kwargs["value"]

    # Real producer output validates against the shared contract.
    validate("decision_event", payload)


def test_decision_event_populated_validates():
    """A fully populated decision — string support_level_used, real checklist,
    tier_data, and risk_assessment — conforms against v0.1.1."""
    producer, sent = _make_producer()
    signal = _make_aggregated_signal(
        tier="TIER_1",
        tier_score=88.0,
        tier_confidence_multiplier=1.1,
        regime_conditional=True,
        allowed_regimes=["BULL", "SIDEWAYS"],
    )

    trade_plan = _make_trade_plan()

    # Real checklist evaluation. ChecklistEvaluator without connect() leaves the
    # Redis client unset, so it degrades gracefully (no Redis dependency here).
    evaluator = ChecklistEvaluator(
        redis_host="localhost", redis_port=6379, redis_db=0
    )
    checklist_result = evaluator.evaluate(
        trade_plan=trade_plan,
        regime_id="BULL",
        symbol="WPM",
        allowed_regimes=["BULL", "SIDEWAYS"],
    )

    risk_result = RiskCheckResult.approve(
        recommended_shares=4,
        max_shares=4,
        recommended_dollar_amount=180.40,
        risk_score=0.18,
        reason="All risk checks passed",
        symbol="WPM",
        risk_metrics={"risk_pct": 1.6, "position_pct": 18.0},
        warnings=[],
    )

    ok = producer.publish_decision(
        signal=signal,
        indicators_snapshot={"rsi_14": 28.4, "macd": -0.15, "atr_14": 1.05},
        risk_result=risk_result,
        trade_plan=trade_plan,
        checklist_result=checklist_result,
    )
    assert ok is True

    topic, kwargs = sent[0]
    assert topic == "trading.decisions"
    payload = kwargs["value"]

    # Sanity: the field that v0.1.0 got wrong is in fact a populated string.
    sl = payload["data"]["trade_plan"]["support_level_used"]
    assert isinstance(sl, str) and sl == "SMA_50 $43.25"
    # The populated optional sections really are present on the wire.
    assert "trade_plan" in payload["data"]
    assert "checklist" in payload["data"]
    assert "tier_data" in payload["data"]
    assert "risk_assessment" in payload["data"]

    # Real, fully-populated producer output validates against v0.1.1.
    validate("decision_event", payload)


def test_ranking_event_validates():
    """The real RankingResult envelope conforms against the ranking schema."""
    producer, sent = _make_producer()

    ranked = [
        RankedSymbol(
            symbol="WPM",
            rank=1,
            score=0.91,
            signal=_make_aggregated_signal(),
            ranking_factors={
                "confidence": 0.85,
                "dip_depth": 0.72,
                "trend_strength": 0.80,
                "volatility": 0.50,
            },
        ),
        RankedSymbol(
            symbol="PPLT",
            rank=2,
            score=0.78,
            signal=_make_aggregated_signal(symbol="PPLT"),
            ranking_factors={
                "confidence": 0.74,
                "dip_depth": 0.60,
                "trend_strength": 0.66,
                "volatility": 0.50,
            },
        ),
    ]
    ranking_result = RankingResult(
        signal_type=SignalType.BUY,
        ranked_symbols=ranked,
        timestamp=TS,
        criteria_used=RankingCriteria.COMPOSITE,
    )

    ok = producer.publish_ranking(ranking_result)
    assert ok is True

    topic, kwargs = sent[0]
    assert topic == "trading.rankings"
    payload = kwargs["value"]

    # Real producer output validates against the shared contract.
    validate("ranking_event", payload)
