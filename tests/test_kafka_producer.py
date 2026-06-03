"""
Producer-side contract guard for the Kafka decision/ranking envelope.

These tests pin the EXACT envelope the producer emits so that downstream
consumers (alert-service) and shared fixtures (trading-testkit) cannot drift
silently. Kafka itself is mocked — we only assert on the dict handed to
KafkaProducer.send(value=...).
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from decision_engine.kafka_producer import DecisionProducer
from decision_engine.models.signals import AggregatedSignal, Signal
from decision_engine.ranker import (
    RankedSymbol,
    RankingCriteria,
    RankingResult,
)
from decision_engine.rules.base import SignalType

TS = datetime(2026, 2, 20, 14, 30, tzinfo=timezone.utc)


def _make_producer():
    """Build a DecisionProducer wired to a mocked KafkaProducer.

    Returns (producer, sent) where `sent` is a list that captures each
    (topic, kwargs) passed to the underlying send().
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


def _make_aggregated_signal():
    contributing = [
        Signal(
            rule_name="MomentumReversalRule",
            rule_description="desc",
            signal_type=SignalType.BUY,
            confidence=0.82,
            reasoning="RSI crossed above 30",
            contributing_factors={},
            timestamp=TS,
        )
    ]
    return AggregatedSignal(
        symbol="AAPL",
        signal_type=SignalType.BUY,
        aggregate_confidence=0.85,
        primary_reasoning="RSI oversold bounce",
        contributing_signals=contributing,
        timestamp=TS,
        rules_triggered=1,
        rules_evaluated=8,
        regime_id="BULL",
        regime_confidence=0.75,
    )


def test_publish_decision_envelope():
    producer, sent = _make_producer()
    signal = _make_aggregated_signal()

    ok = producer.publish_decision(
        signal=signal,
        indicators_snapshot={"rsi_14": 32.5, "macd": -0.15},
    )
    assert ok is True

    assert len(sent) == 1
    topic, kwargs = sent[0]
    assert topic == "trading.decisions"

    event = kwargs["value"]

    # Envelope — these are the canonical values downstream depends on.
    assert event["event_type"] == "DECISION_UPDATE"
    assert event["schema_version"] == "1.2"
    assert event["source"] == "decision-engine"
    assert isinstance(event["timestamp"], str) and event["timestamp"]

    # Required data fields.
    data = event["data"]
    assert data["symbol"] == "AAPL"
    assert data["signal"] == "BUY"
    assert "confidence" in data
    assert "primary_reasoning" in data
    assert "rules_triggered" in data
    assert "indicators_snapshot" in data
    assert data["regime_id"] == "BULL"
    assert "regime_confidence" in data
    assert data["metadata"]["rules_evaluated"] == 8
    assert data["metadata"]["rules_triggered"] == 1


def test_publish_ranking_envelope():
    producer, sent = _make_producer()
    signal = _make_aggregated_signal()

    ranked = RankedSymbol(
        symbol="AAPL",
        rank=1,
        score=0.92,
        signal=signal,
        ranking_factors={"confidence": 0.85},
    )
    ranking_result = RankingResult(
        signal_type=SignalType.BUY,
        ranked_symbols=[ranked],
        timestamp=TS,
        criteria_used=RankingCriteria.COMPOSITE,
    )

    ok = producer.publish_ranking(ranking_result)
    assert ok is True

    assert len(sent) == 1
    topic, kwargs = sent[0]
    assert topic == "trading.rankings"

    event = kwargs["value"]

    # Envelope — ranking uses schema_version 1.0 (distinct from decisions).
    assert event["event_type"] == "RANKING_UPDATE"
    assert event["schema_version"] == "1.0"
    assert event["source"] == "decision-engine"
    assert isinstance(event["timestamp"], str) and event["timestamp"]

    # Required data fields from RankingResult.to_dict().
    data = event["data"]
    assert data["signal_type"] == "BUY"
    assert data["criteria"] == "composite"
    assert data["total_symbols"] == 1
    assert len(data["rankings"]) == 1
    assert data["rankings"][0]["symbol"] == "AAPL"


def test_publish_decision_requires_connection():
    producer = DecisionProducer(
        brokers=["localhost:9092"],
        decision_topic="trading.decisions",
        ranking_topic="trading.rankings",
    )
    with pytest.raises(RuntimeError):
        producer.publish_decision(
            signal=_make_aggregated_signal(),
            indicators_snapshot={},
        )
