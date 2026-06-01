"""Supplementary TierReader tests — connection, caching, getters, degradation."""

import json
import time
from unittest.mock import MagicMock, patch

import redis

from decision_engine.tier_reader import (
    TierReader,
    DEFAULT_CONFIDENCE_MULTIPLIER,
    DEFAULT_POSITION_SIZE_MULTIPLIER,
)


def reader_with_data(data: dict) -> TierReader:
    r = TierReader(host="localhost", port=6379, db=0)
    mock = MagicMock()
    mock.get.return_value = json.dumps(data)
    r._client = mock
    return r


class TestStartStop:
    def test_start_success(self):
        r = TierReader(host="redis", port=6379, db=0, password="pw")
        with patch("decision_engine.tier_reader.redis.Redis") as mock_cls:
            mock_cls.return_value = MagicMock()
            r.start()
            assert r._client is not None

    def test_start_failure_degrades(self):
        r = TierReader(host="redis", port=6379, db=0)
        with patch("decision_engine.tier_reader.redis.Redis") as mock_cls:
            mock_cls.return_value.ping.side_effect = redis.RedisError("down")
            r.start()
            assert r._client is None

    def test_stop_closes(self):
        r = TierReader(host="localhost", port=6379, db=0)
        r._client = MagicMock()
        r.stop()  # should not raise

    def test_stop_no_client(self):
        r = TierReader(host="localhost", port=6379, db=0)
        r.stop()  # no client, must not raise


class TestFetchEdgeCases:
    def test_fetch_no_client_returns_none(self):
        r = TierReader(host="localhost", port=6379, db=0)
        assert r._fetch_tier("AAPL") is None

    def test_fetch_missing_key(self):
        r = TierReader(host="localhost", port=6379, db=0)
        mock = MagicMock()
        mock.get.return_value = None
        r._client = mock
        assert r._fetch_tier("AAPL") is None

    def test_fetch_bad_json(self):
        r = TierReader(host="localhost", port=6379, db=0)
        mock = MagicMock()
        mock.get.return_value = "{not json"
        r._client = mock
        assert r._fetch_tier("AAPL") is None

    def test_fetch_redis_error(self):
        r = TierReader(host="localhost", port=6379, db=0)
        mock = MagicMock()
        mock.get.side_effect = redis.RedisError("boom")
        r._client = mock
        assert r._fetch_tier("AAPL") is None


class TestCaching:
    def test_cache_hit_skips_refetch(self):
        r = reader_with_data({"tier": "S", "confidence_multiplier": 1.15, "trade_count": 50})
        first = r.get_tier("AAPL")
        assert first is not None
        # change underlying data; cache should still return original
        r._client.get.return_value = json.dumps({"tier": "F", "trade_count": 50})
        second = r.get_tier("AAPL")
        assert second.tier == "S"

    def test_cache_expiry_refetches(self):
        r = TierReader(host="localhost", port=6379, db=0, cache_ttl_seconds=0)
        mock = MagicMock()
        mock.get.return_value = json.dumps({"tier": "A", "trade_count": 50})
        r._client = mock
        r.get_tier("AAPL")
        # ttl=0 -> always stale, refetch happens
        r.get_tier("AAPL")
        assert mock.get.call_count >= 2


class TestGetters:
    def test_getters_with_data(self):
        r = reader_with_data({
            "tier": "S", "confidence_multiplier": 1.15,
            "position_size_multiplier": 1.0, "blacklisted": False,
            "allowed_regimes": ["BULL"], "trade_count": 50,
        })
        assert r.get_confidence_multiplier("AAPL") == 1.15
        assert r.get_position_size_multiplier("AAPL") == 1.0
        assert r.get_tier_label("AAPL") == "S"
        assert r.is_blacklisted("AAPL") is False
        assert r.get_allowed_regimes("AAPL") == ["BULL"]

    def test_getters_default_when_unranked(self):
        r = TierReader(host="localhost", port=6379, db=0)  # no client
        assert r.get_confidence_multiplier("X") == DEFAULT_CONFIDENCE_MULTIPLIER
        assert r.get_position_size_multiplier("X") == DEFAULT_POSITION_SIZE_MULTIPLIER
        assert r.get_tier_label("X") == ""
        assert r.is_blacklisted("X") is False
        assert r.get_allowed_regimes("X") is None
        assert r.get_tier("X") is None

    def test_blacklisted_true(self):
        r = reader_with_data({"tier": "F", "blacklisted": True, "trade_count": 0})
        assert r.is_blacklisted("BAD") is True
