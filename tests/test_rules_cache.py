"""Tests for RulesCache and RulesClient — mocked Redis, no live service."""

import json
from unittest.mock import MagicMock, patch

import redis

from decision_engine.rules_cache import (
    RulesCache,
    RulesClient,
    RULES_CONFIG_KEY,
    RULES_UPDATED_KEY,
    EXIT_STRATEGY_KEY,
    SYMBOL_RULES_PREFIX,
)


DEFAULT_EXIT = {"profit_target": 0.07, "stop_loss": 0.05}


def cache_with_mock():
    c = RulesCache()
    c._redis = MagicMock()
    return c


def client_with_mock():
    c = RulesClient()
    c._redis = MagicMock()
    return c


class TestRulesCacheConnect:
    def test_connect_success(self):
        c = RulesCache(password="pw")
        with patch("decision_engine.rules_cache.redis.Redis") as mock_cls:
            mock_cls.return_value = MagicMock()
            assert c.connect() is True

    def test_connect_failure(self):
        c = RulesCache()
        with patch("decision_engine.rules_cache.redis.Redis") as mock_cls:
            mock_cls.return_value.ping.side_effect = redis.RedisError("fail")
            assert c.connect() is False

    def test_close(self):
        c = cache_with_mock()
        client = c._redis
        c.close()
        client.close.assert_called_once()
        assert c._redis is None


class TestPublishRules:
    def test_publish_not_connected(self):
        c = RulesCache()
        assert c.publish_rules({}) is False

    def test_publish_success(self):
        c = cache_with_mock()
        config = {
            "exit_strategy": {"profit_target": 0.1, "stop_loss": 0.04},
            "active_tickers": {"AAPL": {"rules": ["rsi_oversold"]}},
        }
        assert c.publish_rules(config) is True
        keys_set = [call.args[0] for call in c._redis.set.call_args_list]
        assert RULES_CONFIG_KEY in keys_set
        assert RULES_UPDATED_KEY in keys_set
        assert EXIT_STRATEGY_KEY in keys_set
        assert f"{SYMBOL_RULES_PREFIX}AAPL" in keys_set

    def test_publish_defaults_exit_strategy(self):
        c = cache_with_mock()
        assert c.publish_rules({}) is True

    def test_publish_redis_error(self):
        c = cache_with_mock()
        c._redis.set.side_effect = redis.RedisError("boom")
        assert c.publish_rules({}) is False


class TestGetSymbolExitStrategy:
    def test_not_connected_default(self):
        c = RulesCache()
        assert c.get_symbol_exit_strategy("AAPL") == DEFAULT_EXIT

    def test_symbol_override(self):
        c = cache_with_mock()
        c._redis.get.return_value = json.dumps(
            {"exit_strategy": {"profit_target": 0.2, "stop_loss": 0.03}})
        res = c.get_symbol_exit_strategy("AAPL")
        assert res["profit_target"] == 0.2

    def test_falls_back_to_default_key(self):
        c = cache_with_mock()
        c._redis.get.side_effect = [None, json.dumps({"profit_target": 0.15, "stop_loss": 0.06})]
        res = c.get_symbol_exit_strategy("AAPL")
        assert res["profit_target"] == 0.15

    def test_no_data_returns_default(self):
        c = cache_with_mock()
        c._redis.get.return_value = None
        assert c.get_symbol_exit_strategy("AAPL") == DEFAULT_EXIT

    def test_redis_error_returns_default(self):
        c = cache_with_mock()
        c._redis.get.side_effect = redis.RedisError("err")
        assert c.get_symbol_exit_strategy("AAPL") == DEFAULT_EXIT


class TestRulesClientConnect:
    def test_connect_success(self):
        c = RulesClient()
        with patch("decision_engine.rules_cache.redis.Redis") as mock_cls:
            mock_cls.return_value = MagicMock()
            assert c.connect() is True

    def test_connect_failure(self):
        c = RulesClient()
        with patch("decision_engine.rules_cache.redis.Redis") as mock_cls:
            mock_cls.return_value.ping.side_effect = redis.RedisError("fail")
            assert c.connect() is False

    def test_close(self):
        c = client_with_mock()
        c.close()
        assert c._redis is None


class TestGetConfig:
    def test_not_connected_returns_cache(self):
        c = RulesClient()
        c._config_cache = {"foo": 1}
        assert c.get_config() == {"foo": 1}

    def test_loads_from_redis(self):
        c = client_with_mock()
        c._redis.get.return_value = json.dumps({"rules": {"rsi_oversold": {"enabled": True}}})
        cfg = c.get_config()
        assert "rules" in cfg

    def test_uses_cache_within_ttl(self):
        c = client_with_mock()
        c._redis.get.return_value = json.dumps({"v": 1})
        first = c.get_config()
        c._redis.get.return_value = json.dumps({"v": 2})
        second = c.get_config()  # within TTL -> cached
        assert first == second == {"v": 1}

    def test_force_refresh(self):
        c = client_with_mock()
        c._redis.get.return_value = json.dumps({"v": 1})
        c.get_config()
        c._redis.get.return_value = json.dumps({"v": 2})
        assert c.get_config(force_refresh=True) == {"v": 2}

    def test_redis_error_returns_cache(self):
        c = client_with_mock()
        c._redis.get.side_effect = redis.RedisError("err")
        assert c.get_config() is None


class TestClientExitStrategy:
    def test_not_connected_default(self):
        c = RulesClient()
        assert c.get_exit_strategy("AAPL") == DEFAULT_EXIT

    def test_symbol_override(self):
        c = client_with_mock()
        c._redis.get.return_value = json.dumps(
            {"exit_strategy": {"profit_target": 0.3, "stop_loss": 0.02}})
        assert c.get_exit_strategy("AAPL")["profit_target"] == 0.3

    def test_default_fallback(self):
        c = client_with_mock()
        c._redis.get.side_effect = [None, json.dumps({"profit_target": 0.12, "stop_loss": 0.05})]
        assert c.get_exit_strategy("AAPL")["profit_target"] == 0.12

    def test_redis_error_default(self):
        c = client_with_mock()
        c._redis.get.side_effect = redis.RedisError("err")
        assert c.get_exit_strategy("AAPL") == DEFAULT_EXIT


class TestSymbolConfigAndRules:
    def test_symbol_config_not_connected(self):
        assert RulesClient().get_symbol_config("AAPL") is None

    def test_symbol_config_found(self):
        c = client_with_mock()
        c._redis.get.return_value = json.dumps({"rules": ["rsi_oversold"]})
        assert c.get_symbol_config("AAPL") == {"rules": ["rsi_oversold"]}

    def test_symbol_config_error(self):
        c = client_with_mock()
        c._redis.get.side_effect = redis.RedisError("err")
        assert c.get_symbol_config("AAPL") is None

    def test_enabled_rules(self):
        c = client_with_mock()
        c._redis.get.return_value = json.dumps(
            {"rules": {"rsi_oversold": {"enabled": True}, "macd": {"enabled": False}}})
        assert c.get_enabled_rules() == ["rsi_oversold"]

    def test_enabled_rules_no_config(self):
        c = RulesClient()
        assert c.get_enabled_rules() == []

    def test_rule_settings(self):
        c = client_with_mock()
        c._redis.get.return_value = json.dumps(
            {"rules": {"rsi_oversold": {"enabled": True, "threshold": 30}}})
        assert c.get_rule_settings("rsi_oversold")["threshold"] == 30

    def test_rule_settings_no_config(self):
        c = RulesClient()
        assert c.get_rule_settings("rsi_oversold") is None


class TestLastUpdated:
    def test_not_connected(self):
        assert RulesClient().get_last_updated() is None

    def test_found(self):
        c = client_with_mock()
        c._redis.get.return_value = "2026-01-25T10:30:00"
        result = c.get_last_updated()
        assert result is not None

    def test_invalid_value(self):
        c = client_with_mock()
        c._redis.get.return_value = "not-a-date"
        assert c.get_last_updated() is None
