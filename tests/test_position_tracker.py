"""Tests for PositionTracker — order event handling without live Kafka."""

import json
from unittest.mock import MagicMock, patch

from decision_engine.position_tracker import PositionTracker


def order_bytes(symbol="CCJ", side="buy", quantity=100, price=52.30,
                event_type="ORDER_FILLED", timestamp="2026-01-25T10:30:00Z"):
    data = {"symbol": symbol, "side": side, "quantity": quantity, "price": price}
    if timestamp is not None:
        data["timestamp"] = timestamp
    return json.dumps({"event_type": event_type, "data": data}).encode("utf-8")


def make_tracker(**cb):
    return PositionTracker(brokers=["localhost:9092"], **cb)


class TestBuyHandling:
    def test_new_position_opens(self):
        cb = MagicMock()
        t = make_tracker(on_position_open=cb)
        t._handle_message(order_bytes(symbol="CCJ", side="buy", quantity=100, price=52.0))
        assert t.has_position("CCJ")
        pos = t.get_position("CCJ")
        assert pos["shares"] == 100
        assert pos["avg_cost"] == 52.0
        cb.assert_called_once()

    def test_scale_in_updates_avg_cost(self):
        cb = MagicMock()
        t = make_tracker(on_scale_in=cb)
        t._handle_message(order_bytes(symbol="CCJ", side="buy", quantity=100, price=50.0))
        t._handle_message(order_bytes(symbol="CCJ", side="buy", quantity=100, price=60.0))
        pos = t.get_position("CCJ")
        assert pos["shares"] == 200
        assert pos["avg_cost"] == 55.0
        assert pos["scale_in_count"] == 1
        cb.assert_called_once()


class TestSellHandling:
    def test_full_sell_closes_position(self):
        cb = MagicMock()
        t = make_tracker(on_position_close=cb)
        t._handle_message(order_bytes(symbol="CCJ", side="buy", quantity=100, price=50.0))
        t._handle_message(order_bytes(symbol="CCJ", side="sell", quantity=100, price=55.0))
        assert not t.has_position("CCJ")
        cb.assert_called_once_with("CCJ")

    def test_partial_sell_keeps_position(self):
        t = make_tracker()
        t._handle_message(order_bytes(symbol="CCJ", side="buy", quantity=100, price=50.0))
        t._handle_message(order_bytes(symbol="CCJ", side="sell", quantity=40, price=55.0))
        assert t.has_position("CCJ")
        assert t.get_position("CCJ")["shares"] == 60

    def test_oversell_caps_to_position(self):
        t = make_tracker()
        t._handle_message(order_bytes(symbol="CCJ", side="buy", quantity=100, price=50.0))
        t._handle_message(order_bytes(symbol="CCJ", side="sell", quantity=500, price=55.0))
        assert not t.has_position("CCJ")

    def test_sell_no_position_ignored(self):
        cb = MagicMock()
        t = make_tracker(on_position_close=cb)
        t._handle_message(order_bytes(symbol="ZZ", side="sell", quantity=10, price=5.0))
        cb.assert_not_called()


class TestMessageValidation:
    def test_non_order_filled_ignored(self):
        t = make_tracker()
        t._handle_message(order_bytes(event_type="ORDER_PENDING"))
        assert t.get_all_positions() == {}

    def test_invalid_data_ignored(self):
        t = make_tracker()
        t._handle_message(order_bytes(quantity=0))
        assert t.get_all_positions() == {}

    def test_missing_symbol_ignored(self):
        t = make_tracker()
        t._handle_message(order_bytes(symbol="", quantity=10, price=5.0))
        assert t.get_all_positions() == {}

    def test_bad_json_handled(self):
        t = make_tracker()
        t._handle_message(b"not json")
        assert t.get_all_positions() == {}

    def test_bad_timestamp_falls_back(self):
        t = make_tracker()
        t._handle_message(order_bytes(timestamp="garbage"))
        assert t.has_position("CCJ")

    def test_no_timestamp(self):
        t = make_tracker()
        t._handle_message(order_bytes(timestamp=None))
        assert t.has_position("CCJ")


class TestQueries:
    def test_get_all_positions_returns_copy(self):
        t = make_tracker()
        t._handle_message(order_bytes(symbol="AAA", quantity=10, price=5.0))
        all_pos = t.get_all_positions()
        all_pos["AAA"]["shares"] = 999
        assert t.get_position("AAA")["shares"] == 10

    def test_get_position_missing(self):
        t = make_tracker()
        assert t.get_position("NOPE") is None


class TestConnectAndLifecycle:
    def test_connect_success(self):
        t = make_tracker()
        with patch("decision_engine.position_tracker.KafkaConsumer") as mock_kc:
            mock_kc.return_value = MagicMock()
            assert t.connect() is True

    def test_connect_failure(self):
        from kafka.errors import KafkaError
        t = make_tracker()
        with patch("decision_engine.position_tracker.KafkaConsumer", side_effect=KafkaError("boom")):
            assert t.connect() is False

    def test_stop_without_start(self):
        t = make_tracker()
        t.stop()  # should not raise

    def test_start_idempotent(self):
        t = make_tracker()
        t._running = True
        t.start()  # returns early, no thread spawned
        assert t._thread is None
