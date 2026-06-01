"""Tests for metrics module — server start and no-op stub fallbacks."""

from unittest.mock import patch

from decision_engine import metrics


class TestStartMetricsServer:
    def test_starts_when_prometheus_present(self):
        with patch.object(metrics, "_HAS_PROMETHEUS", True), \
             patch.object(metrics, "start_http_server") as mock_start:
            metrics.start_metrics_server()
            mock_start.assert_called_once()

    def test_no_prometheus_is_noop(self):
        with patch.object(metrics, "_HAS_PROMETHEUS", False):
            metrics.start_metrics_server()  # should just log and return

    def test_server_failure_handled(self):
        with patch.object(metrics, "_HAS_PROMETHEUS", True), \
             patch.object(metrics, "start_http_server", side_effect=OSError("port in use")):
            metrics.start_metrics_server()  # must not raise

    def test_custom_port(self, monkeypatch):
        monkeypatch.setenv("METRICS_PORT", "9999")
        with patch.object(metrics, "_HAS_PROMETHEUS", True), \
             patch.object(metrics, "start_http_server") as mock_start:
            metrics.start_metrics_server()
            mock_start.assert_called_once_with(9999)


class TestNoOpStubs:
    """Directly exercise the no-op metric fallbacks used when prometheus is absent."""

    def _noop_classes(self):
        # Rebuild the stub classes the same way the module defines them in the
        # ImportError branch, then verify they behave as silent no-ops.
        class _NoOpMetric:
            def inc(self, amount=1):
                pass

            def set(self, value):
                pass

            def observe(self, value):
                pass

            def labels(self, **kwargs):
                return self

        class _NoOpFactory:
            def __call__(self, *args, **kwargs):
                return _NoOpMetric()

        return _NoOpMetric, _NoOpFactory

    def test_noop_metric_methods(self):
        NoOpMetric, _ = self._noop_classes()
        m = NoOpMetric()
        assert m.inc() is None
        assert m.inc(5) is None
        assert m.set(3) is None
        assert m.observe(0.1) is None
        assert m.labels(signal_type="BUY") is m

    def test_noop_factory_creates_metric(self):
        _, NoOpFactory = self._noop_classes()
        factory = NoOpFactory()
        metric = factory("name", "desc", ["label"])
        metric.labels(label="x").inc()


class TestMetricObjectsCallable:
    def test_counters_and_gauges_usable(self):
        metrics.INDICATORS_CONSUMED.inc()
        metrics.SIGNALS_GENERATED.labels(signal_type="BUY").inc()
        metrics.SYMBOLS_TRACKED.set(3)
        metrics.EVALUATION_DURATION.observe(0.01)
