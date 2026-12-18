"""
Main decision engine service.
"""

import json
import logging
import dataclasses
import math
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import redis

from .config import Settings
from .kafka_consumer import IndicatorConsumer
from .kafka_producer import DecisionProducer
from .checklist import ChecklistEvaluator, ChecklistResult
from .feedback_reader import FeedbackAccuracyReader
from .market_context import MarketContextReader
from .tier_reader import TierReader
from .daily_loss_monitor import DailyLossMonitor
from .portfolio_risk_reader import PortfolioRiskReader
from .state_manager import StateManager
from .position_tracker import PositionTracker
from .ranker import SymbolRanker, RankingCriteria
from .rules.base import Rule, SymbolContext, SignalType
from .rules.registry import RuleRegistry
from .models.signals import Signal, AggregatedSignal, ConfidenceAggregator
from .models.trade_plan import TradePlan
from .rules_cache import RulesCache
from .redis_factory import make_redis
from .trade_planner import TradePlanEngine
from . import metrics as m

# Risk engine integration (mandatory for BUY signal gating)
from risk_engine import RiskAdapter

from . import clock as _clock

logger = logging.getLogger(__name__)


class DecisionEngineService:
    """
    Main decision engine service.

    Flow:
    1. Consume indicator events from Kafka (stock.indicators)
    2. Update state for the symbol
    3. Evaluate all enabled rules (or symbol-specific rules if configured)
    4. Aggregate signals with confidence
    5. Publish decision events (trading.decisions)
    6. Periodically publish rankings (trading.rankings)
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.consumer: Optional[IndicatorConsumer] = None
        self.producer: Optional[DecisionProducer] = None
        self.state_manager: StateManager = StateManager()
        self.position_tracker: Optional[PositionTracker] = None
        self.ranker: SymbolRanker = SymbolRanker(RankingCriteria.COMPOSITE)

        # Rules loaded from config (default rules)
        self.rules: List[Rule] = []
        self.rule_weights: Dict[str, float] = {}

        # Symbol-specific rules cache
        self._symbol_rules: Dict[str, List[Rule]] = {}
        self._symbol_weights: Dict[str, Dict[str, float]] = {}
        self._symbol_exit_strategies: Dict[str, dict] = {}
        self._config: dict = {}  # Full config for symbol override lookups

        # Debouncing
        self._last_publish: Dict[str, datetime] = {}
        self._last_ranking_publish: Optional[datetime] = None

        # Risk engine integration
        self.risk_adapter = None
        self._risk_enabled = getattr(settings, 'risk_engine_enabled', True)

        # Whether the position tracker connected successfully; if False we skip
        # the SELL-signal suppression check because we can't trust the state.
        self._position_tracker_connected: bool = False

        # Trade plan engine (instantiated after config is loaded in initialize())
        self.trade_plan_engine: Optional[TradePlanEngine] = None

        # Rules cache for cross-service access
        self.rules_cache: Optional[RulesCache] = None

        # Market context reader (reads regime from context-service via Redis)
        self.market_context_reader: Optional[MarketContextReader] = None

        # Tier reader (reads tier data from stock-service Redis cache)
        self.tier_reader: Optional[TierReader] = None

        # Daily loss circuit breaker (reads equity data from Redis)
        self.daily_loss_monitor: Optional[DailyLossMonitor] = None

        # Portfolio risk reader (reads guardian's portfolio state from Redis)
        self.portfolio_risk_reader: Optional[PortfolioRiskReader] = None

        # Feedback accuracy reader (reads per-rule accuracy from stock-service Redis cache)
        self.feedback_reader: Optional[FeedbackAccuracyReader] = None

        # Pre-trade checklist evaluator
        self.checklist_evaluator: Optional[ChecklistEvaluator] = None

    def _configure_clock(self) -> None:
        """Install the process-wide clock before anything reads time.

        In production this is a no-op that selects the real clock without
        opening a connection. Only replay mode needs Redis, so the normal path
        pays nothing for the seam.
        """
        from trading_commons.clock import MODE_REAL, mode_from_env

        if mode_from_env() == MODE_REAL:
            _clock.configure_from_env(None)
            return

        client = make_redis(
            host=self.settings.redis_host,
            port=self.settings.redis_port,
            db=self.settings.redis_db,
            password=self.settings.redis_password or None,
            socket_connect_timeout=2,
            socket_timeout=2,
        )._create_client()
        _clock.configure_from_env(client)

    def initialize(self) -> bool:
        """Initialize all connections and load rules."""
        try:
            # Resolve the clock first, so every component built below reads
            # time from the same source. Under CLOCK_MODE=replay this raises
            # if the driver has not published simulated time, failing at
            # startup rather than producing a run stamped with today's date.
            self._configure_clock()

            # Load rules configuration
            self._config = self.settings.load_rules_config()
            self.rules, self.rule_weights = RuleRegistry.load_rules_from_config(self._config)

            if not self.rules:
                logger.warning("No rules loaded! Check your configuration.")

            # Log symbol overrides
            active_tickers = RuleRegistry.get_active_tickers(self._config)
            if active_tickers:
                logger.info(f"Symbol-specific rules configured for: {list(active_tickers.keys())}")
                for symbol, rule_names in active_tickers.items():
                    logger.info(f"  {symbol}: {', '.join(rule_names)}")

            # Initialize trade plan engine (reads symbol exit strategies from config)
            symbol_exit_strategies = {
                sym: data.get("exit_strategy", {})
                for sym, data in self._config.get("active_tickers", {}).items()
            }
            tpe_enabled = self._config.get("trade_plan_engine", {}).get("enabled", True)
            if tpe_enabled:
                self.trade_plan_engine = TradePlanEngine.from_config(
                    config=self._config,
                    symbol_exit_strategies=symbol_exit_strategies,
                    redis_host=self.settings.redis_host,
                    redis_port=self.settings.redis_port,
                    redis_password=self.settings.redis_password,
                    redis_db=self.settings.redis_db,
                )
                logger.info("Trade plan engine initialized")
            else:
                logger.info("Trade plan engine disabled by configuration")

            # Initialize Kafka consumer
            self.consumer = IndicatorConsumer(
                brokers=self.settings.kafka_broker_list,
                topic=self.settings.kafka_input_topic,
                consumer_group=self.settings.kafka_consumer_group,
                message_handler=self.handle_indicator_event,
            )
            if not self.consumer.connect():
                logger.error("Failed to connect to Kafka consumer")
                return False

            # Initialize Kafka producer
            self.producer = DecisionProducer(
                brokers=self.settings.kafka_broker_list,
                decision_topic=self.settings.kafka_decision_topic,
                ranking_topic=self.settings.kafka_ranking_topic,
            )
            if not self.producer.connect():
                logger.error("Failed to connect to Kafka producer")
                return False

            # Initialize position tracker (tracks open positions for context enrichment)
            self.position_tracker = PositionTracker(
                brokers=self.settings.kafka_broker_list,
                topic=getattr(self.settings, 'kafka_orders_topic', 'trading.orders'),
                consumer_group=f"{self.settings.kafka_consumer_group}-positions",
                on_position_open=self._on_position_open,
                on_position_close=self._on_position_close,
                on_scale_in=self._on_scale_in,
            )
            if self.position_tracker.connect():
                logger.info("Position tracker connected to trading.orders")
                self._position_tracker_connected = True
            else:
                logger.warning(
                    "Position tracker failed to connect - position context unavailable; "
                    "SELL signal suppression is DISABLED (cannot verify position state)"
                )

            # Load existing positions from Redis (robinhood-sync stores them there)
            self._load_positions_from_redis()

            # Initialize rules cache and publish rules to Redis
            if getattr(self.settings, 'rules_cache_enabled', True):
                self.rules_cache = RulesCache(
                    host=self.settings.redis_host,
                    port=self.settings.redis_port,
                    db=self.settings.redis_db,
                    password=self.settings.redis_password,
                )
                if self.rules_cache.connect():
                    if self.rules_cache.publish_rules(self._config):
                        logger.info("Published rules to Redis cache for cross-service access")
                    else:
                        logger.warning("Failed to publish rules to Redis cache")
                else:
                    logger.warning("Failed to connect to Redis for rules cache")
                    self.rules_cache = None

            # Initialize market context reader (reads regime published by context-service)
            self.market_context_reader = MarketContextReader(
                host=self.settings.redis_host,
                port=self.settings.redis_port,
                db=self.settings.market_context_redis_db,
                key=self.settings.market_context_redis_key,
                password=self.settings.redis_password,
            )
            self.market_context_reader.start()

            # Initialize tier reader (reads tier data from stock-service Redis cache)
            self.tier_reader = TierReader(
                host=self.settings.redis_host,
                port=self.settings.redis_port,
                db=0,  # stock-service writes to db=0
                password=self.settings.redis_password,
            )
            self.tier_reader.start()

            # Initialize feedback accuracy reader (Stage 4 — opt-in)
            if getattr(self.settings, 'feedback_accuracy_enabled', False):
                self.feedback_reader = FeedbackAccuracyReader(
                    host=self.settings.redis_host,
                    port=self.settings.redis_port,
                    db=0,  # stock-service writes to db=0
                    key=getattr(self.settings, 'feedback_accuracy_redis_key', 'feedback:accuracy'),
                    password=self.settings.redis_password,
                )
                self.feedback_reader.start()

            # Initialize daily loss circuit breaker (reads equity from Redis)
            self.daily_loss_monitor = DailyLossMonitor(
                host=self.settings.redis_host,
                port=self.settings.redis_port,
                db=0,  # robinhood-sync writes to db=0
                password=self.settings.redis_password,
                threshold_pct=self._config.get("daily_loss_threshold_pct", 0.05),
            )
            self.daily_loss_monitor.start()

            # Initialize portfolio risk reader (reads guardian's state from Redis)
            self.portfolio_risk_reader = PortfolioRiskReader(
                host=self.settings.redis_host,
                port=self.settings.redis_port,
                db=0,
                password=self.settings.redis_password or "",
            )
            self.portfolio_risk_reader.connect()  # best-effort; fail-open

            # Initialize pre-trade checklist evaluator
            self.checklist_evaluator = ChecklistEvaluator(
                redis_host=self.settings.redis_host,
                redis_port=self.settings.redis_port,
                redis_db=self.settings.redis_db,
                redis_password=self.settings.redis_password or "",
            )
            self.checklist_evaluator.connect()  # best-effort; degrades gracefully

            # Initialize risk engine (mandatory gate for BUY signals)
            if self._risk_enabled:
                try:
                    self.risk_adapter = RiskAdapter(
                        config_path=getattr(
                            self.settings, 'risk_config_path',
                            'config/risk_config.yaml'
                        ),
                        kafka_brokers=self.settings.kafka_broker_list,
                    )
                    if self.risk_adapter.initialize():
                        logger.info("Risk engine initialized successfully")
                    else:
                        logger.error(
                            "Risk engine failed to initialize — "
                            "all BUY signals will be BLOCKED until resolved"
                        )
                        self.risk_adapter = None
                except Exception as e:
                    logger.error(
                        f"Risk engine initialization error: {e} — "
                        f"all BUY signals will be BLOCKED until resolved"
                    )
                    self.risk_adapter = None
            else:
                logger.warning(
                    "Risk engine disabled by configuration — "
                    "all BUY signals will be BLOCKED. "
                    "Set RISK_ENGINE_ENABLED=true to enable."
                )

            logger.info(f"Decision engine initialized with {len(self.rules)} rules")
            for rule in self.rules:
                logger.info(f"  - {rule.name}: {rule.description}")

            return True

        except Exception as e:
            logger.error(f"Failed to initialize: {e}", exc_info=True)
            return False

    def handle_indicator_event(self, event: dict):
        """Handle incoming indicator event from Kafka."""
        try:
            if event.get("event_type") != "INDICATOR_UPDATE":
                logger.debug(f"Ignoring non-indicator event: {event.get('event_type')}")
                return

            m.INDICATORS_CONSUMED.inc()

            data = event.get("data", {})
            symbol = data.get("symbol")
            indicators = data.get("indicators", {})
            data_quality = data.get("data_quality", {})

            # Flow log: signal evaluation start
            price = indicators.get("close", 0)
            regime = self.market_context_reader.get_regime() if self.market_context_reader else "UNKNOWN"
            logger.debug(f"Evaluating {symbol} price=${price:.2f} regime={regime}")

            if not symbol or not indicators:
                logger.debug("Missing symbol or indicators in event")
                return

            # Input validation at service boundary
            if not isinstance(symbol, str) or len(symbol) > 10:
                logger.warning(f"Invalid symbol in event: {symbol!r}")
                return
            if not isinstance(indicators, dict):
                logger.warning(f"Indicators not a dict for {symbol}")
                return
            # Reject non-finite indicator values early
            for ind_key, ind_val in indicators.items():
                if isinstance(ind_val, float) and (math.isnan(ind_val) or math.isinf(ind_val)):
                    logger.warning(
                        f"Non-finite indicator {ind_key}={ind_val} for {symbol} — skipping event"
                    )
                    return

            # Skip if data quality is not ready
            if data_quality and not data_quality.get("is_ready", True):
                logger.debug(f"Skipping {symbol}: data not ready")
                return

            # Skip symbols not in active_tickers
            if self._config.get("active_tickers_only", False):
                if symbol not in self._config.get("active_tickers", {}):
                    return

            # Suppress blacklisted symbols (F-tier, zero trades)
            if self.tier_reader and self.tier_reader.is_blacklisted(symbol):
                m.SIGNALS_REJECTED.labels(reason="blacklist").inc()
                logger.debug(f"Skipping blacklisted symbol: {symbol}")
                return

            # Parse timestamp
            time_str = data.get("time", _clock.utcnow().isoformat())
            try:
                timestamp = datetime.fromisoformat(time_str.replace("Z", "+00:00"))
            except Exception:
                timestamp = _clock.utcnow()

            # Update state
            self.state_manager.update_indicators(symbol, indicators, timestamp)
            m.SYMBOLS_TRACKED.set(len(self.state_manager._states))

            # Evaluate rules
            _eval_start = time.monotonic()
            aggregated_signal = self._evaluate_rules(
                symbol, indicators, timestamp, data_quality
            )
            m.EVALUATION_DURATION.observe(time.monotonic() - _eval_start)

            if aggregated_signal:
                # Record in state
                self.state_manager.record_signal(symbol, aggregated_signal)
                m.SIGNALS_GENERATED.labels(
                    signal_type=aggregated_signal.signal_type.value
                ).inc()

                # Generate trade plan for BUY signals before publishing
                trade_plan: Optional[TradePlan] = None
                checklist_result: Optional[ChecklistResult] = None
                if (
                    self.trade_plan_engine is not None
                    and aggregated_signal.signal_type == SignalType.BUY
                ):
                    try:
                        # Fetch tier-based position size multiplier, then fold in
                        # the composite capital-temperature scaling (shadow-safe).
                        psm = 1.0
                        if self.tier_reader:
                            psm = self.tier_reader.get_position_size_multiplier(symbol)
                        psm = self._apply_capital_temperature(symbol, psm)
                        trade_plan = self.trade_plan_engine.generate(
                            aggregated_signal, indicators,
                            position_size_multiplier=psm,
                        )
                        m.TRADE_PLANS_GENERATED.inc()
                        if trade_plan.rr_warning:
                            logger.warning(
                                f"Trade plan R:R warning for {symbol}: {trade_plan.rr_warning}"
                            )
                        if trade_plan.warnings:
                            for w in trade_plan.warnings:
                                logger.warning(f"Trade plan warning for {symbol}: {w}")
                    except Exception as exc:
                        # Signal will publish WITHOUT a trade plan — the alert
                        # shows the signal but not entry/stop/target details.
                        # This is better than silently dropping the signal.
                        logger.error(
                            f"Trade plan generation failed for {symbol}: {exc} — "
                            f"signal will publish without trade plan",
                            exc_info=True,
                        )

                # Evaluate pre-trade checklist for all BUY signals.
                # trade_plan may be None (plan engine disabled or threw) — the
                # checklist still runs so the earnings hard gate always fires.
                if (
                    self.checklist_evaluator is not None
                    and aggregated_signal.signal_type == SignalType.BUY
                ):
                    try:
                        # Allowed regimes: tier data takes precedence over per-symbol config
                        allowed_regimes = None
                        if self.tier_reader:
                            allowed_regimes = self.tier_reader.get_allowed_regimes(symbol)
                        if allowed_regimes is None:
                            symbol_config = self._config.get("active_tickers", {}).get(symbol, {})
                            allowed_regimes = symbol_config.get("allowed_regimes")
                        checklist_result = self.checklist_evaluator.evaluate(
                            trade_plan=trade_plan,
                            regime_id=aggregated_signal.regime_id,
                            symbol=symbol,
                            allowed_regimes=allowed_regimes,
                        )
                        m.CHECKLIST_RESULTS.labels(
                            status=checklist_result.status
                        ).inc()
                    except Exception as exc:
                        logger.warning(
                            f"Checklist evaluation failed for {symbol}: {exc}"
                        )

                # Hard gate: a BLOCKED checklist means a hard rule failed
                # (no stop plan, earnings imminent, risk too high, wrong regime).
                # The signal is NON-ACTIONABLE. We publish it MARKED BLOCKED so
                # the trader sees the setup and exactly why it was filtered — but
                # skip the actionable gates below (risk-engine etc.), since it is
                # not tradeable. HARD_GATE_ENABLED=false reverts to silent suppression.
                if (
                    checklist_result is not None
                    and checklist_result.status == "BLOCKED"
                ):
                    reasons = ", ".join(checklist_result.block_reasons) or "hard gate"
                    if not getattr(self.settings, "hard_gate_enabled", True):
                        m.SIGNALS_REJECTED.labels(reason="checklist_blocked").inc()
                        logger.warning(
                            f"Checklist BLOCKED for {symbol} ({reasons}) — "
                            f"suppressing (hard_gate disabled)"
                        )
                        return
                    # Debounce so a persistently-blocked symbol doesn't repeat every cycle.
                    # Judge confidence BEFORE the regime cut: a wrong-regime block
                    # usually also halves confidence, which used to drop the very
                    # alert meant to explain the block.
                    if self._should_publish(
                        symbol, aggregated_signal, use_pre_regime_confidence=True
                    ):
                        self.producer.publish_decision(
                            aggregated_signal,
                            indicators,
                            risk_result=None,
                            trade_plan=trade_plan,
                            checklist_result=checklist_result,
                        )
                        self._last_publish[symbol] = _clock.utcnow()
                        logger.warning(
                            f"Checklist BLOCKED for {symbol} ({reasons}) — "
                            f"published NON-ACTIONABLE alert"
                        )
                    return

                # Suppress BUY signals with R:R below minimum threshold.
                # This prevents low-quality signals from reaching Kafka/alerts.
                if (
                    trade_plan is not None
                    and aggregated_signal.signal_type == SignalType.BUY
                    and not trade_plan.plan_valid
                ):
                    m.SIGNALS_REJECTED.labels(reason="rr_gate").inc()
                    min_rr = self._config.get("trade_plan_engine", {}).get("min_rr_ratio", 2.0)
                    logger.warning(
                        f"R:R gate: suppressing BUY for {symbol} — "
                        f"R:R {trade_plan.risk_reward_ratio:.1f}:1 below "
                        f"minimum {min_rr:.1f}:1"
                    )
                    return

                # A good setup whose confidence only the regime multiplier pushed
                # under the publish threshold: show it as non-actionable rather
                # than dropping it without a trace.
                if (
                    aggregated_signal.signal_type == SignalType.BUY
                    and getattr(self.settings, "hard_gate_enabled", True)
                ):
                    min_conf = self._min_confidence(symbol)
                    if (
                        aggregated_signal.aggregate_confidence < min_conf
                        <= aggregated_signal.pre_regime_confidence
                    ):
                        m.SIGNALS_REJECTED.labels(reason="regime_confidence").inc()
                        if self._should_publish(
                            symbol, aggregated_signal, use_pre_regime_confidence=True
                        ):
                            self._publish_marked_blocked(
                                symbol, aggregated_signal, indicators, trade_plan,
                                checklist_result,
                                [
                                    f"confidence {aggregated_signal.aggregate_confidence:.2f} "
                                    f"after {aggregated_signal.regime_id} regime "
                                    f"×{aggregated_signal.regime_multiplier:.2f} is below "
                                    f"{min_conf:.2f}"
                                ],
                            )
                        return

                # Publish if above threshold and not debounced
                if self._should_publish(symbol, aggregated_signal):
                    # Check risk for BUY signals
                    risk_result = None
                    should_publish = True
                    # Why a BUY was stopped below — published as a marked,
                    # non-actionable alert instead of disappearing.
                    gate_reasons: List[str] = []

                    # Daily loss circuit breaker: suppress BUY signals when
                    # daily loss exceeds threshold (default 5%).
                    if (
                        self.daily_loss_monitor
                        and aggregated_signal.signal_type == SignalType.BUY
                        and self.daily_loss_monitor.is_halted()
                    ):
                        m.SIGNALS_REJECTED.labels(reason="daily_loss").inc()
                        logger.warning(
                            f"Daily loss circuit breaker: suppressing BUY for {symbol} "
                            f"(daily P&L: {self.daily_loss_monitor.get_daily_pnl_pct():.1%})"
                        )
                        should_publish = False
                        gate_reasons.append("daily loss limit hit")

                    # Stale context gate: suppress BUY signals when
                    # context-service hasn't published in >30 minutes.
                    if (
                        should_publish
                        and self.market_context_reader
                        and aggregated_signal.signal_type == SignalType.BUY
                        and self.market_context_reader.is_stale()
                    ):
                        m.SIGNALS_REJECTED.labels(reason="stale_context").inc()
                        staleness = self.market_context_reader.get_staleness_seconds()
                        staleness_min = (staleness or 0) / 60
                        logger.warning(
                            f"Stale context gate: suppressing BUY for {symbol} "
                            f"(context {staleness_min:.0f}min old, limit 30min)"
                        )
                        should_publish = False
                        gate_reasons.append(
                            f"market context stale ({staleness_min:.0f} min old)"
                        )

                    # Portfolio risk gate: reads real-time state from
                    # stop-loss-guardian's portfolio monitor (fail-closed).
                    if (
                        should_publish
                        and self.portfolio_risk_reader
                        and aggregated_signal.signal_type == SignalType.BUY
                    ):
                        pf_state = self.portfolio_risk_reader.get_state()
                        if pf_state is None:
                            # Fail-closed: if guardian state is unavailable,
                            # block BUY signals. Capital preservation > signal
                            # delivery.
                            m.SIGNALS_REJECTED.labels(
                                reason="risk_gate"
                            ).inc()
                            logger.warning(
                                f"Portfolio gate: guardian state unavailable "
                                f"for {symbol} — BLOCKING signal (fail-closed)"
                            )
                            should_publish = False
                            gate_reasons.append("portfolio risk state unavailable")
                        else:
                            max_stops = self._config.get(
                                "portfolio_max_stops_per_day", 3
                            )
                            max_heat = self._config.get(
                                "portfolio_max_actual_heat", 0.10
                            )
                            if pf_state.halted:
                                m.SIGNALS_REJECTED.labels(reason="risk_gate").inc()
                                logger.warning(
                                    f"Portfolio gate: guardian halted — "
                                    f"{pf_state.halt_reason}"
                                )
                                should_publish = False
                                gate_reasons.append(
                                    f"trading halted: {pf_state.halt_reason}"
                                )
                            elif pf_state.stops_hit_today >= max_stops:
                                m.SIGNALS_REJECTED.labels(reason="risk_gate").inc()
                                logger.warning(
                                    f"Portfolio gate: {pf_state.stops_hit_today} "
                                    f"stops hit today (limit: {max_stops})"
                                )
                                should_publish = False
                                gate_reasons.append(
                                    f"{pf_state.stops_hit_today} stops hit today "
                                    f"(limit {max_stops})"
                                )
                            elif pf_state.actual_portfolio_heat > max_heat:
                                m.SIGNALS_REJECTED.labels(reason="risk_gate").inc()
                                logger.warning(
                                    f"Portfolio gate: actual heat "
                                    f"{pf_state.actual_portfolio_heat:.1%} "
                                    f"exceeds {max_heat:.0%} limit"
                                )
                                should_publish = False
                                gate_reasons.append(
                                    f"portfolio heat {pf_state.actual_portfolio_heat:.1%} "
                                    f"over {max_heat:.0%}"
                                )

                            # Sector concentration gate
                            if should_publish and pf_state.sector_heat:
                                symbol_sector = self._get_sector_for_symbol(
                                    symbol
                                )
                                if symbol_sector:
                                    max_sector_heat = self._config.get(
                                        "max_sector_heat", 0.06
                                    )
                                    max_sector_pos = self._config.get(
                                        "max_sector_positions", 2
                                    )
                                    current_heat = pf_state.sector_heat.get(
                                        symbol_sector, 0.0
                                    )
                                    sector_pos_count = sum(
                                        1
                                        for pr in pf_state.position_risks.values()
                                        if pr.get("sector") == symbol_sector
                                    )
                                    if current_heat >= max_sector_heat:
                                        m.SIGNALS_REJECTED.labels(
                                            reason="sector_concentration"
                                        ).inc()
                                        logger.warning(
                                            f"Sector gate: {symbol_sector} "
                                            f"heat {current_heat:.1%} >= "
                                            f"{max_sector_heat:.0%} limit — "
                                            f"blocking {symbol}"
                                        )
                                        should_publish = False
                                        gate_reasons.append(
                                            f"{symbol_sector} sector heat "
                                            f"{current_heat:.1%} at limit"
                                        )
                                    elif sector_pos_count >= max_sector_pos:
                                        m.SIGNALS_REJECTED.labels(
                                            reason="sector_concentration"
                                        ).inc()
                                        logger.warning(
                                            f"Sector gate: {symbol_sector} "
                                            f"has {sector_pos_count} positions "
                                            f"(limit: {max_sector_pos}) — "
                                            f"blocking {symbol}"
                                        )
                                        should_publish = False
                                        gate_reasons.append(
                                            f"{symbol_sector} already has "
                                            f"{sector_pos_count} positions "
                                            f"(limit {max_sector_pos})"
                                        )

                    # Risk gate: MANDATORY for all BUY signals (fail-closed)
                    if aggregated_signal.signal_type == SignalType.BUY:
                        if not self.risk_adapter:
                            m.SIGNALS_REJECTED.labels(reason="risk_gate").inc()
                            m.RISK_GATE_BLOCKS.inc()
                            logger.warning(
                                f"Risk gate BLOCKED {symbol}: "
                                f"risk engine not available — no BUY signals "
                                f"permitted without risk assessment"
                            )
                            should_publish = False
                            gate_reasons.append("risk engine unavailable")
                        else:
                            try:
                                risk_result = self.risk_adapter.check_risk(
                                    symbol=symbol,
                                    signal_type="BUY",
                                    confidence=aggregated_signal.aggregate_confidence,
                                    indicators=indicators,
                                )
                                if not risk_result.passes:
                                    m.SIGNALS_REJECTED.labels(reason="risk_gate").inc()
                                    m.RISK_GATE_BLOCKS.inc()
                                    logger.info(
                                        f"Risk check rejected {symbol}: "
                                        f"{risk_result.reason}"
                                    )
                                    should_publish = False
                                    gate_reasons.append(
                                        f"risk check: {risk_result.reason}"
                                    )
                            except Exception as risk_exc:
                                # Fail-closed: risk engine errors BLOCK the signal.
                                # Capital preservation > signal delivery.
                                m.SIGNALS_REJECTED.labels(reason="risk_gate").inc()
                                m.RISK_GATE_BLOCKS.inc()
                                logger.error(
                                    f"Risk check error for {symbol}: {risk_exc} — "
                                    f"BLOCKING signal (fail-closed)",
                                    exc_info=True,
                                )
                                should_publish = False
                                gate_reasons.append("risk check failed (error)")

                    if (
                        not should_publish
                        and gate_reasons
                        and aggregated_signal.signal_type == SignalType.BUY
                        and getattr(self.settings, "hard_gate_enabled", True)
                    ):
                        self._publish_marked_blocked(
                            symbol, aggregated_signal, indicators, trade_plan,
                            checklist_result, gate_reasons, risk_result=risk_result,
                        )

                    if should_publish:
                        self.producer.publish_decision(
                            aggregated_signal,
                            indicators,
                            risk_result=risk_result,
                            trade_plan=trade_plan,
                            checklist_result=checklist_result,
                        )
                        m.SIGNALS_PUBLISHED.labels(
                            signal_type=aggregated_signal.signal_type.value
                        ).inc()
                        self._last_publish[symbol] = _clock.utcnow()

            # Check if we should publish rankings
            self._maybe_publish_rankings()

        except Exception as e:
            logger.error(f"Error handling indicator event: {e}", exc_info=True)

    def _get_rules_for_symbol(self, symbol: str) -> tuple[List[Rule], Dict[str, float]]:
        """Get the appropriate rules for a symbol (override or default)."""
        # Check cache first
        if symbol in self._symbol_rules:
            return self._symbol_rules[symbol], self._symbol_weights.get(symbol, {})

        # Check for symbol-specific override
        rules, weights, exit_strategy = RuleRegistry.load_symbol_rules(self._config, symbol)

        if rules is not None:
            # Cache the symbol-specific rules
            self._symbol_rules[symbol] = rules
            self._symbol_weights[symbol] = weights
            self._symbol_exit_strategies[symbol] = exit_strategy
            logger.info(f"Using {len(rules)} override rules for {symbol}")
            return rules, weights

        # No override - use default rules
        return self.rules, self.rule_weights

    def get_exit_strategy(self, symbol: str) -> dict:
        """Get the exit strategy for a symbol."""
        if symbol in self._symbol_exit_strategies:
            return self._symbol_exit_strategies[symbol]
        return self._config.get("exit_strategy", {"profit_target": 0.07, "stop_loss": 0.05})

    def _evaluate_rules(
        self,
        symbol: str,
        indicators: Dict[str, float],
        timestamp: datetime,
        data_quality: Optional[dict],
    ) -> Optional[AggregatedSignal]:
        """Evaluate all rules for a symbol."""

        # Build context
        state = self.state_manager.get_state(symbol)

        # Get position metadata (current position state for context enrichment)
        position_metadata = self.state_manager.get_position_metadata(symbol)

        context = SymbolContext(
            symbol=symbol,
            indicators=indicators,
            timestamp=timestamp,
            data_quality=data_quality,
            previous_signals=state.signal_history.get_recent_signals(10),
            current_position=state.position_side,
            metadata=position_metadata,
        )

        # Get rules for this symbol (may be symbol-specific or default)
        rules, _ = self._get_rules_for_symbol(symbol)

        # Evaluate each rule
        buy_signals: List[Signal] = []
        sell_signals: List[Signal] = []
        watch_signals: List[Signal] = []
        rules_evaluated = 0

        for rule in rules:
            if not rule.can_evaluate(context):
                logger.debug(f"Rule {rule.name} cannot evaluate (missing indicators)")
                continue

            rules_evaluated += 1
            m.RULE_EVALUATIONS.labels(rule_name=rule.name).inc()
            result = rule.evaluate(context)

            if result.triggered:
                m.RULE_FIRES.labels(
                    rule_name=rule.name,
                    signal_type=result.signal.value,
                ).inc()
                signal = Signal(
                    rule_name=rule.name,
                    rule_description=rule.description,
                    signal_type=result.signal,
                    confidence=result.confidence,
                    reasoning=result.reasoning,
                    contributing_factors=result.contributing_factors,
                    timestamp=timestamp,
                )

                if result.signal == SignalType.BUY:
                    buy_signals.append(signal)
                    logger.info(
                        f"Rule triggered: {rule.name} -> BUY {symbol} "
                        f"(confidence={result.confidence:.2f})"
                    )
                elif result.signal == SignalType.SELL:
                    sell_signals.append(signal)
                    logger.info(
                        f"Rule triggered: {rule.name} -> SELL {symbol} "
                        f"(confidence={result.confidence:.2f})"
                    )
                else:
                    watch_signals.append(signal)

        # Check consensus requirement
        aggregation_config = self._config.get("aggregation", {})
        require_consensus = aggregation_config.get("require_consensus", False)
        consensus_min_rules = aggregation_config.get("consensus_min_rules", 1)

        # Log evaluation summary at debug level (per-symbol, frequent)
        logger.debug(
            f"Rules evaluated for {symbol}: {rules_evaluated} checked, "
            f"{len(buy_signals)} BUY, {len(sell_signals)} SELL, {len(watch_signals)} WATCH"
        )

        # Determine dominant signal type.
        # Require a strict majority: ties (equal buy and sell counts) produce no
        # actionable signal — a split vote is not a go signal.
        if buy_signals and len(buy_signals) > len(sell_signals):
            # Check if we have enough rules agreeing (consensus)
            if require_consensus and len(buy_signals) < consensus_min_rules:
                logger.info(
                    f"Consensus gate: skipping BUY for {symbol} — "
                    f"{len(buy_signals)} rule(s) triggered "
                    f"({', '.join(s.rule_name for s in buy_signals)}), "
                    f"need {consensus_min_rules}"
                )
                return None
            return self._aggregate_signals(
                symbol, SignalType.BUY, buy_signals, rules_evaluated, timestamp
            )
        elif sell_signals and len(sell_signals) > len(buy_signals):
            # Check if we have enough rules agreeing (consensus)
            if require_consensus and len(sell_signals) < consensus_min_rules:
                logger.info(
                    f"Consensus gate: skipping SELL for {symbol} — "
                    f"{len(sell_signals)} rule(s) triggered "
                    f"({', '.join(s.rule_name for s in sell_signals)}), "
                    f"need {consensus_min_rules}"
                )
                return None
            return self._aggregate_signals(
                symbol, SignalType.SELL, sell_signals, rules_evaluated, timestamp
            )
        elif watch_signals:
            return self._aggregate_signals(
                symbol, SignalType.WATCH, watch_signals, rules_evaluated, timestamp
            )

        return None

    def _aggregate_signals(
        self,
        symbol: str,
        signal_type: SignalType,
        signals: List[Signal],
        rules_evaluated: int,
        timestamp: datetime,
    ) -> AggregatedSignal:
        """Aggregate multiple signals into one."""

        # Calculate aggregate confidence using consensus boost
        aggregate_confidence = ConfidenceAggregator.consensus_boost(signals)

        # Apply regime multiplier to BUY signals (SELL/WATCH unaffected)
        regime_id = "UNKNOWN"
        regime_confidence = 0.0
        regime_multiplier = 1.0
        if self.market_context_reader:
            regime_id = self.market_context_reader.get_regime()
            regime_confidence = self.market_context_reader.get_regime_confidence()
            multiplier = self.market_context_reader.get_multiplier(signal_type.value)
            if multiplier != 1.0:
                regime_multiplier = multiplier
                original = aggregate_confidence
                aggregate_confidence = min(aggregate_confidence * multiplier, 1.0)
                logger.info(
                    f"Regime multiplier: {symbol} regime={regime_id} "
                    f"x{multiplier:.2f} confidence {original:.3f} -> {aggregate_confidence:.3f}"
                )

        # Apply tier confidence multiplier to BUY signals
        tier_label = ""
        tier_score = 0.0
        tier_confidence_multiplier = 1.0
        tier_regime_conditional = False
        tier_allowed_regimes = []
        if self.tier_reader and signal_type == SignalType.BUY:
            tier_data = self.tier_reader.get_tier(symbol)
            if tier_data:
                tier_label = tier_data.tier
                tier_score = tier_data.composite_score
                tier_confidence_multiplier = tier_data.confidence_multiplier
                tier_regime_conditional = tier_data.allowed_regimes is not None
                tier_allowed_regimes = tier_data.allowed_regimes or []
                if tier_confidence_multiplier != 1.0:
                    original = aggregate_confidence
                    aggregate_confidence = min(
                        aggregate_confidence * tier_confidence_multiplier, 1.0
                    )
                    logger.info(
                        f"Tier multiplier: {symbol} tier={tier_label} "
                        f"x{tier_confidence_multiplier:.2f} confidence "
                        f"{original:.3f} -> {aggregate_confidence:.3f}"
                    )

        # Stage 4: Feedback accuracy multiplier (opt-in)
        if self.feedback_reader and signal_type == SignalType.BUY:
            rule_names = [s.rule_name for s in signals]
            feedback_mult = self.feedback_reader.get_aggregate_multiplier(
                rule_names, regime_id
            )
            if feedback_mult != 1.0:
                original = aggregate_confidence
                aggregate_confidence = min(
                    aggregate_confidence * feedback_mult, 1.0
                )
                logger.info(
                    f"Feedback multiplier: {symbol} rules={rule_names} "
                    f"regime={regime_id} x{feedback_mult:.2f} confidence "
                    f"{original:.3f} -> {aggregate_confidence:.3f}"
                )

        # Stage 5: Signal outcome quality multiplier (opt-in)
        # Based on whether signals actually hit their targets or stops.
        if self.feedback_reader and signal_type == SignalType.BUY:
            rule_names = [s.rule_name for s in signals]
            outcome_mult = self.feedback_reader.get_aggregate_outcome_multiplier(
                rule_names, regime_id
            )
            if outcome_mult != 1.0:
                original = aggregate_confidence
                aggregate_confidence = min(
                    aggregate_confidence * outcome_mult, 1.0
                )
                logger.info(
                    f"Outcome quality multiplier: {symbol} rules={rule_names} "
                    f"regime={regime_id} x{outcome_mult:.2f} confidence "
                    f"{original:.3f} -> {aggregate_confidence:.3f}"
                )

        # Pick primary reasoning from highest confidence signal
        primary_signal = max(signals, key=lambda s: s.confidence)

        return AggregatedSignal(
            symbol=symbol,
            signal_type=signal_type,
            aggregate_confidence=aggregate_confidence,
            primary_reasoning=primary_signal.reasoning,
            contributing_signals=signals,
            timestamp=timestamp,
            rules_triggered=len(signals),
            rules_evaluated=rules_evaluated,
            regime_id=regime_id,
            regime_confidence=regime_confidence,
            regime_multiplier=regime_multiplier,
            tier=tier_label,
            tier_score=tier_score,
            tier_confidence_multiplier=tier_confidence_multiplier,
            regime_conditional=tier_regime_conditional,
            allowed_regimes=tier_allowed_regimes,
        )

    def _get_sector_for_symbol(self, symbol: str) -> Optional[str]:
        """Look up which sector a symbol belongs to from risk config."""
        if not hasattr(self, "_symbol_to_sector"):
            self._symbol_to_sector = {}
            sector_groups = self._config.get("sector_groups", {})
            for sector, symbols in sector_groups.items():
                for sym in symbols:
                    self._symbol_to_sector[sym] = sector
        return self._symbol_to_sector.get(symbol)

    def _apply_capital_temperature(self, symbol: str, tier_mult: float) -> float:
        """Scale the position-size multiplier by the composite capital-temperature.

        temp (0..1, 0=risk-on … 1=stressed) → temp_mult = 1 - temp*max_reduction.
        The result is combined with the tier multiplier and re-clamped to 2% by the
        trade planner. Always logs the would-be effect; only APPLIES it when
        capital_temperature_sizing_enabled is True — otherwise it is shadow/log-only.
        """
        if self.market_context_reader is None:
            return tier_mult
        temp = self.market_context_reader.get_capital_temperature()
        if temp <= 0.0:
            return tier_mult  # risk-on, or no temperature published → no change

        max_reduction = getattr(self.settings, "capital_temperature_max_reduction", 0.50)
        temp_mult = 1.0 - temp * max_reduction
        combined = tier_mult * temp_mult
        enabled = getattr(self.settings, "capital_temperature_sizing_enabled", False)
        logger.info(
            f"Capital-temperature sizing {symbol}: temp={temp:.2f} → "
            f"×{temp_mult:.2f} (tier ×{tier_mult:.2f} → combined ×{combined:.2f}) "
            f"[{'APPLIED' if enabled else 'shadow'}]"
        )
        return combined if enabled else tier_mult

    def _min_confidence(self, symbol: str) -> float:
        """Publish threshold — per-symbol override if configured."""
        symbol_config = self._config.get("active_tickers", {}).get(symbol, {})
        return symbol_config.get("min_confidence", self.settings.min_publish_confidence)

    def _publish_marked_blocked(
        self,
        symbol: str,
        signal: AggregatedSignal,
        indicators: dict,
        trade_plan: Optional[TradePlan],
        checklist_result: Optional[ChecklistResult],
        reasons: List[str],
        risk_result=None,
    ) -> None:
        """Publish a BUY as NON-ACTIONABLE (checklist BLOCKED + reasons).

        alert-service renders a BLOCKED checklist as "DO NOT TRADE" with the
        reasons, and still applies its cooldown, so the trader sees which gate
        stopped a setup instead of it vanishing.
        """
        if checklist_result is None:
            marked = ChecklistResult(status="BLOCKED", block_reasons=list(reasons))
        else:
            marked = dataclasses.replace(
                checklist_result,
                status="BLOCKED",
                all_checks_passed=False,
                block_reasons=list(checklist_result.block_reasons) + list(reasons),
            )
        self.producer.publish_decision(
            signal,
            indicators,
            risk_result=risk_result,
            trade_plan=trade_plan,
            checklist_result=marked,
        )
        self._last_publish[symbol] = _clock.utcnow()
        logger.warning(
            f"BUY for {symbol} blocked ({'; '.join(reasons)}) — "
            f"published NON-ACTIONABLE alert"
        )

    def _should_publish(
        self,
        symbol: str,
        signal: AggregatedSignal,
        use_pre_regime_confidence: bool = False,
    ) -> bool:
        """Check if we should publish this signal.

        use_pre_regime_confidence judges the threshold on confidence before the
        regime multiplier — for non-actionable (marked BLOCKED) alerts, whose
        purpose is to explain why a good setup was not tradeable.
        """
        min_conf = self._min_confidence(symbol)
        confidence = (
            signal.pre_regime_confidence
            if use_pre_regime_confidence
            else signal.aggregate_confidence
        )
        if confidence < min_conf:
            m.SIGNALS_REJECTED.labels(reason="low_confidence").inc()
            return False

        # Evict stale debounce entries to prevent unbounded growth on Pi
        now = _clock.utcnow()
        if len(self._last_publish) > 100:
            cutoff = now - timedelta(minutes=30)
            self._last_publish = {
                s: t for s, t in self._last_publish.items() if t > cutoff
            }

        # Check debounce
        last = self._last_publish.get(symbol)
        if last:
            elapsed = (now - last).total_seconds()
            if elapsed < self.settings.debounce_seconds:
                m.SIGNALS_REJECTED.labels(reason="debounce").inc()
                return False

        # Skip SELL signals if we don't have a position in this symbol.
        # Only applies when position tracking is healthy — if the tracker
        # failed to connect we can't trust the state, so we allow the signal
        # through rather than silently dropping legitimate SELL alerts.
        if signal.signal_type == SignalType.SELL and self._position_tracker_connected:
            if not self.state_manager.get_position(symbol):
                logger.warning(
                    f"Suppressing SELL for {symbol}: no tracked position "
                    f"(position tracker connected={self._position_tracker_connected})"
                )
                return False

        return True

    def _maybe_publish_rankings(self):
        """Publish rankings if interval has elapsed."""
        now = _clock.utcnow()

        if self._last_ranking_publish:
            elapsed = (now - self._last_ranking_publish).total_seconds()
            if elapsed < self.settings.ranking_interval_seconds:
                return

        # Get all current signals
        all_signals = self.state_manager.get_all_current_signals()

        if len(all_signals) < 2:
            return

        # Risk gate: suppress BUY rankings under the same conditions
        # that suppress individual BUY signals.
        buy_suppressed = False

        if (
            self.daily_loss_monitor
            and self.daily_loss_monitor.is_halted()
        ):
            m.SIGNALS_REJECTED.labels(reason="ranking_daily_loss").inc()
            logger.warning("Rankings: suppressing BUY ranking — daily loss circuit breaker")
            buy_suppressed = True

        if (
            not buy_suppressed
            and self.market_context_reader
            and self.market_context_reader.is_stale()
        ):
            m.SIGNALS_REJECTED.labels(reason="ranking_stale_context").inc()
            staleness_min = (self.market_context_reader.get_staleness_seconds() or 0) / 60
            logger.warning(
                f"Rankings: suppressing BUY ranking — context {staleness_min:.0f}min old"
            )
            buy_suppressed = True

        if not buy_suppressed and self.portfolio_risk_reader:
            pf_state = self.portfolio_risk_reader.get_state()
            if pf_state is None:
                m.SIGNALS_REJECTED.labels(reason="ranking_risk_gate").inc()
                logger.warning("Rankings: suppressing BUY ranking — guardian state unavailable (fail-closed)")
                buy_suppressed = True
            elif pf_state.halted:
                m.SIGNALS_REJECTED.labels(reason="ranking_risk_gate").inc()
                logger.warning(f"Rankings: suppressing BUY ranking — {pf_state.halt_reason}")
                buy_suppressed = True
            else:
                max_heat = self._config.get("portfolio_max_actual_heat", 0.10)
                if pf_state.actual_portfolio_heat > max_heat:
                    m.SIGNALS_REJECTED.labels(reason="ranking_risk_gate").inc()
                    logger.warning(
                        f"Rankings: suppressing BUY ranking — heat "
                        f"{pf_state.actual_portfolio_heat:.1%} exceeds {max_heat:.0%}"
                    )
                    buy_suppressed = True

        # Rank BUY signals (only if not suppressed by risk gates)
        if not buy_suppressed:
            buy_ranking = self.ranker.rank(all_signals, SignalType.BUY)
            if buy_ranking.ranked_symbols:
                self.producer.publish_ranking(buy_ranking)

        # Rank SELL signals (if any)
        sell_ranking = self.ranker.rank(all_signals, SignalType.SELL)
        if sell_ranking.ranked_symbols:
            self.producer.publish_ranking(sell_ranking)

        self._last_ranking_publish = now

        # Periodically evict stale symbol states to bound memory
        self.state_manager.evict_stale_states()

        # Log summary
        summary = self.state_manager.get_summary()
        logger.info(
            f"State: {summary['buy_signals']} BUY, {summary['sell_signals']} SELL, "
            f"{summary['watch_signals']} WATCH across {summary['total_symbols']} symbols"
        )

    # =========================================================================
    # Position Tracking Callbacks
    # =========================================================================

    def _on_position_open(
        self,
        symbol: str,
        price: float,
        shares: float,
        timestamp: Optional[datetime],
    ):
        """Called when a new position is opened."""
        self.state_manager.open_position(symbol, price, shares, timestamp)
        logger.info(f"Position tracking: opened {symbol} @ ${price:.2f}")

    def _on_position_close(self, symbol: str):
        """Called when a position is closed."""
        self.state_manager.close_position(symbol)
        logger.info(f"Position tracking: closed {symbol}")

    def _on_scale_in(self, symbol: str, price: float, shares: float):
        """Called when scaling into a position."""
        self.state_manager.add_to_position(symbol, price, shares)
        logger.info(f"Position tracking: scale-in {symbol} +{shares} @ ${price:.2f}")

    def _load_positions_from_redis(self):
        """Load existing positions from Redis on startup.

        robinhood-sync stores positions at 'robinhood:positions' as a hash
        with symbol -> JSON position data. This ensures we know about existing
        positions even after a service restart.
        """
        store = None
        try:
            store = make_redis(
                host=self.settings.redis_host,
                port=self.settings.redis_port,
                password=self.settings.redis_password or None,
                db=self.settings.redis_db,
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            if not store.connect():
                logger.warning("Failed to load positions from Redis: connection failed")
                return

            positions_data = store.client.hgetall("robinhood:positions")
            if not positions_data:
                logger.info("No existing positions found in Redis")
                return

            loaded_count = 0
            for symbol, pos_json in positions_data.items():
                try:
                    pos = json.loads(pos_json)
                    quantity = float(pos.get("quantity", 0))
                    avg_price = float(pos.get("average_buy_price", 0))

                    if quantity > 0:
                        self.state_manager.open_position(symbol, avg_price, quantity)
                        loaded_count += 1
                        logger.debug(f"Loaded position: {symbol} - {quantity} shares @ ${avg_price:.2f}")
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    logger.warning(f"Failed to parse position for {symbol}: {e}")

            if loaded_count > 0:
                logger.info(f"Loaded {loaded_count} existing positions from Redis")

        except redis.RedisError as e:
            logger.warning(f"Failed to load positions from Redis: {e}")
        finally:
            if store:
                store.close()

    # =========================================================================
    # Service Lifecycle
    # =========================================================================

    def start(self):
        """Start the service."""
        logger.info("=" * 60)
        logger.info("Starting Decision Engine")
        logger.info("=" * 60)
        logger.info(f"Consuming from: {self.settings.kafka_input_topic}")
        logger.info(f"Publishing decisions to: {self.settings.kafka_decision_topic}")
        logger.info(f"Publishing rankings to: {self.settings.kafka_ranking_topic}")
        logger.info(f"Min confidence to publish: {self.settings.min_publish_confidence}")
        logger.info(f"Ranking interval: {self.settings.ranking_interval_seconds}s")
        logger.info(f"Position tracking: enabled (listening to trading.orders)")

        # Log symbol-specific configurations
        active_tickers = RuleRegistry.get_active_tickers(self._config)
        if active_tickers:
            logger.info("-" * 40)
            logger.info("Symbol-Specific Rule Configurations:")
            for symbol, rule_names in active_tickers.items():
                exit_strat = self._config.get("active_tickers", {}).get(symbol, {}).get("exit_strategy", {})
                pt = exit_strat.get("profit_target", 0.07) * 100
                sl = exit_strat.get("stop_loss", 0.05) * 100
                logger.info(f"  {symbol}: {len(rule_names)} rules, PT={pt:.0f}%, SL={sl:.0f}%")

        logger.info("=" * 60)

        # Start position tracker first
        if self.position_tracker:
            self.position_tracker.start()

        self.consumer.start()

    def shutdown(self):
        """Graceful shutdown."""
        logger.info("Shutting down decision engine...")

        if self.position_tracker:
            self.position_tracker.stop()
        if self.consumer:
            self.consumer.close()
        if self.producer:
            self.producer.close()
        if self.risk_adapter:
            self.risk_adapter.shutdown()
        if self.rules_cache:
            self.rules_cache.close()
        if self.tier_reader:
            self.tier_reader.stop()
        if self.daily_loss_monitor:
            self.daily_loss_monitor.stop()
        if self.portfolio_risk_reader:
            self.portfolio_risk_reader.close()
        if self.feedback_reader:
            self.feedback_reader.stop()
        if self.market_context_reader:
            self.market_context_reader.stop()
        if self.checklist_evaluator:
            self.checklist_evaluator.close()

        logger.info("Decision engine stopped")
