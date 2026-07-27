"""
Configuration management for Decision Engine.

``Settings`` subclasses :class:`trading_commons.config.BaseServiceSettings`,
inheriting the shared Kafka / Redis / Telegram blocks, Docker-secrets support
(``/run/secrets/<name>``), the ``redis_url`` helper, and the documented
**env > YAML > defaults** precedence (``from_yaml``). Service-specific fields,
the ``database_url`` helper, and rules-config loading remain local.
"""

import yaml
from pathlib import Path
from typing import ClassVar, List, Optional, Tuple

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from trading_commons.config import BaseServiceSettings


class Settings(BaseServiceSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Field names that may be supplied via Docker secrets for this service.
    SECRET_FIELDS: ClassVar[Tuple[str, ...]] = (
        "redis_password",
        "db_password",
    )

    # Kafka configuration
    # (kafka_brokers is inherited from BaseServiceSettings with the same default)
    kafka_consumer_group: str = Field(
        "decision-engine",
        description="Kafka consumer group"
    )
    kafka_input_topic: str = Field(
        "stock.indicators",
        description="Input topic for indicator events"
    )
    kafka_decision_topic: str = Field(
        "trading.decisions",
        description="Output topic for decision events"
    )
    kafka_ranking_topic: str = Field(
        "trading.rankings",
        description="Output topic for ranking events"
    )

    # Redis configuration (for state persistence)
    # redis_host/redis_port are inherited; override db default (1) and
    # password default ("" rather than None) to preserve existing behaviour.
    redis_password: str = Field("", description="Redis password")
    redis_db: int = Field(1, description="Redis database number")

    # Market context (published by context-service, read from Redis db=0)
    market_context_redis_db: int = Field(
        0, description="Redis DB where context-service publishes market:context"
    )
    market_context_redis_key: str = Field(
        "market:context", description="Redis key for market regime context"
    )

    # Database (optional, for decision logging)
    db_host: str = Field("localhost", description="PostgreSQL host")
    db_port: int = Field(5432, description="PostgreSQL port")
    db_user: str = Field("trader", description="PostgreSQL user")
    db_password: str = Field(..., description="PostgreSQL password (required)")
    db_name: str = Field("trading_platform", description="Database name")

    # Feedback accuracy (Stage 4 confidence multiplier — opt-in)
    feedback_accuracy_enabled: bool = Field(
        False,
        description="Enable Stage 4 feedback accuracy multiplier for BUY signals"
    )
    feedback_accuracy_redis_key: str = Field(
        "feedback:accuracy",
        description="Redis key for feedback accuracy cache (written by stock-service)"
    )

    # Rule configuration
    rules_config_path: str = Field(
        "config/rules.yaml",
        description="Path to rules configuration file"
    )

    # Processing settings
    min_publish_confidence: float = Field(
        0.5,
        description="Minimum confidence threshold to publish decisions"
    )
    ranking_interval_seconds: int = Field(
        60,
        description="How often to publish rankings (seconds)"
    )
    debounce_seconds: int = Field(
        5,
        description="Minimum time between publishes for same symbol"
    )

    # Rules cache settings
    rules_cache_enabled: bool = Field(
        True,
        description="Enable publishing rules to Redis for cross-service access"
    )

    # Pre-trade hard gate: publish BLOCKED BUYs as NON-ACTIONABLE marked alerts
    # (trader sees the setup + why it was filtered). False = silently suppress them.
    hard_gate_enabled: bool = Field(
        True,
        description="Publish checklist-BLOCKED BUY signals as non-actionable alerts (vs suppress)"
    )

    # Capital-temperature position sizing: scale BUY size by the composite
    # capital-temperature (0..1) from context-service. When disabled (shadow),
    # the would-be multiplier is still computed and logged but NOT applied —
    # mirrors feedback_accuracy_enabled. See market_context.get_capital_temperature.
    capital_temperature_sizing_enabled: bool = Field(
        False,
        description="Apply capital-temperature size scaling (False = shadow: compute + log only)"
    )
    capital_temperature_max_reduction: float = Field(
        0.50,
        description="Max fractional size cut at full stress (temp=1.0): multiplier = 1 - temp*this"
    )

    # Risk engine settings
    risk_engine_enabled: bool = Field(
        True,
        description="Enable portfolio-level risk checks via risk-engine"
    )
    risk_config_path: Optional[str] = Field(
        "config/risk_config.yaml",
        description="Path to risk engine config YAML"
    )

    @property
    def kafka_broker_list(self) -> List[str]:
        """Convert comma-separated brokers string to list."""
        return [b.strip() for b in self.kafka_brokers.split(",")]

    @property
    def database_url(self) -> str:
        """Get PostgreSQL connection URL."""
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    def load_rules_config(self) -> dict:
        """Load rules configuration from YAML file."""
        config_path = Path(self.rules_config_path)

        if not config_path.exists():
            # Return default config if file doesn't exist
            return self._default_rules_config()

        with open(config_path, "r") as f:
            return yaml.safe_load(f)

    def _default_rules_config(self) -> dict:
        """Default rules configuration."""
        return {
            "rules": {
                "buy_dip_in_uptrend": {"enabled": True, "weight": 1.5},
                "strong_buy_signal": {"enabled": True, "weight": 2.0},
                "weekly_uptrend": {"enabled": True, "weight": 1.0},
                "rsi_oversold": {"enabled": True, "threshold": 30.0, "weight": 1.0},
                "rsi_overbought": {"enabled": True, "threshold": 70.0, "weight": 1.0},
                "macd_bullish_crossover": {"enabled": True, "weight": 1.0},
                "macd_bearish_crossover": {"enabled": True, "weight": 1.0},
                "trend_alignment": {"enabled": True, "weight": 1.2},
            },
            "aggregation": {
                "method": "consensus_boost",
                "min_confidence": 0.5,
            },
            "ranking": {
                "criteria": "composite",
                "publish_interval_seconds": 60,
                "min_symbols_for_ranking": 2,
            },
        }
