"""Shared Redis connection helper for decision-engine.

Built on :class:`trading_commons.redisx.RedisBase`, this consolidates the
Redis connection lifecycle (connect / reconnect / retry) so individual
modules don't each re-implement it. ``RedisBase`` (trading-py-commons >= 0.2.0)
constructs its ``redis.Redis`` client with ``retry_on_timeout=False`` and
normalises an empty password to ``None`` by default, which matches the
wire-level configuration the service has always used — so no client-construction
override is needed.

``_with_retry`` is configured with ``backoff_base=0`` and ``max_retries=1`` so
a transient failure triggers a single, no-sleep reconnect+retry — matching the
"try once, then fall back" behaviour of the call sites it replaces.
"""

from __future__ import annotations

from trading_commons.redisx import RedisBase


def make_redis(
    host: str,
    port: int,
    db: int,
    password: str | None = None,
    *,
    socket_timeout: float = 5.0,
    socket_connect_timeout: float = 5.0,
    decode_responses: bool = True,
) -> RedisBase:
    """Build a (not-yet-connected) :class:`RedisBase` helper.

    Call ``.connect()`` to establish + PING-verify the connection. Uses a
    no-sleep single retry (``backoff_base=0``, ``max_retries=1``).
    """
    return RedisBase(
        host=host,
        port=port,
        db=db,
        password=password or None,
        socket_timeout=socket_timeout,
        socket_connect_timeout=socket_connect_timeout,
        max_retries=1,
        backoff_base=0,
        decode_responses=decode_responses,
    )
