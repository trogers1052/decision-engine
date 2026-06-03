"""Shared Redis connection helper for decision-engine.

Built on :class:`trading_commons.redisx.RedisBase`, this consolidates the
Redis connection lifecycle (connect / reconnect / retry) so individual
modules don't each re-implement it. It deliberately preserves the exact
``redis.Redis`` construction parameters the service has always used (no
``retry_on_timeout`` — see :meth:`DecisionRedis._create_client`) so connection
semantics are unchanged.

``_with_retry`` is configured with ``backoff_base=0`` and ``max_retries=1`` so
a transient failure triggers a single, no-sleep reconnect+retry — matching the
"try once, then fall back" behaviour of the call sites it replaces.
"""

from __future__ import annotations

import redis

from trading_commons.redisx import RedisBase


class DecisionRedis(RedisBase):
    """RedisBase specialised for decision-engine's construction parameters.

    Overrides :meth:`_create_client` to omit ``retry_on_timeout`` (which the
    library base sets but the original inline clients did not), keeping the
    wire-level client configuration identical to the pre-migration code.
    """

    def _create_client(self) -> redis.Redis:
        return redis.Redis(
            host=self.host,
            port=self.port,
            db=self.db,
            password=self.password,
            decode_responses=self.decode_responses,
            socket_timeout=self.socket_timeout,
            socket_connect_timeout=self.socket_connect_timeout,
        )


def make_redis(
    host: str,
    port: int,
    db: int,
    password: str | None = None,
    *,
    socket_timeout: float = 5.0,
    socket_connect_timeout: float = 5.0,
    decode_responses: bool = True,
) -> DecisionRedis:
    """Build a (not-yet-connected) :class:`DecisionRedis` helper.

    Call ``.connect()`` to establish + PING-verify the connection. Uses a
    no-sleep single retry (``backoff_base=0``, ``max_retries=1``).
    """
    return DecisionRedis(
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
