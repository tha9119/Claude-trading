from __future__ import annotations

import time
from abc import ABC, abstractmethod

from ..contracts import Account, MarketSnapshot, OrderRequest, OrderResult


TERMINAL = frozenset({"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"})


class Broker(ABC):
    name: str = "broker"

    @abstractmethod
    def account(self) -> Account: ...

    @abstractmethod
    def positions(self) -> dict[str, float]:
        """asset ("BTC/USD") -> quantity held."""

    @abstractmethod
    def submit(self, req: OrderRequest) -> OrderResult: ...

    @abstractmethod
    def cancel(self, order_id: str) -> None: ...

    @abstractmethod
    def order_status(self, order_id: str) -> OrderResult: ...

    def cancel_confirmed(self, order_id: str, timeout_s: float = 10.0, poll_s: float = 0.5) -> OrderResult | None:
        """Cancel an order and wait until the broker reports it terminal. Returns its final state (it may
        have filled), or None if that cannot be confirmed: the order may still be live and hold the qty.
        Brokers such as Alpaca cancel asynchronously, so a cancel call alone proves nothing."""
        try:
            self.cancel(order_id)
        except Exception:
            pass        # the status below decides
        deadline = time.time() + timeout_s
        while True:
            try:
                res = self.order_status(order_id)
            except Exception:
                res = None
            if res is not None and res.status in TERMINAL:
                return res
            if time.time() >= deadline:
                return None
            time.sleep(poll_s)

    def on_market(self, snapshot: MarketSnapshot) -> None:
        """Hook for simulated brokers to process resting orders against new bars."""
