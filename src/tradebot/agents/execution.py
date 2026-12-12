"""⚡ Execution Agent — turns an approved plan into broker orders, and closes positions.

Entries use a marketable IOC limit (ask + capped slippage) so a thin book can't fill us far away; every
filled entry immediately gets a resting protective stop at the broker, so a crash of this process still
leaves the stop live. Take-profit and time-stop exits are managed by the pipeline each cycle.
"""
from __future__ import annotations

import uuid

from pydantic import BaseModel

from ..brokers.base import TERMINAL, Broker
from ..contracts import AssetState, OrderRequest, RiskPlan, TradeRecord, utcnow
from .base import Agent


class ExecOut(BaseModel):
    proceed: bool
    max_slippage_bps: float
    rationale: str


class ExecutionAgent(Agent):
    name = "execution"
    job = ("decide whether to send an approved entry order right now and how much slippage above the ask to "
           "tolerate, given spread, depth imbalance and volatility. Skip if the book looks thin or dislocated.")

    def __init__(self, ctx, broker: Broker):
        super().__init__(ctx)
        self.broker = broker

    def enter(self, plan: RiskPlan, state: AssetState, equity: float) -> TradeRecord | None:
        cap = self.settings.risk.max_entry_slippage_bps
        cand = plan.candidate
        payload = {"asset": cand.asset, "side": cand.side, "qty": plan.quantity, "bid": state.bid, "ask": state.ask,
                   "spread_bps": state.spread_bps, "book_imbalance": state.book_imbalance,
                   "realized_vol_pct": state.realized_vol_pct, "slippage_cap_bps": cap}
        out, _ = self.ask(payload, ExecOut,
                          lambda: ExecOut(proceed=True, max_slippage_bps=min(cap, 10), rationale="default"),
                          lambda: None)
        if out is None or not out.proceed:
            self.journal.log_decision(cand.asset, "execution", "SKIP", {"why": out.rationale if out else "LLM unavailable"})
            return None
        slip = min(cap, max(0.0, out.max_slippage_bps))
        trade_id = f"T{utcnow():%Y%m%d%H%M%S}-{cand.asset.replace('/', '')}-{uuid.uuid4().hex[:6]}"
        side = "buy" if cand.side == "long" else "sell"
        limit = state.ask * (1 + slip / 1e4) if side == "buy" else state.bid * (1 - slip / 1e4)
        req = OrderRequest(asset=cand.asset, side=side, qty=plan.quantity, type="limit", limit_price=limit,
                           tif="ioc", client_order_id=f"{trade_id}-in")
        self.journal.log_event("order", f"entry {cand.asset} {side} {plan.quantity:.6f} @<= {limit:.6f}")
        try:
            res = self.broker.submit(req)
        except Exception as e:
            self.journal.log_event("api_error", f"entry submit {cand.asset}: {e}", "ERROR")
            return None
        if res.status not in ("filled", "partially_filled") or res.filled_qty <= 0:
            self.journal.log_decision(cand.asset, "execution", "NO_FILL", {"status": res.status})
            return None
        held = self.broker.positions().get(cand.asset, res.filled_qty)
        qty = min(res.filled_qty, held) if held > 0 else res.filled_qty
        fill = res.avg_price
        # Keep the planned stop/target distances, re-anchored on the actual fill.
        dist = abs(plan.entry_price - plan.stop_price)
        reward = abs(plan.take_profit_price - plan.entry_price)
        stop = fill - dist if cand.side == "long" else fill + dist
        tp = fill + reward if cand.side == "long" else fill - reward
        stop_id = ""
        try:
            stop_res = self.broker.submit(OrderRequest(
                asset=cand.asset, side="sell" if side == "buy" else "buy", qty=qty, type="stop_limit",
                stop_price=stop, limit_price=stop * (0.995 if side == "buy" else 1.005), tif="gtc",
                client_order_id=f"{trade_id}-stop"))
            if stop_res.status in ("rejected", "canceled", "expired"):
                raise RuntimeError(f"stop {stop_res.status}")
            stop_id = stop_res.order_id
        except Exception as e:   # no protective stop => close immediately, never hold naked
            self.journal.log_event("api_error", f"stop submit failed {cand.asset}: {e}; flattening", "ERROR")
            self.broker.submit(OrderRequest(asset=cand.asset, side="sell" if side == "buy" else "buy", qty=qty,
                                            type="market", tif="gtc"))
            return None
        sign = 1 if cand.side == "long" else -1
        rec = TradeRecord(
            trade_id=trade_id, timestamp=utcnow(), asset=cand.asset, side=cand.side, setup=cand.setup,
            mode=self.settings.mode, entry=fill, position_size=qty, notional_usd=qty * fill,
            risk_pct=qty * dist / max(1e-9, equity) * 100, risk_usd=qty * dist,
            stop_price=stop, take_profit_price=tp, decision_price=cand.decision_price,
            agents_agreed=cand.agents_agreed, agents_disagreed=cand.agents_disagreed,
            agent_signals=[s.model_dump(exclude={"data"}) for s in cand.signals],
            confidence=cand.confidence, reason=cand.reason, expected_return_pct=cand.expected_return_pct,
            fees_usd=res.fee_usd, market_conditions=cand.market_conditions | {"invalidation": cand.invalidation},
            entry_slippage_bps=sign * (fill - cand.decision_price) / cand.decision_price * 1e4,
            entry_order_id=res.order_id, stop_order_id=stop_id,
        )
        self.journal.open_trade(rec)
        return rec

    def exit(self, trade: TradeRecord, reason: str, reference_price: float) -> TradeRecord:
        """Close a position at market. Returns the trade CLOSED only after a real fill (or once the broker
        confirms nothing is held). The resting stop is cancelled first and the cancel is confirmed, since it
        holds the qty. If the exit then fails or does not fill, a fresh stop protects whatever is still held
        and the trade stays OPEN: a position is never left without a stop and never loses track of one."""
        a = trade.asset
        side = "sell" if trade.side == "long" else "buy"
        stop_fill = (0.0, 0.0, 0.0)          # qty, avg price, fee from a stop that (partly) filled
        if trade.stop_order_id:
            stop = self.broker.cancel_confirmed(trade.stop_order_id)
            if stop is None:                 # stop may still be live: change nothing, retry next cycle
                self.journal.log_event("api_error", f"exit {a}: stop cancel not confirmed; retry next cycle", "ERROR")
                return trade
            if stop.filled_qty > 0:
                stop_fill = (stop.filled_qty, stop.avg_price, stop.fee_usd)
            if stop.status == "filled":
                return self.journal.close_trade(trade.trade_id, stop.avg_price, "stop", stop.fee_usd, trade.stop_price)
        # From here the old stop is confirmed gone: every path below either closes the trade or re-protects it.
        try:
            held = self.broker.positions().get(a, 0.0)
        except Exception as e:
            self.journal.log_event("api_error", f"exit {a}: positions failed: {e}", "ERROR")
            return self._reprotect(trade, max(0.0, trade.position_size - stop_fill[0]), side)
        qty = min(trade.position_size, held)
        if qty <= 0:
            if stop_fill[0] > 0:
                return self._close_blended(trade, "stop", stop_fill, (0.0, 0.0, 0.0), reference_price)
            self.journal.log_event("reconcile", f"{a} position missing at exit", "WARN")
            return self.journal.close_trade(trade.trade_id, reference_price, f"{reason}|position_missing", 0.0,
                                            reference_price)
        self.journal.log_event("order", f"exit {a} {side} {qty:.6f} ({reason})")
        res = None
        try:
            res = self.broker.submit(OrderRequest(asset=a, side=side, qty=qty, type="market", tif="gtc",
                                                  client_order_id=f"{trade.trade_id}-out-{uuid.uuid4().hex[:6]}"))
        except Exception as e:
            self.journal.log_event("api_error", f"exit submit {a}: {e}", "ERROR")
        if res is not None and res.status not in TERMINAL:   # still working: stop it before re-protecting
            final = self.broker.cancel_confirmed(res.order_id)
            if final is None:
                self.journal.log_event("api_error", f"exit {a}: market order {res.order_id} still working; "
                                       "retry next cycle", "ERROR")
                self.journal.update_trade(trade.trade_id, stop_order_id="")
                return self.journal.get_trade(trade.trade_id)
            res = final
        filled = res.filled_qty if res else 0.0
        mkt_fill = (filled, res.avg_price if res else 0.0, res.fee_usd if res else 0.0)
        if filled >= qty * (1 - 1e-9):
            return self._close_blended(trade, reason, stop_fill, mkt_fill, reference_price)
        try:
            left = min(trade.position_size, self.broker.positions().get(a, 0.0))
        except Exception:
            left = qty - filled
        if left <= 1e-12 and filled > 0:
            return self._close_blended(trade, reason, stop_fill, mkt_fill, reference_price)
        self.journal.log_event("api_error", f"exit {a} not filled ({res.status if res else 'error'}, filled "
                               f"{filled:.6f} of {qty:.6f})", "ERROR", {"filled_qty": filled,
                                                                        "avg_price": mkt_fill[1]})
        return self._reprotect(trade, left, side)

    def _reprotect(self, trade: TradeRecord, qty: float, side: str) -> TradeRecord:
        """Place a fresh stop_limit at the trade's stop for `qty` and keep the trade OPEN."""
        stop_id = ""
        if qty > 1e-12:
            self.journal.log_event("order", f"re-protect {trade.asset} stop {qty:.6f} @ {trade.stop_price:.6f}")
            try:
                sr = self.broker.submit(OrderRequest(
                    asset=trade.asset, side=side, qty=qty, type="stop_limit", stop_price=trade.stop_price,
                    limit_price=trade.stop_price * (0.995 if side == "sell" else 1.005), tif="gtc",
                    client_order_id=f"{trade.trade_id}-stop-{uuid.uuid4().hex[:6]}"))
                stop_id = sr.order_id if sr.status not in ("rejected", "canceled", "expired") else ""
            except Exception as e:
                self.journal.log_event("api_error", f"re-protect stop {trade.asset}: {e}", "ERROR")
        if not stop_id:
            self.journal.log_event("api_error", f"{trade.asset} held WITHOUT a protective stop; exit retried "
                                   "next cycle", "ERROR")
        self.journal.update_trade(trade.trade_id, stop_order_id=stop_id)
        return self.journal.get_trade(trade.trade_id)

    def _close_blended(self, trade: TradeRecord, reason: str, stop_fill, mkt_fill, reference_price: float):
        """Close at the volume-weighted price of a partly filled stop and the market exit, with both fees."""
        q = stop_fill[0] + mkt_fill[0]
        px = (stop_fill[0] * stop_fill[1] + mkt_fill[0] * mkt_fill[1]) / q if q > 0 else reference_price
        why = reason if mkt_fill[0] > 0 else "stop"
        return self.journal.close_trade(trade.trade_id, px, why, stop_fill[2] + mkt_fill[2], reference_price)

    def _status(self, order_id: str):
        try:
            return self.broker.order_status(order_id)
        except Exception as e:
            self.journal.log_event("api_error", f"order status {order_id}: {e}", "WARN")
            return None
