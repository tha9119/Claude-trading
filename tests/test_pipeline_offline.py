"""End-to-end cycles with synthetic data, the simulated broker and no LLM (deterministic heuristics)."""
from datetime import datetime, timezone

import pandas as pd

from tradebot.brokers.simulated import SimulatedBroker
from tradebot.data.providers import SyntheticProvider
from tradebot.journal import Journal
from tradebot.llm import LLMClient
from tradebot.pipeline import Pipeline
from tradebot.strategies import SETUPS


def build(settings):
    journal = Journal(":memory:")
    llm = LLMClient(settings.llm, journal, offline=True)
    broker = SimulatedBroker(10_000, settings.costs.taker_fee_bps, settings.costs.sim_slippage_bps)
    return Pipeline(settings, SyntheticProvider(seed=3), broker, journal, llm)


def force_validate(p: Pipeline):
    now = datetime.now(timezone.utc).isoformat()
    full = {"trades": 100, "win_rate": 0.55, "profit_factor": 1.5, "expectancy_bps": 20.0, "avg_win_bps": 80,
            "avg_loss_bps": -60, "sharpe_per_trade": 1.0, "max_drawdown_pct": 5.0}
    p.journal.set_state("setup_validation", {n: {"passed": True, "fails": [], "full": full, "oos": full,
                                                  "validated_at": now} for n in SETUPS})


def test_random_walk_setups_do_not_pass_the_gate(settings):
    p = build(settings)
    res = p.backtester.validate(p.provider)
    assert set(res) == set(SETUPS)
    # A random walk has no edge after fees; the gate must not let every setup through.
    assert not all(r["passed"] for r in res.values())


def fire_setups(monkeypatch, settings):
    """Make a validated setup fire on every asset and let any positive vote through the prefilter."""
    import tradebot.agents.market_data as md
    from tradebot.agents.quant import QuantAgent
    from tradebot.contracts import AgentSignal

    monkeypatch.setattr(md, "active_setups", lambda df: ["trend_pullback"])
    monkeypatch.setattr(QuantAgent, "analyze", lambda self, st, **_: AgentSignal(
        agent="quant", asset=st.asset, direction="long", score=0.8, confidence=0.7, probability=0.65,
        expected_return_pct=0.4, rationale="test edge"))
    settings.llm.prefilter_min_abs_score = 0.0


def test_cycle_runs_and_journals_trades(settings, monkeypatch):
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)
    report = p.run_cycle()
    assert report.kill_switch == "OK"
    assert report.scanned == len(settings.universe)
    assert report.opened, report.skipped          # the full path reached the broker
    for t in p.journal.open_trades():
        assert t.stop_price < t.entry < t.take_profit_price
        assert t.stop_order_id                       # every open trade has a resting protective stop
        assert t.risk_pct <= settings.risk.base_risk_pct + 1e-6   # nothing calibrated yet -> base risk
        assert t.reason and t.market_conditions and t.agent_signals
    heat = sum(t.risk_usd for t in p.journal.open_trades()) / p.portfolio_state().equity * 100
    assert heat <= settings.risk.max_portfolio_heat_pct + 1e-6


def test_bot_trades_only_its_allocated_capital(settings, monkeypatch):
    """Broker holds $10k (like an Alpaca paper account); the bot must size and account on its $500 only."""
    fire_setups(monkeypatch, settings)
    settings.allocated_capital_usd = 500
    p = build(settings)
    force_validate(p)
    assert p.portfolio_state().equity == 500
    p.run_cycle()
    opened = p.journal.open_trades()
    assert opened
    cap = 500 * settings.risk.max_position_notional_pct / 100
    assert all(t.notional_usd <= cap + 1e-6 for t in opened)
    assert sum(t.notional_usd + t.fees_usd for t in opened) <= 500
    st = p.portfolio_state()
    assert st.cash <= 500 - sum(t.notional_usd for t in opened) + 1e-6
    assert abs(st.equity - 500) < 10                # only spread/fees/marks moved it


def test_hard_halt_blocks_entries_and_persists(settings):
    p = build(settings)
    force_validate(p)
    p.journal.set_state("halt", {"reason": "test"})
    r = p.run_cycle()
    assert r.kill_switch == "HALT" and not r.opened


def test_time_stop_closes_and_post_trade_runs(settings, monkeypatch):
    fire_setups(monkeypatch, settings)
    settings.max_hold_minutes = 0
    p = build(settings)
    force_validate(p)
    p.run_cycle()
    opened = p.journal.open_trades()
    assert opened
    p.run_cycle()
    for t in opened:
        closed = p.journal.get_trade(t.trade_id)
        assert closed.status == "CLOSED" and closed.result in ("WIN", "LOSS", "BREAKEVEN")
        assert closed.post_trade.get("attribution") is not None


def test_cycle_fills_the_shadow_book_from_closed_bars(settings, monkeypatch):
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)
    p.run_cycle()
    snap = p._last_snapshot
    rows = p.journal.pending_shadow()
    assert rows and {r["asset"] for r in rows} <= set(snap.assets)
    for r in rows:
        bars = snap.bars[r["asset"]]
        assert pd.Timestamp(r["signal_ts"]) in bars.index      # a real bar the rules fired on


def test_shadow_book_failure_never_breaks_a_cycle(settings, monkeypatch):
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)

    def boom(*a, **k):
        raise RuntimeError("shadow down")
    monkeypatch.setattr(p.shadow, "settle", boom)
    monkeypatch.setattr(p.shadow, "record_firings", boom)
    monkeypatch.setattr(p.shadow, "mark", boom)
    assert p.run_cycle().opened


def _drop_market_data(monkeypatch, p, asset):
    """Simulate a data outage for one asset: its bars request fails, so it is missing from the snapshot."""
    real = p.provider.bars

    def bars(a, *args, **kwargs):
        if a == asset:
            raise ConnectionError("simulated outage")
        return real(a, *args, **kwargs)
    monkeypatch.setattr(p.provider, "bars", bars)


def test_time_stop_still_fires_when_the_assets_data_is_missing(settings, monkeypatch):
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)
    p.run_cycle()
    t = p.journal.open_trades()[0]
    settings.max_hold_minutes = 0
    _drop_market_data(monkeypatch, p, t.asset)
    p.run_cycle()
    assert t.asset not in p._last_snapshot.assets
    closed = p.journal.get_trade(t.trade_id)
    assert closed.status == "CLOSED" and closed.exit_reason.startswith("time_stop")
    assert p.broker.positions().get(t.asset, 0.0) == 0.0


def test_unquoted_position_is_never_valued_at_entry(settings, monkeypatch):
    from datetime import timedelta

    import tradebot.pipeline as pl
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)
    p.run_cycle()
    t = p.journal.open_trades()[0]
    p._last_bid[t.asset] = (pl.utcnow(), t.entry * 0.97)          # price fell, then the data went away
    p._last_snapshot.assets.pop(t.asset)
    assert p._mark(t) == t.entry * 0.97
    p._last_bid[t.asset] = (pl.utcnow() - pl.LAST_BID_MAX_AGE - timedelta(minutes=1), t.entry * 0.97)
    assert p._mark(t) == min(t.stop_price, t.entry * 0.97) < t.entry      # stale quote: assume the worst
    p._last_bid.pop(t.asset)
    assert p._mark(t) == t.stop_price


def test_zero_bid_is_not_a_price(settings, monkeypatch):
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)
    p.run_cycle()
    t = p.journal.open_trades()[0]
    st = p._last_snapshot.assets[t.asset]
    p._last_snapshot.assets[t.asset] = st.model_copy(update={"bid": 0.0, "data_ok": False})
    assert p._mark(t) > 0                       # last good bid, not 0: no false drawdown HALT from a bad tick


class _FailingExitBroker:
    """Wraps the simulated broker; market sells fail (raise or come back unfilled)."""

    def __init__(self, inner, mode):
        self.inner, self.mode = inner, mode

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def submit(self, req):
        from tradebot.contracts import OrderResult
        if req.type == "market" and req.side == "sell":
            if self.mode == "raise":
                raise ConnectionError("broker down")
            return OrderResult(order_id="x", status="rejected")
        return self.inner.submit(req)


def _exit_fails(settings, monkeypatch, mode):
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)
    p.run_cycle()
    t = p.journal.open_trades()[0]
    settings.max_hold_minutes = 0
    p.execution.broker = _FailingExitBroker(p.broker, mode)
    r = p.run_cycle()                            # must not crash: the Kill-Switch still runs after this
    after = p.journal.get_trade(t.trade_id)
    assert after.status == "OPEN"
    assert after.stop_order_id and after.stop_order_id != t.stop_order_id
    assert p.broker.order_status(after.stop_order_id).status == "new"     # a live protective stop
    assert p.broker.positions()[t.asset] > 0
    assert r.kill_switch                         # the cycle reached the Kill-Switch
    return p, t


def test_exit_that_raises_keeps_the_trade_open_and_protected(settings, monkeypatch):
    _exit_fails(settings, monkeypatch, "raise")


def test_exit_that_does_not_fill_keeps_the_trade_open_and_protected(settings, monkeypatch):
    p, t = _exit_fails(settings, monkeypatch, "reject")
    p.execution.broker = p.broker                # broker recovers: next cycle closes it for real
    p.run_cycle()
    assert p.journal.get_trade(t.trade_id).status == "CLOSED"


def test_stop_filled_before_exit_is_journaled_as_the_stop(settings, monkeypatch):
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)
    p.run_cycle()
    t = p.journal.open_trades()[0]
    req = p.broker.resting.pop(t.stop_order_id)
    p.broker._fill(t.stop_order_id, req, t.stop_price)           # stop fills between checks
    closed = p.execution.exit(t, "time_stop", t.entry)
    assert closed.status == "CLOSED" and closed.exit_reason == "stop" and closed.exit == t.stop_price


class _ScriptedBroker:
    """Wraps the simulated broker to inject one failure mode at a time."""

    def __init__(self, inner, **faults):
        self.inner, self.faults, self.calls = inner, faults, 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def positions(self):
        self.calls += 1
        if self.faults.get("positions_raise"):
            raise ConnectionError("positions down")
        return self.inner.positions()

    def cancel_confirmed(self, order_id, timeout_s=0.0, poll_s=0.0):
        if self.faults.get("cancel_unconfirmed"):
            return None
        return self.inner.cancel_confirmed(order_id, timeout_s=0.0, poll_s=0.0)

    def submit(self, req):
        from tradebot.contracts import OrderResult
        if req.type == "market" and self.faults.get("market_accepted"):
            self.inner.orders["pending"] = OrderResult(order_id="pending", status="new")    # still working
            return self.inner.orders["pending"]
        return self.inner.submit(req)


def _open_one(settings, monkeypatch):
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)
    p.run_cycle()
    return p, p.journal.open_trades()[0]


def test_positions_failing_after_the_cancel_still_reprotects(settings, monkeypatch):
    p, t = _open_one(settings, monkeypatch)
    p.execution.broker = _ScriptedBroker(p.broker, positions_raise=True)
    after = p.execution.exit(t, "time_stop", t.entry)
    assert after.status == "OPEN" and after.stop_order_id not in ("", t.stop_order_id)
    assert p.broker.order_status(after.stop_order_id).status == "new"


def test_unconfirmed_cancel_changes_nothing(settings, monkeypatch):
    p, t = _open_one(settings, monkeypatch)
    p.execution.broker = _ScriptedBroker(p.broker, cancel_unconfirmed=True)
    after = p.execution.exit(t, "time_stop", t.entry)
    assert after.status == "OPEN" and after.stop_order_id == t.stop_order_id
    assert p.broker.positions()[t.asset] > 0


def test_market_exit_left_working_is_cancelled_then_reprotected(settings, monkeypatch):
    p, t = _open_one(settings, monkeypatch)
    p.execution.broker = _ScriptedBroker(p.broker, market_accepted=True)
    after = p.execution.exit(t, "time_stop", t.entry)
    assert p.broker.order_status("pending").status == "canceled"
    assert after.status == "OPEN" and p.broker.order_status(after.stop_order_id).status == "new"


def test_a_dead_stop_is_not_protection(settings, monkeypatch):
    p, t = _open_one(settings, monkeypatch)
    p.broker.cancel(t.stop_order_id)                 # broker cancelled or expired the stop by itself
    p.run_cycle()
    assert p.journal.get_trade(t.trade_id).status == "CLOSED"
    assert p.journal.get_trade(t.trade_id).exit_reason == "unprotected"


def test_failed_exits_do_not_count_as_orders(settings, monkeypatch):
    p, t = _open_one(settings, monkeypatch)
    settings.max_hold_minutes = 0
    p.execution.broker = _FailingExitBroker(p.broker, "reject")
    def orders_for(asset):
        return p.journal._one("SELECT COUNT(*) FROM events WHERE kind = 'order' AND message LIKE ?",
                              (f"% {asset} %",))[0]
    before = orders_for(t.asset)
    p.run_cycle()
    # one exit attempt + one re-protect stop are real orders; the failure itself is an api_error
    assert orders_for(t.asset) - before == 2
    assert p.journal.count_events("api_error", t.timestamp) >= 1


def test_rejected_entry_stop_flattens_at_once(settings, monkeypatch):
    from tradebot.contracts import OrderResult
    fire_setups(monkeypatch, settings)
    p = build(settings)
    force_validate(p)
    real = p.broker.submit

    def submit(req):
        if req.type == "stop_limit":
            return OrderResult(order_id="dead", status="rejected")     # rejected without raising, as Alpaca can
        return real(req)
    monkeypatch.setattr(p.broker, "submit", submit)
    p.run_cycle()
    assert p.journal.open_trades() == []
    assert p.broker.positions() == {}                                   # never held without a stop
