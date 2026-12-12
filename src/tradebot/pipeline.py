"""One trading cycle, end to end:

  Market Data -> manage open positions -> Kill-Switch -> (per asset with a validated active setup)
  Intelligence layer in parallel -> Orchestrator fusion -> Risk -> Portfolio -> guardrail re-check
  -> Execution -> Journal ; closed trades -> Post-Trade -> learning loop
Alongside, the shadow book (settlement.py) records every setup firing and settles it forward; it only measures.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

from .agents.backtest_agent import BacktestAgent
from .agents.base import AgentContext
from .agents.execution import ExecutionAgent
from .agents.flow import FlowAgent
from .agents.fundamental import FundamentalAgent
from .agents.kill_switch import KillSwitchAgent
from .agents.market_data import MarketDataAgent
from .agents.news import NewsAgent
from .agents.orchestrator import Orchestrator
from .agents.paper_trading import PaperTradingAgent
from .agents.portfolio import PortfolioAgent
from .agents.post_trade import PostTradeAgent
from .agents.quant import QuantAgent
from .agents.replication import ReplicationAgent
from .agents.risk import RiskAgent
from .agents.technical import TechnicalAgent
from .brokers.base import Broker
from .config import Settings
from .contracts import AgentSignal, AssetState, MarketSnapshot, utcnow
from .data.news_sources import NewsHub
from .data.providers import MarketDataProvider
from .guardrails import PortfolioState
from .journal import Journal, start_of_utc_day
from .learning import update_agent_weights
from .llm import LLMClient
from .notify import Notifier
from .settlement import ShadowBook
from .strategies import setup_context

log = logging.getLogger(__name__)

LAST_BID_MAX_AGE = timedelta(minutes=15)   # older than this, an unquoted open position is valued at its stop


@dataclass
class CycleReport:
    ts: datetime
    equity: float = 0.0
    kill_switch: str = "OK"
    kill_reasons: list[str] = field(default_factory=list)
    scanned: int = 0
    candidates: int = 0
    approved: int = 0
    opened: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)


class Pipeline:
    def __init__(self, settings: Settings, provider: MarketDataProvider, broker: Broker, journal: Journal,
                 llm: LLMClient, notifier: Notifier | None = None):
        self.s, self.provider, self.broker, self.journal, self.llm = settings, provider, broker, journal, llm
        self.notify = notifier or Notifier(journal, webhook_url="", mode=settings.mode)
        ctx = AgentContext(settings, llm, journal)
        self.market = MarketDataAgent(ctx, provider)
        self.signal_agents = [TechnicalAgent(ctx), QuantAgent(ctx), NewsAgent(ctx), FlowAgent(ctx),
                              FundamentalAgent(ctx)]
        self.replication = ReplicationAgent(ctx, provider)   # runs after the others: it reads their votes
        # Free pre-screen: the same agents' deterministic heuristics (no AI tokens) vote first.
        free_ctx = AgentContext(settings, LLMClient(settings.llm, None, offline=True), journal)
        self.prescreen_agents = [TechnicalAgent(free_ctx), QuantAgent(free_ctx), FlowAgent(free_ctx)]
        self._analyzed: dict[str, tuple[datetime, frozenset]] = {}
        self.orchestrator = Orchestrator(ctx)
        self.backtester = BacktestAgent(ctx)
        self.risk = RiskAgent(ctx)
        self.portfolio = PortfolioAgent(ctx)
        self.execution = ExecutionAgent(ctx, broker)
        self.kill = KillSwitchAgent(ctx, broker)
        self.post_trade = PostTradeAgent(ctx)
        self.paper = PaperTradingAgent(ctx)
        self.shadow = ShadowBook(journal, settings.costs.taker_fee_bps, settings.costs.sim_slippage_bps,
                                 tf_minutes=settings.bar_timeframe_minutes)
        self._history: dict[str, tuple[datetime, pd.DataFrame]] = {}
        self._last_snapshot: MarketSnapshot | None = None
        self._last_bid: dict[str, tuple[datetime, float]] = {}   # asset -> (when, bid), for data outages
        news_provider = provider if hasattr(provider, "news") else None
        self.news_hub = NewsHub(settings.news, news_provider, journal, daily_budget_usd=settings.llm.daily_budget_usd)

    # ------------------------------------------------------------ helpers
    def portfolio_state(self) -> PortfolioState:
        """Equity/cash the bot may use. With `allocated_capital_usd` set, this is a virtual sub-account:
        allocation + realized P&L + open positions marked at the bid, never more than the broker really has."""
        acct = self.broker.account()
        open_trades = self.journal.open_trades()
        equity, cash = acct.equity, acct.cash
        cap = self.s.allocated_capital_usd
        if cap:
            realized = self.journal.realized_pnl_total(self.s.mode)
            cost = sum(t.entry * t.position_size + t.fees_usd for t in open_trades)
            mark = sum(self._mark(t) * t.position_size for t in open_trades)
            v_cash = cap + realized - cost
            equity = min(acct.equity, v_cash + mark)
            cash = max(0.0, min(acct.cash, v_cash))
        day_start = self.journal.equity_at_or_after(start_of_utc_day()) or equity
        return PortfolioState(equity=equity, cash=cash, open_trades=open_trades, day_start_equity=day_start)

    @staticmethod
    def _quote(snap: MarketSnapshot | None, asset: str):
        """The asset's state if its quote can be used as a price: present, clean data, positive bid."""
        st = snap.assets.get(asset) if snap else None
        return st if st is not None and st.data_ok and st.bid > 0 else None

    def _mark(self, trade) -> float:
        """Current value of one unit. Without a usable quote this cycle, the last good bid seen in the past
        LAST_BID_MAX_AGE, else the lower of the stop price and any older bid: an open loss must never be hidden
        from the drawdown and daily-loss checks by valuing the position at its entry, and a gap through the
        stop-limit can leave it below the stop."""
        st = self._quote(self._last_snapshot, trade.asset)
        if st:
            return st.bid
        seen = self._last_bid.get(trade.asset)
        if seen and utcnow() - seen[0] <= LAST_BID_MAX_AGE:
            return seen[1]
        return min(trade.stop_price, seen[1]) if seen else trade.stop_price

    def history(self, asset: str) -> pd.DataFrame:
        """~14 days of bars for the Quant agent, refreshed hourly."""
        now = utcnow()
        cached = self._history.get(asset)
        if cached and now - cached[0] < timedelta(hours=1):
            return cached[1]
        df = self.provider.bars(asset, self.s.bar_timeframe_minutes, start=now - timedelta(days=14), end=now)
        self._history[asset] = (now, df)
        return df

    def ai_gate(self, st: AssetState, snap: MarketSnapshot) -> str:
        """Why the AI layer should NOT be spent on this asset now ('' = go ahead). Only applies when online."""
        if not self.llm.online:
            return ""
        ok, why = self.llm.budget_status()
        if not ok:
            return why
        prev = self._analyzed.get(st.asset)
        setups = frozenset(st.active_setups)
        cooldown = timedelta(minutes=self.s.llm.reanalyze_cooldown_minutes)
        if prev and utcnow() - prev[0] < cooldown and setups <= prev[1]:
            return f"analyzed {int((utcnow() - prev[0]).total_seconds() // 60)} min ago (cooldown)"
        if self.s.llm.prescreen_min_score is not None:
            inputs = {"bars": snap.bars.get(st.asset), "history": self.history(st.asset)}
            score = self.orchestrator.fused_score([a.analyze(st, **inputs) for a in self.prescreen_agents])
            if score < self.s.llm.prescreen_min_score:
                return f"free pre-screen {score:+.2f} < {self.s.llm.prescreen_min_score}"
        return ""

    def gather_signals(self, st: AssetState, snap: MarketSnapshot) -> list[AgentSignal]:
        try:
            news = snap.news.get(st.asset) or self.news_hub.for_asset(st.asset)
        except Exception as e:
            log.warning("news failed for %s: %s", st.asset, e)
            news = []
        inputs = {"bars": snap.bars.get(st.asset), "news": news, "history": self.history(st.asset)}
        with ThreadPoolExecutor(max_workers=len(self.signal_agents)) as pool:
            futures = [pool.submit(a.analyze, st, **inputs) for a in self.signal_agents]
            out = []
            for agent, f in zip(self.signal_agents, futures):
                try:
                    out.append(f.result())
                except Exception as e:
                    log.exception("agent %s failed", agent.name)
                    out.append(agent.abstain(st.asset, f"error: {e}"))
        try:
            out.append(self.replication.analyze(st, signals=list(out), **inputs))
        except Exception as e:
            log.exception("replication agent failed")
            out.append(self.replication.abstain(st.asset, f"error: {e}"))
        return out

    def _close(self, trade, reason: str, ref_price: float, report: CycleReport) -> None:
        closed = self.execution.exit(trade, reason, ref_price)
        if closed.status != "CLOSED":       # exit failed; the trade stays open with a fresh stop where possible
            report.skipped[trade.asset] = f"exit failed ({reason}); retry next cycle"
            self.notify.send("⚠️ Exit failed", f"{trade.asset}: {reason} exit did not fill; retrying next cycle. "
                             f"Protective stop: {'placed' if closed.stop_order_id else 'NOT PLACED'}.")
            return
        self._after_close(closed, report)

    def _after_close(self, closed, report: CycleReport) -> None:
        report.closed.append(f"{closed.asset}:{closed.result}:{closed.exit_reason}")
        try:
            closed = self.post_trade.analyze(closed)
            update_agent_weights(self.journal, self.s)
        except Exception:
            log.exception("post-trade failed for %s", closed.trade_id)
        self.notify.trade_closed(closed)

    def maybe_daily_summary(self, pstate: PortfolioState) -> None:
        """Once per UTC day, summarize the previous day (P&L, trades, equity, AI credit used)."""
        today = start_of_utc_day()
        last = self.journal.get_state("last_summary_day")
        if last == today.date().isoformat():
            return
        self.journal.set_state("last_summary_day", today.date().isoformat())
        if last is None:        # first run ever: nothing to summarize yet
            return
        y_start = today - timedelta(days=1)
        closed = [t for t in self.journal.closed_trades(limit=500) if t.closed_at and y_start <= t.closed_at < today]
        llm_day = self.journal.llm_spend_since(y_start) - self.journal.llm_spend_since(today)
        self.notify.daily_summary(y_start.date().isoformat(), closed, pstate.equity,
                                  self.journal.equity_at_or_after(y_start), llm_day, self.llm.spend_this_month(),
                                  self.s.llm.monthly_budget_usd, len(pstate.open_trades))

    def _shadow(self, fn, *args, **kwargs) -> None:
        """Shadow-book calls never break a trading cycle."""
        try:
            fn(*args, **kwargs)
        except Exception:
            log.exception("shadow book: %s failed", getattr(fn, "__name__", fn))

    # ------------------------------------------------------------ stages
    def manage_positions(self, snap: MarketSnapshot, report: CycleReport) -> None:
        now = utcnow()
        for t in self.journal.open_trades():
            try:        # one failed exit must not block the others or the Kill-Switch that runs after this
                self._manage_one(t, snap, now, report)
            except Exception as e:
                log.exception("managing %s failed", t.trade_id)
                self.journal.log_event("api_error", f"manage {t.asset}: {e}", "ERROR")

    def _manage_one(self, t, snap: MarketSnapshot, now: datetime, report: CycleReport) -> None:
        if t.stop_order_id:
            try:
                st = self.broker.order_status(t.stop_order_id)
            except Exception as e:
                self.journal.log_event("api_error", f"stop status {t.asset}: {e}", "WARN")
                return
            if st.status == "filled":
                closed = self.journal.close_trade(t.trade_id, st.avg_price, "stop", st.fee_usd, t.stop_price)
                self._after_close(closed, report)
                return
            if st.status in ("canceled", "expired", "rejected"):   # the stop is gone: it protects nothing
                self.journal.log_event("reconcile", f"{t.asset} stop {st.status}; position unprotected", "ERROR")
                q = self._quote(snap, t.asset)
                self._close(t, "unprotected", q.bid if q else self._mark(t), report)   # exit() books any fill
                return
        a = self._quote(snap, t.asset)
        held = (now - t.timestamp).total_seconds() / 60
        if a is None:
            # No usable quote this cycle. The time-stop still applies (and a trade left without a stop by a
            # failed exit is retried): the exit is a market order sized from broker holdings and needs no bar;
            # the price is only the journal reference.
            if held >= self.s.max_hold_minutes or not t.stop_order_id:
                self.journal.log_event("time_stop", f"{t.asset} exit without a usable quote", "WARN")
                self._close(t, "time_stop" if held >= self.s.max_hold_minutes else "unprotected", self._mark(t),
                            report)
            return
        if t.side == "long" and a.bid >= t.take_profit_price:
            self._close(t, "take_profit", a.bid, report)
        elif held >= self.s.max_hold_minutes:
            self._close(t, "time_stop", a.bid if t.side == "long" else a.ask, report)
        elif not t.stop_order_id:
            self._close(t, "unprotected", a.bid, report)

    def flatten_all(self, snap: MarketSnapshot, reason: str, report: CycleReport) -> None:
        for t in self.journal.open_trades():
            try:
                a = self._quote(snap, t.asset)
                self._close(t, f"kill_switch:{reason}", a.bid if a else self._mark(t), report)
            except Exception as e:
                log.exception("flatten %s failed", t.trade_id)
                self.journal.log_event("api_error", f"flatten {t.asset}: {e}", "ERROR")

    def run_cycle(self) -> CycleReport:
        report = CycleReport(ts=utcnow())
        if self.backtester.is_stale():
            log.info("setup validation stale; running backtests")
            self.backtester.validate(self.provider)

        snap = self.market.snapshot()
        self._last_snapshot = snap
        for asset in snap.assets:
            st = self._quote(snap, asset)
            if st:
                self._last_bid[asset] = (snap.ts, st.bid)
        self.broker.on_market(snap)
        report.scanned = len(snap.assets)
        self.manage_positions(snap, report)
        validated = self.backtester.validated_setups()
        self._shadow(self.shadow.settle, snap.bars, snap.ts)
        self._shadow(self.shadow.record_firings, snap, set(validated))

        pstate = self.portfolio_state()
        self.maybe_daily_summary(pstate)
        ks = self.kill.evaluate(pstate, snap)
        report.kill_switch, report.kill_reasons = ks.level, ks.reasons
        prev_level = self.journal.get_state("kill_switch_level", "OK")
        if ks.level != prev_level:
            self.notify.kill_switch_changed(prev_level, ks)
            self.journal.set_state("kill_switch_level", ks.level)
        if self.llm.online and self.llm.monthly_exhausted():
            self.notify.budget_exhausted(self.llm.spend_today(), self.llm.spend_this_month())
        if ks.flatten:
            self.flatten_all(snap, ks.reasons[0] if ks.reasons else "halt", report)
            pstate = self.portfolio_state()
        self.journal.record_equity(pstate.equity, pstate.cash, pstate.heat_pct)
        report.equity = pstate.equity
        if not ks.allows_entries:
            return report

        held_assets = {t.asset for t in pstate.open_trades}
        candidates = []
        for asset, st in snap.assets.items():
            if not st.data_ok:
                report.skipped[asset] = "data: " + "; ".join(st.data_issues)
                continue
            if asset in held_assets:
                report.skipped[asset] = "already held"
                continue
            tradeable = {s: validated[s] | setup_context(s) for s in st.active_setups if s in validated}
            if not tradeable:   # cost gate: no LLM spend without a validated setup firing
                report.skipped[asset] = "no validated setup active" if st.active_setups else "no setup"
                continue
            gate = self.ai_gate(st, snap)
            if gate:
                report.skipped[asset] = gate
                continue
            self._analyzed[asset] = (utcnow(), frozenset(st.active_setups))
            signals = self.gather_signals(st, snap)
            cand, why = self.orchestrator.fuse(st, signals, tradeable, sorted(held_assets))
            self.journal.log_decision(asset, "fusion", "CANDIDATE" if cand else "PASS",
                                      {"why": why, "signals": [s.model_dump(exclude={"data"}) for s in signals]})
            if cand:
                candidates.append(cand)
                self._shadow(self.shadow.mark, asset, cand.setup, st.ts, "candidate", cand.confidence)
            else:
                report.skipped[asset] = why
                for name in tradeable:
                    self._shadow(self.shadow.mark, asset, name, st.ts, "pass")
        report.candidates = len(candidates)

        plans = []
        for c in candidates:
            plan = self.risk.evaluate(c, snap.assets[c.asset], pstate, snap.correlations)
            self.journal.log_decision(c.asset, "risk", "APPROVE" if plan.approved else "REJECT",
                                      {"reasons": plan.reasons, "risk_pct": plan.risk_pct, "qty": plan.quantity})
            self._shadow(self.shadow.mark, c.asset, c.setup, snap.assets[c.asset].ts,
                         "approve" if plan.approved else "reject")
            if plan.approved:
                plans.append(plan)
            else:
                report.skipped[c.asset] = "risk: " + "; ".join(plan.reasons[-2:])
        report.approved = len(plans)

        for plan in self.portfolio.select(plans, pstate):
            st = snap.assets[plan.candidate.asset]
            fresh = self.portfolio_state()   # heat/cluster/cash change after every fill
            plan = self.risk.apply_guardrails(plan.candidate, st, plan.entry_price, plan.stop_price,
                                              plan.take_profit_price, plan.risk_pct, fresh, snap.correlations,
                                              source=plan.source)
            if not plan.approved:
                report.skipped[st.asset] = "re-check: " + "; ".join(plan.reasons[-1:])
                continue
            rec = self.execution.enter(plan, st, fresh.equity)
            if rec:
                self._shadow(self.shadow.mark, rec.asset, plan.candidate.setup, st.ts, "traded")
                report.opened.append(f"{rec.asset} {rec.position_size:.6f} @ {rec.entry:.4f}")
                self.notify.trade_opened(rec)
        if self.s.mode == "paper":
            prev = (self.journal.get_state("promotion") or {}).get("verdict")
            verdict = self.paper.evaluate()
            if prev and verdict.get("verdict") != prev:
                self.notify.promotion_changed(verdict)
        return report

    def run_forever(self) -> None:
        try:
            self.notify.startup(self.portfolio_state().equity, list(self.backtester.validated_setups()),
                                self.llm.backend)
        except Exception:
            log.exception("startup notification failed")
        while True:
            started = time.time()
            try:
                r = self.run_cycle()
                log.info("cycle: equity=%.2f ks=%s scanned=%d cand=%d approved=%d opened=%s closed=%s",
                         r.equity, r.kill_switch, r.scanned, r.candidates, r.approved, r.opened, r.closed)
            except Exception as e:
                log.exception("cycle failed")
                self.journal.log_event("api_error", f"cycle failed: {e}", "ERROR")
                self.notify.cycle_error(f"{type(e).__name__}: {e}")
            time.sleep(max(5.0, self.s.cycle_interval_seconds - (time.time() - started)))
