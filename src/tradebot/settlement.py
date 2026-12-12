"""Shadow book: forward settlement of every setup firing, traded or not.

Adapted from TradingAgents' decision settlement (record a decision, wait a fixed window, score it against a
benchmark). Here a "decision" is a setup firing on a closed 5m bar. Each firing is recorded whether or not
the setup is validated, the AI looked at it, or Risk approved it. Once its holding window has closed it is
settled with `backtest.simulate_trade`, the exact fill rules the Backtest gate uses: next-bar entry, fees and
slippage both sides, stop first on ambiguous bars. The result is compared with holding BTC over the same window.

Why: the learning loop only sees closed trades, and with few setups validated there are almost none.
The shadow book gives forward, out-of-sample evidence for every setup and calibration data for the
Orchestrator's confidence (P(take-profit before stop)) from the first day of paper trading.

Measurement only: nothing here feeds sizing, guardrails, the Backtest gate or the promotion verdict.
No LLM calls and no extra API calls; settlement reads the bars the snapshot already fetched
(`bars_lookback`, ~25h of 5m bars). A firing whose window scrolled out of them before the bot saw it settle
(machine asleep, data outage) is marked EXPIRED instead of guessed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from .backtest import simulate_trade
from .contracts import MarketSnapshot
from .indicators import atr
from .journal import Journal
from .strategies import SETUPS

BENCHMARK = "BTC/USD"
# How far a firing got through the pipeline; a stage only ever moves forward.
STAGES = ("fired", "pass", "candidate", "reject", "approve", "traded")
MIN_SAMPLE = 40     # distinct signal bars; below this a per-setup figure is noise, and the report says so
RECORD_LOOKBACK_BARS = 12   # closed bars scanned each cycle, so a slow or skipped cycle loses no firing
STRESS_SLIPPAGE_BPS = 15    # per side, for the stressed expectancy column (live entries may slip up to 20)


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _utc_index(index: pd.Index) -> pd.DatetimeIndex:
    return index.tz_convert("UTC") if index.tz is not None else index.tz_localize("UTC")


def closed_bars(df: pd.DataFrame, tf_minutes: int, now: datetime) -> pd.DataFrame:
    """Only bars that have closed by `now` (a bar is stamped with its open time); a forming bar is dropped."""
    idx = _utc_index(df.index)
    return df[idx + pd.Timedelta(minutes=tf_minutes) <= _ts(now)]


class ShadowBook:
    def __init__(self, journal: Journal, fee_bps: float, slippage_bps: float, benchmark: str = BENCHMARK,
                 tf_minutes: int = 5):
        self.journal = journal
        self.fee, self.slip = fee_bps / 1e4, slippage_bps / 1e4
        self.benchmark = benchmark
        self.tf = tf_minutes
        # Marks the live pipeline made on a forming bar, applied once that exact bar closes and is recorded.
        self._pending: dict[tuple[str, str, str], tuple[str, Optional[float]]] = {}

    # ------------------------------------------------------------ record
    def record_firings(self, snap: MarketSnapshot, validated: set[str]) -> int:
        """Every firing on the last RECORD_LOOKBACK_BARS closed bars, one row per (asset, setup, bar).
        Rules run on closed bars only, as in the backtest, so a firing seen on a forming bar that is gone by
        the close is not recorded. Re-seeing a bar is a no-op. Firings while the asset's data failed the
        Market Data checks are kept but flagged (data_ok=0) and left out of the stats, so tail events stay
        visible instead of silently vanishing."""
        added = 0
        for asset, st in snap.assets.items():
            df = snap.bars.get(asset)
            if df is None or df.empty:
                continue
            df = closed_bars(df, self.tf, snap.ts)
            if len(df) < 60 + RECORD_LOOKBACK_BARS:    # the backtest's first signal bar is 60
                continue
            a = atr(df)
            for name, setup in SETUPS.items():
                fired = setup.rule(df).fillna(False).astype(bool).iloc[-RECORD_LOOKBACK_BARS:]
                for ts in fired.index[fired.to_numpy()]:
                    ai = float(a.loc[ts])
                    if math.isfinite(ai) and ai > 0:
                        added += self.journal.add_shadow(_ts(ts).isoformat(), asset, name,
                                                         int(name in validated), ai, int(st.data_ok))
        self._apply_pending(snap.ts)
        return added

    def mark(self, asset: str, setup: str, signal_ts: datetime, stage: str,
             confidence: Optional[float] = None) -> None:
        """Tag the firing on exactly the bar the live pipeline decided on. If that bar is still forming, the
        mark waits until it closes: tagging the bar before it would give its shadow trade (entering at the
        forming bar's open) a confidence formed after that entry, a lookahead in the calibration numbers.
        If the forming bar's signal is gone by the close, the mark is dropped."""
        key = (asset, setup, _ts(signal_ts).isoformat())
        rank = STAGES.index(stage)
        if self.journal.advance_shadow(asset, setup, key[2], rank, stage, confidence):
            return
        prev = self._pending.get(key)
        if prev is None or STAGES.index(prev[0]) <= rank:
            self._pending[key] = (stage, confidence if confidence is not None else (prev[1] if prev else None))
        elif confidence is not None and prev[1] is None:
            self._pending[key] = (prev[0], confidence)

    def _apply_pending(self, now: datetime) -> None:
        """Apply a held mark once its bar's firing is recorded. A bar that closed during a data outage is
        recorded on a later cycle (recording looks back RECORD_LOOKBACK_BARS), so the mark waits that long
        and is dropped only after: by then the bar either fired and was recorded, or did not fire."""
        for key, (stage, conf) in list(self._pending.items()):
            asset, setup, ts = key
            if _ts(ts) + pd.Timedelta(minutes=self.tf) > _ts(now):     # bar not closed yet
                continue
            if self.journal.advance_shadow(asset, setup, ts, STAGES.index(stage), stage, conf):
                del self._pending[key]
            elif _ts(ts) + pd.Timedelta(minutes=self.tf * (RECORD_LOOKBACK_BARS + 1)) <= _ts(now):
                del self._pending[key]

    # ------------------------------------------------------------ settle
    def settle(self, bars: dict[str, pd.DataFrame], now: Optional[datetime] = None) -> dict[str, int]:
        """Settle every firing whose hold window has closed. With `now`, forming bars are dropped first, so a
        trade's last bar and the benchmark's close are final, as in the backtest."""
        if now is not None:
            bars = {a: closed_bars(df, self.tf, now) for a, df in bars.items() if df is not None and not df.empty}
        counts = {"SETTLED": 0, "OVERLAP": 0, "EXPIRED": 0}
        last_exit: dict[tuple[str, str], str] = {}
        waiting: set[tuple[str, str]] = set()
        bench = bars.get(self.benchmark)
        if bench is not None and not bench.empty:
            bench = bench.set_axis(_utc_index(bench.index))
        for r in self.journal.pending_shadow():
            key = (r["asset"], r["setup"])
            if key in waiting:          # an earlier firing of this setup is not settled yet; keep order
                continue
            df = bars.get(r["asset"])
            if df is None or df.empty:
                waiting.add(key)
                continue
            setup = SETUPS[r["setup"]]
            sig = _ts(r["signal_ts"])
            idx = _utc_index(df.index)
            if sig < idx[0] or sig not in idx:
                # Unknown outcome. Block this setup for its full hold window, as if it had been held to the
                # time-stop, so later firings the backtest would have skipped are not settled instead.
                # Same text form as BTTrade.exit_ts, so MAX(exit_ts) compares like with like.
                blocked = str(sig + pd.Timedelta(minutes=self.tf * setup.max_hold_bars))
                self.journal.finish_shadow(r["id"], "EXPIRED", exit_ts=blocked)
                last_exit[key] = blocked
                counts["EXPIRED"] += 1
                continue
            i = idx.get_loc(sig)
            if i + setup.max_hold_bars > len(df) - 1:   # window still open
                waiting.add(key)
                continue
            # The backtest holds one position per setup and asset: a firing at or before the previous
            # shadow trade's exit bar is skipped there, so it is skipped here too.
            prev = last_exit.get(key) or self.journal.last_shadow_exit(*key)
            if prev and sig <= _ts(prev):
                self.journal.finish_shadow(r["id"], "OVERLAP")
                counts["OVERLAP"] += 1
                continue
            o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
            t = simulate_trade(o, h, l, c, idx, i, float(r["atr"]), setup, self.fee, self.slip)
            bench_bps = self._bench_bps(bench, t.entry_ts, t.exit_ts)
            ret_bps = t.ret * 1e4
            self.journal.finish_shadow(
                r["id"], "SETTLED", entry_ts=t.entry_ts, exit_ts=t.exit_ts, entry=t.entry, exit=t.exit,
                exit_reason=t.exit_reason, ret_bps=ret_bps, r_multiple=t.r_multiple, bars_held=t.bars_held,
                bench_bps=bench_bps, alpha_bps=None if bench_bps is None else ret_bps - bench_bps)
            last_exit[key] = t.exit_ts
            counts["SETTLED"] += 1
        return counts

    @staticmethod
    def _bench_bps(bench: Optional[pd.DataFrame], entry_ts: str, exit_ts: str) -> Optional[float]:
        """Buy-and-hold benchmark return (no costs) from the entry bar's open to the exit bar's close."""
        if bench is None or bench.empty:
            return None
        e, x = _ts(entry_ts), _ts(exit_ts)
        if e not in bench.index or x not in bench.index:
            return None
        return float(bench.at[x, "close"] / bench.at[e, "open"] - 1) * 1e4


# ------------------------------------------------------------ report

@dataclass
class SetupForward:
    setup: str
    trades: int
    bars: int                   # distinct signal bars: the sample size the t-stat uses
    traded: int                 # firings the bot actually took
    validated_share: float
    expired_share: float        # of this setup's finished firings, those whose outcome is unknown
    win_rate: float
    expectancy_bps: float
    stressed_bps: float         # expectancy at STRESS_SLIPPAGE_BPS per side
    t_stat: float
    alpha_bps: Optional[float]


def forward_stats(journal: Journal, sim_slippage_bps: float = 5.0) -> list[SetupForward]:
    rows = journal.settled_shadow()
    expired = journal.expired_shadow_counts()
    extra = 2 * max(0.0, STRESS_SLIPPAGE_BPS - sim_slippage_bps)
    out = []
    for name in sorted({r["setup"] for r in rows}):
        rs = [r for r in rows if r["setup"] == name]
        rets = np.array([r["ret_bps"] for r in rs])
        # The same setup often fires on several correlated coins on one bar: one observation per bar.
        by_bar: dict[str, list[float]] = {}
        for r in rs:
            by_bar.setdefault(r["signal_ts"], []).append(r["ret_bps"])
        bar_means = np.array([np.mean(v) for v in by_bar.values()])
        sd = bar_means.std(ddof=1) if len(bar_means) > 1 else 0.0
        alphas = [r["alpha_bps"] for r in rs if r["alpha_bps"] is not None]
        n_exp = expired.get(name, 0)
        out.append(SetupForward(
            setup=name, trades=len(rs), bars=len(bar_means), traded=sum(r["stage"] == "traded" for r in rs),
            validated_share=float(np.mean([r["validated"] for r in rs])),
            expired_share=n_exp / (n_exp + len(rs)),
            win_rate=float((rets > 0).mean()), expectancy_bps=float(rets.mean()),
            stressed_bps=float(rets.mean() - extra),
            t_stat=float(bar_means.mean() / sd * math.sqrt(len(bar_means))) if sd > 0 else 0.0,
            alpha_bps=float(np.mean(alphas)) if alphas else None))
    return out


def calibration(journal: Journal, edges=(0.0, 0.4, 0.5, 0.6, 0.7, 1.01)) -> dict:
    """Orchestrator confidence (P(TP before stop)) against how often TP actually came first."""
    rows = [r for r in journal.settled_shadow() if r["confidence"] is not None]
    if not rows:
        return {"n": 0, "brier": None, "buckets": []}
    p = np.array([min(1.0, max(0.0, r["confidence"])) for r in rows])
    hit = np.array([r["exit_reason"] == "take_profit" for r in rows], dtype=float)
    buckets = []
    for lo, hi in zip(edges, edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            buckets.append({"range": f"{lo:.1f}-{min(hi, 1.0):.1f}", "n": int(m.sum()),
                            "predicted": float(p[m].mean()), "tp_first": float(hit[m].mean())})
    return {"n": len(rows), "brier": float(((p - hit) ** 2).mean()), "buckets": buckets}


def report_lines(journal: Journal, sim_slippage_bps: float = 5.0) -> list[str]:
    counts = journal.shadow_counts()
    lines = [f"shadow book: {sum(counts.values())} firings "
             + " ".join(f"{k}={v}" for k, v in sorted(counts.items())),
             f"exp: net of fees + {sim_slippage_bps:g}bps slippage/side, same fill rules as the backtest; "
             f"stress: at {STRESS_SLIPPAGE_BPS}bps/side",
             "alpha: vs holding BTC over the same window, gross (no costs), so it is conservative; "
             "BTC/USD rows are measured against themselves",
             f"t: per distinct signal bar; {len(SETUPS)} setups are compared, so one t above 2 can be chance"]
    bad = journal.bad_data_shadow_count()
    if bad:
        lines.append(f"left out: {bad} firings while the asset's data failed the Market Data checks")
    for s in forward_stats(journal, sim_slippage_bps):
        flag = "" if s.bars >= MIN_SAMPLE else f"  (bars<{MIN_SAMPLE}: noise)"
        alpha = "n/a" if s.alpha_bps is None else f"{s.alpha_bps:+.1f}"
        lines.append(f"  {s.setup:22} trades={s.trades:4d} bars={s.bars:4d} win={s.win_rate:5.1%} "
                     f"exp={s.expectancy_bps:+7.1f} stress={s.stressed_bps:+7.1f}bps t={s.t_stat:+5.2f} "
                     f"alpha={alpha}bps traded={s.traded} validated={s.validated_share:4.0%} "
                     f"expired={s.expired_share:4.0%}{flag}")
    cal = calibration(journal)
    if cal["n"]:
        lines.append(f"orchestrator calibration: n={cal['n']} brier={cal['brier']:.3f} (0.25 = coin flip)")
        for b in cal["buckets"]:
            lines.append(f"  conf {b['range']}: n={b['n']:3d} predicted={b['predicted']:.2f} "
                         f"tp_first={b['tp_first']:.2f}")
    return lines
