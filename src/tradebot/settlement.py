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
MIN_SAMPLE = 30     # below this a per-setup figure is noise, and the report says so


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _utc_index(index: pd.Index) -> pd.DatetimeIndex:
    return index.tz_convert("UTC") if index.tz is not None else index.tz_localize("UTC")


class ShadowBook:
    def __init__(self, journal: Journal, fee_bps: float, slippage_bps: float, benchmark: str = BENCHMARK):
        self.journal = journal
        self.fee, self.slip = fee_bps / 1e4, slippage_bps / 1e4
        self.benchmark = benchmark

    # ------------------------------------------------------------ record
    def record_firings(self, snap: MarketSnapshot, validated: set[str]) -> int:
        """One row per (asset, setup, signal bar). Seeing the same bar again next cycle is a no-op."""
        added = 0
        for asset, st in snap.assets.items():
            df = snap.bars.get(asset)
            if df is None or df.empty or not st.active_setups:
                continue
            a = float(atr(df).iloc[-1])
            if not math.isfinite(a) or a <= 0:
                continue
            signal_ts = _ts(df.index[-1]).isoformat()
            for setup in st.active_setups:
                if setup not in SETUPS:
                    continue
                added += self.journal.add_shadow(signal_ts, asset, setup, int(setup in validated), a)
        return added

    def mark(self, asset: str, setup: str, signal_ts: datetime, stage: str,
             confidence: Optional[float] = None) -> None:
        self.journal.advance_shadow(asset, setup, _ts(signal_ts).isoformat(), STAGES.index(stage), stage,
                                    confidence)

    # ------------------------------------------------------------ settle
    def settle(self, bars: dict[str, pd.DataFrame]) -> dict[str, int]:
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
                self.journal.finish_shadow(r["id"], "EXPIRED")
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
    n: int
    validated_share: float
    win_rate: float
    expectancy_bps: float
    t_stat: float
    alpha_bps: Optional[float]


def forward_stats(journal: Journal) -> list[SetupForward]:
    rows = journal.settled_shadow()
    out = []
    for name in sorted({r["setup"] for r in rows}):
        rs = [r for r in rows if r["setup"] == name]
        rets = np.array([r["ret_bps"] for r in rs])
        alphas = [r["alpha_bps"] for r in rs if r["alpha_bps"] is not None]
        sd = rets.std(ddof=1) if len(rets) > 1 else 0.0
        out.append(SetupForward(
            setup=name, n=len(rs), validated_share=float(np.mean([r["validated"] for r in rs])),
            win_rate=float((rets > 0).mean()), expectancy_bps=float(rets.mean()),
            t_stat=float(rets.mean() / sd * math.sqrt(len(rets))) if sd > 0 else 0.0,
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


def report_lines(journal: Journal) -> list[str]:
    counts = journal.shadow_counts()
    lines = [f"shadow book: {sum(counts.values())} firings "
             + " ".join(f"{k}={v}" for k, v in sorted(counts.items())),
             "net of fees+slippage, same fill rules as the backtest; alpha = vs holding BTC over the same window"]
    for s in forward_stats(journal):
        flag = "" if s.n >= MIN_SAMPLE else f"  (n<{MIN_SAMPLE}: noise)"
        alpha = "n/a" if s.alpha_bps is None else f"{s.alpha_bps:+.1f}"
        lines.append(f"  {s.setup:22} n={s.n:4d} win={s.win_rate:5.1%} exp={s.expectancy_bps:+7.1f}bps "
                     f"t={s.t_stat:+5.2f} alpha={alpha}bps validated={s.validated_share:4.0%}{flag}")
    cal = calibration(journal)
    if cal["n"]:
        lines.append(f"orchestrator calibration: n={cal['n']} brier={cal['brier']:.3f} (0.25 = coin flip)")
        for b in cal["buckets"]:
            lines.append(f"  conf {b['range']}: n={b['n']:3d} predicted={b['predicted']:.2f} "
                         f"tp_first={b['tp_first']:.2f}")
    return lines
