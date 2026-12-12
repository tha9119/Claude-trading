"""Shadow book: forward settlement of every setup firing (settlement.py)."""
import pandas as pd

from tradebot.backtest import run_setup
from tradebot.contracts import AssetState, MarketSnapshot, utcnow
from tradebot.data.providers import SyntheticProvider
from tradebot.indicators import atr
from tradebot.journal import Journal
from tradebot.settlement import ShadowBook, calibration, forward_stats, report_lines
from tradebot.strategies import SETUPS

FEE, SLIP = 25, 5


def _bars(asset="ETH/USD", n=4000):
    return SyntheticProvider(seed=11).bars(asset, 5, limit=n)


def _state(asset, df, setups):
    last = float(df["close"].iloc[-1])
    return AssetState(asset=asset, ts=df.index[-1].to_pydatetime(), last=last, bid=last, ask=last, spread_bps=1,
                      atr=1, atr_pct=1, realized_vol_pct=1, ret_1h_pct=0, ret_24h_pct=0, volume_z=0,
                      book_imbalance=0, active_setups=setups)


def _seed_all_firings(journal, df, asset, setup):
    """Every bar where the setup fires, as record_firings would have stored it live."""
    sig = setup.rule(df).fillna(False).to_numpy()
    a = atr(df).to_numpy()
    for i in range(60, len(df) - 1):
        if sig[i] and a[i] > 0:
            journal.add_shadow(df.index[i].isoformat(), asset, setup.name, 0, float(a[i]))


def test_shadow_settlement_reproduces_the_backtest_exactly():
    df = _bars()
    compared = 0
    for setup in SETUPS.values():
        j = Journal(":memory:")
        _seed_all_firings(j, df, "ETH/USD", setup)
        ShadowBook(j, FEE, SLIP).settle({"ETH/USD": df})
        shadow = [(r["entry_ts"], r["exit_ts"], r["exit_reason"], round(r["ret_bps"], 6))
                  for r in j.settled_shadow()]
        # The backtest truncates a trade at the end of the data; the shadow book waits for the full window.
        last_full = len(df) - 1 - setup.max_hold_bars
        bt = [(t.entry_ts, t.exit_ts, t.exit_reason, round(t.ret * 1e4, 6))
              for t in run_setup(df, setup, FEE, SLIP)
              if df.index.get_loc(pd.Timestamp(t.entry_ts)) - 1 <= last_full]
        assert shadow == bt, setup.name
        compared += len(bt)
    assert compared > 50


def test_waits_for_the_window_then_settles_once():
    df = _bars(n=400)
    setup = SETUPS["trend_pullback"]
    j = Journal(":memory:")
    i = len(df) - 10      # window not closed yet
    j.add_shadow(df.index[i].isoformat(), "ETH/USD", setup.name, 1, 1.0)
    book = ShadowBook(j, FEE, SLIP)
    assert book.settle({"ETH/USD": df})["SETTLED"] == 0
    assert j.shadow_counts() == {"PENDING": 1}
    more = SyntheticProvider(seed=11)
    more.now = more.now + pd.Timedelta(minutes=5 * (setup.max_hold_bars + 5))
    later = more.bars("ETH/USD", 5, limit=400)
    assert book.settle({"ETH/USD": later})["SETTLED"] == 1
    assert book.settle({"ETH/USD": later})["SETTLED"] == 0


def test_firing_older_than_the_bars_expires_instead_of_guessing():
    df = _bars(n=300)
    j = Journal(":memory:")
    j.add_shadow((df.index[0] - pd.Timedelta(hours=2)).isoformat(), "ETH/USD", "trend_pullback", 0, 1.0)
    assert ShadowBook(j, FEE, SLIP).settle({"ETH/USD": df})["EXPIRED"] == 1


def test_record_is_idempotent_and_stage_only_moves_forward():
    df = _bars(n=300)
    snap = MarketSnapshot(ts=utcnow(), assets={"ETH/USD": _state("ETH/USD", df, ["trend_pullback", "vwap_reclaim"])},
                          bars={"ETH/USD": df})
    j = Journal(":memory:")
    book = ShadowBook(j, FEE, SLIP)
    assert book.record_firings(snap, {"vwap_reclaim"}) == 2
    assert book.record_firings(snap, {"vwap_reclaim"}) == 0
    ts = df.index[-1].to_pydatetime()
    book.mark("ETH/USD", "vwap_reclaim", ts, "candidate", 0.62)
    book.mark("ETH/USD", "vwap_reclaim", ts, "traded")
    book.mark("ETH/USD", "vwap_reclaim", ts, "pass")       # a later, lower stage never overwrites
    rows = {r["setup"]: r for r in j.pending_shadow()}
    assert rows["vwap_reclaim"]["stage"] == "traded" and rows["vwap_reclaim"]["confidence"] == 0.62
    assert rows["vwap_reclaim"]["validated"] == 1 and rows["trend_pullback"]["validated"] == 0
    assert rows["trend_pullback"]["stage"] == "fired"


def test_alpha_against_btc_and_report():
    p = SyntheticProvider(seed=11)
    eth, btc = p.bars("ETH/USD", 5, limit=4000), p.bars("BTC/USD", 5, limit=4000)
    j = Journal(":memory:")
    _seed_all_firings(j, eth, "ETH/USD", SETUPS["vwap_reclaim"])
    ShadowBook(j, FEE, SLIP).settle({"ETH/USD": eth, "BTC/USD": btc})
    rows = j.settled_shadow()
    assert rows and all(r["alpha_bps"] == r["ret_bps"] - r["bench_bps"] for r in rows)
    j.db.execute("UPDATE shadow SET confidence = 0.6")
    stats = forward_stats(j)
    assert stats[0].n == len(rows)
    cal = calibration(j)
    assert cal["n"] == len(rows) and 0 <= cal["brier"] <= 1
    text = "\n".join(report_lines(j))
    assert "vwap_reclaim" in text and "calibration" in text
