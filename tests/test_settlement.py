"""Shadow book: forward settlement of every setup firing (settlement.py)."""
import pandas as pd

from tradebot.backtest import run_setup
from tradebot.contracts import AssetState, MarketSnapshot, utcnow
from tradebot.data.providers import SyntheticProvider
from tradebot.indicators import atr
from tradebot.journal import Journal
from tradebot.settlement import (RECORD_LOOKBACK_BARS, ShadowBook, calibration, closed_bars, forward_stats,
                                 report_lines)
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


def _snap(df, now, data_ok=True):
    return MarketSnapshot(ts=now, assets={"ETH/USD": _state("ETH/USD", df, []).model_copy(
        update={"data_ok": data_ok})}, bars={"ETH/USD": df})


def _expected_firings(df):
    return {(df.index[i].isoformat(), name) for name, s in SETUPS.items()
            for i in range(len(df) - RECORD_LOOKBACK_BARS, len(df)) if bool(s.rule(df).fillna(False).iloc[i])}


def test_records_every_closed_bar_firing_from_the_rules_and_is_idempotent():
    df = _bars(n=2000)
    now = df.index[-1] + pd.Timedelta(minutes=5)          # the last bar has just closed
    j = Journal(":memory:")
    book = ShadowBook(j, FEE, SLIP)
    added = book.record_firings(_snap(df, now), {"vwap_reclaim"})
    rows = j.pending_shadow()
    assert {(pd.Timestamp(r["signal_ts"]).isoformat(), r["setup"]) for r in rows} == _expected_firings(df)
    assert added == len(rows) > 0
    assert all(r["validated"] == (r["setup"] == "vwap_reclaim") for r in rows)
    assert book.record_firings(_snap(df, now), {"vwap_reclaim"}) == 0


def test_forming_bar_is_never_recorded():
    df = _bars(n=2000)
    now = df.index[-1] + pd.Timedelta(minutes=2)          # last bar still forming
    assert len(closed_bars(df, 5, now)) == len(df) - 1
    j = Journal(":memory:")
    ShadowBook(j, FEE, SLIP).record_firings(_snap(df, now), set())
    assert all(pd.Timestamp(r["signal_ts"]) < df.index[-1] for r in j.pending_shadow())


def test_a_skipped_cycle_loses_no_firing():
    df = _bars(n=2000)
    j = Journal(":memory:")
    book = ShadowBook(j, FEE, SLIP)
    book.record_firings(_snap(df.iloc[:-6], df.index[-7] + pd.Timedelta(minutes=5)), set())
    book.record_firings(_snap(df, df.index[-1] + pd.Timedelta(minutes=5)), set())   # 5 cycles missed
    got = {(pd.Timestamp(r["signal_ts"]).isoformat(), r["setup"]) for r in j.pending_shadow()}
    assert _expected_firings(df) <= got


def test_bad_data_firings_are_flagged_and_left_out_of_the_stats():
    df = _bars(n=2000)
    j = Journal(":memory:")
    ShadowBook(j, FEE, SLIP).record_firings(_snap(df, df.index[-1] + pd.Timedelta(minutes=5), False), set())
    rows = j.pending_shadow()
    assert rows and all(r["data_ok"] == 0 for r in rows)
    j.db.execute("UPDATE shadow SET status = 'SETTLED', ret_bps = 10, exit_reason = 'time_stop'")
    assert j.settled_shadow() == [] and len(j.settled_shadow(include_bad_data=True)) == len(rows)
    assert any("left out" in line for line in report_lines(j))


def test_mark_on_a_closed_bar_tags_exactly_that_bar_and_stage_only_moves_forward():
    j = Journal(":memory:")
    book = ShadowBook(j, FEE, SLIP)
    t0 = pd.Timestamp("2026-12-01 10:00", tz="UTC")
    j.add_shadow(t0.isoformat(), "ETH/USD", "vwap_reclaim", 1, 1.0)
    book.mark("ETH/USD", "vwap_reclaim", t0.to_pydatetime(), "candidate", 0.62)
    book.mark("ETH/USD", "vwap_reclaim", t0.to_pydatetime(), "traded")
    book.mark("ETH/USD", "vwap_reclaim", t0.to_pydatetime(), "pass")     # a later, lower stage never overwrites
    r = j.pending_shadow()[0]
    assert r["stage"] == "traded" and r["confidence"] == 0.62


def test_mark_on_a_forming_bar_never_tags_an_earlier_firing():
    """No lookahead: a decision made during bar T must not be attached to the firing at T-1, whose shadow trade
    entered at T's open, before the decision."""
    df = _bars(n=2000)
    j = Journal(":memory:")
    book = ShadowBook(j, FEE, SLIP)
    closed_now = df.index[-2] + pd.Timedelta(minutes=5)      # df.index[-1] is forming
    book.record_firings(_snap(df, closed_now), set())
    forming = df.index[-1]
    j.add_shadow(df.index[-2].isoformat(), "ETH/USD", "trend_pullback", 0, 1.0)   # a firing on T-1
    book.mark("ETH/USD", "trend_pullback", forming.to_pydatetime(), "candidate", 0.7)
    book.mark("ETH/USD", "vwap_reclaim", forming.to_pydatetime(), "candidate", 0.6)
    assert all(r["confidence"] is None for r in j.pending_shadow())
    # Bar T closes. Only if a setup really fired on T does its row get the mark; else the mark is dropped.
    j.add_shadow(forming.isoformat(), "ETH/USD", "vwap_reclaim", 0, 1.0)
    book.record_firings(_snap(df, forming + pd.Timedelta(minutes=5)), set())
    rows = {(pd.Timestamp(r["signal_ts"]), r["setup"]): r for r in j.pending_shadow()}
    assert rows[(forming, "vwap_reclaim")]["confidence"] == 0.6
    assert rows[(df.index[-2], "trend_pullback")]["confidence"] is None
    assert all(k[1] != "vwap_reclaim" for k in book._pending)
    book._apply_pending(forming + pd.Timedelta(minutes=5 * 14))     # unfired marks expire after the lookback
    assert book._pending == {}


def test_settlement_never_uses_a_forming_bar():
    df = _bars(n=400)
    setup = SETUPS["vwap_reclaim"]
    j = Journal(":memory:")
    i = len(df) - 1 - setup.max_hold_bars           # its window ends exactly on the last bar
    j.add_shadow(df.index[i].isoformat(), "ETH/USD", setup.name, 0, 1.0)
    book = ShadowBook(j, FEE, SLIP)
    assert book.settle({"ETH/USD": df}, now=df.index[-1] + pd.Timedelta(minutes=2))["SETTLED"] == 0
    assert book.settle({"ETH/USD": df}, now=df.index[-1] + pd.Timedelta(minutes=5))["SETTLED"] == 1


def test_expired_firing_blocks_its_hold_window_like_the_backtest():
    df = _bars(n=300)
    setup = SETUPS["vwap_reclaim"]
    j = Journal(":memory:")
    gone = df.index[0] - pd.Timedelta(minutes=5 * 3)
    j.add_shadow(gone.isoformat(), "ETH/USD", setup.name, 0, 1.0)
    inside = gone + pd.Timedelta(minutes=5 * (setup.max_hold_bars - 1))    # within its window: skipped
    after = gone + pd.Timedelta(minutes=5 * (setup.max_hold_bars + 1))
    j.add_shadow(inside.isoformat(), "ETH/USD", setup.name, 0, 1.0)
    j.add_shadow(after.isoformat(), "ETH/USD", setup.name, 0, 1.0)
    counts = ShadowBook(j, FEE, SLIP).settle({"ETH/USD": df})
    assert counts == {"SETTLED": 1, "OVERLAP": 1, "EXPIRED": 1}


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
    assert stats[0].trades == len(rows) and stats[0].bars == len({r["signal_ts"] for r in rows})
    cal = calibration(j)
    assert cal["n"] == len(rows) and 0 <= cal["brier"] <= 1
    text = "\n".join(report_lines(j))
    assert "vwap_reclaim" in text and "calibration" in text


def test_held_mark_survives_a_data_outage_then_expires():
    j = Journal(":memory:")
    book = ShadowBook(j, FEE, SLIP)
    t = pd.Timestamp("2026-12-01 10:00", tz="UTC")
    book.mark("ETH/USD", "vwap_reclaim", t.to_pydatetime(), "candidate", 0.55)    # bar T forming
    book._apply_pending(t + pd.Timedelta(minutes=10))     # T closed, but no bars came back: keep the mark
    assert book._pending
    j.add_shadow(t.isoformat(), "ETH/USD", "vwap_reclaim", 0, 1.0)   # recorded on a later cycle
    book._apply_pending(t + pd.Timedelta(minutes=15))
    assert not book._pending and j.pending_shadow()[0]["confidence"] == 0.55
    book.mark("ETH/USD", "momentum_breakout", t.to_pydatetime(), "candidate", 0.5)  # T never fires for it
    book._apply_pending(t + pd.Timedelta(minutes=5 * 14))
    assert not book._pending


def test_old_shadow_table_is_migrated(tmp_path):
    import sqlite3
    path = tmp_path / "j.sqlite"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE shadow (id INTEGER PRIMARY KEY AUTOINCREMENT, signal_ts TEXT NOT NULL, "
               "asset TEXT NOT NULL, setup TEXT NOT NULL, validated INTEGER NOT NULL, atr REAL NOT NULL, "
               "recorded_at TEXT NOT NULL, stage TEXT NOT NULL DEFAULT 'fired', stage_rank INTEGER NOT NULL "
               "DEFAULT 0, confidence REAL, status TEXT NOT NULL DEFAULT 'PENDING', entry_ts TEXT, exit_ts TEXT, "
               "entry REAL, exit REAL, exit_reason TEXT, ret_bps REAL, r_multiple REAL, bars_held INTEGER, "
               "bench_bps REAL, alpha_bps REAL, settled_at TEXT, UNIQUE (asset, setup, signal_ts))")
    db.commit()
    db.close()
    j = Journal(path)
    assert j.add_shadow("2026-12-01T10:00:00+00:00", "ETH/USD", "vwap_reclaim", 0, 1.0) == 1
    assert j.pending_shadow()[0]["data_ok"] == 1
