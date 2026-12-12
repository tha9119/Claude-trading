"""Live signals use closed bars only, as the setups and the Backtest gate assume."""
import pandas as pd

from tradebot.agents.base import AgentContext
from tradebot.agents.market_data import MarketDataAgent
from tradebot.contracts import utcnow
from tradebot.data.providers import SyntheticProvider, closed_bars
from tradebot.journal import Journal
from tradebot.llm import LLMClient
from tradebot.strategies import active_setups


class FormingBarProvider(SyntheticProvider):
    """Like Alpaca: returns the bar still forming, here with a spike no closed bar has."""

    def bars(self, asset, timeframe_minutes, limit=None, start=None, end=None):
        df = super().bars(asset, timeframe_minutes, limit, start, end)
        last = df.iloc[-1]
        spike = pd.DataFrame({"open": [last.close], "high": [last.close * 1.08], "low": [last.close],
                              "close": [last.close * 1.07], "volume": [last.volume * 40]},
                             index=[utcnow().replace(second=0, microsecond=0)])
        return pd.concat([df, spike])


def test_closed_bars_keeps_only_bars_whose_period_has_ended():
    idx = pd.date_range("2026-12-01 10:00", periods=4, freq="5min", tz="UTC")
    df = pd.DataFrame({"close": [1, 2, 3, 4]}, index=idx)
    assert list(closed_bars(df, 5, idx[-1] + pd.Timedelta(minutes=4)).close) == [1, 2, 3]
    assert list(closed_bars(df, 5, idx[-1] + pd.Timedelta(minutes=5)).close) == [1, 2, 3, 4]


def test_snapshot_never_reads_the_forming_bar(settings):
    journal = Journal(":memory:")
    ctx = AgentContext(settings, LLMClient(settings.llm, journal, offline=True), journal)
    provider = FormingBarProvider(seed=3)
    snap = MarketDataAgent(ctx, provider).snapshot()
    assert snap.assets
    for asset, st in snap.assets.items():
        df = snap.bars[asset]
        assert df.index[-1] + pd.Timedelta(minutes=settings.bar_timeframe_minutes) <= pd.Timestamp(snap.ts)
        assert df["close"].iloc[-1] == SyntheticProvider(seed=3).bars(asset, 5, limit=10)["close"].iloc[-1]
        assert st.active_setups == active_setups(df)


def test_lookback_covers_the_longest_indicator_warm_up(settings):
    # ema(close, 288) with adjust=False keeps (1 - 2/289) ** n of its first value after n bars
    assert (1 - 2 / 289) ** (settings.bars_lookback - 1) < 1e-3


def test_order_book_levels_parse_with_old_and_new_alpaca_field_names():
    from types import SimpleNamespace as NS

    from tradebot.data.providers import book_top
    new = book_top([NS(price=100.0, size=2.0), NS(price=99.0, size=2.0)], [NS(price=101.0, size=1.0)])
    old = book_top([NS(p=100.0, s=2.0), NS(p=99.0, s=2.0)], [NS(p=101.0, s=1.0)])
    assert new == old
    assert (new.bid, new.ask, new.bid_size, new.ask_size) == (100.0, 101.0, 2.0, 1.0)
    assert abs(new.imbalance - 0.6) < 1e-9
    assert book_top([], []).bid == 0.0          # empty book does not crash; it is flagged as bad data


def test_alpaca_orderbook_model_parses():
    pytest = __import__("pytest")
    models = pytest.importorskip("alpaca.data.models.orderbooks")
    from tradebot.data.providers import book_top
    q = models.OrderbookQuote          # built from the API's raw keys p/s, read as .price/.size in >= 0.45
    top = book_top([q(p=100.0, s=1.0)], [q(p=101.0, s=1.0)])
    assert (top.bid, top.ask) == (100.0, 101.0)
