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
