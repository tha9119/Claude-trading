# Tradebot: a multi-agent Claude crypto swing-trading bot

Fifteen cooperating agents (an Opus 5.5 orchestrator plus Haiku/Sonnet specialists) trade crypto swings
lasting minutes to 4 hours on Alpaca, **paper first**. Hard risk limits are enforced in code. Every trade is
journaled with its full reasoning, and every result feeds back into the system.

> ⚠️ Experimental software. Nothing here is financial advice and no profitability is promised. Run it in paper
> mode until the built-in promotion gate passes, then risk only money you can afford to lose.

## Quick start (local machine; full guide in [docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md))
```bash
bash scripts/setup_local.sh        # venv, install, tests (Windows: scripts\setup_local.ps1)
source .venv/bin/activate
python3 -m pytest -q                                   # offline tests (no network, no AI spend)
tradebot --mode simulated --offline validate           # backtest gate on synthetic data
tradebot --mode simulated --offline cycle              # one dry-run cycle, no API calls

claude                  # once: log in with your Claude subscription (the AI agents use it, no API key)
cp .env.example .env    # add ALPACA_API_KEY, ALPACA_SECRET_KEY (paper), DISCORD_WEBHOOK_URL
tradebot llm-check && tradebot notify-test
tradebot validate       # backtest gate on real Alpaca history
bash scripts/run_local.sh   # paper trading loop with logs in data/tradebot.log
tradebot report         # P&L, validated setups, promotion verdict, LLM spend
tradebot shadow         # forward results of every setup firing (traded or not) + AI confidence calibration
tradebot export data/trades.csv
```

## Docs
- [docs/ASSESSMENT.md](docs/ASSESSMENT.md): does this design make sense, and can it be profitable?
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): pipeline, principles, modules, models
- [docs/AGENTS.md](docs/AGENTS.md): each agent's spec and the trade-journal fields
- [docs/SDLC.md](docs/SDLC.md): agentic development and strategy-promotion lifecycle
- [docs/OPEN_QUESTIONS.md](docs/OPEN_QUESTIONS.md): decisions made and still needed
- [docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md): install, run as a service, what happens when the PC sleeps
- [CLAUDE.md](CLAUDE.md) and [.claude/](.claude): context and sub-agents for Claude Code
- [HANDOFF_PROMPT.md](HANDOFF_PROMPT.md): paste into a new Claude session or account to continue
