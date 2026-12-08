# Portfolio Construction Lab

An interactive tool for comparing portfolio construction methods and projecting long-term wealth outcomes. Built with Python and Streamlit.

## Features

**Walk-forward backtester**
- Compares equal weight, minimum variance, risk parity, and max Sharpe portfolios
- No lookahead: weights at each rebalance use only past data
- Includes transaction costs, weight drift, and a per-asset weight cap
- Reports annualized return, volatility, Sharpe, max drawdown, Calmar, and turnover
- Weights-over-time chart to see why each strategy allocated the way it did

**3D Monte Carlo wealth simulator**
- Simulates thousands of wealth paths with contributions or withdrawals
- 3D wealth landscape showing how outcomes spread over time
- 3D success surface: probability of hitting a goal across contribution and return assumptions
- Fan chart with percentile bands
- Return and volatility can be set manually or estimated from a backtested strategy

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

Data comes from `yfinance`. If the download fails, the app falls back to simulated prices so it still runs.

## Limitations

- Monte Carlo assumes constant return and volatility with lognormal returns, so it understates fat tails and regime changes
- Max Sharpe is sensitive to noisy return estimates, which is why the weight cap matters
- Backtest results are historical and not predictive
