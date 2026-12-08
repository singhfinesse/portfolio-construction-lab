"""
Portfolio Construction Lab
Walk-forward backtest of equal weight, min variance, risk parity and max Sharpe.
No lookahead: weights at each rebalance use only data available before that date.

Run:  pip install -r requirements.txt
      streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

TRADING_DAYS = 252
DEFAULT_TICKERS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ"]


# ----------------------------- data -----------------------------
@st.cache_data(show_spinner=False)
def load_prices(tickers, start, end):
    """Try yfinance; fall back to simulated correlated GBM so the app always runs."""
    try:
        import yfinance as yf
        df = yf.download(list(tickers), start=start, end=end,
                         auto_adjust=True, progress=False)["Close"]
        df = df.dropna(how="all").dropna(axis=1, thresh=int(len(df) * 0.9)).dropna()
        if df.shape[1] >= 3 and len(df) > 500:
            return df, "yfinance"
    except Exception:
        pass
    return simulate_prices(tickers, start, end), "simulated (GBM fallback)"


def simulate_prices(tickers, start, end, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(tickers)
    mu = rng.uniform(0.02, 0.10, n)
    vol = rng.uniform(0.08, 0.25, n)
    A = rng.normal(size=(n, n))
    corr = A @ A.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    corr = 0.5 * corr + 0.5 * np.eye(n)   # soften correlations
    w, v = np.linalg.eigh(corr)
    corr = v @ np.diag(np.clip(w, 1e-3, None)) @ v.T
    cov = np.outer(vol, vol) * corr / TRADING_DAYS
    rets = rng.multivariate_normal((mu - 0.5 * vol**2) / TRADING_DAYS, cov, size=len(idx))
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=tickers)


# --------------------------- optimizers --------------------------
def _cons():
    return [{"type": "eq", "fun": lambda w: w.sum() - 1}]


def equal_weight(mu, cov):
    n = len(mu)
    return np.ones(n) / n


def min_variance(mu, cov, max_w=1.0):
    n = len(mu)
    res = minimize(lambda w: w @ cov @ w, np.ones(n) / n, method="SLSQP",
                   bounds=[(0, max_w)] * n, constraints=_cons())
    return res.x if res.success else np.ones(n) / n


def risk_parity(mu, cov, max_w=1.0):
    n = len(mu)

    def obj(w):
        port_var = w @ cov @ w
        rc = w * (cov @ w) / port_var
        return np.sum((rc - 1 / n) ** 2)

    res = minimize(obj, np.ones(n) / n, method="SLSQP",
                   bounds=[(1e-4, max_w)] * n, constraints=_cons())
    return res.x if res.success else np.ones(n) / n


def max_sharpe(mu, cov, max_w=1.0, rf=0.0):
    n = len(mu)

    def neg_sharpe(w):
        vol = np.sqrt(w @ cov @ w)
        return -(w @ mu - rf) / vol

    res = minimize(neg_sharpe, np.ones(n) / n, method="SLSQP",
                   bounds=[(0, max_w)] * n, constraints=_cons())
    return res.x if res.success else np.ones(n) / n


STRATEGIES = {
    "Equal weight": equal_weight,
    "Min variance": min_variance,
    "Risk parity": risk_parity,
    "Max Sharpe": max_sharpe,
}


# --------------------------- backtester --------------------------
def backtest(prices, strategy_fn, lookback=252, rebalance=21, cost_bps=5.0, max_w=1.0):
    """Walk-forward: weights set on day t use returns strictly before t."""
    rets = prices.pct_change().dropna()
    dates = rets.index
    n = rets.shape[1]
    w = np.ones(n) / n
    port_rets, turnovers, weights_hist = [], [], []
    last_reb = None

    for i in range(lookback, len(dates)):
        if last_reb is None or (i - last_reb) >= rebalance:
            window = rets.iloc[i - lookback:i]           # data BEFORE day i only
            mu = window.mean().values * TRADING_DAYS
            cov = window.cov().values * TRADING_DAYS
            kwargs = {} if strategy_fn is equal_weight else {"max_w": max_w}
            new_w = strategy_fn(mu, cov, **kwargs)
            turnover = np.abs(new_w - w).sum()
            cost = turnover * cost_bps / 10_000
            w = new_w
            last_reb = i
            weights_hist.append(pd.Series(w, index=rets.columns, name=dates[i]))
        else:
            turnover, cost = 0.0, 0.0

        day_ret = float(w @ rets.iloc[i].values) - cost
        # let weights drift with returns between rebalances
        w = w * (1 + rets.iloc[i].values)
        w = w / w.sum()
        port_rets.append(day_ret)
        turnovers.append(turnover)

    out_idx = dates[lookback:]
    return (pd.Series(port_rets, index=out_idx),
            pd.Series(turnovers, index=out_idx),
            pd.DataFrame(weights_hist))


def metrics(r, turnover, rf=0.0):
    ann_ret = (1 + r).prod() ** (TRADING_DAYS / len(r)) - 1
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else np.nan
    curve = (1 + r).cumprod()
    mdd = (curve / curve.cummax() - 1).min()
    years = len(r) / TRADING_DAYS
    return {
        "Ann. return": ann_ret,
        "Ann. vol": ann_vol,
        "Sharpe": sharpe,
        "Max drawdown": mdd,
        "Calmar": ann_ret / abs(mdd) if mdd < 0 else np.nan,
        "Turnover / yr": turnover.sum() / years,
    }


# --------------------------- monte carlo -------------------------
def simulate_wealth(w0, contrib, years, mu, sigma, n=5000, seed=42):
    """Monthly GBM with contributions (negative = withdrawals). Returns (n, steps+1)."""
    rng = np.random.default_rng(seed)
    steps, dt = int(years * 12), 1 / 12
    z = rng.standard_normal((n, steps))
    g = np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
    W = np.empty((n, steps + 1))
    W[:, 0] = w0
    for t in range(steps):
        W[:, t + 1] = np.maximum(W[:, t] * g[:, t] + contrib / 12, 0)
    return W


def goal_surface(w0, years, sigma, goal, contribs, mus, n=1500, seed=1):
    """P(terminal wealth >= goal) over a grid of contribution x expected return."""
    rng = np.random.default_rng(seed)
    steps, dt = int(years * 12), 1 / 12
    ez = np.exp(sigma * np.sqrt(dt) * rng.standard_normal((n, steps)))   # common random numbers
    out = np.zeros((len(mus), len(contribs)))
    for i, mu in enumerate(mus):
        g = ez * np.exp((mu - 0.5 * sigma**2) * dt)
        for j, c in enumerate(contribs):
            w = np.full(n, float(w0))
            for t in range(steps):
                w = np.maximum(w * g[:, t] + c / 12, 0)
            out[i, j] = (w >= goal).mean()
    return out


def wealth_landscape(W, years, n_bins=70):
    """Probability density of wealth at each time slice -> surface (time x wealth)."""
    step = 6                                    # every 6 months
    idx = np.arange(0, W.shape[1], step)
    top = np.percentile(W[:, -1], 99)
    bins = np.linspace(0, top, n_bins + 1)
    centers = 0.5 * (bins[1:] + bins[:-1])
    Z = np.array([np.histogram(np.clip(W[:, k], 0, top), bins=bins)[0] / W.shape[0] for k in idx])
    Z = gaussian_filter(Z, sigma=(0.8, 1.2))
    return idx / 12, centers, Z


DARK = dict(template="plotly_dark", paper_bgcolor="#0b0f1a", font=dict(color="#e6e9f2"),
            margin=dict(l=0, r=0, t=50, b=0))


def render_monte_carlo(results):
    st.subheader("Monte Carlo wealth simulator")
    c1, c2, c3, c4 = st.columns(4)
    w0 = c1.number_input("Starting wealth ($)", 0, 50_000_000, 100_000, 10_000)
    contrib = c2.number_input("Annual contribution ($, negative = withdrawal)",
                              -2_000_000, 2_000_000, 12_000, 1_000)
    years = c3.slider("Horizon (years)", 5, 50, 30)
    goal = c4.number_input("Goal ($)", 10_000, 100_000_000, 1_000_000, 50_000)

    src = st.radio("Return assumptions", ["Manual"] + [f"From {n} backtest" for n in results],
                   horizontal=True)
    if src == "Manual":
        m1, m2 = st.columns(2)
        mu = m1.slider("Expected return (annual)", 0.0, 0.15, 0.07, 0.005)
        sigma = m2.slider("Volatility (annual)", 0.02, 0.40, 0.12, 0.005)
    else:
        r = results[src.replace("From ", "").replace(" backtest", "")][0]
        mu, sigma = float(r.mean() * TRADING_DAYS), float(r.std() * np.sqrt(TRADING_DAYS))
        st.info(f"Estimated from backtest returns: {mu:.2%} return, {sigma:.2%} volatility "
                f"(past data, so treat as optimistic).")
    n_sims = st.select_slider("Simulations", [1000, 2000, 5000, 10000], value=5000)

    W = simulate_wealth(w0, contrib, years, mu, sigma, n_sims)
    final = W[:, -1]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("P(reach goal)", f"{(final >= goal).mean():.1%}")
    k2.metric("Median final", f"${np.median(final):,.0f}")
    k3.metric("5th pct (bad luck)", f"${np.percentile(final, 5):,.0f}")
    k4.metric("95th pct (good luck)", f"${np.percentile(final, 95):,.0f}")

    # 1) 3D landscape
    t, wealth, Z = wealth_landscape(W, years)
    fig = go.Figure(go.Surface(
        x=t, y=wealth, z=Z.T, colorscale="Turbo", showscale=False,
        lighting=dict(ambient=0.5, diffuse=0.8, specular=0.4, roughness=0.5),
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1))))
    fig.update_layout(
        title="Wealth landscape: how outcomes spread out over time", height=620, **DARK,
        scene=dict(xaxis_title="Years", yaxis_title="Wealth ($)", zaxis_title="Probability",
                   bgcolor="#0b0f1a", camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)),
                   aspectratio=dict(x=1.3, y=1.3, z=0.6)))
    st.plotly_chart(fig, width='stretch')
    st.caption("Early on, outcomes cluster in a tall narrow ridge. Over time it flattens and "
               "stretches right: more upside, more uncertainty.")

    # 2) 3D probability-of-success surface
    st.markdown("#### Success landscape: contribution vs expected return")
    contribs = np.linspace(max(0, contrib * 0.25), max(contrib * 2.5, 5_000), 12)
    mus = np.linspace(0.02, 0.12, 12)
    with st.spinner("Building success surface..."):
        P = goal_surface(w0, years, sigma, goal, contribs, mus)
    fig2 = go.Figure(go.Surface(x=contribs, y=mus * 100, z=P * 100, colorscale="Viridis",
                                colorbar=dict(title="P(goal) %")))
    fig2.update_layout(
        title=f"Probability of reaching ${goal:,.0f} in {years} years", height=560, **DARK,
        scene=dict(xaxis_title="Annual contribution ($)", yaxis_title="Expected return (%)",
                   zaxis_title="P(goal) %", bgcolor="#0b0f1a",
                   camera=dict(eye=dict(x=1.7, y=-1.5, z=0.8))))
    st.plotly_chart(fig2, width='stretch')

    # 3) fan chart
    yrs = np.arange(W.shape[1]) / 12
    fig3 = go.Figure()
    for lo, hi, a in [(5, 95, 0.15), (25, 75, 0.30)]:
        fig3.add_trace(go.Scatter(x=yrs, y=np.percentile(W, hi, axis=0), line=dict(width=0),
                                  showlegend=False))
        fig3.add_trace(go.Scatter(x=yrs, y=np.percentile(W, lo, axis=0), fill="tonexty",
                                  line=dict(width=0), name=f"{lo}-{hi}th pct",
                                  fillcolor=f"rgba(0,200,255,{a})"))
    fig3.add_trace(go.Scatter(x=yrs, y=np.median(W, axis=0), name="Median",
                              line=dict(color="white", width=2)))
    fig3.add_hline(y=goal, line_dash="dash", line_color="#ff6b6b", annotation_text="Goal")
    fig3.update_layout(title="Fan chart", height=380, xaxis_title="Years",
                       yaxis_title="Wealth ($)", **DARK)
    st.plotly_chart(fig3, width='stretch')
    st.caption("Simplified model: constant return and volatility, lognormal monthly returns, "
               "no taxes or fees. Real markets have fat tails and changing regimes.")


# ------------------------------- UI -------------------------------
st.set_page_config(page_title="Portfolio Construction Lab", layout="wide")
st.title("Portfolio Construction Lab")

with st.sidebar:
    st.header("Backtest settings")
    tickers = st.text_input("Tickers (comma separated)", ",".join(DEFAULT_TICKERS))
    tickers = tuple(t.strip().upper() for t in tickers.split(",") if t.strip())
    start = st.date_input("Start", pd.Timestamp("2010-01-01")).strftime("%Y-%m-%d")
    end = st.date_input("End", pd.Timestamp.today()).strftime("%Y-%m-%d")
    lookback = st.slider("Estimation window (trading days)", 60, 756, 252, 21)
    rebalance = st.slider("Rebalance every N days", 5, 126, 21, 1)
    cost_bps = st.slider("Transaction cost (bps of turnover)", 0.0, 50.0, 5.0, 0.5)
    max_w = st.slider("Max weight per asset", 0.10, 1.0, 0.40, 0.05)
    chosen = st.multiselect("Strategies", list(STRATEGIES), default=list(STRATEGIES))

prices, source = load_prices(tickers, start, end)
results = {}
if len(prices) > lookback + 50:
    for name in chosen:
        results[name] = backtest(prices, STRATEGIES[name], lookback, rebalance, cost_bps, max_w)

tab1, tab2 = st.tabs(["Backtest", "Monte Carlo (3D)"])

with tab1:
    st.caption("Walk-forward backtest: weights are estimated only on past data at every "
               "rebalance (no lookahead).")
    st.write(f"**Data source:** {source} | **Assets:** {', '.join(prices.columns)} | "
             f"**Range:** {prices.index[0].date()} to {prices.index[-1].date()}")
    if len(prices) <= lookback + 50:
        st.error("Not enough history for this window. Shorten the window or widen the dates.")
    elif not results:
        st.info("Pick at least one strategy in the sidebar.")
    else:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for name, (r, _, _) in results.items():
            ((1 + r).cumprod()).plot(ax=ax, label=name, lw=1.6)
        ax.set_title("Growth of $1 (net of transaction costs)")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)

        table = pd.DataFrame({n: metrics(r, t) for n, (r, t, _) in results.items()}).T
        fmt = {"Ann. return": "{:.2%}", "Ann. vol": "{:.2%}", "Sharpe": "{:.2f}",
               "Max drawdown": "{:.2%}", "Calmar": "{:.2f}", "Turnover / yr": "{:.1f}x"}
        st.subheader("Performance")
        st.dataframe(table.style.format(fmt), width='stretch')

        fig2, ax2 = plt.subplots(figsize=(10, 3))
        for name, (r, _, _) in results.items():
            c = (1 + r).cumprod()
            (c / c.cummax() - 1).plot(ax=ax2, label=name, lw=1.2)
        ax2.set_title("Drawdowns")
        ax2.legend()
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)

        st.subheader("Why did it do that? Weights over time")
        pick = st.selectbox("Strategy", [n for n in results if n != "Equal weight"]
                            or list(results))
        wdf = results[pick][2]
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        ax3.stackplot(wdf.index, wdf.T.values, labels=wdf.columns, alpha=0.9)
        ax3.set_ylim(0, 1)
        ax3.set_title(f"{pick}: weights at each rebalance")
        ax3.legend(loc="upper left", ncol=5, fontsize=7)
        st.pyplot(fig3)
        st.caption("Past performance is not predictive. Max Sharpe is very sensitive to noisy "
                   "return estimates, which is why the max-weight cap matters.")

with tab2:
    render_monte_carlo(results)
