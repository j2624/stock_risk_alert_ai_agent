"""
VaR backtest for the Stock Risk Alert AI Agent.

For every stock, the GARCH(1,1) Student-t model used by the live engine is
re-run day by day on past data only (no peeking at the future). Each day's
one-day VaR 95% and VaR 99% forecast is then compared with the loss that
really happened the next trading day.

A good model should be "breached" (real loss bigger than VaR) on about 5% of
days at 95% and about 1% of days at 99%.

Tests reported
- Breach rate at 95% and 99%
- Kupiec POF test: is the breach rate consistent with 5% / 1%?
- Christoffersen independence test: do breaches cluster together?
- Basel traffic light (99%, last 250 days): green 0-4, yellow 5-9, red 10+
- Expected Shortfall check: average real loss on breach days vs average ES
- Signal check: do Red days really move more than Green days?

Run on Kaggle or Colab (internet on):
    !pip install yfinance arch
    !python var_backtest.py
Outputs are written to ./backtest_results/
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import chi2, t

warnings.filterwarnings("ignore")

TICKERS = [
    # United States
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "JNJ", "XOM", "NFLX",
    # United Kingdom
    "HSBA.L", "BP.L", "ULVR.L",
    # India
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS",
    # Germany, Japan, Hong Kong
    "SAP.DE", "7203.T", "0700.HK",
]

WINDOW = 1000        # trading days used for each fit (about 4 years)
TEST_DAYS = 750      # trading days tested (about 3 years)
REFIT_EVERY = 20     # refit parameters every 20 days; variance updates daily
GREEN_MAX = 2.42     # VaR 95% thresholds used by the live engine
RED_MIN = 4.26


def load_returns(ticker):
    import yfinance as yf
    raw = yf.download(ticker, period="10y", interval="1d",
                      auto_adjust=False, progress=False)
    if raw.empty:
        raise ValueError("no data")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    close = raw["Close"].astype(float)
    if "Adj Close" in raw.columns:
        adj = raw["Adj Close"].astype(float)
        adj = adj.fillna(close * (adj / close).ffill())
    else:
        adj = close
    adj = adj[~adj.index.duplicated(keep="last")].sort_index()
    adj = adj.replace([np.inf, -np.inf], np.nan).dropna()
    adj = adj[adj > 0]
    return (np.log(adj).diff() * 100).dropna()


def synthetic_returns(seed, n=WINDOW + TEST_DAYS + 50):
    # Simulated GARCH Student-t returns, used only to self-test this script.
    rng = np.random.default_rng(seed)
    omega, alpha, beta, nu, mu = 0.03, 0.08, 0.90, 6.0, 0.05
    var, out = omega / (1 - alpha - beta), []
    scale = np.sqrt((nu - 2) / nu)
    for _ in range(n):
        e = rng.standard_t(nu) * scale
        r = mu + np.sqrt(var) * e
        out.append(r)
        var = omega + alpha * (r - mu) ** 2 + beta * var
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(out, index=idx)


VARIANTS = {
    # name: (o, dist, buffer)
    "GARCH-t (live engine)": (0, "t", 1.00),
    "GJR-GARCH-t": (1, "t", 1.00),
    "GJR-GARCH skew-t": (1, "skewt", 1.00),
    "GARCH-t +10% buffer": (0, "t", 1.10),
}

_GRID = (np.arange(1, 401) - 0.5) / 400


def var_es(res, mu, sigma, level, buffer=1.0):
    # VaR and ES from the fitted (standardised) distribution; ES by averaging the tail quantiles.
    dist = res.model.distribution
    k = dist.num_params
    dparams = res.params.iloc[-k:].to_numpy() if k else None
    a = 1 - level
    q = float(dist.ppf(a, dparams))
    tail = np.asarray(dist.ppf(a * _GRID, dparams), dtype=float)
    var = -(mu + sigma * q) * buffer
    es = -(mu + sigma * tail.mean()) * buffer
    return var, es


def rolling_forecasts(returns, o=0, dist="t", buffer=1.0):
    n = len(returns)
    start = n - TEST_DAYS
    if start < WINDOW:
        raise ValueError(f"need {WINDOW + TEST_DAYS} days, have {n}")
    rows = []
    for block in range(start, n, REFIT_EVERY):
        first = block - WINDOW
        end = min(block + REFIT_EVERY, n)
        sample = returns.iloc[first:end]
        model = arch_model(sample, mean="Constant", vol="GARCH",
                           p=1, o=o, q=1, dist=dist)
        res = model.fit(disp="off", last_obs=WINDOW)
        if res.convergence_flag != 0:
            continue
        mu = float(res.params["mu"])
        # Forecast for day k uses data up to day k-1 with fixed parameters.
        fc = res.forecast(horizon=1, start=WINDOW - 1, reindex=False)
        var_path = fc.variance["h.1"].to_numpy()
        for j in range(end - block):
            sigma = float(np.sqrt(var_path[j]))
            v95, e95 = var_es(res, mu, sigma, 0.95, buffer)
            v99, e99 = var_es(res, mu, sigma, 0.99, buffer)
            actual = float(sample.iloc[WINDOW + j])
            rows.append({
                "date": sample.index[WINDOW + j],
                "return_pct": actual,
                "VaR95": v95, "ES95": e95, "VaR99": v99, "ES99": e99,
            })
    df = pd.DataFrame(rows).set_index("date")
    df["loss"] = -df["return_pct"]
    df["breach95"] = df["loss"] > df["VaR95"]
    df["breach99"] = df["loss"] > df["VaR99"]
    df["signal"] = np.where(df["VaR95"] <= GREEN_MAX, "GREEN",
                            np.where(df["VaR95"] >= RED_MIN, "RED", "AMBER"))
    return df


def kupiec(hits, p):
    n, x = len(hits), int(hits.sum())
    if n == 0:
        return np.nan
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = ((n - x) * np.log(1 - ph) if ph < 1 else 0) + (x * np.log(ph) if x > 0 else 0)
    return float(1 - chi2.cdf(-2 * (ll0 - ll1), 1))


def christoffersen(hits):
    h = hits.astype(int).to_numpy()
    n00 = n01 = n10 = n11 = 0
    for a, b in zip(h[:-1], h[1:]):
        if a == 0 and b == 0: n00 += 1
        elif a == 0 and b == 1: n01 += 1
        elif a == 1 and b == 0: n10 += 1
        else: n11 += 1
    if n01 + n11 == 0:
        return 1.0
    p01 = n01 / (n00 + n01) if n00 + n01 else 0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(k, q):
        return k * np.log(q) if k > 0 and q > 0 else 0.0

    l0 = ll(n00 + n10, 1 - p) + ll(n01 + n11, p)
    l1 = ll(n00, 1 - p01) + ll(n01, p01) + ll(n10, 1 - p11) + ll(n11, p11)
    return float(1 - chi2.cdf(-2 * (l0 - l1), 1))


def basel_zone(hits99):
    x = int(hits99.iloc[-250:].sum())
    return x, ("GREEN" if x <= 4 else "YELLOW" if x <= 9 else "RED")


def summarise(ticker, df):
    b95, b99 = df["breach95"], df["breach99"]
    k95, k99 = kupiec(b95, 0.05), kupiec(b99, 0.01)
    c95 = christoffersen(b95)
    bx, zone = basel_zone(b99)
    es_ratio = (df.loc[b95, "loss"].mean() / df.loc[b95, "ES95"].mean()
                if b95.any() else np.nan)
    move = df.groupby("signal")["return_pct"].apply(lambda s: s.abs().mean())
    days = df["signal"].value_counts()
    return {
        "ticker": ticker,
        "days_tested": len(df),
        "from": df.index.min().date(), "to": df.index.max().date(),
        "breach_rate_95_pct": round(100 * b95.mean(), 2),
        "breach_rate_99_pct": round(100 * b99.mean(), 2),
        "kupiec_p_95": round(k95, 3),
        "kupiec_p_99": round(k99, 3),
        "christoffersen_p_95": round(c95, 3),
        "basel_breaches_250d": bx, "basel_zone": zone,
        "es95_ratio": round(es_ratio, 2) if pd.notna(es_ratio) else None,
        "pass_95": bool(k95 >= 0.05 and c95 >= 0.05),
        "pass_99": bool(k99 >= 0.05),
        "green_days": int(days.get("GREEN", 0)),
        "amber_days": int(days.get("AMBER", 0)),
        "red_days": int(days.get("RED", 0)),
        "avg_move_green": round(move.get("GREEN", np.nan), 2),
        "avg_move_amber": round(move.get("AMBER", np.nan), 2),
        "avg_move_red": round(move.get("RED", np.nan), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="self-test on simulated data (no internet)")
    ap.add_argument("--tickers", nargs="*", default=None)
    ap.add_argument("--out", default="backtest_results")
    ap.add_argument("--compare", action="store_true",
                    help="compare the live model with improved variants")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tickers = args.tickers or (["SIM1", "SIM2", "SIM3"] if args.synthetic else TICKERS)
    if args.compare:
        return compare(tickers, args)
    summaries, all_days = [], []
    for i, tk in enumerate(tickers):
        try:
            r = synthetic_returns(i) if args.synthetic else load_returns(tk)
            df = rolling_forecasts(r)
            s = summarise(tk, df)
            summaries.append(s)
            all_days.append(df.assign(ticker=tk))
            print(f"{tk:12s} 95%: {s['breach_rate_95_pct']:5.2f}%  "
                  f"99%: {s['breach_rate_99_pct']:5.2f}%  "
                  f"Basel {s['basel_zone']:6s} "
                  f"{'PASS' if s['pass_95'] and s['pass_99'] else 'CHECK'}")
        except Exception as e:
            print(f"{tk:12s} skipped: {e}")

    if not summaries:
        print("No results.")
        return
    summ = pd.DataFrame(summaries)
    days = pd.concat(all_days)
    summ.to_csv(f"{args.out}/summary_by_stock.csv", index=False)
    days.to_csv(f"{args.out}/daily_forecasts.csv")

    b95, b99 = days["breach95"], days["breach99"]
    move = days.groupby("signal")["return_pct"].apply(lambda s: s.abs().mean())
    big = days.groupby("signal")["loss"].apply(lambda s: (s > 3).mean() * 100)
    overall = {
        "stocks_tested": len(summ),
        "stock_days_tested": len(days),
        "breach_rate_95_pct": round(100 * b95.mean(), 2),
        "breach_rate_99_pct": round(100 * b99.mean(), 2),
        "stocks_passing_95": int(summ["pass_95"].sum()),
        "stocks_passing_99": int(summ["pass_99"].sum()),
        "basel_green_stocks": int((summ["basel_zone"] == "GREEN").sum()),
        "avg_move_green": round(move.get("GREEN", np.nan), 2),
        "avg_move_amber": round(move.get("AMBER", np.nan), 2),
        "avg_move_red": round(move.get("RED", np.nan), 2),
        "pct_days_loss_over_3pct_green": round(big.get("GREEN", np.nan), 2),
        "pct_days_loss_over_3pct_amber": round(big.get("AMBER", np.nan), 2),
        "pct_days_loss_over_3pct_red": round(big.get("RED", np.nan), 2),
    }
    pd.Series(overall).to_csv(f"{args.out}/overall.csv", header=["value"])

    print("\n===== OVERALL =====")
    for k, v in overall.items():
        print(f"{k:32s} {v}")
    print(f"\nFiles saved in {args.out}/  (send overall.csv and summary_by_stock.csv)")


def compare(tickers, args):
    data = {}
    for i, tk in enumerate(tickers):
        try:
            data[tk] = synthetic_returns(i) if args.synthetic else load_returns(tk)
        except Exception as e:
            print(f"{tk:12s} skipped: {e}")
    table = []
    for name, (o, dist, buf) in VARIANTS.items():
        summ, days = [], []
        for tk, r in data.items():
            try:
                df = rolling_forecasts(r, o=o, dist=dist, buffer=buf)
                summ.append(summarise(tk, df))
                days.append(df)
            except Exception as e:
                print(f"{name} / {tk} skipped: {e}")
        if not summ:
            continue
        summ, days = pd.DataFrame(summ), pd.concat(days)
        big = days.groupby("signal")["loss"].apply(lambda s: (s > 3).mean() * 100)
        table.append({
            "model": name,
            "breach_95_pct": round(100 * days["breach95"].mean(), 2),
            "breach_99_pct": round(100 * days["breach99"].mean(), 2),
            "pass_95": f"{int(summ['pass_95'].sum())}/{len(summ)}",
            "pass_99": f"{int(summ['pass_99'].sum())}/{len(summ)}",
            "basel_green": f"{int((summ['basel_zone'] == 'GREEN').sum())}/{len(summ)}",
            "basel_red": int((summ["basel_zone"] == "RED").sum()),
            "avg_VaR95": round(days["VaR95"].mean(), 2),
            "bigloss_green": round(big.get("GREEN", np.nan), 2),
            "bigloss_red": round(big.get("RED", np.nan), 2),
        })
        summ.to_csv(f"{args.out}/compare_{name.split()[0].replace('/', '')}_{dist}_{buf}.csv", index=False)
        print(f"done: {name}")
    out = pd.DataFrame(table)
    out.to_csv(f"{args.out}/model_comparison.csv", index=False)
    print("\n===== MODEL COMPARISON (targets: 5% and 1%) =====")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
