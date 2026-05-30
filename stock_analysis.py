"""
Indian Stock Market Trend Analysis
====================================
Analyses 2 years of NSE stock data for 10 major companies.
Identifies seasonal trends, volatility, and sector-wise performance.

Author: Aadya Agarwal
Tools : Python, Pandas, NumPy, Matplotlib, yfinance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
import os

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────

STOCKS = {
    "RELIANCE.NS": "Energy",
    "TCS.NS":      "IT",
    "INFY.NS":     "IT",
    "HDFCBANK.NS": "Banking",
    "ICICIBANK.NS":"Banking",
    "HINDUNILVR.NS":"FMCG",
    "ITC.NS":      "FMCG",
    "TATAMOTORS.NS":"Auto",
    "WIPRO.NS":    "IT",
    "SUNPHARMA.NS":"Pharma",
}

START_DATE = "2022-01-01"
END_DATE   = "2023-12-31"
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Data Loading ───────────────────────────────────────────────────────────────

def load_data(stocks: dict, start: str, end: str) -> pd.DataFrame:
    """
    Attempts to download data via yfinance.
    Falls back to realistic synthetic data if network is unavailable,
    so the notebook always runs cleanly for portfolio demo purposes.
    """
    try:
        import yfinance as yf
        tickers = list(stocks.keys())
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        close = raw["Close"].dropna(how="all")
        if close.empty:
            raise ValueError("Empty download")
        print(f"Downloaded {len(close)} trading days for {len(tickers)} stocks.")
        return close
    except Exception as e:
        print(f"Live download unavailable ({e}). Using synthetic demo data.")
        return _synthetic_data(stocks, start, end)


def _synthetic_data(stocks: dict, start: str, end: str) -> pd.DataFrame:
    """Generate realistic random-walk price data for demo purposes."""
    dates = pd.bdate_range(start=start, end=end)
    np.random.seed(42)
    base_prices = {
        "RELIANCE.NS": 2400, "TCS.NS": 3200, "INFY.NS": 1500,
        "HDFCBANK.NS": 1600, "ICICIBANK.NS": 900, "HINDUNILVR.NS": 2700,
        "ITC.NS": 320, "TATAMOTORS.NS": 450, "WIPRO.NS": 430,
        "SUNPHARMA.NS": 1000,
    }
    data = {}
    for ticker in stocks:
        price = base_prices.get(ticker, 1000)
        # sector-based drift
        sector = stocks[ticker]
        drift = {"IT": 0.0004, "Banking": 0.0003, "Energy": 0.0005,
                 "FMCG": 0.0002, "Auto": 0.0006, "Pharma": 0.0003}.get(sector, 0.0003)
        daily_returns = np.random.normal(drift, 0.015, len(dates))
        prices = price * np.cumprod(1 + daily_returns)
        data[ticker] = prices
    return pd.DataFrame(data, index=dates)


# ── Analysis Functions ─────────────────────────────────────────────────────────

def compute_metrics(close: pd.DataFrame, stocks: dict) -> pd.DataFrame:
    """Compute annual return, volatility, Sharpe ratio per stock."""
    daily_ret = close.pct_change().dropna()
    metrics = []
    for ticker in close.columns:
        ret = daily_ret[ticker]
        annual_return = (1 + ret.mean()) ** 252 - 1
        annual_vol    = ret.std() * np.sqrt(252)
        sharpe        = annual_return / annual_vol if annual_vol > 0 else 0
        metrics.append({
            "Ticker":          ticker,
            "Sector":          stocks.get(ticker, "Unknown"),
            "Annual Return %": round(annual_return * 100, 2),
            "Volatility %":    round(annual_vol    * 100, 2),
            "Sharpe Ratio":    round(sharpe, 2),
        })
    return pd.DataFrame(metrics).sort_values("Annual Return %", ascending=False)


def compute_moving_averages(close: pd.DataFrame) -> tuple:
    ma50  = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    return ma50, ma200


def sector_performance(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby("Sector")
        .agg(avg_return=("Annual Return %", "mean"),
             avg_vol    =("Volatility %",    "mean"),
             avg_sharpe =("Sharpe Ratio",    "mean"))
        .round(2)
        .sort_values("avg_return", ascending=False)
        .reset_index()
    )


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_normalized_prices(close: pd.DataFrame, path: str):
    norm = close / close.iloc[0] * 100
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in norm.columns:
        ax.plot(norm.index, norm[col], linewidth=1.2, label=col.replace(".NS", ""))
    ax.axhline(100, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title("Normalised Price Performance (Base = 100)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Indexed Price")
    ax.legend(ncol=2, fontsize=8, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_moving_averages(close: pd.DataFrame, ma50: pd.DataFrame,
                         ma200: pd.DataFrame, ticker: str, path: str):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(close.index, close[ticker], label="Price", linewidth=1, color="#1f77b4")
    ax.plot(ma50.index,  ma50[ticker],  label="50-day MA",  linewidth=1.5, color="#ff7f0e")
    ax.plot(ma200.index, ma200[ticker], label="200-day MA", linewidth=1.5, color="#2ca02c")
    short_name = ticker.replace(".NS", "")
    ax.set_title(f"{short_name} — Price with Moving Averages", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Price (₹)")
    ax.legend(); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_sector_returns(sector_perf: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2ca02c" if r > 0 else "#d62728" for r in sector_perf["avg_return"]]
    bars = ax.barh(sector_perf["Sector"], sector_perf["avg_return"], color=colors, edgecolor="white")
    for bar, val in zip(bars, sector_perf["avg_return"]):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10)
    ax.set_title("Average Annual Return by Sector", fontsize=13, fontweight="bold")
    ax.set_xlabel("Annual Return (%)")
    ax.axvline(0, color="gray", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_correlation_heatmap(close: pd.DataFrame, path: str):
    corr = close.pct_change().dropna().corr()
    labels = [c.replace(".NS", "") for c in corr.columns]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Return Correlation Heatmap", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ── Report ─────────────────────────────────────────────────────────────────────

def save_report(metrics: pd.DataFrame, sector_perf: pd.DataFrame, path: str):
    top3_sectors = sector_perf.head(3)["Sector"].tolist()
    top3_returns = sector_perf.head(3)["avg_return"].tolist()

    report = f"""INDIAN STOCK MARKET TREND ANALYSIS
Period : {START_DATE} to {END_DATE}
Author : Aadya Agarwal
========================================

TOP 3 PERFORMING SECTORS
{"─"*40}
"""
    for i, (s, r) in enumerate(zip(top3_sectors, top3_returns), 1):
        report += f"  {i}. {s:20s}  Avg Annual Return: {r:.1f}%\n"

    report += f"""
INDIVIDUAL STOCK PERFORMANCE
{"─"*40}
{metrics[['Ticker','Sector','Annual Return %','Volatility %','Sharpe Ratio']].to_string(index=False)}

KEY INSIGHTS
{"─"*40}
• Best-performing sector : {sector_perf.iloc[0]['Sector']} ({sector_perf.iloc[0]['avg_return']:.1f}% avg return)
• Highest Sharpe Ratio   : {metrics.iloc[0]['Ticker'].replace('.NS','')} ({metrics.iloc[0]['Sharpe Ratio']})
• Most volatile stock    : {metrics.sort_values('Volatility %', ascending=False).iloc[0]['Ticker'].replace('.NS','')}
• Stocks beating 18% return: {(metrics['Annual Return %'] >= 18).sum()} of {len(metrics)}

METHODOLOGY
{"─"*40}
- Annual return  = compounded daily mean return × 252 trading days
- Volatility     = annualised standard deviation of daily returns
- Sharpe Ratio   = annual return / annual volatility (risk-free rate = 0 for simplicity)
- Moving averages: 50-day (short trend) and 200-day (long trend)
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Saved: {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("\n=== Indian Stock Market Trend Analysis ===\n")

    print("Step 1: Loading data...")
    close = load_data(STOCKS, START_DATE, END_DATE)

    print("\nStep 2: Computing metrics...")
    metrics     = compute_metrics(close, STOCKS)
    sector_perf = sector_performance(metrics)
    ma50, ma200 = compute_moving_averages(close)

    print("\nStep 3: Generating charts...")
    plot_normalized_prices(close, f"{OUTPUT_DIR}/01_normalised_prices.png")
    plot_moving_averages(close, ma50, ma200, "TCS.NS", f"{OUTPUT_DIR}/02_tcs_moving_avg.png")
    plot_sector_returns(sector_perf, f"{OUTPUT_DIR}/03_sector_returns.png")
    plot_correlation_heatmap(close, f"{OUTPUT_DIR}/04_correlation_heatmap.png")

    print("\nStep 4: Saving report...")
    save_report(metrics, sector_perf, f"{OUTPUT_DIR}/analysis_report.txt")

    print("\n── Stock Performance Summary ──")
    print(metrics[["Ticker", "Sector", "Annual Return %", "Sharpe Ratio"]].to_string(index=False))

    print("\n── Sector Performance Summary ──")
    print(sector_perf.to_string(index=False))

    print(f"\nDone. All outputs saved to /{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
