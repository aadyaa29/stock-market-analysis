# Indian Stock Market Trend Analysis

Analyses 2 years of NSE (National Stock Exchange) price data for 10 major Indian companies across 5 sectors — identifying trends, volatility patterns, and sector-wise performance.

## What this project does

- Downloads historical stock data using `yfinance` (falls back to synthetic data if offline)
- Calculates annual return, volatility, and Sharpe ratio for each stock
- Builds sector-level performance comparisons
- Plots normalised price charts, moving averages, and a correlation heatmap
- Saves a plain-English analysis report

## Stocks covered

| Ticker | Company | Sector |
|--------|---------|--------|
| RELIANCE.NS | Reliance Industries | Energy |
| TCS.NS | Tata Consultancy Services | IT |
| INFY.NS | Infosys | IT |
| HDFCBANK.NS | HDFC Bank | Banking |
| ICICIBANK.NS | ICICI Bank | Banking |
| HINDUNILVR.NS | Hindustan Unilever | FMCG |
| ITC.NS | ITC Limited | FMCG |
| TATAMOTORS.NS | Tata Motors | Auto |
| WIPRO.NS | Wipro | IT |
| SUNPHARMA.NS | Sun Pharmaceutical | Pharma |

## Output

Running the script generates 4 charts + 1 report in the `output/` folder:

- `01_normalised_prices.png` — all 10 stocks indexed to 100
- `02_tcs_moving_avg.png` — 50-day and 200-day moving averages
- `03_sector_returns.png` — bar chart of sector average returns
- `04_correlation_heatmap.png` — return correlation matrix
- `analysis_report.txt` — plain-text summary with insights

## How to run

```bash
pip install pandas numpy matplotlib yfinance
python stock_analysis.py
```

## Key findings (from synthetic demo run)

- IT sector showed the highest average annual return
- Banking stocks showed the most stable (low volatility) performance
- High correlation between INFY and WIPRO — expected given same sector

## Tools used

`Python` · `Pandas` · `NumPy` · `Matplotlib` · `yfinance`
