from posix import close
import numpy as np
import pandas as pd
import yfinance as yf
import corrino
import time
from backtesting import Strategy, Backtest

forecaster = corrino.Irulan('out/libcorrino.so');
threshold = 0.5

class ARIMATrader(Strategy):
    def init(self):
        pass

    def next(self):
        close_prices = self.data.df["Close"].to_numpy()

        if len(close_prices) > 31:
            forecast, prob = forecaster.ForecastSignal(close_prices);

            if forecast is not None:
                if self.position.is_long:
                    if forecast < close_prices[-1] and prob > threshold:
                        self.position.close()
                        self.sell()
                elif self.position.is_short:
                    if forecast > close_prices[-1] and prob > (1 - threshold):
                        self.position.close()
                        self.buy()
                elif not self.position.is_long and not self.position.is_short:
                    if forecast > close_prices[-1] and prob > (1 - threshold):
                        self.buy()
                    else:
                        self.sell()


tickers_by_sector = {
    "Technology": [
        "AAPL", "MSFT", "GOOG", "META", "NVDA", "INTC", "CSCO", "ORCL", "IBM", "ADBE"
    ],
    "Healthcare": [
        "JNJ", "PFE", "MRK", "ABBV", "TMO", "UNH", "ABT", "BMY", "GILD", "AMGN"
    ],
    "Financials": [
        "JPM", "BAC", "C", "GS", "MS", "WFC", "BLK", "AXP", "SCHW", "BK"
    ],
    "Consumer Discretionary": [
        "AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW", "CMG", "MAR", "BKNG"
    ],
    "Consumer Staples": [
        "PG", "KO", "PEP", "WMT", "COST", "MO", "CL", "KMB", "CVS", "KR"
    ],
    "Energy": [
        "XOM", "CVX", "COP", "SLB", "PSX", "EOG", "OXY", "MRO", "HAL", "VLO"
    ],
    "Industrials": [
        "BA", "CAT", "GE", "MMM", "DE", "HON", "UPS", "LMT", "RTX", "CMI"
    ],
    "Materials": [
        "LIN", "BHP", "APD", "DD", "FCX", "NEM", "NUE", "PPG", "SHW", "ECL"
    ],
    "Utilities": [
        "NEE", "DUK", "SO", "AEP", "EXC", "SRE", "PEG", "PPL", "XEL", "ED"
    ],
    "Real Estate": [
        "PLD", "AMT", "SPG", "EQR", "PSA", "VTR", "DLR", "WELL", "O", "AVB"
    ]
}

allocations = {
    "Technology": 4,
    "Utilities": 3,
    "Materials": 3
}

tickers = []
for sector, allocation in allocations.items():
    selected = np.random.choice(tickers_by_sector[sector], size=allocation, replace=False)
    tickers.extend(selected.tolist())

modelPerformance = pd.Series();
sp500Performance = pd.Series();

t1 = time.time();
for year in range(2015, 2025):
    all_outputs = []
    sp500 = yf.Ticker('^GSPC').history(start=f"{year}-01-01", end=f"{year}-12-31")["Close"].to_numpy()

    for ticker in tickers:
        try:
            data = yf.Ticker(ticker).history(start=f"{year}-01-01", end=f"{year}-12-31");
            bt = Backtest(data, ARIMATrader, cash=1000000 / len(tickers), commission=0.002, spread=0.002, exclusive_orders=True);
            all_outputs.append(bt.run());
        except:
            tickers.remove(ticker)

    model_return = np.sum([output["Equity Final [$]"] for output in all_outputs]) / 1000000;
    sp500_return = sp500[-1] / sp500[0];

    modelPerformance.loc[year] = model_return;
    sp500Performance.loc[year] = sp500_return;

t2 = time.time();

compDF = pd.DataFrame();
compDF["Model (%)"] = np.round((modelPerformance - 1) * 100, 2);
compDF["SP500 (%)"] = np.round((sp500Performance - 1) * 100, 2);
overperformance = (compDF["Model (%)"] - compDF["SP500 (%)"]).mean();
print(compDF);
print(overperformance);
print(f"Time taken: {np.round(t2 - t1, 2)}s");
print(tickers);
