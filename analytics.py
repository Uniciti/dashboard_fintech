from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
MARKET = "SPY"
SECTORS = {
    "Communication Services": "Коммуникации",
    "Consumer Discretionary": "Товары выборочного спроса",
    "Consumer Staples": "Товары первой необходимости",
    "Energy": "Энергетика",
    "Financials": "Финансы",
    "Health Care": "Здравоохранение",
    "Industrials": "Промышленность",
    "Information Technology": "Информационные технологии",
    "Materials": "Материалы",
    "Real Estate": "Недвижимость",
    "Utilities": "Коммунальные услуги",
}
SECTOR_COLORS = dict(zip(SECTORS, [
    "#b197fc", "#ff9caa", "#7ee0b8", "#ffc878", "#6cbcff", "#66dbe3",
    "#f1dc83", "#6790ff", "#efb5ff", "#c2cae5", "#a8d980",
]))
LABELS = {**SECTORS, MARKET: "SPY · рынок"}
TRADING_DAYS = 252


def load_panel():
    quotes = pd.read_parquet(DATA / "quotes.parquet")
    prices = quotes.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    names = pd.read_csv(DATA / "securities.csv", index_col="ticker", dtype={"ticker": str})
    rf = pd.read_csv(DATA / "risk_free.csv", index_col="date", parse_dates=["date"])["rf"]
    snapshot = json.loads((DATA / "snapshot.json").read_text(encoding="utf-8"))
    return prices, names, rf, snapshot


def sector_returns(returns, names, sectors, include_market=True):
    result = {
        sector: returns.loc[:, names.index[names["sector"].eq(sector)]].mean(axis=1, skipna=False)
        for sector in sectors
    }
    if include_market:
        result[MARKET] = returns[MARKET]
    return pd.DataFrame(result, index=returns.index)


def wealth_index(returns, base_date):
    base = pd.DataFrame(1.0, index=pd.DatetimeIndex([base_date], name="date"), columns=returns.columns)
    wealth = (1 + returns).cumprod()
    return pd.concat([base, wealth])


def risk_metrics(returns, rf, base_date):
    wealth = wealth_index(returns, base_date)
    excess = returns.sub(rf.reindex(returns.index), axis=0)
    elapsed_years = (returns.index[-1] - base_date).days / 365.2425
    return pd.DataFrame({
        "total": wealth.iloc[-1] - 1,
        "cagr": wealth.iloc[-1].pow(1 / elapsed_years) - 1,
        "volatility": returns.std(ddof=1) * np.sqrt(TRADING_DAYS),
        "sharpe": excess.mean() / excess.std(ddof=1).replace(0, np.nan) * np.sqrt(TRADING_DAYS),
        "drawdown": (wealth.div(wealth.cummax()) - 1).min(),
    })


def period_returns(returns, calendar, frequency):
    periods = returns.index.to_period(frequency)
    aggregated = (1 + returns).groupby(periods).prod() - 1
    included = returns.groupby(periods).size()
    expected = pd.Series(1, index=calendar.to_period(frequency)).groupby(level=0).sum()
    labels = [
        f"{p.year} · {p.quarter} кв." if frequency == "Q" else str(p.year)
        for p in aggregated.index
    ]
    aggregated.index = [
        label + (" *" if included[p] < expected[p] else "")
        for p, label in zip(aggregated.index, labels)
    ]
    return aggregated


def pareto_mask(metrics):
    """True when no row has both higher CAGR and lower volatility (one strict)."""
    risk = metrics["volatility"].to_numpy()
    gain = metrics["cagr"].to_numpy()
    weak = (risk[:, None] <= risk[None, :]) & (gain[:, None] >= gain[None, :])
    strict = (risk[:, None] < risk[None, :]) | (gain[:, None] > gain[None, :])
    return pd.Series(~(weak & strict).any(axis=0), index=metrics.index)
