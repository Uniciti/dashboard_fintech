import numpy as np
import pandas as pd

HORIZON = 5
WINDOWS = (1, 5, 21, 63)


def forecast(returns):
    """Fixed fit, rolling origins. Date labels in the result mark the end of each target."""
    daily = returns.abs() * 100
    features = pd.DataFrame({w: daily.rolling(w).mean() for w in WINDOWS})
    cut = int(len(daily) * 0.8)
    if cut < max(WINDOWS) + 60 or len(daily) - cut < HORIZON * 5:
        raise ValueError("Для проверки модели выберите хотя бы 154 торговые сессии.")
    target = daily.rolling(HORIZON).mean().shift(-HORIZON)
    train = features.iloc[max(WINDOWS)-1:cut-HORIZON]
    origins = np.arange(cut-1, len(daily)-HORIZON, HORIZON)
    design = features.assign(intercept=1.0)
    weights = np.linalg.lstsq(design.loc[train.index], target.loc[train.index], rcond=None)[0]
    prediction = (design @ weights).clip(lower=0)
    result = pd.DataFrame({
        "Факт": target.iloc[origins].values,
        "Регрессия": prediction.iloc[origins].values,
        "Последние 5 сессий": features[HORIZON].iloc[origins].values,
    }, index=daily.index[origins+HORIZON])
    error = result.iloc[:, 1:].sub(result["Факт"], axis=0)
    scores = pd.DataFrame({"MAE": error.abs().mean(), "RMSE": error.pow(2).mean().pow(0.5)})
    return result, scores, prediction.iloc[-1], daily.index[cut-1]


def anomaly_mask(series, method, threshold):
    if method == "IQR":
        a, b = series.quantile([.25, .75])
        radius = (b-a)*threshold
        return (series < a-radius) | (series > b+radius)
    if method == "Z-score":
        return (series-series.mean()).abs() > threshold*series.std()
    if method == "Окно 20":
        past = series.shift(1).rolling(20)
        return (series-past.mean()).abs() > threshold*past.std()
    return series.abs() > threshold/100


def coverage(prices, symbols):
    """Per-month counts of missing/invalid quotes before filtering."""
    invalid = ~prices.reindex(columns=symbols).gt(0)
    return invalid.groupby(invalid.index.strftime("%Y-%m")).sum().T.rename_axis("ticker")
