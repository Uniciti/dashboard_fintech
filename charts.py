import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    LABELS, MARKET, SECTORS, SECTOR_COLORS, wealth_index,
)

TEXT = "#e9efff"
MUTED = "#a4b2cf"
GRID = "#2a3752"
ACCENT = "#62dcd0"
MARKET_COLOR = "#dce5ff"
STOCK_COLORS = ["#62dcd0", "#8da2ff", "#fab780", "#d8a1ff", "#f48eb3", "#b0de76", "#8acfff", "#f2d783"]
METRICS = {
    "total": "За период",
    "cagr": "CAGR",
    "volatility": "Волатильность",
    "sharpe": "Шарп",
    "drawdown": "Макс. просадка",
}

def chart(fig, key, *, x_title=None, y_title=None, percent_y=False, height=400, select=False):
    fig.update_layout(
        height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#131d33", font={"color": TEXT, "size": 13},
        margin={"l": 52, "r": 20, "t": 18, "b": 45},
        hoverlabel={"bgcolor": "#222f49", "font_color": TEXT},
        legend={"orientation": "h", "y": -0.16, "x": 0, "font": {"size": 11}},
        xaxis_title=x_title, yaxis_title=y_title, separators=", ",
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont_color=MUTED)
    if percent_y:
        fig.update_yaxes(tickformat=".0%")
    return st.plotly_chart(
        fig, key=key, theme=None, width="stretch",
        on_select="rerun" if select else "ignore", config={"displaylogo": False},
    )


def show_index(returns, base_date, labels, colors, key):
    index = wealth_index(returns, base_date) * 100
    fig = go.Figure()
    for name, values in index.items():
        fig.add_trace(go.Scattergl(
            x=values.index, y=values.to_numpy(), name=labels[name],
            line={"color": colors[name], "width": 2, "dash": "dash" if name == MARKET else "solid"},
            hovertemplate="%{x|%d.%m.%Y}<br>Индекс %{y:.1f}<extra>%{fullData.name}</extra>",
        ))
    fig.add_hline(y=100, line_color=GRID, line_dash="dot")
    chart(fig, key, y_title="Индекс, база 100", height=470)


def heatmap(values, key, *, correlation=False, height=420):
    bounds = 1.0 if correlation else max(0.01, values.abs().max().max())
    fmt = ".2f" if correlation else "+.1%"
    formatted = values.map(lambda n: format(n, fmt) if pd.notna(n) else "—")
    fig = go.Figure(go.Heatmap(
        z=values.to_numpy(), x=values.columns.tolist(), y=values.index.tolist(),
        text=formatted.to_numpy(), texttemplate="%{text}", zmin=-bounds, zmax=bounds,
        colorscale=[[0, "#a53d60"], [0.5, "#202944"], [1, "#11756e"]],
        hovertemplate="%{y} · %{x}<br>%{text}<extra></extra>",
        colorbar={"tickformat": ".1f" if correlation else ".0%", "thickness": 12},
    ))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(type="category", automargin=True)
    chart(fig, key, height=height)


def show_risk(metrics, frontier):
    fig = go.Figure()
    edge = metrics.loc[frontier[frontier].index].sort_values("volatility")
    if len(edge) > 1:
        fig.add_trace(go.Scatter(
            x=edge["volatility"], y=edge["cagr"], mode="lines", name="Граница Парето",
            line={"color": MUTED, "dash": "dot", "width": 1.5}, hoverinfo="skip",
        ))
    for name, row in metrics.iterrows():
        fig.add_trace(go.Scatter(
            x=[row["volatility"]], y=[row["cagr"]], mode="markers", name=LABELS[name],
            marker={"size": 15 if name == MARKET else 12,
                    "color": SECTOR_COLORS.get(name, MARKET_COLOR),
                    "symbol": "diamond" if name == MARKET else "circle",
                    "line": {"color": TEXT, "width": 1}},
            hovertemplate="Волатильность %{x:.2%}<br>CAGR %{y:.2%}<extra>%{fullData.name}</extra>",
        ))
    fig.update_xaxes(tickformat=".0%")
    chart(fig, "risk", x_title="Годовая волатильность", y_title="CAGR", percent_y=True, height=480)


def show_table(metrics, labels, counts=None):
    table = metrics.sort_values("sharpe", ascending=False).rename(index=labels, columns=METRICS)
    if counts is not None:
        table.insert(0, "Тикеров", counts.reindex(table.index).astype("Int64").astype("string").fillna("—"))
    formats = {
        METRICS[key]: st.column_config.NumberColumn(format="percent" if key != "sharpe" else "%.2f")
        for key in METRICS
    }
    st.dataframe(table, width="stretch", column_config=formats)


