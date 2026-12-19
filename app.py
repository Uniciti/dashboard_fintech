import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    LABELS, MARKET, SECTORS, SECTOR_COLORS, load_panel, pareto_mask,
    period_returns, risk_metrics, sector_returns, wealth_index,
)

from charts import (ACCENT, STOCK_COLORS, MARKET_COLOR, chart, heatmap, show_index, show_table, show_risk)
import visuals as viz

st.set_page_config(page_title="Доходность акций по секторам", page_icon="📈", layout="wide")

st.html("""
<style>
[data-testid="stMainBlockContainer"] {max-width: 1420px; padding-top: 4.25rem;}
[data-testid="stMetric"] {background: #182238; padding: 0.85rem 1rem;
  border: 1px solid #2a3752; border-radius: 12px; min-width: 0;}
[data-testid="stMetricValue"] {font-size: clamp(1.25rem, 2.3vw, 2.05rem);}
</style>
""")


@st.cache_data
def read_data():
    return load_panel()


try:
    prices, names, rf, snapshot = read_data()
except FileNotFoundError:
    st.error("Датасет отсутствует. Выполните python prepare_data.py из папки проекта.")
    st.stop()

stock_returns = prices.pct_change(fill_method=None).iloc[1:]
calendar = stock_returns.index
sectors = [s for s in SECTORS if s in set(names["sector"])]
names_by_ticker = names["company"].to_dict()
first, last = calendar[0].date(), calendar[-1].date()


pages = ["Обзор", "Динамика", "Сравнение", "Распределения", "Акции и тренды",
         "Корреляции", "Календарь и аномалии", "Прогноз", "Качество данных"]
with st.sidebar:
    st.header("Анализ акций")
    page = st.radio("Раздел", pages, label_visibility="collapsed")
    st.divider()
    with st.expander("Фильтры выборки", expanded=page != pages[-1]):
        if st.button("Сбросить фильтры", width="stretch"):
            for key in ["dates","sectors","benchmark","symbols","quick","target"]:
                st.session_state.pop(key,None)
            st.rerun()
        quick = st.selectbox("Период", ["Весь период","Месяц","Квартал","Год","Три года","Указать даты"],key="quick")
        if quick=="Указать даты":
            dates = st.date_input("Границы периода",(first,last), min_value=first,max_value=last,format="DD.MM.YYYY",key="dates")
        else:
            months = {"Месяц":1,"Квартал":3,"Год":12,"Три года":36}
            dates = ((calendar[-1]-pd.DateOffset(months=months[quick])+pd.Timedelta(days=1)).date() if quick in months else first,last)
        selected_sectors = st.multiselect("Секторы", sectors, default=sectors, format_func=SECTORS.get,key="sectors")
        benchmark = st.checkbox("Показывать SPY", True,key="benchmark")
if page == pages[-1]:
    selected_sectors, benchmark, dates = sectors, True, (first,last)

st.title(page)
# Keep selections when the corresponding controls are on a different page.
for state_key in ("symbols", "target"):
    if state_key in st.session_state:
        st.session_state[state_key] = st.session_state[state_key]
if len(dates) != 2 or not selected_sectors:
    st.info("Выберите обе даты и хотя бы один сектор.")
    st.stop()

window = stock_returns.loc[pd.Timestamp(dates[0]):pd.Timestamp(dates[1])]
if len(window) < 2:
    st.info("Для расчёта риска нужно минимум два торговых дня.")
    st.stop()

base_date = prices.index[prices.index.get_loc(window.index[0]) - 1]
st.caption(f"{window.index[0]:%d.%m.%Y} — {window.index[-1]:%d.%m.%Y} · {len(window):,} сессий · {len(selected_sectors)} секторов · {names.sector.isin(selected_sectors).sum()} акций · база на {base_date:%d.%m.%Y}".replace(",", " "))
if len(window) < 60:
    st.warning("Короткий интервал. Годовые показатели и корреляции могут сильно меняться при сдвиге границ периода.")
sector_window = sector_returns(window, names, selected_sectors, benchmark)
metrics = risk_metrics(sector_window, rf, base_date)
ranked = metrics.loc[selected_sectors]
frontier = pareto_mask(ranked)
short = {
    "Information Technology": "ИТ", "Consumer Discretionary": "Выборочный спрос",
    "Consumer Staples": "Первая необходимость",
}


groups = names.loc[names.sector.isin(selected_sectors),"sector"]
options = groups.index.tolist()
if page in [pages[0],pages[2],pages[3]]:
    stocks = risk_metrics(window[options],rf,base_date)
if page in [pages[4],pages[5]]:
    if "symbols" in st.session_state and any(t not in options for t in st.session_state.symbols):
        del st.session_state["symbols"]
    defaults = [ticker for ticker in ["AAPL","JPM","XOM"] if ticker in options]
    if "symbols" not in st.session_state:
        st.session_state.symbols = defaults or options[:3]
    tickers = st.multiselect("Компании для сравнения", options,
        format_func=lambda t:f"{t} · {names_by_ticker[t]}", max_selections=8,key="symbols")
if page in [pages[6],pages[7]]:
    if "target" in st.session_state and st.session_state.target not in [*sector_window.columns,*options]:
        del st.session_state["target"]
    target = st.selectbox("Сектор или акция", [*sector_window.columns,*options],
        format_func=lambda t:LABELS[t] if t in LABELS else f"{t} · {names_by_ticker[t]}",key="target")
    series = sector_window[target] if target in sector_window else window[target]

if page == pages[0]:
    frames = viz.overview(stocks,groups,ranked,sector_window,base_date,names)
    series = wealth_index(window[frames.index],base_date)*100
    frames["Динамика"] = [series[t].iloc[:-1:max(1,len(series)//100)].tolist()+[series[t].iloc[-1]] for t in frames.index]
    st.dataframe(frames,column_config={"Динамика":st.column_config.LineChartColumn("Динамика")},width="stretch")
    viz.export(stocks.rename(columns=viz.METRICS),"stocks")
elif page == pages[1]:
    top_return = ranked["cagr"].idxmax()
    low_risk = ranked["volatility"].idxmin()
    kpis = st.columns(3)
    kpis[0].metric("Максимальный CAGR", f"{ranked.at[top_return, 'cagr']:.1%}", help=SECTORS[top_return])
    kpis[0].caption(SECTORS[top_return])
    kpis[1].metric("Минимальная волатильность", f"{ranked.at[low_risk, 'volatility']:.1%}", help=SECTORS[low_risk])
    kpis[1].caption(SECTORS[low_risk])
    available = ranked["sharpe"].dropna()
    best = available.idxmax() if not available.empty else None
    kpis[2].metric("Максимальный коэффициент Шарпа", f"{available[best]:.2f}" if best else "—")
    if best:
        kpis[2].caption(SECTORS[best])

    st.subheader("Динамика нормализованной стоимости")
    if st.radio("Представление", ["Один график","Сетка графиков"], horizontal=True)=="Сетка графиков":
        viz.multiples(sector_window,base_date,selected_sectors)
    else:
        show_index(sector_window, base_date, LABELS, {**SECTOR_COLORS, MARKET: MARKET_COLOR}, "sector-index")
    st.subheader("Доходность по годам")
    yearly = period_returns(sector_window, calendar, "Y").rename(columns=LABELS).T
    heatmap(yearly, "years", height=max(300, 65 + 29 * len(yearly)))
    st.caption("* Неполный календарный период в выбранном диапазоне.")

    viz.bumps(sector_window[selected_sectors],calendar)
elif page == pages[2]:
    viz.linked(stocks,groups,ranked,window,sector_window,base_date)
    st.subheader("Доходность и риск")
    show_risk(metrics, frontier)
    counts = names["sector"].value_counts().rename(index=SECTORS)
    show_table(metrics, LABELS, counts)

elif page == pages[3]:
    st.subheader("Насколько различаются результаты акций одного сектора?")
    st.caption("Каждая точка — одна акция. Линия в прямоугольнике показывает медиану, края — 25-й и 75-й процентили. Порядок секторов задан медианой.")
    measure = st.radio("Показатель", ["Доходность за период", "CAGR"], horizontal=True)
    field = "total" if measure.startswith("Дох") else "cagr"
    vals = stocks[field]
    med = vals.groupby(groups).median().sort_values()
    fig = go.Figure()
    for sector in med.index:
        sample = vals[groups == sector]
        fig.add_trace(go.Box(x=sample, name=short.get(sector, SECTORS[sector]), text=sample.index,
            boxpoints="all", jitter=0.42, pointpos=0, orientation="h", quartilemethod="linear",
            marker=dict(color=SECTOR_COLORS[sector], size=5, opacity=.65), line_color=SECTOR_COLORS[sector],
            hovertemplate="%{text} · %{x:.2%}<extra>%{fullData.name}</extra>"))
    if benchmark:
        ref = metrics.at[MARKET, field]
        fig.add_vline(x=ref, line_dash="dot", line_color=MARKET_COLOR)
        st.write(f"Правее линии SPY ({ref:.2%}) находятся {int((vals > ref).sum())} из {len(vals)} акций.")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(automargin=True)
    fig.update_layout(showlegend=False)
    chart(fig, "spread", x_title=measure, height=max(330, 100 + len(med)*54))
    summary = pd.DataFrame({"Акций": groups.value_counts(), "Медиана акций": med,
                            "Корзина": metrics.loc[med.index, field]}).loc[med.index[::-1]]
    if benchmark:
        summary["Выше SPY"] = (vals > ref).groupby(groups).sum()
    st.dataframe(summary.rename(index=SECTORS).style.format({"Медиана акций":"{:.2%}", "Корзина":"{:.2%}"}), width="stretch")
    st.caption("Медиана описывает середину распределения индивидуальных результатов. Корзина рассчитывается из средних дневных доходностей с ежедневным восстановлением равных весов.")


    viz.histogram(vals)
elif page == pages[4]:
    if tickers:
        view = window[tickers + ([MARKET] if benchmark else [])]
        stock_labels = {ticker: ticker for ticker in tickers}
        stock_labels[MARKET] = LABELS[MARKET]
        stock_colors = {**dict(zip(tickers, STOCK_COLORS)), MARKET: MARKET_COLOR}
        st.subheader("Рост от общей базы")
        if st.radio("Шкала", ["База 100", "Цена в USD"], horizontal=True) == "База 100":
            show_index(view, base_date, stock_labels, stock_colors, "stock-index")
        else:
            raw = go.Figure()
            for code in view:
                line = prices.loc[base_date:window.index[-1], code]
                raw.add_scatter(x=line.index, y=line, name=stock_labels[code], line_color=stock_colors[code], mode="lines")
            chart(raw, "prices-usd", y_title="Скорректированная цена, USD", height=470)
        st.subheader("Скорректированная цена и скользящие средние")
        left, right = st.columns(2)
        ticker = left.selectbox("Акция для SMA и EMA", tickers, format_func=lambda s: f"{s} · {names_by_ticker[s]}")
        span = right.select_slider("Окно, торговых дней", [10, 20, 50, 100, 200], value=50)
        history = prices[ticker]
        trend = pd.DataFrame({
            ticker: history,
            f"SMA {span}": history.rolling(span, min_periods=span).mean(),
            f"EMA {span}": history.ewm(span=span, min_periods=span, adjust=False).mean(),
        }).loc[window.index]
        fig = go.Figure()
        for (label, series), color in zip(trend.items(), (MARKET_COLOR, ACCENT, "#fab780")):
            fig.add_scatter(x=series.index, y=series.to_numpy(), name=label, mode="lines", line={"color": color})
        chart(fig, "trend", y_title="Скорректированная цена, USD")
        if trend.iloc[:, 1].isna().all():
            st.caption("Для выбранного окна скользящих средних пока недостаточно наблюдений.")
        st.subheader("Доходность компаний за календарные периоды")
        interval = st.radio("Частота", ["Год", "Квартал"], horizontal=True)
        table = period_returns(view, calendar, "Y" if interval == "Год" else "Q")
        fig = go.Figure()
        for name, series in table.items():
            fig.add_bar(x=series.index.tolist(), y=series.to_numpy(), name=stock_labels[name],
                        marker_color=stock_colors[name],
                        hovertemplate="%{x}<br>%{y:+.2%}<extra>%{fullData.name}</extra>")
        fig.update_layout(barmode="group")
        fig.update_xaxes(type="category", automargin=True)
        chart(fig, "stock-period", percent_y=True, height=440)
        st.caption("* Неполный календарный период в выбранном диапазоне.")
        show_table(risk_metrics(view, rf, base_date), stock_labels)
    else:
        st.info("Выберите хотя бы одну акцию для построения графиков.")

elif page == pages[5]:
    st.subheader("Корреляция дневных доходностей")
    group = st.radio("Ряды для сравнения", ["Секторы", "Выбранные акции"], horizontal=True)
    if group == "Секторы":
        series = sector_window.rename(columns={**SECTORS, **short, MARKET: MARKET})
    else:
        series = window[tickers + ([MARKET] if benchmark else [])]
    if series.shape[1] < 2:
        st.info("Для сравнения нужны минимум два ряда.")
    else:
        matrix = series.corr(method="pearson")
        heatmap(matrix, "correlations", correlation=True, height=max(320, 100 + 31 * len(matrix)))
        if group == "Секторы":
            matrix = matrix.drop(index=MARKET, columns=MARKET, errors="ignore")
            st.caption("Крайние значения ниже рассчитаны только между секторами, без SPY.")
        pairs = matrix.where(pd.DataFrame(
            [[i < j for j in range(len(matrix))] for i in range(len(matrix))],
            index=matrix.index, columns=matrix.columns, dtype=bool,
        )).stack()
        if not pairs.empty:
            a, b = pairs.idxmin()
            c, d = pairs.idxmax()
            st.caption(f"Минимум {a} / {b} ({pairs.min():.2f}) · максимум {c} / {d} ({pairs.max():.2f}).")

        first_col, second_col = st.columns(2)
        one = first_col.selectbox("Первый ряд",series.columns)
        two = second_col.selectbox("Второй ряд",[s for s in series if s!=one])
        days = st.select_slider("Окно корреляции",[10,20,60,90,120],value=60)
        if len(series)>=days:
            values = series[one].rolling(days).corr(series[two])
            fig = go.Figure(go.Scatter(x=values.index,y=values,mode="lines",line_color=ACCENT))
            fig.update_yaxes(range=[-1,1])
            chart(fig,"rolling",y_title="Скользящая корреляция")
        else:
            st.info("Уменьшите окно или увеличьте период.")
elif page == pages[6]:
    viz.calendar_view(series)
    viz.anomalies(series)
elif page == pages[7]:
    viz.prediction(series,sector_window[selected_sectors])
elif page == pages[8]:
    viz.quality(prices,names,snapshot)
    st.subheader("Как подготовлены данные")
    st.write("503 тикера из более позднего справочника → исключены 22 неполных ряда → 481 акция и отдельно SPY. Состав секторов фиксирован, поэтому возможна систематическая ошибка отбора.")
    st.write("Ключ котировок — дата и тикер. Сектор присоединён по тикеру, ставка — по дате. Из 1 509 цен получено 1 508 дневных изменений на каждый ряд.")
    st.write("База 100 задана на закрытии перед выбранным интервалом. Сектор — среднее дневных изменений акций с равными весами. Годовая волатильность и коэффициент Шарпа рассчитаны по 252 торговым дням. Граница Парето сравнивает только выбранные секторы.")
    st.subheader("Выборка и источники")
    st.markdown(
        "- Котировки и SPY [sp500-data](https://github.com/Johnbrick123/sp500-data)\n"
        "- Тикеры и классификация [S&P 500 Companies](https://github.com/datasets/s-and-p-500-companies)\n"
        "- Дневная ставка RF [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/f-f_factors.html)"
    )
    st.dataframe(names.rename(columns={"company": "Компания", "sector": "Сектор GICS"}), width="stretch")
