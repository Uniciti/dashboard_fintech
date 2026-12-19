import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analytics import DATA, period_returns, wealth_index
from research import anomaly_mask, forecast
from charts import (ACCENT, GRID, LABELS, MARKET, MARKET_COLOR, METRICS,
                    SECTORS, SECTOR_COLORS, STOCK_COLORS, chart, heatmap, show_index)

SCALE = [[0, "#c34464"], [.5, "#27344d"], [1, "#0b937e"]]
GOLD = "#ffbf79"


def export(df, key):
    st.download_button("Скачать CSV", df.to_csv(sep=";", decimal=",").encode("utf-8-sig"),
                       file_name=key+".csv", mime="text/csv", key="download_"+key)


def overview(stocks, groups, ranked, sector_window, base, names):
    cards = st.columns(4)
    for col, label, value in zip(cards, ["Акции", "Секторы", "Сессии", "Акции с ростом"],
                                 [len(groups), len(ranked), len(sector_window), f"{(stocks.total>0).mean():.1%}"]):
        col.metric(label, value)
    st.subheader("Карта акций")
    st.caption("Площадь сектора отражает число акций. Нажмите на сектор для увеличения, на верхнюю полосу для возврата.")
    field = st.radio("Цвет ячейки", ["total", "cagr"], format_func=METRICS.get, horizontal=True)
    symbols = list(groups.index)
    sectors = list(ranked.index)
    ids = ["all"] + sectors + symbols
    colors = [0] + ranked[field].tolist() + stocks.loc[symbols, field].tolist()
    limit = max(.001, np.quantile(np.abs(colors), .95))
    hover = ["Все выбранные акции"] + [
        f"{SECTORS[s]} · корзина {ranked.at[s,field]:+.2%}" for s in sectors
    ] + [f"{t} · {names.at[t,'company']}<br>{stocks.at[t,field]:+.2%}" for t in symbols]
    fig = go.Figure(go.Treemap(ids=ids, labels=["Все секторы"]+[SECTORS[s] for s in sectors]+symbols,
        parents=[""]+["all"]*len(sectors)+groups.tolist(),
        values=[len(symbols)]+[int((groups==s).sum()) for s in sectors]+[1]*len(symbols),
        branchvalues="total", customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        marker=dict(colors=colors, colorscale=SCALE, cmin=-limit, cmax=limit, showscale=True,
                    colorbar=dict(tickformat=".0%", thickness=10))))
    chart(fig, "tree", height=515)
    st.caption(f"Бирюзовый — рост, красный — снижение. Насыщенность ограничена на уровне ±{limit:.1%} (95-й процентиль модулей). Точные значения видны при наведении.")
    left, right = st.columns(2)
    order = ranked[field].sort_values()
    with left:
        st.subheader("Рейтинг секторов")
        fig = go.Figure(go.Bar(x=order, y=[LABELS[s] for s in order.index], orientation="h",
                              marker_color=[SECTOR_COLORS[s] for s in order.index]))
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(automargin=True)
        chart(fig, "bars", height=470)
    with right:
        st.subheader("Динамика лидеров")
        leaders = list(order.tail(3).index)
        if MARKET in sector_window:
            leaders.append(MARKET)
        show_index(sector_window[leaders], base, LABELS, {**SECTOR_COLORS, MARKET: MARKET_COLOR}, "leaders")
    st.write(f"По показателю «{METRICS[field]}» лидирует сектор «{LABELS[order.index[-1]]}» ({order.iloc[-1]:+.2%}). "
             f"Медиана отдельных акций составляет {stocks[field].median():+.2%}.")
    st.subheader("Акции с наибольшим изменением за период")
    top = stocks.total.abs().nlargest(10).index
    frames = names.loc[top, ["company"]].rename(columns={"company":"Компания"})
    frames["За период, %"] = (stocks.loc[top, "total"]*100).round(2)
    return frames


def multiples(frame, base, sectors):
    shared = st.checkbox("Общая шкала Y", True)
    ncols = min(3, len(sectors))
    rows = (len(sectors)+ncols-1)//ncols
    fig = make_subplots(rows=rows, cols=ncols, subplot_titles=[LABELS[s] for s in sectors],
                        shared_yaxes="all" if shared else False, vertical_spacing=.10)
    idx = wealth_index(frame, base)*100
    for j, s in enumerate(sectors):
        for t in ([MARKET, s] if MARKET in frame else [s]):
            fig.add_scatter(x=idx.index, y=idx[t], name=LABELS[t], mode="lines",
                            line=dict(width=1.6, color=SECTOR_COLORS.get(t, MARKET_COLOR),
                                      dash="dot" if t==MARKET else "solid"),
                            row=j//ncols+1, col=j%ncols+1)
    fig.update_annotations(font_size=12)
    fig.update_layout(showlegend=False)
    chart(fig, "multiples", height=285*rows)
    st.caption("База 100 на предыдущем закрытии." + (" Пунктир — SPY." if MARKET in frame else ""))


def bumps(frame, calendar):
    st.subheader("Как менялись позиции секторов?")
    mode = st.radio("Ранжировать по", ["Доходности", "Волатильности"], horizontal=True)
    by_year = period_returns(frame, calendar, "Y")
    if mode == "Волатильности":
        vol = frame.groupby(frame.index.year).std()*np.sqrt(252)
        vol.index = by_year.index
        by_year = vol
    ranks = by_year.rank(axis=1, ascending=mode!="Доходности", method="min")
    focus = st.selectbox("Выделить сектор", ["Все", *frame.columns], format_func=lambda s:LABELS.get(s,s))
    fig = go.Figure()
    for s in ranks:
        fig.add_scatter(x=ranks.index, y=ranks[s], name=LABELS[s], mode="lines+markers",
                        opacity=1 if focus in ("Все",s) else .18, customdata=by_year[s],
                        line_color=SECTOR_COLORS[s],
                        hovertemplate="%{x} · место %{y} · %{customdata:.2%}<extra>%{fullData.name}</extra>")
    fig.update_yaxes(autorange="reversed", dtick=1)
    fig.update_xaxes(type="category")
    chart(fig, "rank", height=485)
    st.caption("Первое место — наибольшая доходность или наименьшая волатильность. * Неполный год.")


def histogram(vals):
    st.subheader("Где сосредоточена основная часть значений?")
    left, right = st.columns(2)
    bins = left.slider("Число интервалов", 5, 80, 30)
    relative = right.checkbox("Доля вместо числа акций", True)
    counts, edges = np.histogram(vals, bins=bins)
    fig = go.Figure(go.Bar(x=(edges[:-1]+edges[1:])/2, y=counts/len(vals) if relative else counts,
                           width=np.diff(edges)*.95, marker_color=ACCENT))
    chosen = st.selectbox("Отметить акцию", ["—", *vals.index])
    for name, pos, color in [("Среднее", vals.mean(), GOLD), ("Медиана", vals.median(), MARKET_COLOR),
                             ("Q1", vals.quantile(.25), "#ab95ff"), ("Q3", vals.quantile(.75), "#ab95ff"),
                             (chosen, vals.get(chosen), "#ff7d94")]:
        if pos is not None:
            fig.add_vline(x=pos, line_color=color, line_dash="dot", showlegend=True, name=f"{name} {pos:.1%}")
    fig.update_xaxes(tickformat=".0%")
    chart(fig, "hist", percent_y=relative)


def linked(stocks, groups, ranked, window, sector_window, base):
    st.subheader("Выделите область для сравнения")
    a,b,c = st.columns(3)
    level = a.radio("Каждая точка", ["Акция","Сектор"], horizontal=True)
    x = b.selectbox("Ось X", list(METRICS), index=2, format_func=METRICS.get)
    y = c.selectbox("Ось Y", [k for k in METRICS if k!=x], index=1, format_func=METRICS.get)
    source = stocks if level=="Акция" else ranked
    size = st.selectbox("Размер точки", ["Одинаковый","volatility","drawdown"],
                        format_func=lambda k:METRICS.get(k,k))
    data = source.dropna(subset=[x,y])
    if st.checkbox("Скрыть значения вне 1,5 IQR по осям"):
        v = data[[x,y]]
        lo, hi = v.quantile(.25), v.quantile(.75)
        data = data.loc[((v>=lo-1.5*(hi-lo)) & (v<=hi+1.5*(hi-lo))).all(axis=1)]
    if data.empty:
        st.info("Нет точек для заданных осей и фильтров.")
        return
    fig = go.Figure()
    for s in ranked.index:
        sample = data.loc[data.index.intersection(groups[groups==s].index if level=="Акция" else [s])]
        if sample.empty:
            continue
        radii = 12 if size=="Одинаковый" else 7+18*sample[size].abs()/max(.001,data[size].abs().max())
        fig.add_scatter(x=sample[x], y=sample[y], text=sample.index, customdata=sample.index,
                        mode="markers", marker=dict(color=SECTOR_COLORS[s], size=radii, opacity=.82),
                        name=LABELS[s], hovertemplate="%{text}<br>%{x} · %{y}<extra>%{fullData.name}</extra>")
    fig.add_vline(x=data[x].median(), line_dash="dot", line_width=1)
    fig.add_hline(y=data[y].median(), line_dash="dot", line_width=1)
    fig.update_layout(dragmode="select")
    fig.update_xaxes(tickformat=".1%" if x!="sharpe" else ".2f")
    st.caption(f"Показано {len(data)} из {len(source)}. Пунктир — медианы. Рамка или лассо обновляют таблицу, динамику и корреляции ниже. Двойной щелчок снимает выделение.")
    token = str(pd.util.hash_pandas_object(data, index=True).sum())
    event = chart(fig, f"scatter-{token}-{x}-{y}-{size}", height=540, x_title=METRICS[x],
                  y_title=METRICS[y], percent_y=y!="sharpe", select=True)
    selected = []
    for point in event.selection.points:
        code = point.get("customdata")
        if isinstance(code, list):
            code = code[0] if code else None
        if code is None and "curve_number" in point and "point_index" in point:
            code = fig.data[point["curve_number"]].text[point["point_index"]]
        if code in data.index and code not in selected:
            selected.append(code)
    rows = data.loc[selected] if selected else data
    table = rows.rename(index=LABELS,columns=METRICS)
    if level=="Акция":
        table.insert(0,"Сектор",groups.loc[rows.index].map(SECTORS))
    st.write(f"В таблице {len(rows)} объектов. Процентные показатели даны в долях единицы.")
    st.dataframe(table, width="stretch")
    export(table,"selection")
    if selected:
        subset = sorted(selected,key=lambda s:rows.at[s,"total"],reverse=True)[:8]
        if len(selected)>8:
            st.caption("На графиках показаны 8 лидеров выделения по доходности за период.")
        view = (window if level=="Акция" else sector_window)[subset]
        colors = {k:SECTOR_COLORS[groups[k] if level=="Акция" else k] for k in subset}
        if level=="Акция":
            colors = dict(zip(subset,STOCK_COLORS))
        show_index(view,base,{s:LABELS.get(s,s) for s in subset},colors,"brush")
        if len(subset)>1:
            heatmap(view.rename(columns=LABELS).corr(),"brush-corr",correlation=True)


def calendar_view(series):
    st.subheader("Календарь торговых дней")
    year = st.selectbox("Год", sorted(series.index.year.unique(), reverse=True))
    absolute = st.checkbox("Показать модуль изменения")
    values = series[series.index.year==year]
    if absolute:
        values = values.abs()
    start = pd.Timestamp(year=year,month=1,day=1)
    start -= pd.Timedelta(days=start.weekday())
    weeks = (values.index-start).days//7
    z = np.full((5,54), np.nan)
    dates = np.full(z.shape, "", dtype=object)
    z[values.index.weekday,weeks] = values
    dates[values.index.weekday,weeks] = values.index.strftime("%d.%m.%Y")
    lim = max(.0001, values.abs().max())
    fig = go.Figure(go.Heatmap(z=z, customdata=dates, y=["Пн","Вт","Ср","Чт","Пт"], xgap=2,ygap=2,
                         zmin=0 if absolute else -lim, zmax=lim, hoverongaps=False,
                         colorscale="Teal" if absolute else SCALE, colorbar=dict(tickformat=".1%"),
                         hovertemplate="%{customdata} · %{z:.2%}<extra></extra>"))
    months = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
    fig.update_xaxes(tickvals=(months-start).days//7,
                     ticktext="Янв Фев Мар Апр Май Июн Июл Авг Сен Окт Ноя Дек".split())
    fig.update_yaxes(autorange="reversed")
    chart(fig, "calendar", height=215)
    st.caption("Пустые ячейки — дни без торгов или вне выбранного интервала.")


def anomalies(series):
    st.subheader("Какие дни выделяются?")
    method = st.radio("Метод", ["IQR","Z-score","Окно 20","Порог, %"], horizontal=True)
    threshold = st.slider("Порог", .1, 50. if method=="Порог, %" else 8.,
                          {"IQR":1.5,"Порог, %":5.}.get(method,3.),.1,key="sensitivity"+method)
    st.caption({"IQR":"За пределами квартилей более чем на заданное число межквартильных размахов.",
                "Z-score":"Расстояние от среднего в стандартных отклонениях по выбранному периоду.",
                "Окно 20":"Расстояние от среднего за предыдущие 20 сессий в стандартных отклонениях. Первые 20 сессий пропущены.",
                "Порог, %":"Модуль дневного изменения выше указанного процента."}[method])
    hits = series[anomaly_mask(series, method, threshold)]
    fig = go.Figure()
    fig.add_scatter(x=series.index,y=series,mode="lines",name="Дневное изменение",line_color=ACCENT)
    fig.add_scatter(x=hits.index,y=hits,mode="markers",name="Выделенные дни",marker_color=GOLD)
    chart(fig,"anomalies",percent_y=True)
    st.write(f"Выделено {len(hits)} дней. Экстремальное изменение само по себе не доказывает ошибку данных.")
    if len(hits):
        table = hits.sort_values(key=abs,ascending=False).mul(100).to_frame("Изменение, %")
        st.dataframe(table, height=215)
        export(table,"anomalies")


def prediction(series, sectors):
    st.subheader("Насколько велики будут дневные изменения?")
    st.write("Прогноз среднего модуля дневной доходности за следующие пять торговых сессий. Знак изменения не учитывается.")
    try:
        results, scores, next_value, end = forecast(series)
    except ValueError as exc:
        st.info(str(exc))
        return
    st.caption(f"Обучение до {end:%d.%m.%Y} включительно · проверка на {len(results)} непересекающихся интервалах по 5 сессий. Дата точки — конец интервала.")
    a,b,c = st.columns(3)
    model, baseline = scores.MAE
    a.metric("MAE регрессии",f"{model:.3f} п. п.")
    b.metric("MAE базового метода",f"{baseline:.3f} п. п.")
    c.metric("Прогноз на 5 сессий",f"{next_value:.2f}%")
    st.caption(f"Прогноз справа рассчитан на закрытии {series.index[-1]:%d.%m.%Y}. Это историческая оценка среднего дневного движения.")
    fig = go.Figure()
    for (name,values),color in zip(results.items(),[MARKET_COLOR,ACCENT,GOLD]):
        fig.add_scatter(x=values.index,y=values,mode="lines+markers",name=name,
                        line=dict(color=color,width=2),marker_size=4)
    fig.update_layout(hovermode="x unified")
    chart(fig,"forecast",y_title="Средний модуль изменения, %")
    st.write(f"На проверке MAE регрессии {('ниже' if model<baseline else 'выше')} базовой на {abs(model-baseline):.3f} п. п." if not np.isclose(model,baseline) else "Ошибки MAE совпадают.")
    st.dataframe(scores.round(4))
    st.caption("Обе ошибки в процентных пунктах. MAE — средний модуль ошибки, RMSE сильнее реагирует на крупные ошибки. Меньше — лучше.")
    residual = results["Регрессия"]-results["Факт"]
    chart(go.Figure(go.Bar(x=residual.index,y=residual,marker_color=np.where(residual>0,GOLD,ACCENT))),
          "errors",height=255,y_title="Прогноз минус факт, п. п.")
    with st.expander("Как проверена модель"):
        st.write("Линейная регрессия со свободным членом использует средние модули изменений за 1, 5, 21 и 63 сессии. "
                 "Первые 80% ряда отведены под обучение. Целевые окна обучения полностью заканчиваются до проверки. "
                 "Коэффициенты зафиксированы, признаки обновляются по мере поступления наблюдений. Отрицательные оценки заменяются нулём. "
                 "Базовый метод повторяет средний модуль за предыдущие пять сессий. Последний неполный блок исключён из оценки ошибок. "
                 "Выборка собрана по позднему справочнику. Смена периода или ряда меняет оценку качества.")
    export(results,"forecast")
    st.subheader("Сравнение ошибок по выбранным секторам")
    sector_mae = pd.DataFrame({LABELS[k]:forecast(v)[1].MAE for k,v in sectors.items()}).T
    sector_mae = sector_mae.sort_values("Регрессия",ascending=False)
    fig = go.Figure()
    for name,color in zip(sector_mae,[ACCENT,GOLD]):
        fig.add_bar(x=sector_mae[name],y=sector_mae.index,orientation="h",name=name,marker_color=color)
    fig.update_layout(barmode="group")
    fig.update_yaxes(automargin=True)
    chart(fig,"model-compare",height=max(300,120+42*len(sector_mae)),x_title="MAE, п. п.")
    wins = (sector_mae.iloc[:,0]<sector_mae.iloc[:,1]).sum()
    st.write(f"На выбранном интервале ошибка MAE регрессии ниже у {wins} из {len(sector_mae)} секторов. Результат зависит от периода проверки.")
    export(sector_mae,"sector_errors")


def quality(prices, names, snapshot):
    st.caption("Проверки всего исходного снимка до применения фильтров интерфейса.")
    cards = st.columns(3)
    for col,label,value in zip(cards,["Справочник","После отбора","Цен вместе с SPY"],
                               [snapshot["reference_tickers"],len(names),prices.size]):
        col.metric(label, f"{value:,}".replace(","," "))
    st.write(f"После отбора пропущено {prices.isna().sum().sum()} цен. Повторов дат в матрице — {prices.index.duplicated().sum()}. Уникальность пары «дата и тикер» проверяется при сборке.")
    path = DATA/"coverage.csv"
    if not path.exists():
        st.info("Для карты пропусков нужна пересборка данных с coverage.csv.")
        return
    mask = pd.read_csv(path,index_col=0)
    missing = mask.sum(axis=1).sort_values(ascending=False)
    excluded = missing[missing>0]
    if not len(excluded):
        st.success("Все ряды полные.")
        return
    st.subheader("Почему исключены тикеры?")
    fig = go.Figure(go.Heatmap(z=mask.loc[excluded.index].values, y=list(excluded.index),
                x=list(mask.columns), colorscale="OrRd", colorbar=dict(title="Дней"),
                hovertemplate="%{y} · %{x} · нет цен за %{z} дн.<extra></extra>"))
    fig.update_xaxes(type="category",nticks=12)
    chart(fig,"missing",height=525)
    st.caption("Число отсутствующих или некорректных цен по месяцам с учётом базовой даты. Белый — нет пропусков.")
    report = pd.DataFrame({"Пропуски":excluded,"Пригодные цены":len(prices)-excluded,
        "Причина":np.where(excluded==len(prices),"Нет пригодных цен","Неполный ряд")})
    st.write(f"Без пригодных цен — {(excluded==len(prices)).sum()}, с неполным рядом — {(excluded<len(prices)).sum()}.")
    st.dataframe(report)
    export(report,"excluded")
    counts = names.sector.value_counts().sort_values()
    fig = go.Figure(go.Bar(x=counts,y=counts.index.map(SECTORS),orientation="h",
                           marker_color=counts.index.map(SECTOR_COLORS)))
    fig.update_yaxes(automargin=True)
    chart(fig,"counts",x_title="Акции после отбора")
