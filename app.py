"""台美多元資產 ETF 配置與歷史回測視覺化系統

執行方式:
    pip install -r requirements.txt
    streamlit run app.py
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ---------------------------------------------------------------------------
# 基本設定
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="台美多元資產 ETF 配置回測系統",
    page_icon="📈",
    layout="wide",
)

NAVY = "#1E3A8A"
TEAL = "#0D9488"
GOLD = "#D97706"
GREY = "#64748B"
CARD_BG = "#F8FAFC"

RISK_FREE = 0.015
TRADING_DAYS = 245

ETF_POOL = {
    "0050.TW": {"name": "元大台灣50", "cls": "台股市值型"},
    "00981A.TW": {"name": "主動統一台股增長", "cls": "台股主動式"},
    "0056.TW": {"name": "元大高股息", "cls": "台股高股息"},
    "00646.TW": {"name": "元大S&P500", "cls": "美股大盤"},
    "00662.TW": {"name": "富邦NASDAQ", "cls": "美股科技大盤"},
    "00635U.TW": {"name": "期元大S&P黃金", "cls": "大宗商品/避險"},
}

DEFAULT_SELECTED = ["0050.TW", "00646.TW", "00635U.TW"]
DEFAULT_WEIGHTS = {"0050.TW": 40, "00646.TW": 40, "00635U.TW": 20}

PERIODS = {
    "近 1 個月": pd.DateOffset(months=1),
    "近 6 個月": pd.DateOffset(months=6),
    "近 1 年": pd.DateOffset(years=1),
    "近 3 年": pd.DateOffset(years=3),
    "近 5 年": pd.DateOffset(years=5),
}

DONUT_COLORS = [NAVY, TEAL, GOLD, "#3B82F6", "#64748B", "#94A3B8"]

st.markdown(
    """
<style>
.stApp { background-color: #FFFFFF; }
h1, h2, h3 { color: #1E3A8A; }
[data-testid="stMetric"] {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #1E3A8A;
    border-radius: 10px;
    padding: 14px 16px;
}
[data-testid="stMetricLabel"] { color: #475569; }
[data-testid="stMetricValue"] { color: #1E3A8A; font-size: 1.5rem; }
.period-banner {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #0D9488;
    border-radius: 10px;
    padding: 12px 18px;
    margin-bottom: 12px;
    color: #1E293B;
}
.period-banner b { color: #1E3A8A; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 工具函式
# ---------------------------------------------------------------------------
def short_code(code):
    return code.split(".")[0]


def etf_label(code):
    return short_code(code) + "｜" + ETF_POOL[code]["name"]


def extract_close(df):
    """從 yfinance 回傳的 DataFrame 取出 Close 欄位,相容新舊版 MultiIndex。"""
    if df is None or df.empty:
        return None

    close = None
    if isinstance(df.columns, pd.MultiIndex):
        level0 = df.columns.get_level_values(0)
        level_last = df.columns.get_level_values(-1)
        if "Close" in level0:
            close = df["Close"]
        elif "Close" in level_last:
            close = df.xs("Close", axis=1, level=-1)
    else:
        if "Close" in df.columns:
            close = df["Close"]

    if close is None:
        return None

    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    close = pd.to_numeric(close, errors="coerce").dropna()
    if close.empty:
        return None

    idx = pd.to_datetime(close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    close.index = idx.normalize()
    close = close[~close.index.duplicated(keep="last")]
    return close.sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers, start, end):
    """逐檔下載還原股價(auto_adjust=True),回傳 (價格表, 失敗清單)。"""
    series_list = []
    failed = []
    for ticker in tickers:
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
            )
            close = extract_close(raw)
        except Exception:
            close = None

        if close is None:
            failed.append(ticker)
        else:
            close.name = ticker
            series_list.append(close)

    if len(series_list) == 0:
        return pd.DataFrame(), failed

    prices = pd.concat(series_list, axis=1)
    return prices, failed


def perf_stats(value):
    """計算資產淨值序列的績效指標。"""
    ret = value.pct_change().dropna()
    days = (value.index[-1] - value.index[0]).days
    years = max(days / 365.25, 1 / 365.25)

    total = value.iloc[-1] / value.iloc[0] - 1
    if total > -1:
        cagr = (1 + total) ** (1 / years) - 1
    else:
        cagr = -1.0

    if len(ret) > 1:
        vol = ret.std() * np.sqrt(TRADING_DAYS)
    else:
        vol = 0.0

    ann_ret = ret.mean() * TRADING_DAYS if len(ret) > 0 else 0.0
    if vol > 0:
        sharpe = (ann_ret - RISK_FREE) / vol
    else:
        sharpe = float("nan")

    drawdown = value / value.cummax() - 1
    mdd = drawdown.min()

    return {
        "final": float(value.iloc[-1]),
        "total": float(total),
        "cagr": float(cagr),
        "vol": float(vol),
        "sharpe": float(sharpe),
        "mdd": float(mdd),
        "years": float(years),
        "drawdown": drawdown,
    }


def style_figure(fig, height, title):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=NAVY)),
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=60, b=30),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def fmt_pct(x):
    return f"{x * 100:.2f}%"


def fmt_sharpe(x):
    if np.isnan(x):
        return "N/A"
    return f"{x:.2f}"


# ---------------------------------------------------------------------------
# 側邊欄
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ 配置控制面板")

selected = st.sidebar.multiselect(
    "1. 挑選 ETF 標的",
    options=list(ETF_POOL.keys()),
    default=DEFAULT_SELECTED,
    format_func=etf_label,
)

if len(selected) == 0:
    st.title("台美多元資產 ETF 配置與歷史回測視覺化系統")
    st.warning("請至少在左側挑選 1 檔 ETF 才能開始回測。")
    st.stop()

st.sidebar.markdown("**2. 持股比例滑桿 (%)**")
weights_raw = {}
for code in selected:
    default_w = DEFAULT_WEIGHTS.get(code, 20)
    weights_raw[code] = st.sidebar.slider(
        etf_label(code),
        min_value=0,
        max_value=100,
        value=default_w,
        step=1,
        key="w_" + code,
    )

total_weight = sum(weights_raw.values())
st.sidebar.metric("目前權重加總", str(total_weight) + "%")

if total_weight == 0:
    st.sidebar.warning("權重加總為 0%,已暫以等權重配置計算。")
    weights = {code: 1.0 / len(selected) for code in selected}
elif total_weight != 100:
    st.sidebar.info(
        "權重加總為 " + str(total_weight) + "%,已自動按比例標準化為 100%。"
    )
    weights = {code: weights_raw[code] / total_weight for code in selected}
else:
    st.sidebar.success("權重加總 = 100% ✅")
    weights = {code: weights_raw[code] / 100.0 for code in selected}

period_label = st.sidebar.radio(
    "3. 回測區間",
    options=list(PERIODS.keys()),
    index=2,
)

initial_amount = st.sidebar.number_input(
    "4. 初始投入金額 (新台幣)",
    min_value=100000,
    value=1000000,
    step=100000,
    format="%d",
)

benchmark = st.sidebar.selectbox(
    "5. 對照基準 (Benchmark)",
    options=list(ETF_POOL.keys()),
    index=0,
    format_func=etf_label,
)

st.sidebar.caption("回測假設:期初依權重一次買進並持有(Buy & Hold),不再平衡、不計交易成本。")

# ---------------------------------------------------------------------------
# 資料下載與整理
# ---------------------------------------------------------------------------
today = pd.Timestamp.today().normalize()
requested_start = today - PERIODS[period_label]
download_start = (requested_start - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
download_end = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

all_codes = list(dict.fromkeys(selected + [benchmark]))

with st.spinner("正在從 Yahoo Finance 下載還原股價..."):
    prices_raw, failed = load_prices(tuple(all_codes), download_start, download_end)

if len(failed) > 0:
    st.error("下列標的無法取得資料:" + "、".join(failed) + "。請稍後重試或更換標的。")
    st.stop()

prices_raw = prices_raw[all_codes]

first_dates = prices_raw.apply(lambda s: s.first_valid_index())
latest_code = first_dates.idxmax()

# 只保留使用者選擇區間內的資料,再取共同交易日
prices_raw = prices_raw[prices_raw.index >= requested_start]
prices = prices_raw.dropna(how="any")

if len(prices) < 2:
    st.error("所選標的在此區間內的共同交易日不足 2 天,請縮短標的組合或拉長回測區間。")
    st.stop()

# 資產淨值(Buy & Hold)
first_prices = prices.iloc[0]
shares = {}
for code in selected:
    shares[code] = initial_amount * weights[code] / first_prices[code]

port_value = pd.Series(0.0, index=prices.index)
for code in selected:
    port_value = port_value + prices[code] * shares[code]

bench_value = prices[benchmark] / first_prices[benchmark] * initial_amount

port_stats = perf_stats(port_value)
bench_stats = perf_stats(bench_value)

actual_start = prices.index[0]
actual_end = prices.index[-1]

# ---------------------------------------------------------------------------
# 主畫面標題與期間提示
# ---------------------------------------------------------------------------
st.title("📈 台美多元資產 ETF 配置與歷史回測視覺化系統")
st.caption("資料來源:Yahoo Finance(還原除權息價格)｜僅供課程學習,非投資建議")

st.markdown(
    "<div class='period-banner'>📅 <b>實際回測期間:</b>"
    + actual_start.strftime("%Y-%m-%d")
    + " ～ "
    + actual_end.strftime("%Y-%m-%d")
    + "(共 "
    + str(len(prices))
    + " 個共同交易日)｜所選區間:<b>"
    + period_label
    + "</b>｜基準:<b>"
    + etf_label(benchmark)
    + "</b></div>",
    unsafe_allow_html=True,
)

if actual_start > requested_start + pd.Timedelta(days=7):
    st.info(
        "實際回測天數短於所選區間,這是受限於所選標的中最晚上市的 ETF:"
        + etf_label(latest_code)
        + "(最早可用資料日 "
        + first_dates[latest_code].strftime("%Y-%m-%d")
        + ")。"
    )

# ---------------------------------------------------------------------------
# 模組 A:KPI 指標卡片
# ---------------------------------------------------------------------------
st.subheader("A｜投資組合關鍵績效指標")

pnl = port_stats["final"] - initial_amount
diff_final = port_stats["final"] - bench_stats["final"]
diff_total = (port_stats["total"] - bench_stats["total"]) * 100
diff_cagr = (port_stats["cagr"] - bench_stats["cagr"]) * 100
diff_vol = (port_stats["vol"] - bench_stats["vol"]) * 100

if np.isnan(port_stats["sharpe"]) or np.isnan(bench_stats["sharpe"]):
    diff_sharpe_text = None
else:
    diff_sharpe_text = f"{port_stats['sharpe'] - bench_stats['sharpe']:+.2f} vs 基準"

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.metric(
        "期末總資產 (NT$)",
        f"{port_stats['final']:,.0f}",
        delta=f"{diff_final:+,.0f} vs 基準",
    )
    st.caption(f"總損益:NT$ {pnl:+,.0f}")

with c2:
    st.metric(
        "累積總報酬率",
        fmt_pct(port_stats["total"]),
        delta=f"{diff_total:+.2f}% vs 基準",
    )

with c3:
    if port_stats["years"] < 1:
        cagr_label = "年化報酬率 (換算)"
        cagr_help = "回測期間不足 1 年,此為依區間報酬複利換算的年化數字,波動較大,僅供參考。"
    else:
        cagr_label = "年化報酬率 (CAGR)"
        cagr_help = "以實際回測期間計算的複合年均成長率。"
    st.metric(
        cagr_label,
        fmt_pct(port_stats["cagr"]),
        delta=f"{diff_cagr:+.2f}% vs 基準",
        help=cagr_help,
    )

with c4:
    st.metric(
        "年化波動度",
        fmt_pct(port_stats["vol"]),
        delta=f"{diff_vol:+.2f}% vs 基準",
        delta_color="inverse",
        help="日報酬標準差 x 根號 245(台股年交易日數)。數字越低代表波動越小。",
    )

with c5:
    st.metric(
        "夏普值 / 最大回檔",
        fmt_sharpe(port_stats["sharpe"]) + " / " + f"{port_stats['mdd'] * 100:.2f}%",
        delta=diff_sharpe_text,
        help="夏普值無風險利率設為 1.5%;最大回檔為期間內自高點下跌的最大幅度。",
    )
    st.caption(f"基準最大回檔:{bench_stats['mdd'] * 100:.2f}%")

# ---------------------------------------------------------------------------
# 模組 B:淨值曲線 + 配置環圈圖
# ---------------------------------------------------------------------------
st.subheader("B｜資產成長與配置結構")

col_left, col_right = st.columns([65, 35])

with col_left:
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=port_value.index,
            y=port_value.values,
            mode="lines",
            name="自訂投資組合",
            line=dict(color=NAVY, width=3),
            hovertemplate="NT$ %{y:,.0f}<extra>自訂投資組合</extra>",
        )
    )
    fig_line.add_trace(
        go.Scatter(
            x=bench_value.index,
            y=bench_value.values,
            mode="lines",
            name="基準:" + etf_label(benchmark),
            line=dict(color=GREY, width=2, dash="dash"),
            hovertemplate="NT$ %{y:,.0f}<extra>基準</extra>",
        )
    )
    style_figure(fig_line, 440, "資產淨值成長曲線 (NT$)")
    fig_line.update_yaxes(tickformat=",.0f", title_text="資產淨值 (NT$)")
    fig_line.update_xaxes(title_text="日期")
    st.plotly_chart(fig_line)

with col_right:
    labels = [etf_label(c) for c in selected]
    values = [round(weights[c] * 100, 2) for c in selected]
    classes = [ETF_POOL[c]["cls"] for c in selected]
    colors = [DONUT_COLORS[i % len(DONUT_COLORS)] for i in range(len(selected))]

    fig_donut = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                customdata=classes,
                hole=0.55,
                marker=dict(colors=colors, line=dict(color="white", width=2)),
                textinfo="percent",
                hovertemplate="%{label}<br>資產類別:%{customdata}<br>佔比:%{value:.2f}%<extra></extra>",
                sort=False,
            )
        ]
    )
    fig_donut.update_layout(
        title=dict(text="實際配置權重(標準化後)", font=dict(size=16, color=NAVY)),
        template="plotly_white",
        height=440,
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5),
        annotations=[
            dict(
                text="100%",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=22, color=NAVY),
            )
        ],
    )
    st.plotly_chart(fig_donut)

# ---------------------------------------------------------------------------
# 模組 C:水下回檔圖 + 相關係數熱力圖
# ---------------------------------------------------------------------------
st.subheader("C｜風險與分散效果")

col_dd, col_corr = st.columns(2)

with col_dd:
    dd_port = port_stats["drawdown"] * 100
    dd_bench = bench_stats["drawdown"] * 100

    fig_dd = go.Figure()
    fig_dd.add_trace(
        go.Scatter(
            x=dd_port.index,
            y=dd_port.values,
            mode="lines",
            name="自訂投資組合",
            line=dict(color=NAVY, width=2),
            fill="tozeroy",
            fillcolor="rgba(30,58,138,0.20)",
            hovertemplate="%{y:.2f}%<extra>自訂投資組合</extra>",
        )
    )
    fig_dd.add_trace(
        go.Scatter(
            x=dd_bench.index,
            y=dd_bench.values,
            mode="lines",
            name="基準:" + etf_label(benchmark),
            line=dict(color=GOLD, width=2, dash="dash"),
            hovertemplate="%{y:.2f}%<extra>基準</extra>",
        )
    )
    style_figure(fig_dd, 400, "水下回檔圖 (Underwater Chart)")
    fig_dd.update_yaxes(ticksuffix="%", title_text="距前高回檔幅度")
    fig_dd.update_xaxes(title_text="日期")
    st.plotly_chart(fig_dd)

with col_corr:
    if len(selected) >= 2:
        daily_ret = prices[selected].pct_change().dropna()
        corr = daily_ret.corr()
        axis_labels = [short_code(c) + " " + ETF_POOL[c]["name"] for c in selected]

        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr.values,
                x=axis_labels,
                y=axis_labels,
                zmin=-1,
                zmax=1,
                colorscale=[[0.0, GOLD], [0.5, CARD_BG], [1.0, NAVY]],
                texttemplate="%{z:.2f}",
                textfont=dict(size=13),
                hovertemplate="%{y} vs %{x}<br>相關係數:%{z:.3f}<extra></extra>",
                colorbar=dict(title="相關係數"),
            )
        )
        fig_corr.update_layout(
            title=dict(text="成分 ETF 日報酬相關係數", font=dict(size=16, color=NAVY)),
            template="plotly_white",
            height=400,
            margin=dict(l=20, r=20, t=60, b=30),
        )
        fig_corr.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_corr)
    else:
        st.info("相關係數熱力圖需要至少 2 檔 ETF,請在左側多選一檔標的。")

# ---------------------------------------------------------------------------
# 模組 D:成分 ETF 區間表現明細
# ---------------------------------------------------------------------------
st.subheader("D｜各成分 ETF 區間表現明細")

rows = []
for code in selected:
    series = prices[code]
    ret = series.pct_change().dropna()
    if len(ret) > 1:
        vol = ret.std() * np.sqrt(TRADING_DAYS) * 100
    else:
        vol = 0.0
    rows.append(
        {
            "代號": short_code(code),
            "名稱": ETF_POOL[code]["name"],
            "資產類別": ETF_POOL[code]["cls"],
            "配置權重(%)": round(weights[code] * 100, 2),
            "期初價": round(float(series.iloc[0]), 2),
            "期末價": round(float(series.iloc[-1]), 2),
            "區間報酬率(%)": round(float(series.iloc[-1] / series.iloc[0] - 1) * 100, 2),
            "年化波動度(%)": round(float(vol), 2),
        }
    )

detail_df = pd.DataFrame(rows)

st.dataframe(
    detail_df,
    hide_index=True,
    column_config={
        "配置權重(%)": st.column_config.NumberColumn(format="%.2f"),
        "期初價": st.column_config.NumberColumn(format="%.2f"),
        "期末價": st.column_config.NumberColumn(format="%.2f"),
        "區間報酬率(%)": st.column_config.NumberColumn(format="%.2f"),
        "年化波動度(%)": st.column_config.NumberColumn(format="%.2f"),
    },
)

csv_df = prices.copy()
csv_df.columns = [short_code(c) + "_還原收盤價" for c in csv_df.columns]
csv_df["組合資產淨值"] = port_value.round(2)
csv_df["基準資產淨值"] = bench_value.round(2)
csv_df["組合回檔(%)"] = (port_stats["drawdown"] * 100).round(4)
csv_df["基準回檔(%)"] = (bench_stats["drawdown"] * 100).round(4)
csv_df.index.name = "日期"

csv_bytes = csv_df.to_csv().encode("utf-8-sig")

st.download_button(
    label="⬇️ 下載回測日資料 CSV",
    data=csv_bytes,
    file_name="etf_backtest_daily.csv",
    mime="text/csv",
)

st.caption(
    "方法說明:股價皆為還原除權息價格;組合採期初一次買進持有;"
    "夏普值 = (年化平均報酬 - 1.5%) / 年化波動度;年化以 245 個交易日換算。"
)
