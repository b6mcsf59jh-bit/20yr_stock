import os
import platform
from concurrent.futures import ThreadPoolExecutor, as_completed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# 設定網頁標題與寬版版面
st.set_page_config(
    page_title="台股近 20 年 240MA 乖離率與殖利率分析系統",
    page_icon="📈",
    layout="wide",
)

# 設定 Matplotlib 支援繁體中文顯示
sys_os = platform.system()
if sys_os == "Windows":
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei"]
elif sys_os == "Darwin":
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang TC"]
else:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "WenQuanYi Micro Hei"]
plt.rcParams["axes.unicode_minus"] = False

CSV_FILE_PATH = "stock_list.csv"
ANALYSIS_YEARS = 20
FETCH_PERIOD = "21y"
MIN_VALID_YEARS = 10
SWING_WINDOW_WEEKS = 26


@st.cache_data
def load_stock_map(csv_path=CSV_FILE_PATH):
    """從 CSV 檔案讀取股票清單並建立雙向查詢字典（快取加速）"""
    if not os.path.exists(csv_path):
        return {}, {}

    df_list = None
    for enc in ("utf-8-sig", "utf-8", "cp950", "big5"):
        try:
            df_list = pd.read_csv(csv_path, dtype=str, encoding=enc)
            break
        except UnicodeDecodeError:
            continue

    if df_list is None:
        return {}, {}

    df_list.columns = df_list.columns.str.strip()
    code_candidates = ["代碼", "股票代碼", "代號", "股票代號", "code", "Code", "CODE"]
    name_candidates = ["名稱", "股票名稱", "公司名稱", "簡稱", "name", "Name", "NAME"]

    code_col = next((c for c in code_candidates if c in df_list.columns), None)
    name_col = next((c for c in name_candidates if c in df_list.columns), None)

    if code_col is None or name_col is None:
        if len(df_list.columns) >= 2:
            code_col, name_col = df_list.columns[0], df_list.columns[1]
        else:
            return {}, {}

    df_clean = df_list[[code_col, name_col]].dropna()
    codes = df_clean[code_col].str.strip()
    names = df_clean[name_col].str.strip()

    return dict(zip(codes, names)), dict(zip(names, codes))


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_history(ticker_code):
    """抓取上市 (.TW) 或上櫃 (.TWO) 近 21 年日線與股利資料（快取 1 小時）"""
    for suffix in (".TW", ".TWO"):
        symbol = f"{ticker_code}{suffix}"
        try:
            stock = yf.Ticker(symbol)
            temp_hist = stock.history(
                period=FETCH_PERIOD, interval="1d", auto_adjust=False
            )
            if temp_hist is not None and not temp_hist.empty:
                divs = stock.dividends
                if temp_hist.index.tz is not None:
                    temp_hist.index = temp_hist.index.tz_localize(None)
                if divs is not None and not divs.empty and divs.index.tz is not None:
                    divs.index = divs.index.tz_localize(None)
                return temp_hist, divs, symbol
        except Exception:
            continue
    return pd.DataFrame(), pd.Series(dtype=float), f"{ticker_code}.TW"


def calc_annual_dividend_yield(hist_df, divs_series, data_period, years=ANALYSIS_YEARS):
    """計算近 N 年每年的現金股利、股息殖利率、年平均240MA乖離率，以及(殖利率+乖離率)"""
    annual_price = hist_df["Close"].groupby(hist_df.index.year).last()

    if divs_series is not None and not divs_series.empty:
        annual_div = divs_series.groupby(divs_series.index.year).sum()
    else:
        annual_div = pd.Series(dtype=float)

    annual_bias = data_period["Bias_240"].groupby(data_period.index.year).mean()

    div_df = pd.DataFrame({"年底收盤價": annual_price})
    div_df["年度股利"] = div_df.index.map(annual_div).fillna(0.0)
    div_df["股息殖利率(%)"] = (div_df["年度股利"] / div_df["年底收盤價"]) * 100
    div_df["年平均乖離率(%)"] = div_df.index.map(annual_bias)

    div_df = div_df.tail(years).copy()
    div_df["殖利率+乖離率(%)"] = div_df["股息殖利率(%)"] + div_df["年平均乖離率(%)"]
    div_df.index.name = "年度"
    return div_df


def evaluate_bias_distribution(weekly_df):
    """評估近 20 年 240MA 乖離率的集中度與穩健性"""
    s = weekly_df["週平均乖離率"].dropna()
    mean_val = s.mean()
    median_val = s.median()
    std_val = s.std()
    q25 = s.quantile(0.25)
    q75 = s.quantile(0.75)
    iqr_val = q75 - q25
    skew_val = s.skew()
    pos_ratio = (s > 0).mean() * 100

    pos_sum = s[s > 0].sum()
    top10_n = max(1, int(len(s) * 0.10))
    top10_sum = s.nlargest(top10_n).clip(lower=0).sum()
    top10_contrib = (top10_sum / pos_sum * 100) if pos_sum > 0 else 0.0

    mean_median_gap = mean_val - median_val
    bias_ir = mean_val / std_val if std_val > 0 else 0.0

    if mean_val <= 0:
        pattern_type = "weak"
        pattern_label = "長期偏弱／負乖離型（多數時間處於年線下方）"
    elif pos_ratio >= 65 and mean_median_gap <= 3.0 and top10_contrib < 35:
        pattern_type = "steady"
        pattern_label = "穩健平均高型（長期穩定站穩年線，高乖離分布均勻）"
    elif top10_contrib >= 40 or mean_median_gap > 5.0 or skew_val > 1.0:
        pattern_type = "spike"
        pattern_label = "集中暴衝高型（少數波段急漲拉高平均，平日乖離較低）"
    else:
        pattern_type = "moderate"
        pattern_label = "溫和波段偏多型（中度波動、整體趨勢向上）"

    return {
        "mean": mean_val,
        "median": median_val,
        "gap": mean_median_gap,
        "std": std_val,
        "iqr": iqr_val,
        "skew": skew_val,
        "pos_ratio": pos_ratio,
        "top10_contrib": top10_contrib,
        "bias_ir": bias_ir,
        "type": pattern_type,
        "label": pattern_label,
    }


def compute_stock_summary(ticker_code, stock_name, min_years=MIN_VALID_YEARS):
    """供批次掃描呼叫的單檔精簡計算函式"""
    hist, divs, _ = fetch_stock_history(ticker_code)
    if hist.empty or "Close" not in hist.columns:
        return None

    data = pd.DataFrame({"Close": hist["Close"]}).dropna()
    data["MA240"] = data["Close"].rolling(window=240).mean()
    data["Bias_240"] = ((data["Close"] - data["MA240"]) / data["MA240"]) * 100

    data = data.dropna(subset=["MA240"]).copy()
    if data.empty:
        return None

    cutoff_date = data.index.max() - pd.DateOffset(years=ANALYSIS_YEARS)
    data_20y = data[data.index >= cutoff_date].copy()
    if data_20y.empty:
        return None

    weekly_df = (
        data_20y.resample("W-FRI")
        .agg(週平均乖離率=("Bias_240", "mean"))
        .dropna()
        .reset_index()
    )
    if weekly_df.empty:
        return None

    eval_stats = evaluate_bias_distribution(weekly_df)
    div_df = calc_annual_dividend_yield(hist, divs, data_20y, years=ANALYSIS_YEARS)

    valid_years = div_df["殖利率+乖離率(%)"].dropna()
    if len(valid_years) < min_years:
        return None

    return {
        "代碼": ticker_code,
        "名稱": stock_name,
        "有效年數": len(valid_years),
        "平均殖利率(%)": div_df["股息殖利率(%)"].mean(),
        "平均乖離率(%)": div_df["年平均乖離率(%)"].mean(),
        "殖利率+乖離率均值(%)": valid_years.mean(),
        "穩健比": eval_stats["bias_ir"],
        "型態代碼": eval_stats["type"],
        "型態判讀": eval_stats["label"].split("（")[0],
    }


def find_swing_extrema(series, window=SWING_WINDOW_WEEKS):
    """偵測序列的波段局部高點與低點索引"""
    vals = series.to_numpy()
    n = len(vals)
    if n < window * 2 + 1:
        window = max(4, n // 6)

    raw_peaks, raw_troughs = [], []
    for i in range(window, n - window):
        seg = vals[i - window : i + window + 1]
        if vals[i] == np.max(seg):
            raw_peaks.append(i)
        if vals[i] == np.min(seg):
            raw_troughs.append(i)

    def filter_close_points(indices, is_peak=True):
        filtered = []
        for idx in indices:
            if not filtered or (idx - filtered[-1]) >= window:
                filtered.append(idx)
            else:
                prev_idx = filtered[-1]
                if (is_peak and vals[idx] > vals[prev_idx]) or (
                    not is_peak and vals[idx] < vals[prev_idx]
                ):
                    filtered[-1] = idx
        return filtered

    return filter_close_points(raw_peaks, True), filter_close_points(raw_troughs, False)


def annotate_extrema_and_swings(
    ax, vals, x_labels, val_fmt="{:.1f}", include_date_on_abs=True
):
    """在指定的子圖上同時標示「全區間最高/最低點」與「各波段高低點」"""
    if vals.empty:
        return

    n = len(vals)
    abs_max_pos = int(vals.idxmax())
    abs_min_pos = int(vals.idxmin())
    abs_max_val = vals.iloc[abs_max_pos]
    abs_min_val = vals.iloc[abs_min_pos]

    peaks, troughs = find_swing_extrema(vals, window=SWING_WINDOW_WEEKS)

    min_sep = max(12, SWING_WINDOW_WEEKS // 2)
    swing_peaks = [p for p in peaks if abs(p - abs_max_pos) >= min_sep]
    swing_troughs = [t for t in troughs if abs(t - abs_min_pos) >= min_sep]

    y_span = abs_max_val - abs_min_val
    pad_top = max(y_span * 0.24, abs(abs_max_val) * 0.08, 2.0)
    pad_bot = max(y_span * 0.24, abs(abs_min_val) * 0.08, 2.0)
    ax.set_ylim(abs_min_val - pad_bot, abs_max_val + pad_top)

    def get_x_offset(pos):
        if pos > n * 0.88:
            return -14
        elif pos < n * 0.12:
            return 14
        return 0

    for p in swing_peaks:
        p_val = vals.iloc[p]
        p_date = x_labels[p][:7]
        ax.scatter([p], [p_val], color="#ff7f0e", s=26, zorder=4)
        ax.annotate(
            f"{val_fmt.format(p_val)}({p_date})",
            xy=(p, p_val),
            xytext=(get_x_offset(p), 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#a63603",
            bbox=dict(
                boxstyle="round,pad=0.18",
                fc="#fffaf0",
                ec="#fd8d3c",
                lw=0.7,
                alpha=0.88,
            ),
            arrowprops=dict(arrowstyle="-", color="#fd8d3c", lw=0.7),
            zorder=5,
        )

    for t in swing_troughs:
        t_val = vals.iloc[t]
        t_date = x_labels[t][:7]
        ax.scatter([t], [t_val], color="#17becf", s=26, zorder=4)
        ax.annotate(
            f"{val_fmt.format(t_val)}({t_date})",
            xy=(t, t_val),
            xytext=(get_x_offset(t), -10),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7.2,
            color="#08519c",
            bbox=dict(
                boxstyle="round,pad=0.18",
                fc="#f2f9ff",
                ec="#6baed6",
                lw=0.7,
                alpha=0.88,
            ),
            arrowprops=dict(arrowstyle="-", color="#6baed6", lw=0.7),
            zorder=5,
        )

    max_date_str = (
        x_labels[abs_max_pos] if include_date_on_abs else x_labels[abs_max_pos][:7]
    )
    ax.scatter([abs_max_pos], [abs_max_val], color="#d62728", s=50, zorder=6)
    ax.annotate(
        f"最高: {val_fmt.format(abs_max_val)}({max_date_str})",
        xy=(abs_max_pos, abs_max_val),
        xytext=(get_x_offset(abs_max_pos), 13),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#b22222",
        bbox=dict(
            boxstyle="round,pad=0.25",
            fc="#fff0f0",
            ec="#d62728",
            lw=1.0,
            alpha=0.95,
        ),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.1),
        zorder=7,
    )

    min_date_str = (
        x_labels[abs_min_pos] if include_date_on_abs else x_labels[abs_min_pos][:7]
    )
    ax.scatter([abs_min_pos], [abs_min_val], color="#1f77b4", s=50, zorder=6)
    ax.annotate(
        f"最低: {val_fmt.format(abs_min_val)}({min_date_str})",
        xy=(abs_min_pos, abs_min_val),
        xytext=(get_x_offset(abs_min_pos), -14),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color="#0b5394",
        bbox=dict(
            boxstyle="round,pad=0.25",
            fc="#eef7ff",
            ec="#1f77b4",
            lw=1.0,
            alpha=0.95,
        ),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.1),
        zorder=7,
    )


def build_stock_figure(
    ticker_code, stock_name, weekly_df, avg_bias_20y, div_df, avg_yield_20y
):
    """建立 3 合 1 Matplotlib 圖表物件供網頁渲染"""
    x_labels = weekly_df["週別日期"].tolist()
    x_idx = range(len(x_labels))

    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=(14.5, 11.5),
        gridspec_kw={"height_ratios": [1.35, 1.15, 0.85]},
    )

    ax1.plot(x_idx, weekly_df["週均價"], label="週均價", color="#1f77b4", linewidth=1.4)
    ax1.plot(
        x_idx,
        weekly_df["MA240週均價"],
        label="240MA 週均價（年線）",
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.4,
    )
    annotate_extrema_and_swings(
        ax1, weekly_df["週均價"], x_labels, val_fmt="{:.1f}元", include_date_on_abs=True
    )
    ax1.set_title(
        f"【{ticker_code} {stock_name}】近 {ANALYSIS_YEARS} 年週均價、240MA 乖離率與歷年股息殖利率（含波段高低點標示）",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax1.set_ylabel("股價 (元)", fontsize=11)
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)

    bias_vals = weekly_df["週平均乖離率"]
    median_bias = bias_vals.median()
    ax2.plot(
        x_idx,
        bias_vals,
        label="240MA 週平均乖離率 (%)",
        color="#2ca02c",
        linewidth=1.2,
    )
    ax2.fill_between(
        x_idx, bias_vals, 0, where=(bias_vals >= 0), color="#2ca02c", alpha=0.15
    )
    ax2.fill_between(
        x_idx, bias_vals, 0, where=(bias_vals < 0), color="#d62728", alpha=0.15
    )
    ax2.axhline(0, color="gray", linestyle="-", linewidth=1, alpha=0.8)
    ax2.axhline(
        avg_bias_20y,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"20 年平均值 ({avg_bias_20y:+.2f}%)",
    )
    ax2.axhline(
        median_bias,
        color="#17becf",
        linestyle="-.",
        linewidth=1.4,
        label=f"20 年中位數 ({median_bias:+.2f}%)",
    )
    annotate_extrema_and_swings(
        ax2, bias_vals, x_labels, val_fmt="{:+.1f}%", include_date_on_abs=True
    )
    ax2.set_ylabel("乖離率 (%)", fontsize=11)
    ax2.legend(loc="upper left", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)

    step = max(1, len(x_labels) // 24)
    tick_positions = list(x_idx)[::step]
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels([])
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels(x_labels[::step], rotation=45, ha="right", fontsize=8.5)

    years_str = div_df.index.astype(str).tolist()
    yield_vals = div_df["股息殖利率(%)"].tolist()
    bars = ax3.bar(
        years_str,
        yield_vals,
        color="#9467bd",
        alpha=0.82,
        width=0.58,
        label="年度股息殖利率 (%)",
    )
    ax3.axhline(
        avg_yield_20y,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"近 {len(div_df)} 年平均殖利率 ({avg_yield_20y:.2f}%)",
    )
    max_y = max(yield_vals) if yield_vals else 0
    ax3.set_ylim(0, max(max_y * 1.25, 1.0))
    for bar, y_val in zip(bars, yield_vals):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (max_y * 0.03 if max_y > 0 else 0.05),
            f"{y_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax3.set_ylabel("殖利率 (%)", fontsize=11)
    ax3.set_xlabel("除息年度", fontsize=11)
    ax3.tick_params(axis="x", rotation=45)
    ax3.legend(loc="upper left", fontsize=10)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    return fig


def render_single_stock_tab(code_to_name, name_to_code):
    """單檔股票深度分析分頁"""
    col_input, col_btn = st.columns([3, 1])
    with col_input:
        if code_to_name:
            options = [f"{c} {n}" for c, n in code_to_name.items()]
            selected = st.selectbox(
                "選擇或搜尋股票（可直接輸入代碼或公司名稱過濾）",
                options=options,
                index=0,
            )
            custom_code = st.text_input(
                "或手動輸入清單外股票代碼（例如 2345、0050）",
                placeholder="若上方已選好可留空",
            ).strip()
        else:
            st.warning(f"未偵測到 `{CSV_FILE_PATH}`，可直接手動輸入股票代碼查詢。")
            selected = None
            custom_code = st.text_input("請輸入股票代碼（例如 2330、2345）", value="2330").strip()

    with col_btn:
        st.write("")
        st.write("")
        run_btn = st.button("🚀 開始分析", type="primary", use_container_width=True)

    if custom_code:
        code = custom_code
        name = code_to_name.get(code, "清單外股票/ETF")
    elif selected:
        code, name = selected.split(" ", 1)
    else:
        return

    if run_btn or custom_code or selected:
        with st.spinner(f"正在下載【{code} {name}】近 {ANALYSIS_YEARS} 年歷史股價與股利資料..."):
            hist, divs, used_symbol = fetch_stock_history(code)

        if hist.empty:
            st.error(f"找不到 `{code}.TW` 或 `{code}.TWO` 的交易資料，請確認代碼是否正確。")
            return

        data = pd.DataFrame({"Close": hist["Close"]}).dropna()
        data["MA240"] = data["Close"].rolling(window=240).mean()
        data["Bias_240"] = ((data["Close"] - data["MA240"]) / data["MA240"]) * 100
        data = data.dropna(subset=["MA240"]).copy()

        cutoff_date = data.index.max() - pd.DateOffset(years=ANALYSIS_YEARS)
        data_20y = data[data.index >= cutoff_date].copy()

        if data_20y.empty:
            st.warning("該股票上市時間不足以計算 240MA，無法產出分析。")
            return

        weekly_df = (
            data_20y.resample("W-FRI")
            .agg(
                週均價=("Close", "mean"),
                MA240週均價=("MA240", "mean"),
                週平均乖離率=("Bias_240", "mean"),
            )
            .dropna()
            .reset_index()
        )
        weekly_df["週別日期"] = weekly_df["Date"].dt.strftime("%Y-%m-%d")
        first_week_price = weekly_df["週均價"].iloc[0]
        weekly_df["起始週累計漲跌幅(%)"] = (
            (weekly_df["週均價"] - first_week_price) / first_week_price
        ) * 100

        eval_stats = evaluate_bias_distribution(weekly_df)
        avg_bias_20y = eval_stats["mean"]
        div_df = calc_annual_dividend_yield(hist, divs, data_20y, years=ANALYSIS_YEARS)
        avg_yield_20y = div_df["股息殖利率(%)"].mean()
        avg_combo_20y = div_df["殖利率+乖離率(%)"].mean()

        st.subheader(f"📊 【{used_symbol} {name}】近 {ANALYSIS_YEARS} 年核心指標摘要")
        st.info(f"**結構型態判讀**：{eval_stats['label']}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("20 年平均乖離率", f"{avg_bias_20y:+.2f}%", f"中位數 {eval_stats['median']:+.2f}%")
        m2.metric("20 年平均殖利率", f"{avg_yield_20y:.2f}%")
        m3.metric("殖利率 + 乖離率均值", f"{avg_combo_20y:+.2f}%")
        m4.metric("乖離穩健比 (均值/標準差)", f"{eval_stats['bias_ir']:+.2f}", f"正乖離佔比 {eval_stats['pos_ratio']:.1f}%")

        fig = build_stock_figure(code, name, weekly_df, avg_bias_20y, div_df, avg_yield_20y)
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("📋 查看乖離率集中度與穩健性詳細統計", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.write(f"- **均值 - 中位數落差**：`{eval_stats['gap']:+.2f}%`")
            c1.write(f"- **標準差 (波動度)**：`{eval_stats['std']:.2f}%`")
            c2.write(f"- **四分位距 (IQR)**：`{eval_stats['iqr']:.2f}%`")
            c2.write(f"- **偏態係數**：`{eval_stats['skew']:+.2f}`")
            c3.write(f"- **正乖離週數佔比**：`{eval_stats['pos_ratio']:.1f}%`")
            c3.write(f"- **前 10% 高峰週貢獻度**：`{eval_stats['top10_contrib']:.1f}%`")

        tab_annual, tab_weekly = st.tabs(["📅 歷年股息殖利率與年均乖離率", "📈 每週 240MA 均價與乖離率明細"])
        with tab_annual:
            div_display = pd.DataFrame(
                {
                    "年度": div_df.index.astype(str),
                    "年度股利(元)": div_df["年度股利"].round(2),
                    "年底收盤價(元)": div_df["年底收盤價"].round(2),
                    "股息殖利率(%)": div_df["股息殖利率(%)"].map(lambda x: f"{x:.2f}%"),
                    "年平均乖離率(%)": div_df["年平均乖離率(%)"].map(
                        lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A"
                    ),
                    "殖利率+乖離率(%)": div_df["殖利率+乖離率(%)"].map(
                        lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A"
                    ),
                }
            )
            st.dataframe(div_display, use_container_width=True, hide_index=True)

        with tab_weekly:
            weekly_display = pd.DataFrame(
                {
                    "週別日期": weekly_df["週別日期"],
                    "週均價": weekly_df["週均價"].round(2),
                    "240MA週均價": weekly_df["MA240週均價"].round(2),
                    "起始週累計漲跌幅(%)": weekly_df["起始週累計漲跌幅(%)"].map(lambda x: f"{x:+.2f}%"),
                    "240MA乖離率(%)": weekly_df["週平均乖離率"].map(lambda x: f"{x:+.2f}%"),
                }
            )
            st.dataframe(weekly_display, use_container_width=True, hide_index=True)


def render_batch_scan_tab(code_to_name):
    """全市場批次掃描 Top 50 分頁"""
    if not code_to_name:
        st.error(f"找不到 `{CSV_FILE_PATH}`，無法執行全市場掃描。請將股票清單放在程式同一目錄下。")
        return

    mode_options = {
        "排除「集中暴衝高型」（推薦：保留穩健平均高型 + 溫和波段偏多型）": ("no_spike", ["steady", "moderate", "weak"]),
        "全部類型（不篩選，含集中暴衝高型）": ("all_types", None),
        "僅限「穩健平均高型」（最嚴格：長期穩定站穩年線、均勻高乖離）": ("steady_only", ["steady"]),
        "僅限「溫和波段偏多型」": ("moderate_only", ["moderate"]),
    }

    selected_mode = st.selectbox("選擇乖離率結構篩選條件", options=list(mode_options.keys()))
    top_n = st.slider("顯示前幾名排行榜", min_value=10, max_value=100, value=50, step=10)

    if st.button("🔍 開始全市場批次掃描", type="primary"):
        mode_key, allowed_types = mode_options[selected_mode]
        total = len(code_to_name)
        progress_bar = st.progress(0, text=f"準備掃描共 {total} 檔股票...")
        results = []
        completed = 0

        with ThreadPoolExecutor(max_workers=8) as executor:
            future_to_stock = {
                executor.submit(compute_stock_summary, code, name): (code, name)
                for code, name in code_to_name.items()
            }
            for future in as_completed(future_to_stock):
                completed += 1
                if completed % 10 == 0 or completed == total:
                    progress_bar.progress(
                        completed / total,
                        text=f"掃描進度：{completed} / {total} 檔 ({completed / total * 100:.1f}%)",
                    )
                try:
                    res = future.result()
                    if res is not None:
                        results.append(res)
                except Exception:
                    continue

        progress_bar.empty()

        if not results:
            st.error("未能取得任何有效股票數據，請檢查網路連線或 CSV 內容。")
            return

        res_df = pd.DataFrame(results)
        filtered_df = (
            res_df[res_df["型態代碼"].isin(allowed_types)].copy()
            if allowed_types is not None
            else res_df.copy()
        )

        if filtered_df.empty:
            st.warning("在所選篩選條件下沒有符合的股票。")
            return

        filtered_df = filtered_df.sort_values(
            by="殖利率+乖離率均值(%)", ascending=False
        ).reset_index(drop=True)
        top_df = filtered_df.head(top_n).copy()
        top_df.insert(0, "排名", range(1, len(top_df) + 1))

        st.success(f"掃描完成！共分析 {len(res_df)} 檔有效股票，符合條件共 {len(filtered_df)} 檔。")

        export_df = top_df.drop(columns=["型態代碼"])
        csv_bytes = export_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            label=f"📥 下載 Top {len(top_df)} 排行榜 CSV",
            data=csv_bytes,
            file_name=f"top{len(top_df)}_20yr_yield_plus_bias_{mode_key}.csv",
            mime="text/csv",
        )

        display_top = pd.DataFrame(
            {
                "排名": top_df["排名"],
                "代碼": top_df["代碼"],
                "名稱": top_df["名稱"],
                "有效年數": top_df["有效年數"],
                "20年平均殖利率": top_df["平均殖利率(%)"].map(lambda x: f"{x:.2f}%"),
                "20年平均乖離率": top_df["平均乖離率(%)"].map(lambda x: f"{x:+.2f}%"),
                "殖利率+乖離率均值": top_df["殖利率+乖離率均值(%)"].map(lambda x: f"{x:+.2f}%"),
                "穩健比": top_df["穩健比"].map(lambda x: f"{x:+.2f}"),
                "乖離型態判讀": top_df["型態判讀"],
            }
        )
        st.dataframe(display_top, use_container_width=True, hide_index=True)


def main():
    st.title("📈 台股近 20 年 240MA 乖離率與股息殖利率分析系統")
    code_to_name, name_to_code = load_stock_map(CSV_FILE_PATH)

    if code_to_name:
        st.caption(f"已從 `{CSV_FILE_PATH}` 載入共 {len(code_to_name)} 檔股票清單")

    tab1, tab2 = st.tabs(["🔎 單檔股票深度分析", "🏆 全市場批次掃描排行"])
    with tab1:
        render_single_stock_tab(code_to_name, name_to_code)
    with tab2:
        render_batch_scan_tab(code_to_name)


if __name__ == "__main__":
    main()
