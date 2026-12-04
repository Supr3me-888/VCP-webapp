import io
import math
import datetime
import warnings
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="SEPA® VCP 港美股真實數據掃描器",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@media (max-width: 768px) {
    .block-container { padding: 1rem 0.6rem 2rem 0.6rem !important; }
    h1 { font-size: 1.35rem !important; }
    h2, h3 { font-size: 1.1rem !important; }
    [data-testid="stMetricValue"] { font-size: 1.15rem !important; }
    [data-testid="stMetricDelta"] { font-size: 0.78rem !important; }
    [data-testid="stMetric"] {
        background: #161f33;
        padding: 8px 10px;
        border-radius: 8px;
        border: 1px solid #1e293b;
    }
}
</style>
""", unsafe_allow_html=True)

HKT = datetime.timezone(datetime.timedelta(hours=8))

# ===================== 1. 股票池 =====================
def get_hk_universe():
    hk_tickers = [
        "0005.HK", "0011.HK", "0388.HK", "0939.HK", "1299.HK", "1398.HK", "2318.HK",
        "2388.HK", "2601.HK", "2628.HK", "3328.HK", "3968.HK", "3988.HK", "0966.HK",
        "1336.HK", "2328.HK", "1658.HK", "6030.HK", "6886.HK", "3908.HK", "1776.HK",
        "0001.HK", "0002.HK", "0003.HK", "0006.HK", "0012.HK", "0016.HK", "0017.HK",
        "0019.HK", "0066.HK", "0083.HK", "0101.HK", "0316.HK", "0688.HK", "0823.HK",
        "0836.HK", "0902.HK", "0916.HK", "1038.HK", "1109.HK", "1113.HK", "1193.HK",
        "1919.HK", "1972.HK", "1997.HK", "2688.HK", "0293.HK", "0267.HK", "0991.HK",
        "0700.HK", "9988.HK", "3690.HK", "1810.HK", "9618.HK", "9999.HK", "9888.HK",
        "1024.HK", "9961.HK", "0981.HK", "1347.HK", "0992.HK", "2382.HK", "0285.HK",
        "2018.HK", "0268.HK", "3888.HK", "0780.HK", "6618.HK", "0241.HK", "9626.HK",
        "9898.HK", "1797.HK", "0020.HK", "6690.HK", "0772.HK", "1357.HK", "2400.HK",
        "0857.HK", "0883.HK", "0386.HK", "1088.HK", "1171.HK", "1898.HK", "2899.HK",
        "1378.HK", "3993.HK", "2099.HK", "1818.HK", "1787.HK", "1208.HK", "2600.HK",
        "0941.HK", "0728.HK", "0762.HK", "0669.HK", "0914.HK", "1800.HK", "0390.HK",
        "1186.HK", "1766.HK", "2338.HK", "3898.HK", "0968.HK", "3800.HK", "1072.HK",
        "1211.HK", "0175.HK", "2015.HK", "9868.HK", "9866.HK", "9863.HK", "2333.HK",
        "2020.HK", "2331.HK", "2313.HK", "9633.HK", "0291.HK", "0168.HK", "2319.HK",
        "1876.HK", "6862.HK", "9992.HK", "6181.HK", "0300.HK", "0027.HK", "1928.HK",
        "1128.HK", "2282.HK", "0880.HK", "1929.HK", "9922.HK", "0151.HK", "0322.HK",
        "2269.HK", "2359.HK", "1093.HK", "1177.HK", "3692.HK", "1801.HK", "6160.HK",
        "9926.HK", "1099.HK", "0867.HK", "1530.HK", "1548.HK", "2196.HK", "6855.HK"
    ]
    return sorted(list(set(hk_tickers)))


@st.cache_data(ttl=86400)
def get_us_universe():
    headers = {"User-Agent": "Mozilla/5.0"}
    tickers = set([
        "SN", "GKOS", "PLMR", "SEZL", "APP", "PLTR", "HOOD", "RDDT", "HIMS",
        "DUOL", "CAVA", "CELH", "ONON", "ELF", "VRT", "MOD", "FIX", "EME",
        "CLS", "ALAB", "ASTS", "RKLB", "SOFI", "AFRM", "TOST", "IOT", "NET"
    ])
    try:
        r_sp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=10)
        sp_df = pd.read_html(io.StringIO(r_sp.text))[0]
        for s in sp_df["Symbol"].dropna():
            tickers.add(str(s).strip().replace(".", "-"))
    except Exception:
        pass
    try:
        r_ndx = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers, timeout=10)
        for tbl in pd.read_html(io.StringIO(r_ndx.text)):
            col = "Ticker" if "Ticker" in tbl.columns else ("Symbol" if "Symbol" in tbl.columns else None)
            if col:
                for s in tbl[col].dropna():
                    tickers.add(str(s).strip().replace(".", "-"))
                break
    except Exception:
        pass
    if len(tickers) < 50:
        tickers.update([
            "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "LLY", "ABBV",
            "JPM", "V", "MA", "UNH", "XOM", "COST", "HD", "PG", "JNJ", "NFLX", "AMD", "CRM"
        ])
    return sorted(list(tickers))


# ===================== 2. 工具函數 =====================
def safe_float(val, digits=2):
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def fmt_large_num(num, currency=""):
    if num is None:
        return "N/A"
    try:
        v = float(num)
        if math.isnan(v) or math.isinf(v):
            return "N/A"
        sign = "-" if v < 0 else ""
        av = abs(v)
        if av >= 1e12:
            return f"{sign}{currency}{av/1e12:.2f}T"
        if av >= 1e9:
            return f"{sign}{currency}{av/1e9:.2f}B"
        if av >= 1e6:
            return f"{sign}{currency}{av/1e6:.1f}M"
        return f"{sign}{currency}{av:,.0f}"
    except Exception:
        return "N/A"


def calc_weighted_rs_raw(close_series):
    c = close_series.values
    n = len(c)
    if n < 200:
        return np.nan
    c0 = c[-1]
    return (
        0.4 * (c0 / c[max(0, n - 63)] - 1.0) +
        0.2 * (c0 / c[max(0, n - 126)] - 1.0) +
        0.2 * (c0 / c[max(0, n - 189)] - 1.0) +
        0.2 * (c0 / c[max(0, n - 252)] - 1.0)
    )


def measure_contraction_wave(df_slice):
    highs, lows, dates = df_slice["High"].values, df_slice["Low"].values, df_slice.index
    best_dd, peak_val, peak_i = 0.0, float(highs[0]), 0
    best_pair = (0, 0, float(highs[0]), float(lows[0]))

    for i in range(len(df_slice)):
        if highs[i] > peak_val:
            peak_val, peak_i = float(highs[i]), i
        dd = (peak_val - float(lows[i])) / peak_val * 100.0 if peak_val > 0 else 0.0
        if dd > best_dd:
            best_dd = dd
            best_pair = (peak_i, i, peak_val, float(lows[i]))

    if best_dd < 0.5:
        hi_i, lo_i = int(np.argmax(highs)), int(np.argmin(lows))
        hi_v, lo_v = float(highs[hi_i]), float(lows[lo_i])
        best_dd = (hi_v - lo_v) / hi_v * 100.0 if hi_v > 0 else 0.0
        best_pair = (hi_i, lo_i, hi_v, lo_v)

    p_i, t_i, p_v, t_v = best_pair
    return {
        "depth_pct": round(float(best_dd), 2),
        "peak_date": dates[p_i],
        "trough_date": dates[t_i],
        "peak_price": round(p_v, 2),
        "trough_price": round(t_v, 2)
    }


def batch_download_yf(tickers, auto_adjust=True, chunk_size=80, progress_bar=None, base_p=0.0, span_p=1.0):
    data_map = {}
    total = len(tickers)
    for i in range(0, total, chunk_size):
        chunk = tickers[i:i + chunk_size]
        try:
            df = yf.download(
                chunk, period="18mo", interval="1d", group_by="ticker",
                auto_adjust=auto_adjust, threads=True, progress=False
            )
            if df is not None and not df.empty:
                if len(chunk) == 1:
                    t = chunk[0]
                    sub = df.copy()
                    if isinstance(sub.columns, pd.MultiIndex):
                        sub.columns = sub.columns.get_level_values(-1)
                    sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna()
                    if len(sub) >= 220:
                        sub.index = pd.to_datetime(sub.index).tz_localize(None)
                        data_map[t] = sub
                else:
                    avail = set(df.columns.get_level_values(0))
                    for t in chunk:
                        if t not in avail:
                            continue
                        sub = df[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
                        if len(sub) >= 220:
                            sub.index = pd.to_datetime(sub.index).tz_localize(None)
                            data_map[t] = sub
        except Exception:
            pass
        if progress_bar is not None:
            pct = min(1.0, base_p + span_p * (min(i + chunk_size, total) / max(1, total)))
            progress_bar.progress(pct)
    return data_map


# ===================== 3. 核心掃描引擎 =====================
def scan_market(market_code, tickers, cfg, progress_bar, base_p, span_p):
    data_map = batch_download_yf(tickers, auto_adjust=cfg["auto_adjust"], progress_bar=progress_bar, base_p=base_p, span_p=span_p)
    if not data_map:
        return []

    raw_rs = {sym: calc_weighted_rs_raw(df["Close"]) for sym, df in data_map.items()}
    raw_rs = {k: v for k, v in raw_rs.items() if not np.isnan(v)}
    rs_percentiles = (pd.Series(raw_rs).rank(pct=True) * 99).round().clip(1, 99).astype(int).to_dict()

    min_price = cfg["hk_min_price"] if market_code == "HK" else cfg["us_min_price"]
    min_turnover = (cfg["hk_min_turnover_m"] if market_code == "HK" else cfg["us_min_turnover_m"]) * 1_000_000
    currency = "HK$" if market_code == "HK" else "US$"
    results = []

    for sym, df in data_map.items():
        if sym not in rs_percentiles:
            continue
        close, vol = df["Close"], df["Volume"]
        last_close = float(close.iloc[-1])
        last_date = df.index[-1]
        avg_turnover_20 = float((close * vol).tail(20).mean())

        if last_close < min_price or avg_turnover_20 < min_turnover:
            continue

        sma50, sma150, sma200 = close.rolling(50).mean(), close.rolling(150).mean(), close.rolling(200).mean()
        vol_sma20, vol_sma50 = vol.rolling(20).mean(), vol.rolling(50).mean()

        s50, s150, s200, s200_1m = float(sma50.iloc[-1]), float(sma150.iloc[-1]), float(sma200.iloc[-1]), float(sma200.iloc[-21])
        if any(np.isnan([s50, s150, s200, s200_1m])):
            continue

        df_1y = df.tail(252)
        high_52w, low_52w = float(df_1y["High"].max()), float(df_1y["Low"].min())
        pct_above_low = (last_close / low_52w - 1.0) * 100.0
        pct_from_high = (1.0 - last_close / high_52w) * 100.0

        prev_yr = df[df.index.year < last_date.year]
        ytd_base = float(prev_yr["Close"].iloc[-1]) if not prev_yr.empty else float(df[df.index.year == last_date.year]["Close"].iloc[0])
        ytd_pct = (last_close / ytd_base - 1.0) * 100.0
        if cfg["require_ytd"] and ytd_pct <= 0:
            continue

        rs_rating = rs_percentiles[sym]
        stage2_rules = [
            (last_close > s150) and (last_close > s200),
            (s150 > s200),
            (s200 > s200_1m),
            (s50 > s150) and (s50 > s200),
            (last_close > s50),
            (last_close >= low_52w * 1.30),
            (last_close >= high_52w * 0.75),
            (rs_rating > cfg["min_rs"])
        ]
        if sum(stage2_rules) < 8:
            continue

        w1 = measure_contraction_wave(df.iloc[-55:-28])
        w2 = measure_contraction_wave(df.iloc[-28:-11])
        w3 = measure_contraction_wave(df.iloc[-11:])
        t1, t2, t3 = w1["depth_pct"], w2["depth_pct"], w3["depth_pct"]

        v5 = float(vol.tail(5).mean())
        v50 = float(vol_sma50.iloc[-1]) if not np.isnan(vol_sma50.iloc[-1]) else float(vol.tail(50).mean())
        v_ratio = (v5 / v50) if v50 > 0 else 1.0
        min_v5_ratio = (float(vol.tail(5).min()) / v50) if v50 > 0 else 1.0
        vdu_pass = (v_ratio < 0.90) or (min_v5_ratio < 0.65)

        progressive_vcp = (t1 > t2) and (t2 >= t3) and (t3 <= cfg["max_t3"]) and (t1 <= 35.0)
        tight_handle = (t3 <= cfg["max_t3"]) and (t2 <= 16.0)

        if progressive_vcp and vdu_pass:
            vcp_status, status_label = "STRICT_VCP", "精選 VCP (T1>T2>T3 + VDU)"
        elif tight_handle and vdu_pass:
            vcp_status, status_label = "TIGHT_VCP", "窄幅手柄 + VDU"
        elif progressive_vcp:
            vcp_status, status_label = "VCP_NO_VDU", "VCP 收縮（待縮量）"
        else:
            vcp_status, status_label = "STAGE2_LEADER", "Stage 2 強勢股"

        pivot_trigger = round(float(df.tail(12)["High"].max()), 2)
        max_buy = round(pivot_trigger * 1.015, 2)
        stop_loss = round(float(df.tail(10)["Low"].min()) * 0.995, 2)
        dist_to_pivot = round((pivot_trigger - last_close) / last_close * 100.0, 2)
        risk_pct = round((stop_loss - pivot_trigger) / pivot_trigger * 100.0, 2)
        target_2r = round(pivot_trigger + 2.0 * (pivot_trigger - stop_loss), 2)

        plot_df = df.tail(252).copy()
        plot_df["SMA50"] = sma50.tail(252)
        plot_df["SMA150"] = sma150.tail(252)
        plot_df["SMA200"] = sma200.tail(252)
        plot_df["VOL20"] = vol_sma20.tail(252)

        tier_score = {"STRICT_VCP": 300, "TIGHT_VCP": 200, "VCP_NO_VDU": 120, "STAGE2_LEADER": 50}[vcp_status]
        rank_score = tier_score + rs_rating - abs(dist_to_pivot) * 2.0 - t3 * 1.5

        results.append({
            "symbol": sym, "market": market_code, "currency": currency,
            "lastDate": last_date.strftime("%Y-%m-%d"), "close": round(last_close, 2),
            "turnoverM": round(avg_turnover_20 / 1_000_000, 1), "ytdPct": round(ytd_pct, 1),
            "rs": int(rs_rating), "pctAboveLow": round(pct_above_low, 1),
            "pctFromHigh": round(pct_from_high, 1),
            "t1": t1, "t2": t2, "t3": t3, "waves": [w1, w2, w3],
            "vduRatio": round(v_ratio * 100, 0), "vduPass": bool(vdu_pass),
            "vcpStatus": vcp_status, "statusLabel": status_label,
            "pivot": pivot_trigger, "maxBuy": max_buy, "distPivotPct": dist_to_pivot,
            "stopLoss": stop_loss, "riskPct": risk_pct, "target2R": target_2r,
            "rankScore": round(rank_score, 2), "df": plot_df
        })

    results.sort(key=lambda x: x["rankScore"], reverse=True)
    return results


# ===================== 4. 按需抓取公司背景、ER 及三大財報 (帶快取) =====================
def get_row_val(df, col, candidates):
    if df is None or df.empty:
        return None
    for key in candidates:
        if key in df.index:
            f = safe_float(df.loc[key, col], 4)
            if f is not None:
                return f
    return None


def build_statement_dfs(inc_df, bs_df, cf_df, cur):
    def _inc(df):
        if df is None or df.empty:
            return pd.DataFrame()
        cols = list(df.columns)[:4]
        periods = [pd.to_datetime(c).strftime("%Y-%m-%d") for c in cols]
        revs = [get_row_val(df, c, ["Total Revenue", "Operating Revenue"]) for c in cols]
        gps = [get_row_val(df, c, ["Gross Profit"]) for c in cols]
        ops = [get_row_val(df, c, ["Operating Income", "EBIT"]) for c in cols]
        nis = [get_row_val(df, c, ["Net Income", "Net Income Common Stockholders"]) for c in cols]
        epss = [get_row_val(df, c, ["Diluted EPS", "Basic EPS"]) for c in cols]
        data = {
            "總營收 (Total Revenue)": [fmt_large_num(v, cur) for v in revs],
            "毛利 (Gross Profit)": [fmt_large_num(v, cur) for v in gps],
            "毛利率 (Gross Margin)": [f"{g/r*100:.1f}%" if (g is not None and r) else "N/A" for g, r in zip(gps, revs)],
            "營業利潤 (Operating Income)": [fmt_large_num(v, cur) for v in ops],
            "淨利潤 (Net Income)": [fmt_large_num(v, cur) for v in nis],
            "淨利率 (Net Margin)": [f"{n/r*100:.1f}%" if (n is not None and r) else "N/A" for n, r in zip(nis, revs)],
            "攤薄 EPS (Diluted EPS)": [f"{v:.2f}" if v is not None else "N/A" for v in epss],
        }
        return pd.DataFrame(data, index=periods).T

    def _bs(df):
        if df is None or df.empty:
            return pd.DataFrame()
        cols = list(df.columns)[:4]
        periods = [pd.to_datetime(c).strftime("%Y-%m-%d") for c in cols]
        assets = [get_row_val(df, c, ["Total Assets"]) for c in cols]
        liabs = [get_row_val(df, c, ["Total Liabilities Net Minority Interest", "Total Liab"]) for c in cols]
        eq = [get_row_val(df, c, ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"]) for c in cols]
        cash = [get_row_val(df, c, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"]) for c in cols]
        debt = [get_row_val(df, c, ["Total Debt", "Long Term Debt"]) for c in cols]
        data = {
            "總資產 (Total Assets)": [fmt_large_num(v, cur) for v in assets],
            "總負債 (Total Liabilities)": [fmt_large_num(v, cur) for v in liabs],
            "股東權益 (Equity)": [fmt_large_num(v, cur) for v in eq],
            "現金及等價物 (Cash)": [fmt_large_num(v, cur) for v in cash],
            "總債務 (Total Debt)": [fmt_large_num(v, cur) for v in debt],
            "負債權益比 (D/E)": [f"{d/e*100:.1f}%" if (d is not None and e) else "N/A" for d, e in zip(debt, eq)],
        }
        return pd.DataFrame(data, index=periods).T

    def _cf(df):
        if df is None or df.empty:
            return pd.DataFrame()
        cols = list(df.columns)[:4]
        periods = [pd.to_datetime(c).strftime("%Y-%m-%d") for c in cols]
        ocf = [get_row_val(df, c, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]) for c in cols]
        capex = [get_row_val(df, c, ["Capital Expenditure"]) for c in cols]
        fcf = [get_row_val(df, c, ["Free Cash Flow"]) for c in cols]
        for i in range(len(fcf)):
            if fcf[i] is None and ocf[i] is not None and capex[i] is not None:
                fcf[i] = ocf[i] + capex[i]
        data = {
            "經營現金流 (OCF)": [fmt_large_num(v, cur) for v in ocf],
            "資本開支 (CapEx)": [fmt_large_num(v, cur) for v in capex],
            "自由現金流 (FCF)": [fmt_large_num(v, cur) for v in fcf],
        }
        return pd.DataFrame(data, index=periods).T

    return {"income": _inc(inc_df), "balance": _bs(bs_df), "cashflow": _cf(cf_df)}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_details(symbol, market_currency):
    tk = yf.Ticker(symbol)
    try:
        info = tk.info or {}
    except Exception:
        info = {}

    fin_cur_code = info.get("financialCurrency")
    fin_cur = "¥" if fin_cur_code == "CNY" else ("HK$" if fin_cur_code == "HKD" else ("US$" if fin_cur_code == "USD" else (f"{fin_cur_code} " if fin_cur_code else market_currency)))

    rev_g = safe_float(info.get("revenueGrowth"), 4)
    eps_g = safe_float(info.get("earningsGrowth"), 4)
    pm = safe_float(info.get("profitMargins"), 4)

    details = {
        "name": info.get("shortName") or info.get("longName") or symbol,
        "sector": info.get("sector") or "N/A",
        "industry": info.get("industry") or "N/A",
        "marketCap": fmt_large_num(info.get("marketCap"), market_currency),
        "trailingPE": f"{safe_float(info.get('trailingPE'), 1)}x" if safe_float(info.get("trailingPE"), 1) else "N/A",
        "forwardPE": f"{safe_float(info.get('forwardPE'), 1)}x" if safe_float(info.get("forwardPE"), 1) else "N/A",
        "revGrowth": f"{rev_g * 100:+.1f}%" if rev_g is not None else "N/A",
        "epsGrowth": f"{eps_g * 100:+.1f}%" if eps_g is not None else "N/A",
        "profitMargin": f"{pm * 100:.1f}%" if pm is not None else "N/A",
        "finCurrency": fin_cur_code or ("HKD" if market_currency == "HK$" else "USD"),
        "summary": info.get("longBusinessSummary") or "Yahoo Finance 暫未提供詳細公司簡介。"
    }

    # 最近 4 次 ER
    er_rows = []
    try:
        ed = tk.earnings_dates
        if ed is not None and not ed.empty:
            ed = ed.copy()
            ed.index = pd.to_datetime(ed.index).tz_localize(None)
            past_ed = ed[ed["Reported EPS"].notna()].sort_index(ascending=False).head(4)
            for dt, r in past_ed.iterrows():
                est = safe_float(r.get("EPS Estimate"), 2)
                act = safe_float(r.get("Reported EPS"), 2)
                surp = safe_float(r.get("Surprise(%)"), 2)
                if surp is None and est is not None and act is not None and abs(est) > 1e-6:
                    surp = round((act - est) / abs(est) * 100.0, 2)
                verdict = "BEAT" if (surp is not None and surp > 0) else ("MISS" if (surp is not None and surp < 0) else "INLINE")
                er_rows.append({
                    "業績日期": dt.strftime("%Y-%m-%d"),
                    "預期 EPS": f"{est:.2f}" if est is not None else "-",
                    "實際 EPS": f"{act:.2f}" if act is not None else "-",
                    "驚喜 %": f"{surp:+.2f}%" if surp is not None else "-",
                    "結果": verdict
                })
    except Exception:
        pass
    details["er_df"] = pd.DataFrame(er_rows)

    try:
        a_inc, a_bs, a_cf = tk.income_stmt, tk.balance_sheet, tk.cashflow
    except Exception:
        a_inc, a_bs, a_cf = None, None, None
    try:
        q_inc, q_bs, q_cf = tk.quarterly_income_stmt, tk.quarterly_balance_sheet, tk.quarterly_cashflow
    except Exception:
        q_inc, q_bs, q_cf = None, None, None

    details["annual"] = build_statement_dfs(a_inc, a_bs, a_cf, fin_cur)
    details["quarterly"] = build_statement_dfs(q_inc, q_bs, q_cf, fin_cur)
    return details


# ===================== 5. Plotly 真實 K 線繪圖 (iPhone 手機優化版) =====================
def plot_vcp_candlestick(stock, company_name, days_to_show=252, lock_touch=False):
    df_full = stock["df"]
    df = df_full.tail(days_to_show)
    cur = stock["currency"]

    # 自動計算當前時間範圍嘅 Y 軸上下限（避免 K 線壓扁）
    y_min = min(float(df["Low"].min()), stock["stopLoss"])
    y_max = max(float(df["High"].max()), stock["maxBuy"])
    y_pad = (y_max - y_min) * 0.08 if y_max > y_min else 1.0

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=[0.76, 0.24]
    )

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing_line_color="#089981", decreasing_line_color="#f23645",
        increasing_fillcolor="#089981", decreasing_fillcolor="#f23645",
        name="OHLC"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], line=dict(color="#38bdf8", width=1.6), name="50D"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA150"], line=dict(color="#818cf8", width=1.4), name="150D"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA200"], line=dict(color="#f59e0b", width=1.6), name="200D"), row=1, col=1)

    # Pivot 突破區 (+1.5%) 與 SEPA 止蝕線
    fig.add_hrect(
        y0=stock["pivot"], y1=stock["maxBuy"],
        fillcolor="rgba(34,211,238,0.16)", line_width=0, row=1, col=1
    )
    fig.add_hline(
        y=stock["pivot"], line_dash="dash", line_color="#22d3ee", line_width=1.4,
        annotation_text=f"Pivot {cur}{stock['pivot']:.2f}", annotation_position="top left",
        annotation_font_color="#22d3ee", row=1, col=1
    )
    fig.add_hline(
        y=stock["stopLoss"], line_dash="dash", line_color="#f23645", line_width=1.4,
        annotation_text=f"Stop {cur}{stock['stopLoss']:.2f}", annotation_position="bottom left",
        annotation_font_color="#fb7185", row=1, col=1
    )

    # 只顯示落喺當前可見日期內嘅 T1 -> T2 -> T3 收縮線
    min_dt = df.index[0]
    for i, w in enumerate(stock["waves"], 1):
        if w["trough_date"] >= min_dt:
            fig.add_trace(go.Scatter(
                x=[max(w["peak_date"], min_dt), w["trough_date"]],
                y=[w["peak_price"], w["trough_price"]],
                mode="lines+text",
                line=dict(color="#fde047", width=2),
                text=["", f"T{i}: -{w['depth_pct']}%"],
                textposition="bottom center",
                textfont=dict(color="#fde047", size=11),
                showlegend=False,
                hoverinfo="skip"
            ), row=1, col=1)

    # 成交量與 20D 均量線
    vol_colors = ["rgba(8,153,129,0.6)" if c >= o else "rgba(242,54,69,0.6)" for o, c in zip(df["Open"], df["Close"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors, name="Vol"), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["VOL20"], line=dict(color="#e2e8f0", width=1.2), name="20D Vol"), row=2, col=1)

    fig.update_layout(
        title=dict(text=f"{stock['symbol']} {company_name}（{stock['lastDate']}）", font=dict(size=15)),
        template="plotly_dark",
        paper_bgcolor="#0b1120",            # 新增：圖表外框深藍黑底色
        plot_bgcolor="#0f172a",             # 新增：K 線畫布深色背景
        height=490,
        dragmode="pan",                     # 預設改為平移，唔會亂畫縮放框
        xaxis_rangeslider_visible=False,
        hovermode="x",                      # 手機單點觸控睇數值，唔會成塊遮住個畫面
        margin=dict(l=8, r=8, t=46, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11))
    )

    fig.update_xaxes(
        rangebreaks=[dict(bounds=["sat", "mon"])],
        fixedrange=lock_touch
    )
    # 鎖定 Y 軸防誤觸，上下碌網頁會順暢好多
    fig.update_yaxes(range=[y_min - y_pad, y_max + y_pad], fixedrange=True, side="right", row=1, col=1)
    fig.update_yaxes(fixedrange=True, side="right", row=2, col=1)
    return fig


# ===================== 6. Streamlit 介面 =====================
st.title("📈 Mark Minervini SEPA® VCP 港美股真實數據掃描器")
st.caption("100% Yahoo Finance 真實收市 OHLCV ｜ Stage 2 (8/8) + VCP 收縮 + VDU + 公司背景 + ER + 三大財務報表")

with st.sidebar:
    st.header("⚙️ 掃描參數設定")
    markets = st.multiselect("選擇市場", ["HK", "US"], default=["HK", "US"])
    min_rs = st.slider("最低 RS 相對強弱評分", 70, 95, 85)
    max_t3 = st.slider("T3 最後手柄最大波幅 (%)", 3.0, 12.0, 8.5, 0.5)
    hk_min_price = st.number_input("港股最低股價 (HK$)", value=2.0, step=0.5)
    hk_min_turnover_m = st.number_input("港股最低 20D 均額 (百萬 HK$)", value=20.0, step=5.0)
    us_min_price = st.number_input("美股最低股價 (US$)", value=10.0, step=1.0)
    us_min_turnover_m = st.number_input("美股最低 20D 均額 (百萬 US$)", value=20.0, step=5.0)
    require_ytd = st.checkbox("要求年初至今 (YTD) 為正回報", value=True)
    auto_adjust = st.checkbox("使用除權息調整價 (Adjusted)", value=True)
    extra_tickers = st.text_input("額外追加股票代號（逗號分隔）", placeholder="例：0019.HK, NVDA")
    run_btn = st.button("🚀 開始即時掃描", type="primary", use_container_width=True)

if run_btn:
    if not markets:
        st.warning("請最少選擇一個市場（HK 或 US）。")
    else:
        cfg = {
            "min_rs": min_rs, "max_t3": max_t3,
            "hk_min_price": hk_min_price, "hk_min_turnover_m": hk_min_turnover_m,
            "us_min_price": us_min_price, "us_min_turnover_m": us_min_turnover_m,
            "require_ytd": require_ytd, "auto_adjust": auto_adjust
        }
        custom_list = [x.strip().upper() for x in extra_tickers.split(",") if x.strip()]
        pbar = st.progress(0.0, text="正在從 Yahoo Finance 下載真實收市數據並計算 Stage 2 & VCP...")
        all_res = []
        span = 1.0 / len(markets)
        for idx, m in enumerate(markets):
            uni = get_hk_universe() if m == "HK" else get_us_universe()
            for ct in custom_list:
                if (m == "HK" and ct.endswith(".HK")) or (m == "US" and not ct.endswith(".HK")):
                    if ct not in uni:
                        uni.append(ct)
            all_res.extend(scan_market(m, uni, cfg, pbar, idx * span, span))
        all_res.sort(key=lambda x: x["rankScore"], reverse=True)
        pbar.empty()
        st.session_state["scan_results"] = all_res
        st.session_state["scan_time"] = datetime.datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT")

if "scan_results" not in st.session_state:
    st.info("👈 請喺左邊側欄調整參數，然後撳 **「🚀 開始即時掃描」** 即時抓取 Yahoo Finance 真實收市數據。")
    st.stop()

results = st.session_state["scan_results"]
st.success(f"✅ 掃描完成（{st.session_state.get('scan_time', '')}），共篩出 **{len(results)}** 隻全數通過 Stage 2 (8/8) 條件之港美股。")

if not results:
    st.warning("今日暫無股票符合目前所有嚴格條件，可喺左側略為調低 RS 門檻或放寬 T3 手柄幅度再試。")
    st.stop()

# 篩選列
fcol1, fcol2, fcol3 = st.columns([2, 2, 1.5])
with fcol1:
    mkt_filter = st.radio("市場篩選", ["全部", "HK", "US"], horizontal=True)
with fcol2:
    only_vcp = st.checkbox("只顯示精選 VCP / 窄幅手柄", value=False)
with fcol3:
    mobile_mode = st.toggle("📱 手機精簡模式", value=False)

filtered = [
    r for r in results
    if (mkt_filter == "全部" or r["market"] == mkt_filter)
    and (not only_vcp or r["vcpStatus"] in ("STRICT_VCP", "TIGHT_VCP"))
]

if not filtered:
    st.info("此篩選條件暫無股票，請取消勾選「只顯示精選 VCP」查看全部 Stage 2 強勢股。")
    st.stop()

# 總結矩陣表格
summary_df = pd.DataFrame([{
    "市場": s["market"], "代號": s["symbol"], "收市日": s["lastDate"],
    "最新收市": f"{s['currency']}{s['close']:.2f}",
    "20D均額(M)": s["turnoverM"], "YTD%": f"+{s['ytdPct']}%", "RS": s["rs"],
    "收縮(T1→T2→T3)": f"{s['t1']}%→{s['t2']}%→{s['t3']}%",
    "5D/50D量比": f"{int(s['vduRatio'])}%{' (VDU)' if s['vduPass'] else ''}",
    "Pivot買點": f"{s['currency']}{s['pivot']:.2f}",
    "距買點%": f"{s['distPivotPct']:+.2f}%",
    "SEPA止蝕": f"{s['currency']}{s['stopLoss']:.2f}",
    "風險%": f"{s['riskPct']}%",
    "2R目標": f"{s['currency']}{s['target2R']:.2f}",
    "形態狀態": s["statusLabel"]
} for s in filtered])

# 1. 總結矩陣表格（手機模式自動只顯示最關鍵 5 欄）
st.subheader("📋 掃描總結矩陣")
if mobile_mode:
    mobile_cols = ["代號", "最新收市", "RS", "Pivot買點", "形態狀態"]
    st.dataframe(summary_df[mobile_cols], use_container_width=True, hide_index=True, height=220)
else:
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

# 2. 揀選股票
st.divider()
sym_options = [f"{s['symbol']} ({s['market']} | RS:{s['rs']} | {s['statusLabel']})" for s in filtered]
selected_label = st.selectbox("🔍 選擇股票：", sym_options)
stock = filtered[sym_options.index(selected_label)]

with st.spinner(f"載入 {stock['symbol']} 數據中..."):
    details = fetch_stock_details(stock["symbol"], stock["currency"])

# 3. 關鍵指標卡片（手機用 2 欄 x 3 行，電腦用 6 欄）
c = stock["currency"]
metrics_data = [
    ("最新收市價", f"{c}{stock['close']:.2f}", f"YTD +{stock['ytdPct']}%", "normal"),
    ("總市值", details["marketCap"], f"RS {stock['rs']}/99", "normal"),
    ("VCP 收縮", f"{stock['t1']}→{stock['t2']}→{stock['t3']}%", f"距高 -{stock['pctFromHigh']}%", "normal"),
    ("Pivot 買點", f"{c}{stock['pivot']:.2f}", f"上限 {c}{stock['maxBuy']:.2f}", "normal"),
    ("SEPA 止蝕", f"{c}{stock['stopLoss']:.2f}", f"風險 {stock['riskPct']}%", "inverse"),
    ("2R 目標", f"{c}{stock['target2R']:.2f}", f"20D均額 {stock['turnoverM']}M", "normal"),
]

if mobile_mode:
    for row_i in range(0, 6, 2):
        mc1, mc2 = st.columns(2)
        for col_obj, item in zip((mc1, mc2), metrics_data[row_i:row_i + 2]):
            col_obj.metric(item[0], item[1], item[2], delta_color=item[3])
else:
    cols = st.columns(6)
    for col_obj, item in zip(cols, metrics_data):
        col_obj.metric(item[0], item[1], item[2], delta_color=item[3])

# 4. 用主分頁分隔 K 線、基本面、財報（手機唔使狂碌）
main_tab1, main_tab2, main_tab3 = st.tabs(["📈 K 線圖", "🏢 背景 & ER", "📑 三大財報"])

with main_tab1:
    tf_map = {"1M": 22, "3M": 65, "6M": 126, "1Y": 252}
    if mobile_mode:
        tf_choice = st.radio("週期", list(tf_map.keys()), index=1, horizontal=True, label_visibility="collapsed")
        lock_touch = st.checkbox("🔒 鎖定圖表防誤觸", value=True)
        chart_h = 380
        show_bar = False
    else:
        c_tf, c_lock = st.columns([3, 1.5])
        with c_tf:
            tf_choice = st.radio("📅 圖表週期", list(tf_map.keys()), index=1, horizontal=True)
        with c_lock:
            lock_touch = st.checkbox("🔒 鎖定圖表", value=False)
        chart_h = 520
        show_bar = True

    fig = plot_vcp_candlestick(stock, details["name"], days_to_show=tf_map[tf_choice], lock_touch=lock_touch)
    fig.update_layout(height=chart_h)
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"scrollZoom": not mobile_mode, "displayModeBar": show_bar}
    )

with main_tab2:
    st.markdown(
        f"**{details['name']}**（{details['sector']} / {details['industry']}）  \n"
        f"**P/E (TTM/Fwd)**：{details['trailingPE']} / {details['forwardPE']} ｜ "
        f"**營收增長**：{details['revGrowth']} ｜ **盈利增長**：{details['epsGrowth']} ｜ **淨利率**：{details['profitMargin']}"
    )
    st.caption(details["summary"])
    st.markdown("**🗓️ 最近 4 次業績表現 (Recent ER)**")
    if not details["er_df"].empty:
        st.dataframe(details["er_df"], use_container_width=True, hide_index=True)
    else:
        st.info("Yahoo Finance 暫未收錄 EPS 預期對比，請轉去「📑 三大財報」查看。")

with main_tab3:
    st.caption(f"結算貨幣：{details['finCurrency']}")
    freq_choice = st.radio("報表週期", ["年度 (Annual)", "季度 (Quarterly)"], horizontal=True, label_visibility="collapsed")
    freq_key = "annual" if "Annual" in freq_choice else "quarterly"

    tab_inc, tab_bs, tab_cf = st.tabs(["損益表", "資產負債表", "現金流量表"])
    with tab_inc:
        df_show = details[freq_key]["income"]
        if not df_show.empty:
            st.dataframe(df_show, use_container_width=True)
        else:
            st.info("暫無損益表數據。")
    with tab_bs:
        df_show = details[freq_key]["balance"]
        if not df_show.empty:
            st.dataframe(df_show, use_container_width=True)
        else:
            st.info("暫無資產負債表數據。")
    with tab_cf:
        df_show = details[freq_key]["cashflow"]
        if not df_show.empty:
            st.dataframe(df_show, use_container_width=True)
        else:
            st.info("暫無現金流量表數據。")
