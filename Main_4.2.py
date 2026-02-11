# app.py
#
# Run:
#   streamlit run app.py

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ============================================================
# PAGE CONFIG (ONLY ONCE)
# ============================================================
st.set_page_config(page_title="Master Thesis — Combined Figures", layout="wide")


# ============================================================
# GLOBAL CONSTANTS & REGIMES
# ============================================================

# --- DATE-BASED REGIMES (Figs 4.1, 7, 8, 9) ---
CUT_1 = pd.Timestamp("2020-02-01")
CUT_2 = pd.Timestamp("2022-01-01")

REGIME_RECTS_PLOTLY = [
    ("Pre-COVID",      None,  CUT_1, "LightGreen", 0.18),
    ("COVID / Crisis", CUT_1,  CUT_2, "LightSalmon", 0.18),
    ("Post-COVID",     CUT_2,  None,  "LightSkyBlue", 0.18),
]

REGIME_RECTS_MPL = [
    ("Pre-COVID",      None,  CUT_1, "LightGreen", 0.28),
    ("COVID / Crisis", CUT_1,  CUT_2, "LightSalmon", 0.28),
    ("Post-COVID",     CUT_2,  None,  "LightSkyBlue", 0.28),
]

# --- ROW-BASED REGIMES (Heatmaps only) ---
# Maps Excel row numbers to (start_row, end_row)
# Note: Excel row 1 is header.
HEATMAP_ROW_INDICES = {
    "Pre-COVID": (3, 14),
    "During-COVID": (15, 37),
    "Post-COVID": (38, 73),
}
HEATMAP_REGIME_ORDER = ["Pre-COVID", "During-COVID", "Post-COVID"]
HEATMAP_METRIC_ORDER = ["Sharpe", "Beta", "Treynor", "Alpha"]
HEATMAP_SKIP_SHEETS = {"Risk-free rate"}


# ============================================================
# 1) FIGURE 4.1 — CUMULATIVE (BASE=100) — PLOTLY
# ============================================================

DEFAULT_CUM_PATH = "4.2 Cumulative Return Fund vs Benchmark.xlsx"

CHART_PALETTES: List[Tuple[str, str]] = [
    ("#00FF2A", "#9467bd"),
    ("#FFEA00", "#ff7f0e"),
    ("#FF00A8", "#1f77b4"),
    ("#8B5A00", "#d62728"),
]

ALCHWTU_FUND_COLOR = "#8B5A00"
ALCHWTU_BENCH_COLOR = "#d62728"

def _norm_name_fig41(x: str) -> str:
    return str(x or "").strip().lower()

def _is_alchwtu_fig41(sheet_name: str, cols: List[str]) -> bool:
    s = _norm_name_fig41(sheet_name)
    if "alchwtu" in s:
        return True
    for c in cols:
        if "alchwtu" in _norm_name_fig41(c):
            return True
    return False

def pick_palette_fig41(sheet_name: str, index_100: pd.DataFrame, fallback: Tuple[str, str]) -> Tuple[str, str]:
    cols = list(index_100.columns)
    if _is_alchwtu_fig41(sheet_name, cols):
        return (ALCHWTU_FUND_COLOR, ALCHWTU_BENCH_COLOR)
    return fallback

@dataclass
class SheetData:
    sheet: str
    index_100: pd.DataFrame

def standardize_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    return df

def guess_date_column(df: pd.DataFrame) -> str:
    if "Date" in df.columns:
        return "Date"
    for c in df.columns:
        if "date" in str(c).lower():
            return c

    best, best_score = None, -1.0
    for c in df.columns[: min(6, len(df.columns))]:
        parsed = pd.to_datetime(df[c], errors="coerce")
        score = parsed.notna().mean()
        if score > best_score:
            best_score, best = score, c

    if best is None or best_score < 0.5:
        raise ValueError("Could not infer a Date column.")
    return best

def detect_numeric_series(df: pd.DataFrame, date_col: str) -> List[str]:
    cols = [c for c in df.columns if c != date_col]
    numeric_cols = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() >= max(10, int(0.3 * len(df))):
            numeric_cols.append(c)
    if not numeric_cols:
        raise ValueError("No numeric series found besides Date.")
    return numeric_cols

def series_to_base100(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").astype(float)
    x_non = x.dropna()
    if x_non.empty:
        return x * np.nan

    med = float(np.nanmedian(np.abs(x_non)))
    minv = float(np.nanmin(x_non))
    maxv = float(np.nanmax(x_non))

    looks_decimal_returns = (med <= 0.2) and (minv >= -1.2) and (maxv <= 2.0)
    looks_percent_returns = (0.2 < med <= 50.0) and (minv >= -120.0) and (maxv <= 200.0)

    if looks_decimal_returns or looks_percent_returns:
        r = x.copy()
        if looks_percent_returns:
            r = r / 100.0
        return 100.0 * (1.0 + r.fillna(0.0)).cumprod()

    base = float(x_non.iloc[0])
    if base == 0:
        return x * np.nan
    return (x / base) * 100.0

def add_regime_background_plotly(fig: go.Figure, x_min: pd.Timestamp, x_max: pd.Timestamp) -> go.Figure:
    for _, x0, x1, color, opacity in REGIME_RECTS_PLOTLY:
        left = x_min if x0 is None else max(pd.Timestamp(x0), x_min)
        right = x_max if x1 is None else min(pd.Timestamp(x1), x_max)
        if left < right:
            fig.add_vrect(x0=left, x1=right, fillcolor=color, opacity=opacity, line_width=0, layer="below")
    fig.add_vline(x=CUT_1, line_dash="dash", line_width=2)
    fig.add_vline(x=CUT_2, line_dash="dash", line_width=2)
    return fig

@st.cache_data(show_spinner=False)
def load_all_sheets(path_or_file) -> List[SheetData]:
    xls = pd.ExcelFile(path_or_file)
    out: List[SheetData] = []

    for sh in xls.sheet_names:
        df = pd.read_excel(path_or_file, sheet_name=sh)
        df = standardize_df(df)
        if df.empty:
            continue

        date_col = guess_date_column(df)
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col)

        series_cols = detect_numeric_series(df, date_col)

        idx = pd.DataFrame({"Date": df[date_col]})
        for c in series_cols:
            idx[c] = series_to_base100(df[c])

        idx = idx.dropna(subset=["Date"]).set_index("Date")
        idx = idx.ffill().dropna(how="all")

        out.append(SheetData(sheet=sh, index_100=idx))

    return out

def build_interactive_figure(index_100: pd.DataFrame, title: str, palette: Tuple[str, str]) -> go.Figure:
    fig = go.Figure()
    cols = list(index_100.columns)
    if not cols:
        return fig

    fund_col = cols[0]
    fund_color, bench_color = palette

    for col in cols:
        is_fund = (col == fund_col)
        fig.add_trace(
            go.Scatter(
                x=index_100.index,
                y=index_100[col],
                mode="lines",
                name=str(col),
                line=dict(color=fund_color if is_fund else bench_color, width=2),
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.6f}<extra></extra>",
            )
        )

    x_min, x_max = index_100.index.min(), index_100.index.max()
    fig = add_regime_background_plotly(fig, x_min, x_max)

    x0 = pd.Timestamp(x_min).normalize()
    x1 = pd.Timestamp(x_max).normalize()
    years = pd.date_range(x0, x1, freq="YS")
    tickvals = [x0] + [d for d in years if d != x0]

    fig.update_xaxes(
        range=[x_min, x_max],
        tickmode="array",
        tickvals=tickvals,
        ticktext=[d.strftime("%Y-%m-%d") if d == x0 else d.strftime("%Y") for d in tickvals],
        hoverformat="%Y-%m-%d",
    )

    y_top = float(index_100.max().max()) * 1.02
    fig.add_annotation(x=x_min + (min(CUT_1, x_max) - x_min) / 2, y=y_top, text="Pre-COVID", showarrow=False)
    if x_min < CUT_2 and x_max > CUT_1:
        mid_l = max(CUT_1, x_min)
        mid_r = min(CUT_2, x_max)
        if mid_l < mid_r:
            fig.add_annotation(x=mid_l + (mid_r - mid_l) / 2, y=y_top, text="COVID / Crisis", showarrow=False)
    if x_max > CUT_2:
        fig.add_annotation(x=CUT_2 + (x_max - CUT_2) / 2, y=y_top, text="Post-COVID", showarrow=False)

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Index Level (Base = 100)",
        hovermode="x unified",
        height=520,
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(title="Series"),
    )
    return fig


# ============================================================
# FIGURE 7 — MAX DRAWDOWN BY REGIME (Matplotlib)
# ============================================================

def clean_title(name: str) -> str:
    s = str(name).replace("NAV ", "").strip()
    if s == "ALCHWTU LX v China all shar":
        s = "ALCHWTU LX vs China all shares"
    return s

COLOR_MAP = {
    "MGGIX": ("#00FF2A", "#9467bd"),
    "ACWI": ("#00FF2A", "#9467bd"),
    "EMF US": ("#FFEA00", "#ff7f0e"),
    "MSCI EM": ("#FFEA00", "#ff7f0e"),
    "GSCEQBA": ("#FF00A8", "#1f77b4"),
    "MSCI World Index": ("#FF00A8", "#1f77b4"),
    "ALCHWTU LX": ("#8B5A00", "#d62728"),
    "China all shares": ("#8B5A00", "#d62728"),
}

PAIR_COLOR_RULES = [
    (["MGGIX"], ["ACWI"], ("#00FF2A", "#9467bd")),
    (["EMF US"], ["MSCI EM"], ("#FFEA00", "#ff7f0e")),
    (["GSCEQBA"], ["MSCI World Index", "MSCI WORLD", "MSCI_World", "MSCI World"], ("#FF00A8", "#1f77b4")),
    (["ALCHWTU LX"], ["China all shar", "China all shares", "MSCI China", "China"], ("#8B5A00", "#d62728")),
]

def pick_colors(fund_name: str, bench_name: str):
    f = (fund_name or "").strip().lower()
    b = (bench_name or "").strip().lower()

    for fund_keys, bench_keys, (fc, bc) in PAIR_COLOR_RULES:
        if any(k.lower() in f for k in fund_keys) and any(k.lower() in b for k in bench_keys):
            return fc, bc

    for k, (fc, bc) in COLOR_MAP.items():
        if k.lower() in f:
            return fc, bc

    return None, None

def infer_cols_fig7(df: pd.DataFrame):
    cols = list(df.columns)
    if len(cols) < 3:
        raise ValueError("Sheet must have at least 3 columns: Date, Fund, Benchmark.")
    date_col = cols[0]

    numeric_candidates = []
    for c in cols[1:]:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() > 10:
            numeric_candidates.append(c)

    if len(numeric_candidates) < 2:
        raise ValueError(f"Could not infer fund/benchmark columns. Numeric candidates found: {numeric_candidates}")

    return date_col, numeric_candidates[0], numeric_candidates[1]

def max_drawdown_from_levels_within_window(levels: pd.Series) -> float:
    levels = pd.to_numeric(levels, errors="coerce").dropna()
    if len(levels) < 2:
        return np.nan
    peak = levels.cummax()
    dd = (levels / peak) - 1.0
    return float(dd.min())

@st.cache_data(show_spinner=False)
def load_sheet_fig7(xlsx_source, sheet_name: str):
    df = pd.read_excel(xlsx_source, sheet_name=sheet_name)
    date_col, fund_col, bench_col = infer_cols_fig7(df)

    data = df[[date_col, fund_col, bench_col]].copy()
    data.columns = ["Date", "Fund", "Benchmark"]

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Fund"] = pd.to_numeric(data["Fund"], errors="coerce")
    data["Benchmark"] = pd.to_numeric(data["Benchmark"], errors="coerce")
    data = data.dropna(subset=["Date", "Fund", "Benchmark"]).sort_values("Date")

    return data, fund_col, bench_col

def compute_regime_mdds(data: pd.DataFrame, regimes_dict: dict):
    fund_vals = []
    bench_vals = []
    for _, (start, end) in regimes_dict.items():
        w = data[(data["Date"] >= start) & (data["Date"] <= end)]
        fund_vals.append(max_drawdown_from_levels_within_window(w["Fund"]))
        bench_vals.append(max_drawdown_from_levels_within_window(w["Benchmark"]))
    return fund_vals, bench_vals

DESIRED_ORDER_FIG7 = [
    ("MGGIX", "ACWI"),
    ("EMF US", "MSCI EM"),
    ("GSCEQBA", "MSCI World Index"),
    ("ALCHWTU LX", "China all shar"),
]

def sheet_matches(sheet_name: str, fund_key: str, bench_key: str) -> bool:
    s = str(sheet_name).lower()
    return (fund_key.lower() in s) and (bench_key.lower() in s)


# ============================================================
# FIGURE 8 — DRAWDOWN TIME SERIES (Plotly)
# ============================================================

DEFAULT_XLSX_FIG8 = "4.2 NAV_Max Drawdown.xlsx"

PALETTES_FIG8 = [
    ("#00FF2A", "#9467bd"),
    ("#FFEA00", "#ff7f0e"),
    ("#FF00A8", "#1f77b4"),
    ("#FB5607", "#d62728"),
]

def _standardize_columns_fig8(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    return df

def _guess_date_column_fig8(df: pd.DataFrame) -> str:
    if "Date" in df.columns:
        return "Date"
    for c in df.columns:
        if "date" in str(c).lower():
            return c

    best_col, best_score = None, -1.0
    for c in df.columns[: min(8, len(df.columns))]:
        parsed = pd.to_datetime(df[c], errors="coerce")
        score = float(parsed.notna().mean())
        if score > best_score:
            best_score, best_col = score, c

    if best_col is None or best_score < 0.5:
        raise ValueError("Could not infer a Date column (expected 'Date' or similar).")
    return best_col

def _to_numeric_series_fig8(s: pd.Series) -> pd.Series:
    if s.dtype == "object":
        s = (
            s.astype(str)
            .str.replace("%", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
    return pd.to_numeric(s, errors="coerce").astype(float)

def drawdown_time_series_fig8(levels: pd.Series) -> pd.Series:
    s = _to_numeric_series_fig8(levels).replace([np.inf, -np.inf], np.nan).ffill()
    non_na = s.dropna()
    if len(non_na) < 2:
        raise ValueError("Selected column is not usable as a LEVEL series (too few numeric values after cleaning).")
    peak = s.cummax()
    dd = (s / peak) - 1.0
    first_idx = dd.first_valid_index()
    if first_idx is not None:
        dd.loc[first_idx] = 0.0
    return dd

def _warn_if_flat_fig8(name: str, s: pd.Series) -> None:
    x = _to_numeric_series_fig8(s).dropna()
    if len(x) < 5:
        return
    rng = float(x.max() - x.min())
    if rng < 1e-9:
        st.warning(f"Series '{name}' is effectively constant after cleaning. Check the input column.")
    if (x.diff().dropna() >= 0).mean() > 0.99:
        st.info(f"Series '{name}' is almost strictly increasing; drawdown will be near 0 most of the time.")

@dataclass
class SheetFrameFig8:
    name: str
    df: pd.DataFrame

@st.cache_data(show_spinner=False)
def load_drawdown_workbook_fig8(xlsx_source) -> List[SheetFrameFig8]:
    xls = pd.ExcelFile(xlsx_source)
    frames: List[SheetFrameFig8] = []

    for sh in xls.sheet_names:
        df0 = pd.read_excel(xlsx_source, sheet_name=sh)
        if df0 is None or df0.empty:
            continue

        df0 = _standardize_columns_fig8(df0)
        date_col = _guess_date_column_fig8(df0)

        df0[date_col] = pd.to_datetime(df0[date_col], errors="coerce")
        df0 = df0.dropna(subset=[date_col]).sort_values(date_col)

        keep_cols: List[str] = []
        for c in df0.columns:
            if c == date_col:
                continue
            s_num = _to_numeric_series_fig8(df0[c])
            if s_num.notna().sum() >= max(10, int(0.3 * len(df0))):
                keep_cols.append(c)

        if not keep_cols:
            continue

        out = df0[[date_col] + keep_cols].copy()
        out = out.set_index(date_col).sort_index()
        out[keep_cols] = out[keep_cols].apply(_to_numeric_series_fig8).ffill()

        frames.append(SheetFrameFig8(name=sh, df=out))

    return frames

def _pick_static_pair_fig8(cols: List[str]) -> Tuple[str, str]:
    if len(cols) < 2:
        raise ValueError("Need at least 2 numeric level columns to draw Fund vs Benchmark.")
    return cols[0], cols[1]

def _norm(s: str) -> str:
    return str(s or "").strip().lower()

def enforce_fund_benchmark_colors_fig8(fig: go.Figure, fund_col: str, bench_col: str) -> go.Figure:
    fund_color, bench_color = pick_colors(fund_col, bench_col)

    if "gsceqba" in _norm(fund_col):
        fund_color = "#FF00A8"

    if not fund_color:
        fund_color = "#444444"
    if not bench_color:
        bench_color = "#777777"

    for tr in fig.data:
        nm = _norm(getattr(tr, "name", ""))
        if nm == "fund":
            tr.update(line=dict(color=fund_color))
        elif nm == "benchmark":
            tr.update(line=dict(color=bench_color))

    return fig

def build_drawdown_figure_fig8(
    df_levels: pd.DataFrame,
    fund_col: str,
    bench_col: str,
    title: str,
    colors: Tuple[str, str],
) -> go.Figure:
    fund_dd = drawdown_time_series_fig8(df_levels[fund_col])
    bench_dd = drawdown_time_series_fig8(df_levels[bench_col])

    _warn_if_flat_fig8(fund_col, df_levels[fund_col])
    _warn_if_flat_fig8(bench_col, df_levels[bench_col])

    dd_df = pd.DataFrame({"Fund": fund_dd, "Benchmark": bench_dd}).dropna(how="all")
    x_min, x_max = dd_df.index.min(), dd_df.index.max()

    fund_color, bench_color = colors
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dd_df.index,
            y=dd_df["Fund"],
            mode="lines",
            name="Fund",
            line=dict(color=fund_color, width=2.2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dd_df.index,
            y=dd_df["Benchmark"],
            mode="lines",
            name="Benchmark",
            line=dict(color=bench_color, width=2.2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2%}<extra></extra>",
        )
    )

    add_regime_background_plotly(fig, x_min, x_max)

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Drawdown (Peak-to-trough)",
        yaxis_tickformat=".0%",
        hovermode="x unified",
        height=520,
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(title="Series"),
    )
    fig.update_yaxes(range=[min(-1.0, float(dd_df.min().min()) * 1.1), 0.02])

    fig = enforce_fund_benchmark_colors_fig8(fig, fund_col=fund_col, bench_col=bench_col)
    return fig


# ============================================================
# 2) FIGURE 4.2 — UP-DOWN CAPTURE SCATTER — MATPLOTLIB
# ============================================================

FUND_FILES_DEFAULT: Dict[str, str] = {
    "ALCHWTU LX": "4_2_Allianz_All_China_Equity_MSCI_CHINA_ALL_SHARES_TOTAL_36m.xlsx",
    "GSCEQBA": "4_2_Goldman_Sachs_Global_CORE_Equity_vs_Benchmark_MSCI_World_Index.xlsx",
    "EMF US": "4_2_Templeton_Emerging_Markets_&_MSCI_Emerging_Markets_36m.xlsx",
    "MGGIX": "4_2_Morgan_Stanley_Global_Opportunity_MGGIX_NAV_2019_2024_36m.xlsx",
}

FUND_COLORS: Dict[str, str] = {
    "ALCHWTU LX": "#8B5A00",
    "GSCEQBA": "#FF00A8",
    "EMF US": "#FFEA00",
    "MGGIX": "#00FF2A",
}

SHEET_NAME_SCATTER = "Up-Down Scatter Plot"
REGIME_MARKERS = {1: "^", 2: "s", 3: "o"}

@dataclass
class RegimePoint:
    fund: str
    regime_id: int
    regime_label: str
    downside: float
    upside: float

def read_scatter_tab_k_to_q(path_or_file) -> pd.DataFrame:
    df = pd.read_excel(path_or_file, sheet_name=SHEET_NAME_SCATTER, header=0)
    df_kq = df.iloc[:, 10:17].copy()
    df_kq.columns = [str(c).strip() for c in df_kq.columns]
    return df_kq

def _to_pct(x) -> float:
    if pd.isna(x):
        return np.nan
    if isinstance(x, str):
        x = x.strip().replace("%", "")
    v = float(x)
    if 0 <= v <= 2:
        return v * 100.0
    return v

def extract_regime_table(df_kq: pd.DataFrame) -> pd.DataFrame:
    def find_col(keys: List[str]) -> Optional[str]:
        for k in keys:
            for c in df_kq.columns:
                if k in str(c).lower():
                    return c
        return None

    regime_col = find_col(["regime", "period", "bucket", "timeframe"])
    uc_col = find_col(["uc", "upside", "up capture", "upside capture"])
    dc_col = find_col(["dc", "downside", "down capture", "downside capture"])

    if regime_col is None:
        for c in df_kq.columns:
            if df_kq[c].dtype == "object":
                regime_col = c
                break

    if uc_col is None or dc_col is None:
        numeric_cols = []
        for c in df_kq.columns:
            s = pd.to_numeric(df_kq[c], errors="coerce")
            if s.notna().sum() >= 2:
                numeric_cols.append(c)

        def score(col: str) -> float:
            s = pd.to_numeric(df_kq[col], errors="coerce")
            return abs(float(np.nanmedian(s)) - 100.0)

        numeric_cols = sorted(numeric_cols, key=score)

        if len(numeric_cols) >= 2:
            down_named = [c for c in numeric_cols if "down" in c.lower() or "dc" in c.lower()]
            up_named = [c for c in numeric_cols if "up" in c.lower() or "uc" in c.lower()]
            dc_col = down_named[0] if down_named else numeric_cols[0]
            uc_col = up_named[0] if up_named else numeric_cols[1]

    if regime_col is None or uc_col is None or dc_col is None:
        raise ValueError(f"Could not detect Regime/UC/DC columns in K:Q. Columns={list(df_kq.columns)}")

    out = df_kq[[regime_col, uc_col, dc_col]].copy()
    out.columns = ["RegimeText", "UC", "DC"]
    out["UC"] = out["UC"].apply(_to_pct)
    out["DC"] = out["DC"].apply(_to_pct)
    out = out.dropna(subset=["UC", "DC"])
    return out

def classify_regime_id(reg_text: str) -> Optional[int]:
    t = str(reg_text).lower()
    if ("regime i" in t) or ("regime 1" in t) or ("pre" in t) or ("pre-covid" in t):
        return 1
    if ("regime ii" in t) or ("regime 2" in t) or ("crisis" in t) or ("during" in t) or ("covid" in t):
        if "post" in t:
            return 3
        return 2
    if ("regime iii" in t) or ("regime 3" in t) or ("post" in t) or ("post-covid" in t):
        return 3
    return None

def pick_regimes_strict(df_reg: pd.DataFrame) -> pd.DataFrame:
    df = df_reg.copy()
    df["regime_id"] = df["RegimeText"].apply(classify_regime_id)

    picked_rows = []
    for rid in [1, 2, 3]:
        m = df[df["regime_id"] == rid]
        picked_rows.append(m.iloc[0] if not m.empty else None)

    if any(r is None for r in picked_rows):
        base = df.dropna(subset=["UC", "DC"]).reset_index(drop=True)
        if len(base) < 3:
            raise ValueError("Not enough rows in regime table to pick 3 regimes.")
        fallback = [base.iloc[0], base.iloc[len(base) // 2], base.iloc[-1]]
        for i in range(3):
            if picked_rows[i] is None:
                picked_rows[i] = fallback[i]

    out = pd.DataFrame(picked_rows)[["RegimeText", "UC", "DC"]].copy()
    out["regime_id"] = [1, 2, 3]
    out["regime_label"] = ["Pre-COVID", "During-COVID", "Post-COVID"]
    return out

def build_points_for_all_funds(fund_sources: Dict[str, object]) -> List[RegimePoint]:
    points: List[RegimePoint] = []
    for fund, src in fund_sources.items():
        df_kq = read_scatter_tab_k_to_q(src)
        df_reg = extract_regime_table(df_kq)
        picked = pick_regimes_strict(df_reg)

        for _, r in picked.iterrows():
            points.append(
                RegimePoint(
                    fund=fund,
                    regime_id=int(r["regime_id"]),
                    regime_label=str(r["regime_label"]),
                    downside=float(r["DC"]),
                    upside=float(r["UC"]),
                )
            )
    return points

def plot_all_funds(points: List[RegimePoint], title: str, show_arrows: bool) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12.5, 9))

    ax.axvline(100, linestyle="-", color="black", linewidth=1.6)
    ax.axhline(100, linestyle="-", color="black", linewidth=1.6)

    ax.text(68, 130, "Asymmetric Defensive Exposure", color="black", fontsize=10, alpha=0.8)
    ax.text(68, 85, "Low-Engagement Exposure", color="black", fontsize=10, alpha=0.8)
    ax.text(140, 85, "Adverse Asymmetry", color="black", fontsize=10, alpha=0.8)
    ax.text(140, 130, "Aggressive Exposure", color="black", fontsize=10, alpha=0.8)

    fund_names = list(FUND_FILES_DEFAULT.keys())

    def fund_color(name: str) -> str:
        return FUND_COLORS.get(name, "#444444")

    for fund in fund_names:
        ps = sorted([p for p in points if p.fund == fund], key=lambda p: p.regime_id)
        c = fund_color(fund)

        for p in ps:
            ax.scatter(
                [p.downside],
                [p.upside],
                s=140,
                marker=REGIME_MARKERS[p.regime_id],
                color=c,
                edgecolor="black",
                linewidth=1.0,
                zorder=6,
            )
                
        if show_arrows and len(ps) == 3:
            for a, b in zip(ps, ps[1:]):
                ax.annotate(
                    "",
                    xy=(b.downside, b.upside),
                    xytext=(a.downside, a.upside),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color="black",
                        linewidth=0.4,
                        mutation_scale=14,
                        shrinkA=5,
                        shrinkB=5,
                    ),
                    zorder=2,
                )


    fund_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=fund_color(f),
                   markeredgecolor="black", markersize=9, label=f)
        for f in fund_names
    ]
    regime_handles = [
        plt.Line2D([0], [0], marker=REGIME_MARKERS[1], color="none", markerfacecolor="gray",
                   markeredgecolor="black", markersize=9, label="Pre-COVID"),
        plt.Line2D([0], [0], marker=REGIME_MARKERS[2], color="none", markerfacecolor="gray",
                   markeredgecolor="black", markersize=9, label="During-COVID"),
        plt.Line2D([0], [0], marker=REGIME_MARKERS[3], color="none", markerfacecolor="gray",
                   markeredgecolor="black", markersize=9, label="Post-COVID"),
    ]
    ax.legend(handles=fund_handles + regime_handles, loc="upper right", frameon=True, fontsize=9)

    ax.set_title(title, fontsize=15, weight="bold")
    ax.set_xlabel("Downside Capture Ratio (DC) in %")
    ax.set_ylabel("Upside Capture Ratio (UC) in %")
    ax.set_xlim(60, 190)
    ax.set_ylim(80, 135)
    ax.grid(True, linestyle="--", alpha=0.25)
    fig.tight_layout()
    return fig


# ============================================================
# 3) ROLLING ALPHA (OSCILLATOR) — MATPLOTLIB
# ============================================================

ALPHA_FILES: Dict[str, str] = {
    "ALCHWTU LX vs China All Shares": "4_2_Allianz_All_China_Equity_MSCI_CHINA_ALL_SHARES_TOTAL_36m.xlsx",
    "GSCEQBA vs MSCI World": "4_2_Goldman_Sachs_Global_CORE_Equity_vs_Benchmark_MSCI_World_Index.xlsx",
    "MGGIX vs ACWI": "4_2_Morgan_Stanley_Global_Opportunity_MGGIX_NAV_2019_2024_36m.xlsx",
    "EMF US vs MSCI EM": "4_2_Templeton_Emerging_Markets_&_MSCI_Emerging_Markets_36m.xlsx",
}

@dataclass
class ColGuess:
    date: str
    alpha: str

def guess_columns_alpha(df: pd.DataFrame) -> ColGuess:
    cols = [c.strip() for c in df.columns]
    df.columns = cols

    date_candidates = [c for c in cols if "date" in c.lower()]
    alpha_candidates = [c for c in cols if c.strip().lower() == "alpha" or "alpha" in c.lower()]

    if not date_candidates:
        for alt in ["time", "month", "period"]:
            date_candidates = [c for c in cols if alt in c.lower()]
            if date_candidates:
                break

    if not alpha_candidates:
        for alt in ["rolling", "excess", "return", "spread"]:
            alpha_candidates = [c for c in cols if alt in c.lower()]
            if alpha_candidates:
                break

    if not date_candidates or not alpha_candidates:
        raise ValueError("Could not infer Date/Alpha columns.")

    return ColGuess(date=date_candidates[0], alpha=alpha_candidates[0])

def pick_sheet_alpha(xls: pd.ExcelFile) -> str:
    for s in xls.sheet_names:
        if "rolling" in s.lower() and "alpha" in s.lower():
            return s
    return xls.sheet_names[0]

def load_fund_alpha_excel(path: str) -> pd.DataFrame:
    xls = pd.ExcelFile(path)
    sheet = pick_sheet_alpha(xls)
    df = xls.parse(sheet)

    guessed = guess_columns_alpha(df)
    date_col, alpha_col = guessed.date, guessed.alpha

    df = df[[date_col, alpha_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df["alpha"] = pd.to_numeric(df[alpha_col], errors="coerce")
    df = df.dropna(subset=[date_col, "alpha"]).sort_values(date_col)

    if df["alpha"].abs().median() > 0.5:
        df["alpha"] = df["alpha"] / 100.0

    df = df.rename(columns={date_col: "Date"})
    return df[["Date", "alpha"]]

def add_regime_background_matplotlib(ax, x_min: pd.Timestamp, x_max: pd.Timestamp):
    for _, x0, x1, color, opacity in REGIME_RECTS_MPL:
        left = x_min if x0 is None else max(pd.Timestamp(x0), x_min)
        right = x_max if x1 is None else min(pd.Timestamp(x1), x_max)
        if left < right:
            ax.axvspan(left, right, color=color, alpha=opacity, zorder=0)

    if x_min < CUT_1 < x_max:
        ax.axvline(CUT_1, color="black", linestyle="--", linewidth=1.0)
    if x_min < CUT_2 < x_max:
        ax.axvline(CUT_2, color="black", linestyle="--", linewidth=1.0)

    y_top = 0.98
    pre_l, pre_r = x_min, min(CUT_1, x_max)
    if pre_l < pre_r:
        ax.text(pre_l + (pre_r - pre_l) / 2, y_top, "Pre-COVID",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)
    mid_l, mid_r = max(CUT_1, x_min), min(CUT_2, x_max)
    if mid_l < mid_r:
        ax.text(mid_l + (mid_r - mid_l) / 2, y_top, "COVID / Crisis",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)
    post_l, post_r = max(CUT_2, x_min), x_max
    if post_l < post_r:
        ax.text(post_l + (post_r - post_l) / 2, y_top, "Post-COVID",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)

def plot_oscillator_matplotlib(df: pd.DataFrame, title: str, shade_alpha: float, show_zero: bool) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13, 5.5))

    if show_zero:
        ax.axhline(0, linewidth=2.2, color="black")

    ax.fill_between(df["Date"], df["alpha"], 0, where=(df["alpha"] > 0), interpolate=True,
                    color="blue", alpha=shade_alpha, edgecolor="none", linewidth=0, zorder=2)
    ax.fill_between(df["Date"], df["alpha"], 0, where=(df["alpha"] < 0), interpolate=True,
                    color="red", alpha=shade_alpha, edgecolor="none", linewidth=0, zorder=2)

    start = df["Date"].min()
    end = df["Date"].max()
    years = pd.date_range(
        start=pd.Timestamp(year=start.year, month=1, day=1),
        end=pd.Timestamp(year=end.year, month=1, day=1),
        freq="YS",
    )
    ax.set_xlim(start, end)
    ax.set_xticks(years)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    add_regime_background_matplotlib(ax, start, end)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(title, fontsize=16, weight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rolling 12-Month CAPM Alpha (annualized)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y*100:.1f}%"))
    ax.grid(True, alpha=0.30, zorder=1)
    fig.tight_layout()
    return fig

def summary_stats_alpha(df: pd.DataFrame) -> Dict[str, float]:
    y = df["alpha"]
    return {
        "Mean": float(y.mean()),
        "Median": float(y.median()),
        "Min": float(y.min()),
        "Max": float(y.max()),
        "Last": float(y.iloc[-1]),
        "Hit Rate (>0)": float((y > 0).mean()),
    }


# ============================================================
# 4) FIGURE 9 — ROLLING VOLATILITY & TRACKING ERROR (Plotly)
# ============================================================

FILE_PATH_FIG9 = Path(__file__).parent / "Fund vs Benchmark.xlsx"
WINDOW_FIG9 = 60
HOVERMODE_FIG9 = "x unified"
SHOW_MARKERS_FIG9 = False

BENCHMARK_TOKENS_FIG9 = [
    "acwi",
    "msci em",
    "msci emerging",
    "msci world index",
    "msci world",
    "china all shares",
    "china all shar",
    "china",
]

def clean_title_vol_fig9(name: str) -> str:
    s = str(name)
    s = re.sub(r"\bNAV\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if s == "ALCHWTU LX v China all shar":
        s = "ALCHWTU LX vs China all shares"
    return s

def clean_title_te_fig9(name: str) -> str:
    # FIX: also remove "Return" (case-insensitive)
    s = str(name)
    s = re.sub(r"\bNAV\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bvs\.?\b|\bv\.?\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\blog[-\s]?return\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\breturn\b", "", s, flags=re.IGNORECASE)  # <-- remove standalone "Return"
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s

def fund_only_label_fig9(fund_col_name: str) -> str:
    # FIX: remove postfix Rp only for ALCHWTU LX
    s = clean_title_te_fig9(fund_col_name)
    for tok in BENCHMARK_TOKENS_FIG9:
        s = re.sub(rf"\b{re.escape(tok)}\b", "", s, flags=re.IGNORECASE)

    # Only for ALCHWTU LX: remove "Rp"
    if "alchwtu lx" in s.lower():
        s = re.sub(r"\brp\b", "", s, flags=re.IGNORECASE)

    s = re.sub(r"\s{2,}", " ", s).strip()
    return s or str(fund_col_name).strip()

COLOR_MAP_VOL_FIG9 = {
    "MGGIX": ("#00FF2A", "#9467bd"),
    "ACWI": ("#00FF2A", "#9467bd"),
    "EMF US": ("#FFEA00", "#ff7f0e"),
    "MSCI EM": ("#FFEA00", "#ff7f0e"),
    "GSCEQBA": ("#FF00A8", "#1f77b4"),
    "MSCI World Index": ("#FF00A8", "#1f77b4"),
    "ALCHWTU LX": ("#8B5A00", "#d62728"),
    "China all shares": ("#8B5A00", "#d62728"),
}
PAIR_COLOR_RULES_VOL_FIG9 = [
    (["MGGIX"], ["ACWI"], ("#00FF2A", "#9467bd")),
    (["EMF US"], ["MSCI EM"], ("#FFEA00", "#ff7f0e")),
    (["GSCEQBA"], ["MSCI World Index", "MSCI WORLD", "MSCI_World", "MSCI World"], ("#FF00A8", "#1f77b4")),
    (["ALCHWTU LX"], ["China all shar", "China all shares", "MSCI China", "China"], ("#8B5A00", "#d62728")),
]
def pick_colors_vol_fig9(fund_name: str, bench_name: str):
    f = (fund_name or "").strip().lower()
    b = (bench_name or "").strip().lower()
    for fund_keys, bench_keys, (fc, bc) in PAIR_COLOR_RULES_VOL_FIG9:
        if any(k.lower() in f for k in fund_keys) and any(k.lower() in b for k in bench_keys):
            return fc, bc
    for k, (fc, bc) in COLOR_MAP_VOL_FIG9.items():
        kk = k.lower()
        if kk in f or kk in b:
            return fc, bc
    return None, None

COLOR_MAP_TE_FIG9 = {
    "MGGIX": ("#00FF2A", "#3A86FF"),
    "ACWI": ("#00FF2A", "#3A86FF"),
    "EMF US": ("#FFEA00", "#FF9F1C"),
    "MSCI EM": ("#FFEA00", "#FF9F1C"),
    "GSCEQBA": ("#FF00A8", "#7B2CBF"),
    "MSCI World Index": ("#FF00A8", "#7B2CBF"),
    "ALCHWTU LX": ("#8B5A00", "#00BBF9"),
    "China all shares": ("#8B5A00", "#00BBF9"),
}
PAIR_COLOR_RULES_TE_FIG9 = [
    (["MGGIX"], ["ACWI"], ("#00FF2A", "#3A86FF")),
    (["EMF US"], ["MSCI EM"], ("#FFEA00", "#FF9F1C")),
    (["GSCEQBA"], ["MSCI World Index", "MSCI WORLD", "MSCI_World", "MSCI World"], ("#FF00A8", "#7B2CBF")),
    (["ALCHWTU LX"], ["China all shar", "China all shares", "MSCI China", "China"], ("#8B5A00", "#00BBF9")),
]
def pick_colors_te_fig9(fund_name: str, bench_name: str):
    f = (fund_name or "").strip().lower()
    b = (bench_name or "").strip().lower()
    for fund_keys, bench_keys, (fc, bc) in PAIR_COLOR_RULES_TE_FIG9:
        if any(k.lower() in f for k in fund_keys) and any(k.lower() in b for k in bench_keys):
            return fc, bc
    for k, (fc, bc) in COLOR_MAP_TE_FIG9.items():
        if k.lower() in f:
            return fc, bc
    return None, None

def infer_annualization_factor_fig9(date_series: pd.Series) -> float:
    d = pd.to_datetime(date_series, errors="coerce").dropna().sort_values()
    if len(d) < 3:
        return 252.0
    median_days = d.diff().dt.days.dropna().median()
    if median_days <= 3:
        return 252.0
    if median_days <= 10:
        return 52.0
    if median_days <= 40:
        return 12.0
    return 252.0

def rolling_annualized_volatility_fig9(returns: pd.Series, w: int, ann_factor: float) -> pd.Series:
    return returns.rolling(window=w, min_periods=w).std(ddof=1) * math.sqrt(ann_factor)

def standardize_df_relaxed_date_fig9(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    if "Date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date")
    return df

@st.cache_data(show_spinner=False)
def read_sheet_fig9(path: Path, sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name)

def split_fund_bench_columns_fig9(df: pd.DataFrame) -> tuple[pd.DataFrame, str, str, float]:
    """
    Use Fund in column D and Benchmark in column E (Excel letters),
    after standardizing Date.
    """
    df = standardize_df_relaxed_date_fig9(df)
    if df.shape[1] < 5:
        raise ValueError("Not enough columns (need at least A..E, with Fund in D and Benchmark in E).")

    fund_col = df.columns[3]   # D
    bench_col = df.columns[4]  # E

    df[fund_col] = pd.to_numeric(df[fund_col], errors="coerce")
    df[bench_col] = pd.to_numeric(df[bench_col], errors="coerce")

    ann = infer_annualization_factor_fig9(df["Date"])
    return df, str(fund_col), str(bench_col), ann

def build_vol_df_fund_vs_bench_fig9(df: pd.DataFrame, w: int) -> tuple[pd.DataFrame, float, str, str]:
    df, fund_col_name, bench_col_name, ann = split_fund_bench_columns_fig9(df)
    df["Fund_RollVol"] = rolling_annualized_volatility_fig9(df[fund_col_name], w, ann)
    df["Bench_RollVol"] = rolling_annualized_volatility_fig9(df[bench_col_name], w, ann)
    plot_df = df[["Date", "Fund_RollVol", "Bench_RollVol"]].dropna()
    return plot_df, ann, fund_col_name, bench_col_name

def make_plotly_vol_fund_vs_bench_fig9(
    plot_df: pd.DataFrame,
    sheet_title: str,
    fund_col_name: str,
    bench_col_name: str,
) -> go.Figure:
    mode = "lines+markers" if SHOW_MARKERS_FIG9 else "lines"

    fund_color, bench_color = pick_colors_vol_fig9(fund_col_name, bench_col_name)

    if fund_color is None or bench_color is None:
        t = str(sheet_title or "").strip()
        parts = re.split(r"\s+vs\.?\s+", t, flags=re.IGNORECASE)
        if len(parts) >= 2:
            left = parts[0].strip()
            right = parts[1].strip()
            fund_color, bench_color = pick_colors_vol_fig9(left, right)
        else:
            fund_color, bench_color = pick_colors_vol_fig9(t, t)

    if fund_color is None:
        fund_color = "#444444"
    if bench_color is None:
        bench_color = "#888888"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["Fund_RollVol"],
            mode=mode,
            name="Fund",
            line=dict(color=fund_color, width=2.2),
            hovertemplate="%{x|%Y-%m-%d}<br>Fund Vol: %{y:.6f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["Bench_RollVol"],
            mode=mode,
            name="Benchmark",
            line=dict(color=bench_color, width=2.2),
            hovertemplate="%{x|%Y-%m-%d}<br>Benchmark Vol: %{y:.6f}<extra></extra>",
        )
    )

    x_min, x_max = plot_df["Date"].min(), plot_df["Date"].max()
    add_regime_background_plotly(fig, x_min, x_max)

    fig.update_layout(
        title=clean_title_vol_fig9(sheet_title),
        xaxis_title="Date",
        yaxis_title="Annualized Volatility",
        hovermode=HOVERMODE_FIG9,
        height=520,
        margin=dict(l=40, r=40, t=70, b=40),
        legend_title="Series",
    )
    fig.update_xaxes(range=[x_min, x_max], hoverformat="%Y-%m-%d")
    return fig

def build_te_df_fund_only_fig9(df: pd.DataFrame, w: int) -> tuple[pd.DataFrame, float, str, str]:
    """
    Rolling Tracking Error (annualized, raw number):
      Active_t = Fund_t - Benchmark_t
      TE_t     = STDEV.S(Active_{t-w+1 : t}) * SQRT(ann)

    Display: raw (no % formatting).
    Auto-scale safeguard:
      If median(TE) > 1 (looks like "percent points"), divide by 100.
    """
    df, fund_col_name, bench_col_name, ann = split_fund_bench_columns_fig9(df)

    df["ActiveRet"] = df[fund_col_name] - df[bench_col_name]
    te_raw = df["ActiveRet"].rolling(window=w, min_periods=w).std(ddof=1) * math.sqrt(ann)

    # If TE looks like it is already in "percent points" (e.g., 5.2), convert to decimal (0.052)
    te = te_raw.copy()
    med = float(np.nanmedian(te.dropna())) if te.dropna().shape[0] else np.nan
    if med == med and med > 1.0:
        te = te / 100.0

    df["RollTE"] = te
    plot_df = df[["Date", "RollTE"]].dropna()
    return plot_df, ann, fund_col_name, bench_col_name

def make_plotly_te_small_multiple_fig9(
    plot_df: pd.DataFrame,
    fund_label: str,
    fund_col_name: str,
    bench_col_name: str,
) -> go.Figure:
    mode = "lines+markers" if SHOW_MARKERS_FIG9 else "lines"

    fund_color, _ = pick_colors_te_fig9(fund_col_name, bench_col_name)
    if fund_color is None:
        fund_color = "#444444"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["RollTE"],
            mode=mode,
            name=fund_label,
            line=dict(color=fund_color, width=2.2),
            hovertemplate="%{x|%Y-%m-%d}<br>TE: %{y:.6f}<extra></extra>",
        )
    )

    x_min, x_max = plot_df["Date"].min(), plot_df["Date"].max()
    add_regime_background_plotly(fig, x_min, x_max)

    fig.update_layout(
        title=fund_label,
        xaxis_title="Date",
        yaxis_title="Tracking Error (annualized)",
        hovermode=HOVERMODE_FIG9,
        height=520,
        margin=dict(l=40, r=40, t=70, b=40),
        showlegend=False,
    )
    fig.update_xaxes(range=[x_min, x_max], hoverformat="%Y-%m-%d")
    # NOTE: no percent tickformat
    return fig


# ============================================================
# 5) RISK-ADJUSTED PERFORMANCE HEATMAPS FUNCTIONS
# ============================================================

def excel_slice(df: pd.DataFrame, start_row: int, end_row: int) -> pd.DataFrame:
    """
    Excel row numbers are 1-based, row 1 is header.
    Pandas df.iloc[0] corresponds to Excel row 2.
    So Excel row r -> pandas index r-2.
    """
    start_idx = max(start_row - 2, 0)
    end_idx = max(end_row - 2, 0)
    return df.iloc[start_idx : end_idx + 1]


def fit_alpha_beta(er_fund: pd.Series, er_bench: pd.Series) -> tuple[float, float]:
    """
    Match Excel:
      Beta  = SLOPE(ER_fund, ER_bench)
      Alpha = INTERCEPT(ER_fund, ER_bench)
    """
    x = pd.to_numeric(er_bench, errors="coerce").to_numpy()
    y = pd.to_numeric(er_fund, errors="coerce").to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, np.nan
    beta, alpha = np.polyfit(x[mask], y[mask], 1)  # slope, intercept
    return alpha, beta


def sharpe_annualized(er_fund: pd.Series) -> float:
    """
    Excel: AVERAGE(ER_fund)/STDEV.S(ER_fund)*SQRT(12)
    """
    er = pd.to_numeric(er_fund, errors="coerce").dropna()
    if len(er) < 3:
        return np.nan
    sd = er.std(ddof=1)  # STDEV.S
    if sd == 0 or np.isnan(sd):
        return np.nan
    return er.mean() / sd * np.sqrt(12)


def treynor_annualized(er_fund: pd.Series, beta: float) -> float:
    """
    Excel: AVERAGE(ER_fund)*12 / Beta
    """
    er = pd.to_numeric(er_fund, errors="coerce").dropna()
    if len(er) < 3 or not np.isfinite(beta) or abs(beta) < 1e-8:
        return np.nan
    return er.mean() * 12 / beta


def compute_regime_metrics_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for regime, (start, end) in HEATMAP_ROW_INDICES.items():
        sub = excel_slice(df, start, end)
        er_f = sub["ER_fund"]
        er_b = sub["ER_bench"]

        alpha_m, beta = fit_alpha_beta(er_f, er_b)

        rows.append(
            {
                "Regime": regime,
                "Sharpe": sharpe_annualized(er_f),
                "Beta": beta,
                "Treynor": treynor_annualized(er_f, beta),
                "Alpha": alpha_m * 12 if np.isfinite(alpha_m) else np.nan,  # INTERCEPT * 12
            }
        )

    out = pd.DataFrame(rows)
    out["Regime"] = pd.Categorical(out["Regime"], categories=HEATMAP_REGIME_ORDER, ordered=True)
    out = out.sort_values("Regime")
    return out


def plot_heatmap(metrics_df: pd.DataFrame, fund_title: str) -> go.Figure:
    """
    True heatmap (no aggregation), with y-axis reversed so:
    TOP: Pre-COVID
    MID: During-COVID
    BOT: Post-COVID
    """
    # Build matrix in deterministic order
    mat = (
        metrics_df.set_index("Regime")[HEATMAP_METRIC_ORDER]
        .reindex(HEATMAP_REGIME_ORDER)
    )

    z = mat.to_numpy(dtype=float)
    y = list(mat.index)
    x = list(mat.columns)

    text = [[("" if not np.isfinite(v) else f"{v:.2f}") for v in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            text=text,
            texttemplate="%{text}",
            hovertemplate="Regime=%{y}<br>Metric=%{x}<br>Value=%{z:.4f}<extra></extra>",
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="Value"),
        )
    )

    fig.update_layout(
        title=dict(
            text=fund_title,
            x=0.5,
            xanchor="center",
            y=0.98,
            yanchor="top",
            font=dict(size=18),
        ),
        height=560,  # slightly taller to fit title comfortably
        margin=dict(l=60, r=20, t=70, b=60),  # top margin ensures title is included in export
        font=dict(size=14),
    )

    # Make first category appear at TOP
    fig.update_yaxes(autorange="reversed")

    # Keep square-ish cells
    fig.update_yaxes(scaleanchor="x")
    fig.update_xaxes(constrain="domain")

    return fig


# ============================================================
# MAIN APP
# ============================================================

def main() -> None:
    # ---------------------------
    # SIDEBAR
    # ---------------------------
    with st.sidebar:

        cum_source = DEFAULT_CUM_PATH

        default_file_fig7 = Path(__file__).parent / "Fund vs Benchmark.xlsx"
        if default_file_fig7.exists():
            source7 = str(default_file_fig7)
        else:
            source7 = None

        st.subheader("Figure 11 regime date ranges")
        default_regimes = {
            "Pre-COVID": ("2019-01-01", "2020-01-31"),
            "During-COVID": ("2020-02-01", "2021-12-31"),
            "Post-COVID": ("2022-01-01", "2024-12-31"),
        }
        regimes7 = {}
        for name, (d1, d2) in default_regimes.items():
            start = st.date_input(f"{name} start", pd.to_datetime(d1).date(), key=f"r7_{name}_start_main")
            end = st.date_input(f"{name} end", pd.to_datetime(d2).date(), key=f"r7_{name}_end_main")
            regimes7[name] = (pd.Timestamp(start), pd.Timestamp(end))

        st.subheader("Figure 11 options")
        show_values7 = st.checkbox("Show value labels (Figure 11)", value=True, key="fig7_values_main")
        unify_ylim7 = st.checkbox("Use same y-axis across all charts (Figure 11)", value=True, key="fig7_ylim_main")

        source8 = DEFAULT_XLSX_FIG8

        st.divider()
        st.subheader("Figure 16 options")
        scatter_title = ""
        show_arrows = st.checkbox("Show connecting paths (Pre → Crisis → Post)", value=True)

        st.divider()
        st.subheader("Figure 17 options")
        alpha_layout = st.selectbox(
            "Rolling Alpha layout",
            [
                "One page 2x2 (ALL funds)",
                "Tabs (one fund per tab)",
                "Selector (one chart + stats)",
                "Compare lines (overlay, no fill)",
            ],
            key="alpha_layout",
        )
        alpha_fill = st.slider("Alpha fill opacity", 0.05, 0.6, 0.22, 0.01, key="alpha_fill")
        alpha_zero = st.checkbox("Show zero line (alpha)", value=True, key="alpha_zero")

        default_file_hm = Path(__file__).parent / "Fund vs Benchmark_monthly.xlsx"
        if default_file_hm.exists():
            source_hm = str(default_file_hm)
        else:
            source_hm = None

    # ---------------------------
    # Figure 10
    # ---------------------------
    st.header("Figure 10. Comparative Cumulative Performance of Active Funds vs. Benchmarks Across Market Regimes (Based 100) ")

    try:
        sheets = load_all_sheets(cum_source)
    except Exception as e:
        st.error(f"Failed to read cumulative workbook: {e}")
        st.stop()

    if not sheets:
        st.error("No usable sheets found in the cumulative workbook.")
        st.stop()

    sheets = sheets[:4]

    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)
    slots = [c1, c2, c3, c4]

    for i, s in enumerate(sheets):
        fallback_palette = CHART_PALETTES[i % len(CHART_PALETTES)]
        palette = pick_palette_fig41(sheet_name=s.sheet, index_100=s.index_100, fallback=fallback_palette)
        fig = build_interactive_figure(s.index_100, title=s.sheet, palette=palette)
        with slots[i]:
            st.plotly_chart(fig, use_container_width=True)

    # ---------------------------
    # Figure 11
    # ---------------------------
    st.divider()
    st.header("Figure 11. Maximum Peak-to-Trough Drawdown by Fund and Market Regime")

    if source7 is None:
        st.info("Upload Fund vs Benchmark.xlsx in the sidebar to display Figure 11.")
    else:
        try:
            xl = pd.ExcelFile(source7)
            sheet_names = xl.sheet_names
        except Exception as e:
            st.error(f"Could not read Excel workbook for Figure 11: {e}")
            sheet_names = []

        ordered, used = [], set()
        for fund_key, bench_key in DESIRED_ORDER_FIG7:
            for sh in sheet_names:
                if sh in used:
                    continue
                if sheet_matches(sh, fund_key, bench_key):
                    ordered.append(sh)
                    used.add(sh)
                    break
        for sh in sheet_names:
            if sh not in used:
                ordered.append(sh)
        sheet_names = ordered

        results, all_vals = [], []
        for sh in sheet_names[:4]:
            try:
                data, fund_col, bench_col = load_sheet_fig7(source7, sh)
                fund_vals, bench_vals = compute_regime_mdds(data, regimes7)

                fund_vals = [v * 100.0 if v == v else np.nan for v in fund_vals]
                bench_vals = [v * 100.0 if v == v else np.nan for v in bench_vals]

                results.append((sh, fund_col, bench_col, fund_vals, bench_vals))
                all_vals.extend([v for v in fund_vals if v == v])
                all_vals.extend([v for v in bench_vals if v == v])
            except Exception as e:
                results.append((sh, None, None, None, None))
                st.error(f"Sheet '{sh}' skipped (Figure 11): {e}")

        ymin, ymax = None, 1.0
        if unify_ylim7 and all_vals:
            ymin = min(all_vals) - 1.0
            ymin = min(ymin, -60.0)

        col1, col2 = st.columns(2)
        for i, (sh, fund_col, bench_col, fund_vals, bench_vals) in enumerate(results):
            target_col = col1 if i % 2 == 0 else col2
            with target_col:
                st.subheader(clean_title(sh))
                if fund_vals is None:
                    st.info("No chart (sheet skipped).")
                    continue

                fund_color, bench_color = pick_colors(fund_col, bench_col)
                fig, ax = plt.subplots(figsize=(8.5, 4.8))
                regime_labels = list(regimes7.keys())
                x = np.arange(len(regime_labels))
                bw = 0.38

                bars_fund = ax.bar(x - bw / 2, fund_vals, width=bw, label="Fund",
                                   color=fund_color if fund_color else None)
                bars_bench = ax.bar(x + bw / 2, bench_vals, width=bw, label="Benchmark",
                                    color=bench_color if bench_color else None)

                ax.set_xticks(x)
                ax.set_xticklabels(regime_labels)
                ax.set_ylabel("Maximum Drawdown (%)")
                ax.axhline(0, linewidth=1)
                ax.legend(loc="lower left", frameon=True)

                if show_values7:
                    ax.bar_label(bars_fund, label_type="edge", fmt="%.2f%%", padding=3, fontsize=11)
                    ax.bar_label(bars_bench, label_type="edge", fmt="%.2f%%", padding=3, fontsize=11)

                if unify_ylim7 and ymin is not None:
                    ax.set_ylim(ymin, ymax)

                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

    # ---------------------------
    # Figure 12
    # ---------------------------
    st.divider()
    st.header("Figure 12. Rolling drawdown time series")

    try:
        sheets_all_8 = load_drawdown_workbook_fig8(source8)
    except Exception as e:
        st.error(f"Could not load Figure 12 workbook: {e}")
        st.stop()

    if not sheets_all_8:
        st.error("No usable sheets found for Figure 12 (need a Date column and at least 2 numeric level series).")
        st.stop()

    sheets8 = sheets_all_8[:4]

    r1 = st.columns(2)
    r2 = st.columns(2)
    slots8 = [r1[0], r1[1], r2[0], r2[1]]

    for i, sf in enumerate(sheets8):
        with slots8[i]:
            cols = list(sf.df.columns)
            try:
                fund_col, bench_col = _pick_static_pair_fig8(cols)
            except Exception as e:
                st.warning(str(e))
                continue

            chart_title = f"{fund_col} vs {bench_col}"
            palette = PALETTES_FIG8[i % len(PALETTES_FIG8)]

            fig8 = build_drawdown_figure_fig8(sf.df, fund_col, bench_col, chart_title, palette)
            st.plotly_chart(fig8, use_container_width=True)

    # ---------------------------
    # Figure 9
    # ---------------------------
    st.divider()
    #st.header("Figure 9: Rolling Volatility & Rolling Tracking Error")

    if not FILE_PATH_FIG9.exists():
        st.error("Missing file: 'Fund vs Benchmark.xlsx' must be placed next to app.py (for Figure 9).")
        st.stop()

    try:
        xls9 = pd.ExcelFile(FILE_PATH_FIG9)
        sheets9 = xls9.sheet_names
    except Exception as e:
        st.error(f"Failed to read Excel for Figure 9: {e}")
        st.stop()

    if not sheets9:
        st.error("No sheets found in 'Fund vs Benchmark.xlsx' (Figure 9).")
        st.stop()

    cols_per_row = 2

    # Figure 13 Rolling Volatility
    st.header("Figure 13. Rolling Annualized Volatility: Fund vs Benchmark")

    for row_start in range(0, len(sheets9), cols_per_row):
        c1, c2 = st.columns(cols_per_row)
        for col_i, sheet in enumerate(sheets9[row_start: row_start + cols_per_row]):
            with (c1 if col_i == 0 else c2):
                try:
                    raw = read_sheet_fig9(FILE_PATH_FIG9, sheet)
                    plot_df, _, fund_col_name, bench_col_name = build_vol_df_fund_vs_bench_fig9(raw, WINDOW_FIG9)
                    if plot_df.empty:
                        st.warning(f"{clean_title_vol_fig9(sheet)}: Not enough observations for window={WINDOW_FIG9}.")
                        continue
                    st.plotly_chart(
                        make_plotly_vol_fund_vs_bench_fig9(plot_df, sheet, fund_col_name, bench_col_name),
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"Sheet '{sheet}' could not be plotted (Figure 13: {e}")

    # ---------------------------
    # Figure 14 Rolling Annualized Tracking Error
    # ---------------------------
    st.divider()
    st.header("Figure 14. Rolling Annualized Tracking Error")

    for row_start in range(0, len(sheets9), cols_per_row):
        c1, c2 = st.columns(cols_per_row)
        for col_i, sheet in enumerate(sheets9[row_start: row_start + cols_per_row]):
            with (c1 if col_i == 0 else c2):
                try:
                    raw = read_sheet_fig9(FILE_PATH_FIG9, sheet)
                    plot_df, _, fund_col_name, bench_col_name = build_te_df_fund_only_fig9(raw, WINDOW_FIG9)
                    if plot_df.empty:
                        st.warning(f"{clean_title_te_fig9(sheet)}: Not enough observations for window={WINDOW_FIG9}.")
                        continue

                    label = fund_only_label_fig9(fund_col_name)
                    st.plotly_chart(
                        make_plotly_te_small_multiple_fig9(plot_df, label, fund_col_name, bench_col_name),
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"Sheet '{sheet}' could not be plotted (9B): {e}")

    # Figure 14 Rolling Annualized Tracking Error (Overlay)
    st.divider()
    st.header("Figure 14. Rolling Annualized Tracking Error (Overlay)")

    top_sheets = sheets9[:4]
    combined = go.Figure()
    all_dates: List[pd.Series] = []

    for sheet in top_sheets:
        try:
            raw = read_sheet_fig9(FILE_PATH_FIG9, sheet)
            plot_df, _, fund_col_name, bench_col_name = build_te_df_fund_only_fig9(raw, WINDOW_FIG9)
            if plot_df.empty:
                st.warning(f"{clean_title_te_fig9(sheet)}: Not enough observations for window={WINDOW_FIG9}.")
                continue

            fund_color, _ = pick_colors_te_fig9(fund_col_name, bench_col_name)
            if fund_color is None:
                fund_color = "#444444"

            label = fund_only_label_fig9(fund_col_name)

            combined.add_trace(
                go.Scatter(
                    x=plot_df["Date"],
                    y=plot_df["RollTE"],
                    mode="lines+markers" if SHOW_MARKERS_FIG9 else "lines",
                    name=label,
                    line=dict(color=fund_color, width=2.2),
                    hovertemplate="%{x|%Y-%m-%d}<br>TE: %{y:.6f}<extra></extra>",
                )
            )
            all_dates.append(plot_df["Date"])

        except Exception as e:
            st.error(f"Sheet '{sheet}' could not be plotted (9C): {e}")

    if not combined.data:
        st.error("No data could be plotted for Figure 9C (all sheets failed or had insufficient data).")
    else:
        x_min = pd.concat(all_dates).min()
        x_max = pd.concat(all_dates).max()
        add_regime_background_plotly(combined, x_min, x_max)

        combined.update_layout(
            xaxis_title="Date",
            yaxis_title="Tracking Error (annualized)",
            hovermode=HOVERMODE_FIG9,
            height=600,
            margin=dict(l=40, r=40, t=70, b=40),
            legend_title="Funds",
        )
        combined.update_xaxes(range=[x_min, x_max], hoverformat="%Y-%m-%d")
        st.plotly_chart(combined, use_container_width=True)

                    
    # ---------------------------
    # Figure 15
    # ---------------------------
    st.divider()
    st.header("Figure 15. Heatmap of Risk-Adjusted Performance Metrics by Market Regime ")

    if source_hm is None:
        st.info("Please upload 'Fund vs Benchmark_monthly.xlsx' in the sidebar.")
    else:
        try:
            xls_hm = pd.ExcelFile(source_hm)
            sheet_names_hm = xls_hm.sheet_names
        except Exception as e:
            st.error(f"Failed to read Monthly Heatmap Excel: {e}")
            sheet_names_hm = []

        cols = st.columns(2)
        col_idx = 0
        rendered_any = False

        for sheet in sheet_names_hm:
            if sheet in HEATMAP_SKIP_SHEETS:
                continue

            try:
                df = pd.read_excel(source_hm, sheet_name=sheet, usecols="A:F")
            except Exception:
                continue

            df = df.dropna(how="all")
            if df.empty or df.shape[1] < 6:
                continue

            # Fund-only title from header B1 (pandas column name of column B)
            original_headers = list(df.columns)
            fund_title = str(original_headers[1]).strip() if len(original_headers) > 1 else sheet

            # Standardize column names by position A..F
            df.columns = [
                "Date",
                "Fund_Level",
                "Benchmark_Level",
                "Fund_Return",
                "Benchmark_Return",
                "Risk_Free",
            ]

            for col in ["Fund_Return", "Benchmark_Return", "Risk_Free"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            # Excess returns
            df["ER_fund"] = df["Fund_Return"] - df["Risk_Free"]
            df["ER_bench"] = df["Benchmark_Return"] - df["Risk_Free"]

            metrics = compute_regime_metrics_heatmap(df)
            rendered_any = True

            with cols[col_idx]:
                st.plotly_chart(plot_heatmap(metrics, fund_title), use_container_width=False)

            col_idx += 1
            if col_idx == 2:
                cols = st.columns(2)
                col_idx = 0

        if not rendered_any and sheet_names_hm:
            st.warning("No eligible fund sheets were found in the heatmap workbook (tabs must have cols A-F).")



    # ---------------------------
    # Figure 16
    # ---------------------------
    st.divider()
    st.header("Figure 16. Up/Down Market Capture Scatter Plot by Regime")

    fund_sources: Dict[str, object] = {
        "ALCHWTU LX": FUND_FILES_DEFAULT["ALCHWTU LX"],
        "GSCEQBA": FUND_FILES_DEFAULT["GSCEQBA"],
        "EMF US": FUND_FILES_DEFAULT["EMF US"],
        "MGGIX": FUND_FILES_DEFAULT["MGGIX"],
    }

    try:
        points = build_points_for_all_funds(fund_sources)
    except Exception as e:
        st.error(f"Failed to build scatter chart: {e}")
        st.stop()

    st.pyplot(plot_all_funds(points, scatter_title, show_arrows))

    # ---------------------------
    # Figure 17 Rolling 12-Month CAPM Alpha Relative to Benchmark
    # ---------------------------
    st.divider()
    st.header("Figure 17. Rolling 12-Month CAPM Alpha Relative to Benchmark")

    alpha_data: Dict[str, pd.DataFrame] = {}
    alpha_errors: List[Tuple[str, str]] = []
    for name, path in ALPHA_FILES.items():
        try:
            alpha_data[name] = load_fund_alpha_excel(path)
        except Exception as e:
            alpha_errors.append((name, f"{e}"))

    if alpha_errors:
        st.error("Some alpha files could not be loaded:")
        for n, msg in alpha_errors:
            st.write(f"- {n}: {msg}")
        st.stop()

    if alpha_layout == "One page 2x2 (ALL funds)":
        names = list(alpha_data.keys())
        r1 = st.columns(2)
        r2 = st.columns(2)
        slots = [r1[0], r1[1], r2[0], r2[1]]
        for i, fund in enumerate(names[:4]):
            slots[i].pyplot(plot_oscillator_matplotlib(alpha_data[fund], fund, alpha_fill, alpha_zero))

    elif alpha_layout == "Tabs (one fund per tab)":
        tabs = st.tabs(list(alpha_data.keys()))
        for (fund_name, df), tab in zip(alpha_data.items(), tabs):
            with tab:
                st.pyplot(plot_oscillator_matplotlib(df, fund_name, alpha_fill, alpha_zero))

    elif alpha_layout == "Selector (one chart + stats)":
        fund_name = st.selectbox("Fund", list(alpha_data.keys()), key="alpha_fund_pick")
        df = alpha_data[fund_name]

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        stats = summary_stats_alpha(df)
        c1.metric("Mean", f"{stats['Mean']:.2%}")
        c2.metric("Median", f"{stats['Median']:.2%}")
        c3.metric("Min", f"{stats['Min']:.2%}")
        c4.metric("Max", f"{stats['Max']:.2%}")
        c5.metric("Last", f"{stats['Last']:.2%}")
        c6.metric("Hit Rate", f"{stats['Hit Rate (>0)']:.0%}")

        st.pyplot(plot_oscillator_matplotlib(df, fund_name, alpha_fill, alpha_zero))

        with st.expander("Preview alpha data"):
            st.dataframe(df, use_container_width=True)

    else:
        fig, ax = plt.subplots(figsize=(13, 5.5))
        for fund_name, df in alpha_data.items():
            ax.plot(df["Date"], df["alpha"], linewidth=2.0, label=fund_name)

        if alpha_zero:
            ax.axhline(0, linewidth=2.2, color="black")

        for spine in ax.spines.values():
            spine.set_visible(False)

        x_min = min(d["Date"].min() for d in alpha_data.values())
        x_max = max(d["Date"].max() for d in alpha_data.values())

        years = pd.date_range(
            start=pd.Timestamp(year=x_min.year, month=1, day=1),
            end=pd.Timestamp(year=x_max.year, month=1, day=1),
            freq="YS",
        )
        ax.set_xlim(x_min, x_max)
        ax.set_xticks(years)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        add_regime_background_matplotlib(ax, x_min, x_max)

        ax.set_title("Rolling Alpha (Overlay comparison)", fontsize=16, weight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Alpha")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y*100:.1f}%"))
        ax.grid(True, alpha=0.30, zorder=1)
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)



if __name__ == "__main__":
    main()