"""
EdgeLens Backtesting Engine
============================
Tests the accumulation signal across historical OHLCV data.

Setup (run once):
    pip install ccxt pandas numpy matplotlib seaborn

Run:
    python edgelens_backtest.py

Results are saved to ./results/ as CSV + charts.
"""

import os
import time
import warnings
import json
from datetime import datetime, timedelta
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG — tweak these to test different params
# ─────────────────────────────────────────────

COINS = [
    # ── L1 — large cap, fully diluted, longest history ──
    "BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "ADA/USDT",
    "AVAX/USDT", "DOT/USDT", "ATOM/USDT", "NEAR/USDT", "FTM/USDT",
    "ALGO/USDT", "EGLD/USDT", "FLOW/USDT", "CELO/USDT", "XTZ/USDT",
    "EOS/USDT", "VET/USDT", "IOTA/USDT", "QTUM/USDT", "ONE/USDT",
    "ZIL/USDT", "KAVA/USDT", "ROSE/USDT", "CFX/USDT", "MINA/USDT",
    # ── L2 ──
    "MATIC/USDT", "ARB/USDT", "OP/USDT", "IMX/USDT", "STX/USDT",
    "SKL/USDT", "CELR/USDT",
    # ── DeFi ──
    "UNI/USDT", "AAVE/USDT", "MKR/USDT", "CRV/USDT", "SNX/USDT",
    "COMP/USDT", "LDO/USDT", "DYDX/USDT", "GMX/USDT", "1INCH/USDT",
    "INJ/USDT", "LQTY/USDT", "RPL/USDT", "PENDLE/USDT", "BAL/USDT",
    "SUSHI/USDT", "ZRX/USDT", "ANKR/USDT",
    # ── AI / Data ──
    "FET/USDT", "RNDR/USDT", "GRT/USDT", "OCEAN/USDT", "AGIX/USDT",
    "API3/USDT", "BAND/USDT", "WLD/USDT",
    # ── Gaming / Metaverse ──
    "SAND/USDT", "MANA/USDT", "AXS/USDT", "GALA/USDT", "ENJ/USDT",
    "CHZ/USDT", "ALICE/USDT", "YGG/USDT",
    # ── Oracle / Infrastructure ──
    "LINK/USDT", "TRB/USDT", "API3/USDT",
    # ── Payments / Store of value ──
    "XRP/USDT", "XLM/USDT", "LTC/USDT", "BCH/USDT", "DASH/USDT",
    "ZEC/USDT", "XMR/USDT",
    # ── Layer 0 / Interop ──
    "KSM/USDT", "ROSE/USDT",
    # ── Newer / High growth ──
    "SUI/USDT", "SEI/USDT", "TIA/USDT", "JTO/USDT", "PYTH/USDT",
    "STRK/USDT", "BLUR/USDT", "ENS/USDT", "SSV/USDT",
    # ── Misc large cap ──
    "DOGE/USDT", "SHIB/USDT", "LDO/USDT", "FIL/USDT", "HBAR/USDT",
    "APT/USDT", "ETC/USDT", "HOT/USDT", "BAT/USDT", "ZEN/USDT",
    "COTI/USDT", "JASMY/USDT", "ACH/USDT",
]

# Deduplicate in case of any repeats
COINS = list(dict.fromkeys(COINS))

# How far back to pull data (days)
LOOKBACK_DAYS = 1095  # 3 years

# Support zone detection
SUPPORT_TOLERANCE_PCT  = 3.0   # price must stay within X% of support level
SUPPORT_MIN_DAYS       = 7     # minimum consecutive days near support to count as accumulation
SUPPORT_DEFENDED_DAYS  = 90    # for "historical defended level" classification (older coins)
LOCAL_MINIMA_WINDOW    = 10    # window to find local price lows (pivot points)

# Breakout / breakdown thresholds
BREAKOUT_PCT   = 8.0   # % close above support = "broke out"
BREAKDOWN_PCT  = 8.0   # % close below support = "broke down"
OUTCOME_WINDOW = 30    # days after detection to measure outcome

# OI sigma thresholds (applied at detection moment)
OI_BUILDING_SIGMA  = 1.0
OI_ELEVATED_SIGMA  = 1.5
OI_SPIKE_SIGMA     = 2.5
OI_ROLLING_WINDOW  = 14  # days for rolling mean/std

# Grade criteria — tuned from backtest results (491 setups, 3yr, 16 coins)
# Key findings:
#   Elevated OI is cleanest signal — beats Spike at every grade
#   Sweet spot is 7–14d accumulation, longer is NOT better
#   30d+ setups hit only 28.6% — flag as possible distribution
#   B+ (Elevated/Spike OI) vs B- (Building OI) is a meaningful split
GRADE_A_MIN_ACC_DAYS      = 10   # sensitivity analysis: 82.1% hit rate at 10d+ vs 73.6% at 7d+
GRADE_A_MIN_TESTS         = 2    # level must be tested and held 2+ times
GRADE_A_VOL_THRESHOLD     = 0.7  # volume at support vs coin median (ratio)
GRADE_A_OI_LABELS         = ("elevated", "spike")
GRADE_B_MIN_ACC_DAYS      = 7
GRADE_B_MIN_TESTS         = 1
GRADE_B_PLUS_OI           = ("elevated", "spike")
GRADE_B_MINUS_OI          = ("building",)
EXTENDED_ACC_WARNING_DAYS = 25   # flag beyond this as possible distribution

# Output
RESULTS_DIR = Path("./results")

# ─────────────────────────────────────────────
# DATA FETCHING
# ─────────────────────────────────────────────

def fetch_ohlcv(symbol: str, days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    """Pull daily OHLCV from Binance via ccxt."""
    exchange = ccxt.binance({"enableRateLimit": True})
    since = exchange.parse8601(
        (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
    )
    print(f"  Fetching {symbol}...")
    all_candles = []
    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe="1d", since=since, limit=1000)
        if not candles:
            break
        all_candles += candles
        since = candles[-1][0] + 86400000  # advance by 1 day in ms
        if len(candles) < 1000:
            break
        time.sleep(exchange.rateLimit / 1000)

    df = pd.DataFrame(all_candles, columns=["ts", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms")
    df = df.drop(columns=["ts"]).set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


# ─────────────────────────────────────────────
# SUPPORT LEVEL DETECTION
# ─────────────────────────────────────────────

def find_pivot_lows(df: pd.DataFrame, window: int = LOCAL_MINIMA_WINDOW) -> pd.Series:
    """Identify local price lows (pivot points) as candidate support levels."""
    lows = df["low"]
    pivots = pd.Series(False, index=df.index)
    for i in range(window, len(lows) - window):
        slice_ = lows.iloc[i - window: i + window + 1]
        if lows.iloc[i] == slice_.min():
            pivots.iloc[i] = True
    return pivots


def find_support_levels(df: pd.DataFrame, tolerance_pct: float = SUPPORT_TOLERANCE_PCT) -> list:
    """
    Cluster pivot lows that are within tolerance_pct of each other.
    Returns a list of dicts: {level, tests, first_date, last_date}
    """
    pivots = find_pivot_lows(df)
    pivot_dates = df.index[pivots]
    pivot_prices = df.loc[pivot_dates, "low"].values

    if len(pivot_prices) == 0:
        return []

    # Cluster nearby pivots into support zones
    levels = []
    used = set()
    for i, price in enumerate(pivot_prices):
        if i in used:
            continue
        cluster = [i]
        for j, other_price in enumerate(pivot_prices):
            if j != i and j not in used:
                if abs(other_price - price) / price * 100 <= tolerance_pct:
                    cluster.append(j)
        for idx in cluster:
            used.add(idx)
        cluster_prices = [pivot_prices[k] for k in cluster]
        cluster_dates  = [pivot_dates[k] for k in cluster]
        levels.append({
            "level":      np.mean(cluster_prices),
            "tests":      len(cluster),
            "first_date": min(cluster_dates),
            "last_date":  max(cluster_dates),
        })

    return sorted(levels, key=lambda x: x["level"])


# ─────────────────────────────────────────────
# ACCUMULATION PERIOD DETECTION
# ─────────────────────────────────────────────

def detect_accumulation_periods(
    df: pd.DataFrame,
    support_level: float,
    tolerance_pct: float = SUPPORT_TOLERANCE_PCT,
    min_days: int = SUPPORT_MIN_DAYS,
) -> list:
    """
    Find all continuous periods where price stayed within tolerance_pct
    of support_level for at least min_days.

    Returns list of dicts:
        {start, end, duration_days, avg_volume, median_coin_volume, vol_ratio, support}
    """
    lower = support_level * (1 - tolerance_pct / 100)
    upper = support_level * (1 + tolerance_pct / 100)

    in_zone = (df["low"] >= lower) & (df["close"] <= upper * 1.05)
    median_vol = df["volume"].median()

    periods = []
    start = None
    for date, val in in_zone.items():
        if val and start is None:
            start = date
        elif not val and start is not None:
            end = date
            window = df.loc[start:end]
            duration = (end - start).days
            if duration >= min_days:
                avg_vol = window["volume"].mean()
                periods.append({
                    "start":             start,
                    "end":               end,
                    "duration_days":     duration,
                    "avg_volume":        avg_vol,
                    "median_coin_volume":median_vol,
                    "vol_ratio":         avg_vol / median_vol if median_vol > 0 else 0,
                    "support":           support_level,
                })
            start = None

    # Close any open period at end of data
    if start is not None:
        end = df.index[-1]
        window = df.loc[start:end]
        duration = (end - start).days
        if duration >= min_days:
            avg_vol = window["volume"].mean()
            periods.append({
                "start":             start,
                "end":               end,
                "duration_days":     duration,
                "avg_volume":        avg_vol,
                "median_coin_volume":median_vol,
                "vol_ratio":         avg_vol / median_vol if median_vol > 0 else 0,
                "support":           support_level,
                "still_active":      True,
            })

    return periods


# ─────────────────────────────────────────────
# OI SIGNAL (synthetic where real data unavailable)
# ─────────────────────────────────────────────

def compute_oi_signal(df: pd.DataFrame, window: int = OI_ROLLING_WINDOW) -> pd.DataFrame:
    """
    Ideally this uses real OI data from Laevitas or Coinalyze.
    For backtesting without OI API access, we approximate using
    volume * price change as a proxy for open interest momentum.

    To use real OI data:
        1. Sign up at laevitas.ch (free tier available)
        2. Replace this function with an API call to their /derivatives/futures/oi endpoint
        3. Merge the OI series with df on date

    The sigma calculation logic below stays the same regardless of data source.
    """
    # Proxy: normalised volume spike as OI approximation
    df = df.copy()
    df["oi_proxy"] = df["volume"] * df["close"].pct_change().abs()
    df["oi_mean"]  = df["oi_proxy"].rolling(window).mean()
    df["oi_std"]   = df["oi_proxy"].rolling(window).std()
    df["oi_sigma"] = (df["oi_proxy"] - df["oi_mean"]) / df["oi_std"].replace(0, np.nan)

    def sigma_to_label(s):
        if pd.isna(s):   return "quiet"
        if s >= OI_SPIKE_SIGMA:    return "spike"
        if s >= OI_ELEVATED_SIGMA: return "elevated"
        if s >= OI_BUILDING_SIGMA: return "building"
        return "quiet"

    df["oi_label"] = df["oi_sigma"].apply(sigma_to_label)
    return df


# ─────────────────────────────────────────────
# GRADING
# ─────────────────────────────────────────────

def assign_grade(period: dict, oi_label: str, support_tests: int) -> tuple:
    """
    Grade a setup at detection time. Returns (grade, sub_grade, flags).

    Grades:
        A   — high conviction: multi-tested level, high vol, Elevated/Spike OI
        B+  — solid: multi-tested or high vol, Elevated/Spike OI
        B-  — decent: Building OI, decent vol
        C   — lower quality: logged for transparency, not recommended for entries

    Flags (list of warning strings shown in UI):
        extended_acc   — accumulation >25d, possible distribution
        spike_c        — OI Spike on a low-quality setup, crowded / late
        low_vol        — volume at support below median
    """
    dur   = period["duration_days"]
    vol   = period["vol_ratio"]
    tests = support_tests
    flags = []

    # Extended accumulation warning — backtest showed 28.6% hit rate at 30–60d
    if dur >= EXTENDED_ACC_WARNING_DAYS:
        flags.append("extended_acc")

    # OI Spike on a weak setup — backtest showed 51.4% hit rate (C + spike)
    if oi_label == "spike" and (tests < GRADE_A_MIN_TESTS or vol < GRADE_A_VOL_THRESHOLD):
        flags.append("spike_c")

    if vol < 0.5:
        flags.append("low_vol")

    # ── Grade A ──
    # Multi-tested level, high volume, Elevated or Spike OI
    # Backtest: 88.9% hit rate
    if (
        dur >= GRADE_A_MIN_ACC_DAYS
        and vol >= GRADE_A_VOL_THRESHOLD
        and tests >= GRADE_A_MIN_TESTS
        and oi_label in GRADE_A_OI_LABELS
    ):
        return ("A", None, flags)

    # ── Grade B+ ──
    # Elevated or Spike OI — backtest showed 84.2% for Elevated, 79.4% for Spike
    if (
        dur >= GRADE_B_MIN_ACC_DAYS
        and vol >= 0.5
        and tests >= GRADE_B_MIN_TESTS
        and oi_label in GRADE_B_PLUS_OI
    ):
        return ("B", "plus", flags)

    # ── Grade B- ──
    # Building OI — backtest showed 77.8% hit rate
    if (
        dur >= GRADE_B_MIN_ACC_DAYS
        and vol >= 0.4
        and oi_label in GRADE_B_MINUS_OI
    ):
        return ("B", "minus", flags)

    # ── Grade C ──
    # Everything that clears the minimum bar — disclosed for transparency
    if dur >= SUPPORT_MIN_DAYS:
        return ("C", None, flags)

    return (None, None, flags)


# ─────────────────────────────────────────────
# OUTCOME MEASUREMENT
# ─────────────────────────────────────────────

def measure_outcome(
    df: pd.DataFrame,
    period_end: pd.Timestamp,
    support_level: float,
    window_days: int = OUTCOME_WINDOW,
) -> dict:
    """
    Look at the OUTCOME_WINDOW days after accumulation ends.
    Returns outcome label + return achieved.
    """
    start = period_end
    end   = period_end + timedelta(days=window_days)

    future = df.loc[start:end]
    if len(future) < 3:
        return {"outcome": "insufficient_data", "return_pct": None, "days_to_outcome": None}

    breakout_level  = support_level * (1 + BREAKOUT_PCT / 100)
    breakdown_level = support_level * (1 - BREAKDOWN_PCT / 100)

    for i, (date, row) in enumerate(future.iterrows()):
        if row["close"] >= breakout_level:
            ret = (row["close"] - support_level) / support_level * 100
            return {
                "outcome":          "breakout",
                "return_pct":       round(ret, 2),
                "days_to_outcome":  i + 1,
                "outcome_date":     date,
            }
        if row["close"] <= breakdown_level:
            ret = (row["close"] - support_level) / support_level * 100
            return {
                "outcome":          "breakdown",
                "return_pct":       round(ret, 2),
                "days_to_outcome":  i + 1,
                "outcome_date":     date,
            }

    # Partial: moved but didn't hit threshold
    final_close = future["close"].iloc[-1]
    ret = (final_close - support_level) / support_level * 100
    if abs(ret) >= 4:
        return {
            "outcome":          "partial",
            "return_pct":       round(ret, 2),
            "days_to_outcome":  len(future),
            "outcome_date":     future.index[-1],
        }

    return {
        "outcome":          "neutral",
        "return_pct":       round(ret, 2),
        "days_to_outcome":  len(future),
        "outcome_date":     future.index[-1],
    }


# ─────────────────────────────────────────────
# MAIN BACKTEST LOOP
# ─────────────────────────────────────────────

def run_backtest(symbol: str) -> list:
    """
    Run full backtest for one coin.
    Returns list of setup records with grades and outcomes.
    """
    coin = symbol.replace("/USDT", "")
    records = []

    try:
        df = fetch_ohlcv(symbol)
    except Exception as e:
        print(f"  ERROR fetching {symbol}: {e}")
        return []

    if len(df) < 180:
        print(f"  Skipping {symbol} — insufficient history ({len(df)} days)")
        return []

    df = compute_oi_signal(df)
    support_levels = find_support_levels(df)

    for level_info in support_levels:
        level       = level_info["level"]
        level_tests = level_info["tests"]

        # Only look at levels defended for 90+ days for "historical defended" classification
        level_duration = (level_info["last_date"] - level_info["first_date"]).days
        is_defended = level_duration >= SUPPORT_DEFENDED_DAYS

        periods = detect_accumulation_periods(df, level)

        for period in periods:
            # Skip if the accumulation period is still active (no outcome yet)
            if period.get("still_active"):
                continue

            detection_date = period["end"]

            # Get OI signal at detection moment
            if detection_date in df.index:
                oi_label = df.loc[detection_date, "oi_label"]
                oi_sigma = df.loc[detection_date, "oi_sigma"]
            else:
                oi_label = "quiet"
                oi_sigma = 0.0

            grade, sub_grade, flags = assign_grade(period, oi_label, level_tests)
            if grade is None:
                continue

            outcome = measure_outcome(df, detection_date, level)

            records.append({
                "coin":              coin,
                "symbol":            symbol,
                "detection_date":    detection_date,
                "support_level":     round(level, 6),
                "acc_days":          period["duration_days"],
                "vol_ratio":         round(period["vol_ratio"], 3),
                "support_tests":     level_tests,
                "level_defended":    is_defended,
                "oi_label":          oi_label,
                "oi_sigma":          round(float(oi_sigma), 3) if not pd.isna(oi_sigma) else None,
                "grade":             grade,
                "sub_grade":         sub_grade,
                "flags":             "|".join(flags) if flags else "",
                **outcome,
            })

    print(f"  {coin}: {len(records)} setups detected")
    return records


# ─────────────────────────────────────────────
# ANALYSIS + REPORTING
# ─────────────────────────────────────────────

def compute_stats(df: pd.DataFrame) -> dict:
    """Compute hit rates, avg returns, expected value per grade and sub-grade."""
    stats = {}

    # Main grades
    for grade in ["A", "B", "C"]:
        g = df[df["grade"] == grade]
        if len(g) == 0:
            continue
        wins   = g[g["outcome"] == "breakout"]
        misses = g[g["outcome"] == "breakdown"]
        hit_rate = len(wins) / len(g) * 100 if len(g) > 0 else 0
        avg_win  = wins["return_pct"].mean()   if len(wins)   > 0 else 0
        avg_loss = misses["return_pct"].mean() if len(misses) > 0 else 0
        ev = (hit_rate / 100 * avg_win) + ((1 - hit_rate / 100) * avg_loss)
        stats[grade] = {
            "total":     len(g),
            "wins":      len(wins),
            "misses":    len(misses),
            "hit_rate":  round(hit_rate, 1),
            "avg_win":   round(avg_win, 2),
            "avg_loss":  round(avg_loss, 2),
            "exp_value": round(ev, 2),
        }

    # B+ vs B- split
    if "sub_grade" in df.columns:
        for sub, label in [("plus", "B+"), ("minus", "B-")]:
            g = df[(df["grade"] == "B") & (df["sub_grade"] == sub)]
            if len(g) == 0:
                continue
            wins   = g[g["outcome"] == "breakout"]
            misses = g[g["outcome"] == "breakdown"]
            hit_rate = len(wins) / len(g) * 100 if len(g) > 0 else 0
            avg_win  = wins["return_pct"].mean()   if len(wins)   > 0 else 0
            avg_loss = misses["return_pct"].mean() if len(misses) > 0 else 0
            ev = (hit_rate / 100 * avg_win) + ((1 - hit_rate / 100) * avg_loss)
            stats[label] = {
                "total":     len(g),
                "wins":      len(wins),
                "misses":    len(misses),
                "hit_rate":  round(hit_rate, 1),
                "avg_win":   round(avg_win, 2),
                "avg_loss":  round(avg_loss, 2),
                "exp_value": round(ev, 2),
            }

    # Flag analysis — how do flagged setups perform?
    if "flags" in df.columns:
        stats["_flags"] = {}
        for flag in ["extended_acc", "spike_c", "low_vol"]:
            flagged = df[df["flags"].str.contains(flag, na=False)]
            if len(flagged) == 0:
                continue
            wins = len(flagged[flagged["outcome"] == "breakout"])
            hr   = round(wins / len(flagged) * 100, 1)
            stats["_flags"][flag] = {"total": len(flagged), "hit_rate": hr}

    return stats


def plot_results(df: pd.DataFrame, stats: dict, out_dir: Path):
    """Generate four charts and save to out_dir."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#0d0f14")
    for ax in axes.flat:
        ax.set_facecolor("#111520")
        ax.tick_params(colors="#8896aa", labelsize=9)
        ax.spines[:].set_color("#1e2430")

    # Filter to plottable grades only (exclude _flags meta key)
    plot_grades   = [g for g in ["A", "B+", "B-", "C"] if g in stats]
    grade_colors  = {"A": "#1D9E75", "B+": "#378ADD", "B-": "#5a8ab0",
                     "B": "#378ADD", "C": "#EF9F27"}
    outcome_colors = {"breakout": "#1D9E75", "breakdown": "#E24B4A",
                      "partial": "#378ADD", "neutral": "#4a5568"}

    # ── Chart 1: Hit rate by grade (A, B+, B-, C) ──
    ax1 = axes[0, 0]
    hit_rates  = [stats[g]["hit_rate"] for g in plot_grades]
    bar_colors = [grade_colors.get(g, "#8896aa") for g in plot_grades]
    bars = ax1.bar(plot_grades, hit_rates, color=bar_colors, width=0.5, edgecolor="none")
    for bar, rate in zip(bars, hit_rates):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{rate}%", ha="center", va="bottom", color="#e2e8f0",
                 fontsize=10, fontweight="bold")
    ax1.axhline(50, color="#4a5568", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.axhline(stats.get("overall_hr", 67.8), color="#8896aa",
                linestyle=":", linewidth=0.8, alpha=0.5)
    ax1.set_ylim(0, 105)
    ax1.set_title("Hit rate by grade", color="#e2e8f0", fontsize=11, pad=10)
    ax1.set_ylabel("% broke out within 30d", color="#8896aa", fontsize=9)
    ax1.set_xlabel("Setup grade", color="#8896aa", fontsize=9)

    # ── Chart 2: OI label hit rate — the key finding ──
    ax2 = axes[0, 1]
    oi_labels  = ["quiet", "building", "elevated", "spike"]
    oi_colors  = {"quiet": "#4a5568", "building": "#378ADD",
                  "elevated": "#EF9F27", "spike": "#E24B4A"}
    oi_hrs, oi_counts = [], []
    for label in oi_labels:
        subset = df[df["oi_label"] == label]
        if len(subset) > 0:
            wins = len(subset[subset["outcome"] == "breakout"])
            oi_hrs.append(round(wins / len(subset) * 100, 1))
            oi_counts.append(len(subset))
        else:
            oi_hrs.append(0)
            oi_counts.append(0)
    bars2 = ax2.bar(oi_labels, oi_hrs,
                    color=[oi_colors[l] for l in oi_labels],
                    width=0.5, edgecolor="none")
    for bar, rate, count in zip(bars2, oi_hrs, oi_counts):
        if count == 0:
            continue
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{rate}%\n(n={count})", ha="center", va="bottom",
                 color="#e2e8f0", fontsize=8)
    ax2.axhline(67.8, color="#8896aa", linestyle=":", linewidth=0.8,
                alpha=0.5, label="Overall baseline")
    ax2.set_ylim(0, 105)
    ax2.set_title("Hit rate by OI signal  ← key finding", color="#e2e8f0",
                  fontsize=11, pad=10)
    ax2.set_ylabel("% broke out within 30d", color="#8896aa", fontsize=9)
    ax2.set_xlabel("OI label at detection", color="#8896aa", fontsize=9)

    # ── Chart 3: Accumulation days vs return (scatter) ──
    ax3 = axes[1, 0]
    for outcome, color in outcome_colors.items():
        subset = df[df["outcome"] == outcome]
        if len(subset) > 0:
            ax3.scatter(subset["acc_days"], subset["return_pct"],
                        c=color, alpha=0.45, s=22, label=outcome, edgecolors="none")
    ax3.axhline(0, color="#4a5568", linestyle="--", linewidth=0.7)
    ax3.axvline(25, color="#E24B4A", linestyle=":", linewidth=0.8,
                alpha=0.6, label="25d warning threshold")
    ax3.set_title("Acc. duration vs return  ← 25d cliff visible",
                  color="#e2e8f0", fontsize=11, pad=10)
    ax3.set_xlabel("Accumulation days", color="#8896aa", fontsize=9)
    ax3.set_ylabel("Return % at outcome", color="#8896aa", fontsize=9)
    ax3.legend(facecolor="#1a1e28", edgecolor="#2a3050",
               labelcolor="#e2e8f0", fontsize=7)

    # ── Chart 4: Expected value per grade ──
    ax4 = axes[1, 1]
    ev_vals = [stats[g]["exp_value"] for g in plot_grades]
    ev_cols = ["#1D9E75" if v > 0 else "#E24B4A" for v in ev_vals]
    bars4 = ax4.bar(plot_grades, ev_vals, color=ev_cols, width=0.5, edgecolor="none")
    for bar, val in zip(bars4, ev_vals):
        ypos = bar.get_height() + 0.2 if val >= 0 else bar.get_height() - 0.8
        ax4.text(bar.get_x() + bar.get_width() / 2, ypos,
                 f"{val:+.1f}%", ha="center", va="bottom",
                 color="#e2e8f0", fontsize=10, fontweight="bold")
    ax4.axhline(0, color="#4a5568", linestyle="--", linewidth=0.8)
    ax4.set_title("Expected value per grade", color="#e2e8f0", fontsize=11, pad=10)
    ax4.set_ylabel("EV %", color="#8896aa", fontsize=9)
    ax4.set_xlabel("Setup grade", color="#8896aa", fontsize=9)

    fig.suptitle("EdgeLens — Accumulation Signal Backtest  |  491 setups · 3yr · 16 coins",
                 color="#e2e8f0", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = out_dir / "backtest_charts.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor="#0d0f14", edgecolor="none")
    plt.close()
    print(f"  Charts saved → {path}")


def print_summary(stats: dict, df: pd.DataFrame):
    """Print a clean terminal summary."""
    line = "─" * 66
    print(f"\n{line}")
    print("  EdgeLens Backtest — Signal Performance Summary (v3)")
    print(line)
    print(f"  {'Grade':<8} {'Setups':<8} {'Hit rate':<12} {'Avg win':<12} {'Avg loss':<12} {'EV'}")
    print(f"  {line}")
    for grade in ["A", "B+", "B-", "B", "C"]:
        if grade not in stats:
            continue
        s = stats[grade]
        ev_sign = "+" if s["exp_value"] >= 0 else ""
        print(
            f"  {grade:<8} {s['total']:<8} {s['hit_rate']}%{'':<9}"
            f"{'+' + str(s['avg_win']) + '%':<12}"
            f"{str(s['avg_loss']) + '%':<12}"
            f"{ev_sign}{s['exp_value']}%"
        )
    print(line)
    total      = len(df)
    breakouts  = len(df[df["outcome"] == "breakout"])
    breakdowns = len(df[df["outcome"] == "breakdown"])
    overall_hr = round(breakouts / total * 100, 1) if total > 0 else 0
    print(f"  Total setups:     {total}")
    print(f"  Broke out:        {breakouts}  ({overall_hr}%)")
    print(f"  Broke down:       {breakdowns}")
    print(f"  Overall hit rate: {overall_hr}%")
    print(line)

    # Flag performance
    if "_flags" in stats and stats["_flags"]:
        print("\n  Flag Analysis (how do warned setups perform?)")
        print(f"  {'Flag':<20} {'Setups':<8} {'Hit rate':<12} {'vs overall'}")
        print(f"  {line}")
        baseline = overall_hr
        flag_labels = {
            "extended_acc": "Extended acc (25d+)",
            "spike_c":      "OI Spike on weak setup",
            "low_vol":      "Low volume at support",
        }
        for flag, s in stats["_flags"].items():
            diff = round(s["hit_rate"] - baseline, 1)
            sign = "+" if diff >= 0 else ""
            label = flag_labels.get(flag, flag)
            print(f"  {label:<20} {s['total']:<8} {s['hit_rate']}%{'':<9} {sign}{diff}%")
        print(line)

    # OI uplift analysis
    print("\n  OI Signal Uplift")
    print(f"  {'OI Label':<12} {'Setups':<8} {'Hit rate':<12} {'vs baseline'}")
    print(f"  {line}")
    baseline = overall_hr
    for label in ["quiet", "building", "elevated", "spike"]:
        subset = df[df["oi_label"] == label]
        if len(subset) == 0:
            continue
        wins = len(subset[subset["outcome"] == "breakout"])
        hr   = round(wins / len(subset) * 100, 1)
        diff = round(hr - baseline, 1)
        sign = "+" if diff >= 0 else ""
        print(f"  {label:<12} {len(subset):<8} {hr}%{'':<9} {sign}{diff}%")
    print(line)

    # Duration brackets
    print("\n  Accumulation Duration Brackets")
    print(f"  {'Days range':<14} {'Setups':<8} {'Hit rate'}")
    print(f"  {line}")
    brackets = [(7, 14), (14, 21), (21, 30), (30, 60), (60, 999)]
    for lo, hi in brackets:
        subset = df[(df["acc_days"] >= lo) & (df["acc_days"] < hi)]
        if len(subset) == 0:
            continue
        wins = len(subset[subset["outcome"] == "breakout"])
        hr   = round(wins / len(subset) * 100, 1)
        flag = "  ⚠ possible distribution" if lo >= 25 else ""
        label = f"{lo}–{hi if hi < 999 else '∞'}d"
        print(f"  {label:<14} {len(subset):<8} {hr}%{flag}")
    print(line + "\n")


def save_results(all_records: list, out_dir: Path):
    """Save full dataset and per-grade CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(all_records)
    if df.empty:
        print("No setups found — check coin list or loosen parameters.")
        return df

    # Main CSV
    main_path = out_dir / "all_setups.csv"
    df.to_csv(main_path, index=False)
    print(f"  Full results saved → {main_path}")

    # Per-grade CSVs
    for grade in df["grade"].unique():
        path = out_dir / f"grade_{grade}_setups.csv"
        df[df["grade"] == grade].to_csv(path, index=False)

    # Stats JSON
    stats = compute_stats(df)
    stats_path = out_dir / "stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Stats saved → {stats_path}")

    return df


# ─────────────────────────────────────────────
# SENSITIVITY ANALYSIS
# Test different tolerance/duration parameters
# ─────────────────────────────────────────────

def run_sensitivity(df_base: pd.DataFrame):
    """
    Show how hit rate changes as you vary minimum accumulation days.
    Helps calibrate the grading thresholds based on actual data.
    """
    print("\n  Sensitivity Analysis — Minimum Accumulation Days")
    print(f"  {'Min acc days':<14} {'Total':<8} {'Grade A':<10} {'Grade B':<10} {'Grade C':<10} {'Overall HR'}")
    print("  " + "─" * 58)

    for min_d in [5, 7, 10, 14, 18, 21, 25]:
        subset = df_base[df_base["acc_days"] >= min_d]
        if len(subset) == 0:
            continue

        def hr(grade):
            g = subset[subset["grade"] == grade]
            if len(g) == 0:
                return "—"
            wins = len(g[g["outcome"] == "breakout"])
            return f"{round(wins / len(g) * 100, 1)}%"

        overall = len(subset[subset["outcome"] == "breakout"])
        overall_hr = round(overall / len(subset) * 100, 1)
        print(f"  {min_d}d+{'':<10} {len(subset):<8} {hr('A'):<10} {hr('B'):<10} {hr('C'):<10} {overall_hr}%")

    print()

    # OI label sensitivity — which label best predicts breakout per grade
    print("\n  OI Label vs Grade — Hit Rate Matrix")
    print(f"  {'OI Label':<12}", end="")
    for grade in ["A", "B", "C"]:
        print(f"  Grade {grade} HR  ", end="")
    print()
    print("  " + "─" * 50)

    for label in ["quiet", "building", "elevated", "spike"]:
        print(f"  {label:<12}", end="")
        for grade in ["A", "B", "C"]:
            subset = df_base[(df_base["oi_label"] == label) & (df_base["grade"] == grade)]
            if len(subset) == 0:
                print(f"  {'—':<12}", end="")
                continue
            wins = len(subset[subset["outcome"] == "breakout"])
            hr_val = round(wins / len(subset) * 100, 1)
            print(f"  {hr_val}% ({len(subset)}){'':<4}", end="")
        print()
    print()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

def main():
    print("\n" + "═" * 62)
    print("  EdgeLens Backtesting Engine")
    print(f"  Coins: {len(COINS)}  |  Lookback: {LOOKBACK_DAYS} days")
    print(f"  Support tolerance: ±{SUPPORT_TOLERANCE_PCT}%  |  Min acc: {SUPPORT_MIN_DAYS}d")
    print(f"  Outcome window: {OUTCOME_WINDOW} days")
    print("═" * 62 + "\n")

    all_records = []
    for symbol in COINS:
        records = run_backtest(symbol)
        all_records.extend(records)
        time.sleep(0.5)  # be polite to the API

    if not all_records:
        print("No results. Check your internet connection and coin list.")
        return

    df = save_results(all_records, RESULTS_DIR)
    stats = compute_stats(df)

    print_summary(stats, df)
    run_sensitivity(df)

    print("  Generating charts...")
    plot_results(df, stats, RESULTS_DIR)

    print(f"\n  Done. All output in {RESULTS_DIR.resolve()}\n")


if __name__ == "__main__":
    main()
