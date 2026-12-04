"""
EdgeLens — Results Analyzer
=============================
Reads results/all_setups.csv and outputs:
  1. Per-coin Grade A setup count and hit rate
  2. Best performing coins by signal reliability
  3. Sector breakdown (where applicable)
  4. Recommended coin priority list for the live tool

Run from the same folder as your results/ directory:
    python3 edgelens_analyze.py
"""

import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("./results")
CSV_PATH    = RESULTS_DIR / "all_setups.csv"


# ─────────────────────────────────────────────
# SECTOR MAP
# ─────────────────────────────────────────────

SECTOR_MAP = {
    # L1
    "BTC": "L1", "ETH": "L1", "BNB": "L1", "SOL": "L1", "ADA": "L1",
    "AVAX": "L1", "DOT": "L1", "ATOM": "L1", "NEAR": "L1", "FTM": "L1",
    "ALGO": "L1", "EGLD": "L1", "FLOW": "L1", "CELO": "L1", "XTZ": "L1",
    "EOS": "L1", "VET": "L1", "IOTA": "L1", "QTUM": "L1", "ONE": "L1",
    "ZIL": "L1", "KAVA": "L1", "CFX": "L1", "MINA": "L1", "APT": "L1",
    "SUI": "L1", "SEI": "L1", "TIA": "L1", "ETC": "L1", "HBAR": "L1",
    # L2
    "MATIC": "L2", "ARB": "L2", "OP": "L2", "IMX": "L2", "STX": "L2",
    "SKL": "L2", "CELR": "L2", "STRK": "L2",
    # DeFi
    "UNI": "DeFi", "AAVE": "DeFi", "MKR": "DeFi", "CRV": "DeFi",
    "SNX": "DeFi", "COMP": "DeFi", "LDO": "DeFi", "DYDX": "DeFi",
    "GMX": "DeFi", "1INCH": "DeFi", "INJ": "DeFi", "LQTY": "DeFi",
    "RPL": "DeFi", "PENDLE": "DeFi", "BAL": "DeFi", "SUSHI": "DeFi",
    "ZRX": "DeFi", "ANKR": "DeFi",
    # AI / Data
    "FET": "AI", "RNDR": "AI", "GRT": "AI", "OCEAN": "AI", "AGIX": "AI",
    "API3": "AI", "BAND": "AI", "WLD": "AI", "PYTH": "AI",
    # Gaming
    "SAND": "Gaming", "MANA": "Gaming", "AXS": "Gaming", "GALA": "Gaming",
    "ENJ": "Gaming", "CHZ": "Gaming", "ALICE": "Gaming", "YGG": "Gaming",
    "BLUR": "Gaming",
    # Oracle
    "LINK": "Oracle", "TRB": "Oracle",
    # Payments
    "XRP": "Payments", "XLM": "Payments", "LTC": "Payments",
    "BCH": "Payments", "DASH": "Payments", "ZEC": "Payments", "XMR": "Payments",
    # Layer 0 / Interop
    "KSM": "Interop", "ROSE": "Interop",
    # Infrastructure
    "FIL": "Storage", "ENS": "Infra", "SSV": "Infra", "JTO": "Infra",
    # Meme
    "DOGE": "Meme", "SHIB": "Meme", "HOT": "Meme", "JASMY": "Meme",
    # Misc
    "BAT": "Misc", "ZEN": "Misc", "COTI": "Misc", "ACH": "Misc",
}


def load_data() -> pd.DataFrame:
    if not CSV_PATH.exists():
        print(f"ERROR: {CSV_PATH} not found.")
        print("Run edgelens_backtest_v5.py first to generate results.")
        exit(1)
    df = pd.read_csv(CSV_PATH, parse_dates=["detection_date"])
    df["sector"] = df["coin"].map(SECTOR_MAP).fillna("Other")
    return df


# ─────────────────────────────────────────────
# ANALYSIS FUNCTIONS
# ─────────────────────────────────────────────

def coin_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Per-coin summary: total setups, Grade A count, hit rates, EV."""
    rows = []
    for coin in sorted(df["coin"].unique()):
        c = df[df["coin"] == coin]
        a = c[c["grade"] == "A"]

        def hr(subset):
            if len(subset) == 0: return None
            return round(len(subset[subset["outcome"] == "breakout"]) / len(subset) * 100, 1)

        def ev(subset):
            if len(subset) == 0: return None
            wins   = subset[subset["outcome"] == "breakout"]["return_pct"]
            misses = subset[subset["outcome"] == "breakdown"]["return_pct"]
            hit    = len(wins) / len(subset)
            aw = wins.mean()   if len(wins)   > 0 else 0
            al = misses.mean() if len(misses) > 0 else 0
            return round(hit * aw + (1 - hit) * al, 2)

        rows.append({
            "coin":           coin,
            "sector":         SECTOR_MAP.get(coin, "Other"),
            "total_setups":   len(c),
            "grade_A":        len(a),
            "grade_B":        len(c[c["grade"] == "B"]),
            "grade_C":        len(c[c["grade"] == "C"]),
            "overall_hr":     hr(c),
            "grade_A_hr":     hr(a),
            "grade_A_ev":     ev(a),
            "avg_acc_days":   round(c["acc_days"].mean(), 1),
            "pct_flagged":    round(len(c[c["flags"] != ""]) / len(c) * 100, 1) if len(c) > 0 else 0,
        })

    return pd.DataFrame(rows).sort_values("grade_A", ascending=False)


def sector_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Sector-level hit rates and setup counts."""
    rows = []
    for sector in sorted(df["sector"].unique()):
        s  = df[df["sector"] == sector]
        a  = s[s["grade"] == "A"]
        wins = len(s[s["outcome"] == "breakout"])
        rows.append({
            "sector":       sector,
            "coins":        s["coin"].nunique(),
            "total_setups": len(s),
            "grade_A":      len(a),
            "overall_hr":   round(wins / len(s) * 100, 1) if len(s) > 0 else 0,
            "grade_A_hr":   round(
                len(a[a["outcome"] == "breakout"]) / len(a) * 100, 1
            ) if len(a) > 0 else None,
        })
    return pd.DataFrame(rows).sort_values("overall_hr", ascending=False)


def priority_list(coin_df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank coins for inclusion in the live tool.
    Priority score = Grade A setups × Grade A hit rate / 100
    Filters to coins with at least 1 Grade A setup and overall HR ≥ 55%.
    """
    qualified = coin_df[
        (coin_df["grade_A"] >= 1) &
        (coin_df["overall_hr"] >= 55)
    ].copy()

    qualified["priority_score"] = (
        qualified["grade_A"] * qualified["grade_A_hr"].fillna(0) / 100
    ).round(2)

    return qualified.sort_values("priority_score", ascending=False)


# ─────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────

def plot_coin_analysis(coin_df: pd.DataFrame, sector_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor("#0d0f14")
    for ax in axes:
        ax.set_facecolor("#111520")
        ax.tick_params(colors="#8896aa", labelsize=8)
        ax.spines[:].set_color("#1e2430")

    # ── Chart 1: Grade A hit rate per coin (top 15 by Grade A count) ──
    ax1 = axes[0]
    top = coin_df[coin_df["grade_A"] >= 2].head(15).copy()
    top = top.sort_values("grade_A_hr", ascending=True)
    colors = ["#1D9E75" if hr >= 70 else "#EF9F27" if hr >= 55 else "#E24B4A"
              for hr in top["grade_A_hr"].fillna(0)]
    bars = ax1.barh(top["coin"], top["grade_A_hr"].fillna(0),
                    color=colors, edgecolor="none", height=0.6)
    for bar, (_, row) in zip(bars, top.iterrows()):
        ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{row['grade_A_hr']}%  (n={int(row['grade_A'])})",
                 va="center", color="#e2e8f0", fontsize=8)
    ax1.axvline(67.8, color="#8896aa", linestyle=":", linewidth=0.8, alpha=0.6)
    ax1.set_xlim(0, 115)
    ax1.set_title("Grade A hit rate by coin  (≥2 setups)", color="#e2e8f0",
                  fontsize=11, pad=10)
    ax1.set_xlabel("Hit rate %", color="#8896aa", fontsize=9)

    # ── Chart 2: Sector hit rate ──
    ax2 = axes[1]
    sec = sector_df[sector_df["total_setups"] >= 5].sort_values("overall_hr", ascending=True)
    sec_colors = ["#1D9E75" if hr >= 70 else "#EF9F27" if hr >= 60 else "#E24B4A"
                  for hr in sec["overall_hr"]]
    bars2 = ax2.barh(sec["sector"], sec["overall_hr"],
                     color=sec_colors, edgecolor="none", height=0.5)
    for bar, (_, row) in zip(bars2, sec.iterrows()):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{row['overall_hr']}%  ({row['coins']} coins, {row['total_setups']} setups)",
                 va="center", color="#e2e8f0", fontsize=8)
    ax2.axvline(67.8, color="#8896aa", linestyle=":", linewidth=0.8, alpha=0.6)
    ax2.set_xlim(0, 115)
    ax2.set_title("Signal hit rate by sector", color="#e2e8f0", fontsize=11, pad=10)
    ax2.set_xlabel("Overall hit rate %", color="#8896aa", fontsize=9)

    fig.suptitle("EdgeLens — Coin & Sector Analysis", color="#e2e8f0",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = RESULTS_DIR / "coin_analysis.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor="#0d0f14", edgecolor="none")
    plt.close()
    print(f"  Charts saved → {path}")


# ─────────────────────────────────────────────
# PRINT FUNCTIONS
# ─────────────────────────────────────────────

def print_coin_table(coin_df: pd.DataFrame):
    line = "─" * 80
    print(f"\n{line}")
    print("  Per-Coin Breakdown — sorted by Grade A setup count")
    print(line)
    print(f"  {'Coin':<8} {'Sector':<10} {'Total':<7} {'A':<5} {'B':<5} {'C':<5} "
          f"{'Overall HR':<12} {'Grade A HR':<12} {'Grade A EV'}")
    print(f"  {line}")
    for _, row in coin_df.iterrows():
        a_hr = f"{row['grade_A_hr']}%" if row["grade_A_hr"] is not None else "—"
        a_ev = f"+{row['grade_A_ev']}%" if row["grade_A_ev"] and row["grade_A_ev"] >= 0 \
               else (f"{row['grade_A_ev']}%" if row["grade_A_ev"] is not None else "—")
        print(
            f"  {row['coin']:<8} {row['sector']:<10} {int(row['total_setups']):<7}"
            f"{int(row['grade_A']):<5} {int(row['grade_B']):<5} {int(row['grade_C']):<5}"
            f"{str(row['overall_hr']) + '%':<12} {a_hr:<12} {a_ev}"
        )
    print(line)


def print_sector_table(sector_df: pd.DataFrame):
    line = "─" * 68
    print(f"\n{line}")
    print("  Sector Breakdown")
    print(line)
    print(f"  {'Sector':<12} {'Coins':<8} {'Setups':<9} {'Grade A':<10} "
          f"{'Overall HR':<12} {'Grade A HR'}")
    print(f"  {line}")
    for _, row in sector_df.iterrows():
        a_hr = f"{row['grade_A_hr']}%" if row["grade_A_hr"] is not None else "—"
        print(
            f"  {row['sector']:<12} {int(row['coins']):<8} {int(row['total_setups']):<9}"
            f"{int(row['grade_A']):<10} {str(row['overall_hr']) + '%':<12} {a_hr}"
        )
    print(line)


def priority_list(coin_df: pd.DataFrame) -> tuple:
    """
    Split coins into three tiers based on Grade A EV and hit rate.
    Returns (featured_df, caution_df, avoid_df)
    """
    has_A = coin_df[coin_df["grade_A"] >= 1].copy()

    # Featured — positive EV, hit rate ≥ 50%
    featured = has_A[
        (has_A["overall_hr"] >= 55) &
        (has_A["grade_A_ev"].notna()) &
        (has_A["grade_A_ev"] > 0) &
        (has_A["grade_A_hr"].notna()) &
        (has_A["grade_A_hr"] >= 50)
    ].copy()
    featured["priority_score"] = (
        featured["grade_A"] * featured["grade_A_hr"].fillna(0) / 100
    ).round(2)
    featured = featured.sort_values("priority_score", ascending=False)

    # Caution — Grade A exists but EV ≤ 0 or hit rate < 50%
    caution = has_A[
        (has_A["grade_A_ev"].notna()) &
        ((has_A["grade_A_ev"] <= 0) | (has_A["grade_A_hr"].fillna(100) < 50))
    ].copy()

    # Avoid — confirmed negative EV worse than -3%
    avoid = has_A[
        (has_A["grade_A_ev"].notna()) &
        (has_A["grade_A_ev"] < -3)
    ].copy()

    return featured, caution, avoid


def print_priority_list(featured: pd.DataFrame, caution: pd.DataFrame, avoid: pd.DataFrame):
    line = "─" * 74
    print(f"\n{line}")
    print("  FEATURED TIER — reliable Grade A signals, positive EV")
    print(f"  (Grade A setups × hit rate · filtered to positive expected value)")
    print(line)
    print(f"  {'Rank':<6} {'Coin':<8} {'Sector':<10} {'A setups':<10} "
          f"{'A HR':<10} {'A EV':<12} {'Score'}")
    print(f"  {line}")
    for rank, (_, row) in enumerate(featured.head(20).iterrows(), 1):
        a_ev = f"+{row['grade_A_ev']}%"
        tier = "★★★" if rank <= 3 else "★★" if rank <= 8 else "★"
        print(
            f"  {rank:<6} {row['coin']:<8} {row['sector']:<10} "
            f"{int(row['grade_A']):<10} {str(row['grade_A_hr']) + '%':<10} "
            f"{a_ev:<12} {row['priority_score']:.2f}  {tier}"
        )
    print(line)
    top3 = featured.head(3)["coin"].tolist()
    print(f"\n  Core three (always-on): {', '.join(top3)}")

    if len(caution) > 0:
        print(f"\n{line}")
        print("  CAUTION TIER — Grade A setups exist but EV thin or negative")
        print("  Show in screener but don't feature. Add warning label.")
        print(line)
        print(f"  {'Coin':<8} {'Sector':<10} {'A setups':<10} {'A HR':<10} {'A EV'}")
        print(f"  {line}")
        for _, row in caution.iterrows():
            ev_str = f"{row['grade_A_ev']}%" if row["grade_A_ev"] is not None else "—"
            hr_str = f"{row['grade_A_hr']}%" if row["grade_A_hr"] is not None else "—"
            print(f"  {row['coin']:<8} {row['sector']:<10} {int(row['grade_A']):<10} "
                  f"{hr_str:<10} {ev_str}")

    if len(avoid) > 0:
        print(f"\n{line}")
        print("  AVOID TIER — Grade A signals historically lose money on these coins")
        print("  Do not show Grade A signals. Downgrade to C or suppress entirely.")
        print(line)
        print(f"  {'Coin':<8} {'Sector':<10} {'A setups':<10} {'A HR':<10} {'A EV'}")
        print(f"  {line}")
        for _, row in avoid.iterrows():
            print(f"  {row['coin']:<8} {row['sector']:<10} {int(row['grade_A']):<10} "
                  f"{row['grade_A_hr']}%{'':<7} {row['grade_A_ev']}%")
    print()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

def main():
    print("\n" + "═" * 68)
    print("  EdgeLens Results Analyzer v3")
    print("═" * 68)

    df = load_data()
    print(f"\n  Loaded {len(df)} setups from {CSV_PATH}")
    print(f"  Coins: {df['coin'].nunique()}  |  "
          f"Date range: {df['detection_date'].min().date()} → "
          f"{df['detection_date'].max().date()}\n")

    coin_df   = coin_breakdown(df)
    sector_df = sector_breakdown(df)
    featured, caution, avoid = priority_list(coin_df)

    print_coin_table(coin_df)
    print_sector_table(sector_df)
    print_priority_list(featured, caution, avoid)

    # Save outputs
    coin_df.to_csv(RESULTS_DIR / "coin_breakdown.csv", index=False)
    sector_df.to_csv(RESULTS_DIR / "sector_breakdown.csv", index=False)
    featured.to_csv(RESULTS_DIR / "featured_coins.csv", index=False)
    caution.to_csv(RESULTS_DIR / "caution_coins.csv", index=False)
    avoid.to_csv(RESULTS_DIR / "avoid_coins.csv", index=False)
    print(f"  CSVs saved to {RESULTS_DIR.resolve()}")

    print("  Generating charts...")
    plot_coin_analysis(coin_df, sector_df)
    print(f"\n  Done.\n")


if __name__ == "__main__":
    main()
