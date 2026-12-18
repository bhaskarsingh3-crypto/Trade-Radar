"""Second-stage robustness checks for Swing Edge V1 event outcomes.

Reads the first-stage event_outcomes.csv. It reports calendar-year results and
a conservative per-symbol/per-signal non-overlap subset. This is still an
event-study filter, not a portfolio-level capital allocation simulation.
"""
from pathlib import Path
import pandas as pd

ROOT = Path("swing_edge_results")
SOURCE = ROOT / "event_outcomes.csv"


def metrics(group):
    r = pd.to_numeric(group["Net Return %"], errors="coerce").dropna()
    gains = r[r > 0].sum()
    losses = -r[r < 0].sum()
    return pd.Series({
        "Trades": len(r),
        "Win Rate %": round((r > 0).mean() * 100, 2) if len(r) else 0,
        "Average Net %": round(r.mean(), 3) if len(r) else 0,
        "Median Net %": round(r.median(), 3) if len(r) else 0,
        "Profit Factor": round(gains / losses, 3) if losses else float("inf"),
    })


def select_non_overlapping(group):
    """Greedy earliest-entry selection; next entry must be after prior exit."""
    group = group.sort_values(["Entry Date", "Exit Date"])
    chosen = []
    last_exit = pd.Timestamp.min
    for idx, row in group.iterrows():
        if row["Entry Date"] > last_exit:
            chosen.append(idx)
            last_exit = row["Exit Date"]
    return group.loc[chosen]


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing {SOURCE}; run swing_edge_backtest.py first")
    df = pd.read_csv(SOURCE, parse_dates=["Entry Date", "Exit Date"])
    df["Year"] = df["Entry Date"].dt.year

    annual = (df.groupby(["Method", "Horizon Sessions", "Year"])
              .apply(metrics, include_groups=False).reset_index())
    annual.to_csv(ROOT / "annual_summary.csv", index=False)

    selected = []
    for _, group in df.groupby(["Method", "Horizon Sessions", "Symbol"], sort=False):
        selected.append(select_non_overlapping(group))
    non_overlap = pd.concat(selected, ignore_index=True) if selected else df.iloc[0:0]
    overall = (non_overlap.groupby(["Method", "Horizon Sessions"])
               .apply(metrics, include_groups=False).reset_index())
    overall.to_csv(ROOT / "nonoverlap_summary.csv", index=False)

    non_overlap["Year"] = non_overlap["Entry Date"].dt.year
    annual_non_overlap = (non_overlap.groupby(["Method", "Horizon Sessions", "Year"])
                          .apply(metrics, include_groups=False).reset_index())
    annual_non_overlap.to_csv(ROOT / "annual_nonoverlap_summary.csv", index=False)

    print("=== NON-OVERLAPPING EVENT SUMMARY ===")
    print(overall.to_string(index=False))
    print("\n=== ANNUAL NON-OVERLAPPING RESULTS ===")
    print(annual_non_overlap.to_string(index=False))
    print(f"Selected {len(non_overlap)} of {len(df)} event rows.")
    print("Note: non-overlap is enforced within each symbol/method/horizon only;")
    print("different symbols can still overlap and there is no portfolio sizing/capital cap.")


if __name__ == "__main__":
    main()
