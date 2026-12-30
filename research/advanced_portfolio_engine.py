"""Repeatable portfolio simulation for ATR-stop research variants.

Uses the same execution/slot/cost model as portfolio_engine.py. The
market50 filter and each ATR horizon are reported separately. Results are
exploratory because the universe is today's available symbol set.
"""
from pathlib import Path
import pandas as pd
import portfolio_engine as base

ROOT = Path("research_output")
STRATEGIES = ["breakout_retest", "early_momentum", "trend_pullback", "breakout_volume", "trend_pullback_rsi50", "trend_pullback_rsi55", "trend_pullback_adx20", "trend_pullback_rsi50_adx20"]


def main():
    path = ROOT / "advanced_trades.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    trades = pd.read_csv(path)
    trades["signal_date"] = pd.to_datetime(trades["signal_date"], errors="coerce").dt.normalize()
    prices = base.load_prices()
    summaries, annual_rows = [], []

    for period, subset in [
        ("full_sample", trades),
        ("holdout_2024_onward", trades[trades["signal_date"] >= "2024-01-01"]),
    ]:
        for strategy in STRATEGIES:
            for market_filter in ("unfiltered", "market50"):
                variants = [(f"atr2_{h}d", None, h) for h in (10, 20, 30, 40, 60)]
                variants += [
                    (f"atr2_tp{tp}_{h}d", tp, h)
                    for tp in (3, 4, 5) for h in (10, 20, 30, 40, 60)
                ]
                for exit_rule, target_pct, horizon in variants:
                    selected = subset[
                        (subset["strategy"] == strategy)
                        & (subset["filter"] == market_filter)
                        & (subset["exit_rule"] == exit_rule)
                    ].copy()
                    if selected.empty:
                        continue
                    # Reuse the established portfolio engine without changing
                    # its execution assumptions; it expects the label "60d".
                    selected["exit_rule"] = "60d"
                    for slots in (3, 5):
                        summary, annual = base.simulate(selected, prices, strategy, slots)
                        if summary is None:
                            continue
                        summary.update({
                            "filter": market_filter,
                            "atr_stop": "2x_signal_ATR",
                            "profit_target_pct": target_pct,
                            "max_hold_sessions": horizon,
                            "period": period,
                        })
                        summaries.append(summary)
                        for row in annual:
                            row.update({
                                "filter": market_filter,
                                "atr_stop": "2x_signal_ATR",
                                "profit_target_pct": target_pct,
                                "max_hold_sessions": horizon,
                                "period": period,
                            })
                            annual_rows.append(row)

    pd.DataFrame(summaries).to_csv(ROOT / "advanced_portfolio_summary.csv", index=False)
    pd.DataFrame(annual_rows).to_csv(ROOT / "advanced_portfolio_annual.csv", index=False)
    missing = set(STRATEGIES) - set(pd.DataFrame(summaries).get("strategy", []))
    if missing:
        raise RuntimeError(f"Missing portfolio strategies: {sorted(missing)}")
    print(f"Advanced portfolio simulations completed: {len(summaries)}")
    if summaries:
        print(pd.DataFrame(summaries).query("period == 'holdout_2024_onward'").sort_values("cagr", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
