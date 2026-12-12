from pathlib import Path
from datetime import datetime, timezone
import json
import traceback

import numpy as np
import pandas as pd

from breakout_engine import backtest_symbol, summarize_results

INPUT_DIR = Path("historical_data_audit_results")
OUTPUT_DIR = Path("breakout_research_results/full_200")
EXPECTED_STOCKS = 200
REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def profit_factor(values):
    values = pd.to_numeric(values, errors="coerce").dropna()
    gains = values[values > 0].sum()
    losses = abs(values[values < 0].sum())
    return round(float(gains / losses), 3) if losses > 0 else np.nan


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(INPUT_DIR.rglob("*_daily_history.csv"))
    symbols = [p.name.replace("_daily_history.csv", "").upper() for p in files]

    if len(files) != EXPECTED_STOCKS or len(set(symbols)) != EXPECTED_STOCKS:
        raise RuntimeError(
            f"Expected exactly {EXPECTED_STOCKS} unique daily-history files; "
            f"found {len(files)} files and {len(set(symbols))} unique symbols. "
            "Run Historical Data Audit first; refusing to publish a partial scan."
        )

    trades = []
    quality = []
    failures = []
    no_signal = []

    print(f"Starting full-universe breakout research: {len(files)} stocks", flush=True)

    for number, path in enumerate(files, start=1):
        symbol = path.name.replace("_daily_history.csv", "").upper()
        try:
            raw = pd.read_csv(path)
            missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
            if missing:
                raise ValueError(f"Missing columns: {missing}")

            raw_count = len(raw)
            stock_trades = backtest_symbol(symbol, raw)
            trades.extend(stock_trades)

            quality.append({
                "Symbol": symbol,
                "Status": "PASS",
                "Raw Candles": raw_count,
                "Trades Generated": len(stock_trades),
                "First Date": pd.to_datetime(raw["Date"], errors="coerce").min(),
                "Last Date": pd.to_datetime(raw["Date"], errors="coerce").max(),
                "Error": ""
            })
            if not stock_trades:
                no_signal.append({"Symbol": symbol, "Reason": "No qualifying breakout signals"})
            print(f"[{number}/{len(files)}] {symbol}: {raw_count} candles, {len(stock_trades)} trades", flush=True)

        except Exception as exc:
            failures.append({"Symbol": symbol, "Error": str(exc), "Traceback": traceback.format_exc()})
            quality.append({
                "Symbol": symbol,
                "Status": "FAIL",
                "Raw Candles": 0,
                "Trades Generated": 0,
                "First Date": "",
                "Last Date": "",
                "Error": str(exc)
            })
            print(f"[{number}/{len(files)}] {symbol}: ERROR - {exc}", flush=True)

    trades_df = pd.DataFrame(trades)
    quality_df = pd.DataFrame(quality)

    quality_df.to_csv(OUTPUT_DIR / "data_quality.csv", index=False)
    pd.DataFrame(failures).to_csv(OUTPUT_DIR / "stock_errors.csv", index=False)
    pd.DataFrame(no_signal).to_csv(OUTPUT_DIR / "stocks_without_signals.csv", index=False)

    if not trades_df.empty:
        trades_df.to_csv(OUTPUT_DIR / "all_trades.csv", index=False)
        summarize_results(trades_df).to_csv(OUTPUT_DIR / "overall_summary.csv", index=False)

        per_stock = trades_df.groupby("Symbol").agg(
            Trades=("Net R", "size"),
            Win_Rate_Pct=("Net R", lambda x: round((x > 0).mean() * 100, 2)),
            Average_Net_R=("Net R", "mean"),
            Median_Net_R=("Net R", "median"),
            Total_Net_R=("Net R", "sum"),
            Average_Net_Return_Pct=("Net Return %", "mean"),
            Average_MFE_R=("MFE R", "mean"),
            Average_MAE_R=("MAE R", "mean"),
            Average_Holding_Sessions=("Holding Sessions", "mean")
        ).reset_index()
        per_stock = per_stock.merge(
            trades_df.groupby("Symbol")["Net R"].apply(profit_factor).rename("Profit_Factor"),
            on="Symbol", how="left"
        ).sort_values("Total_Net_R", ascending=False)
        per_stock.to_csv(OUTPUT_DIR / "per_stock_performance.csv", index=False)

        dated = trades_df.copy()
        dated["Exit_Year"] = pd.to_datetime(dated["Exit Date"], errors="coerce").dt.year
        dated.groupby("Exit_Year").agg(
            Trades=("Net R", "size"),
            Win_Rate_Pct=("Net R", lambda x: round((x > 0).mean() * 100, 2)),
            Average_Net_R=("Net R", "mean"),
            Total_Net_R=("Net R", "sum"),
            Profit_Factor=("Net R", profit_factor)
        ).reset_index().to_csv(OUTPUT_DIR / "yearly_performance.csv", index=False)

        trades_df.groupby("Exit Reason").agg(
            Trades=("Net R", "size"),
            Win_Rate_Pct=("Net R", lambda x: round((x > 0).mean() * 100, 2)),
            Average_Net_R=("Net R", "mean"),
            Total_Net_R=("Net R", "sum"),
            Profit_Factor=("Net R", profit_factor)
        ).reset_index().to_csv(OUTPUT_DIR / "exit_reason_analysis.csv", index=False)

        trades_df.groupby("Holding Sessions").agg(
            Trades=("Net R", "size"),
            Average_Net_R=("Net R", "mean"),
            Total_Net_R=("Net R", "sum")
        ).reset_index().to_csv(OUTPUT_DIR / "holding_period_analysis.csv", index=False)

        trades_df.sort_values("Net R", ascending=False).head(50).to_csv(
            OUTPUT_DIR / "top_50_winning_trades.csv", index=False
        )
        trades_df.sort_values("Net R", ascending=True).head(50).to_csv(
            OUTPUT_DIR / "top_50_losing_trades.csv", index=False
        )

        total_r = float(trades_df["Net R"].sum())
        top5_r = float(trades_df.nlargest(5, "Net R")["Net R"].sum())
        pd.DataFrame([{
            "Total Trades": len(trades_df),
            "Total Net R": round(total_r, 3),
            "Top 5 Trade Net R": round(top5_r, 3),
            "Top 5 Share of Total Net R Pct": round(top5_r / total_r * 100, 2) if total_r > 0 else np.nan,
            "Stocks With Trades": trades_df["Symbol"].nunique(),
            "Stocks Scanned": len(files),
            "Stocks Passed": int((quality_df["Status"] == "PASS").sum()),
            "Stocks Failed": int((quality_df["Status"] == "FAIL").sum())
        }]).to_csv(OUTPUT_DIR / "portfolio_concentration.csv", index=False)
    else:
        pd.DataFrame().to_csv(OUTPUT_DIR / "all_trades.csv", index=False)
        pd.DataFrame().to_csv(OUTPUT_DIR / "overall_summary.csv", index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "universe_expected": EXPECTED_STOCKS,
        "stocks_found": len(files),
        "stocks_processed": len(quality_df),
        "stocks_passed": int((quality_df["Status"] == "PASS").sum()),
        "stocks_failed": int((quality_df["Status"] == "FAIL").sum()),
        "trades_generated": len(trades_df),
        "configuration": {
            "breakout_lookback_sessions": 55,
            "volume_threshold": 2.5,
            "trend_filter": "EMA50",
            "exit_method": "EMA50_TRAIL",
            "maximum_holding_sessions": 250,
            "initial_stop_atr": 1.5,
            "round_trip_cost_pct": 0.1,
            "entry": "Next session open after completed-day breakout signal"
        },
        "output_directory": str(OUTPUT_DIR)
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("\n========== FULL 200-STOCK RESEARCH COMPLETE ==========", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    if failures:
        print(f"WARNING: {len(failures)} stocks failed; inspect stock_errors.csv", flush=True)
    if len(quality_df) != EXPECTED_STOCKS:
        raise RuntimeError("Not all 200 stocks were accounted for.")


if __name__ == "__main__":
    main()
