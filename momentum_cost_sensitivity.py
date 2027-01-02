"""Transaction-cost sensitivity for monthly, weekly and hybrid momentum research."""
import argparse
from pathlib import Path
import pandas as pd
from momentum_ranking_comparison import run as run_monthly
from momentum_weekly_comparison import backtest_weekly


def metrics(name, equity, trades, cost):
    e = equity.sort_values("date").equity.astype(float)
    years = (pd.to_datetime(equity.date.iloc[-1]) - pd.to_datetime(equity.date.iloc[0])).days / 365.25
    if years <= 0 or len(e) < 2:
        raise ValueError("Insufficient simulation period")
    returns = trades["return"].astype(float) if not trades.empty else pd.Series(dtype=float)
    wins = returns[returns > 0].sum()
    losses = -returns[returns < 0].sum()
    return {
        "strategy": name,
        "round_trip_cost": cost,
        "cagr": (e.iloc[-1] / e.iloc[0]) ** (1 / years) - 1,
        "max_drawdown": (e / e.cummax() - 1).min(),
        "closed_trades": int(len(returns)),
        "win_rate": float((returns > 0).mean()) if len(returns) else float("nan"),
        "profit_factor": float(wins / losses) if losses > 0 else float("nan"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--output", default="momentum_cost_sensitivity")
    a = p.parse_args()
    raw = pd.read_csv(a.input)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cost in (0.0025, 0.005, 0.01):
        monthly_eq, monthly_tr, _, _ = run_monthly(raw, cost)
        for name, g in monthly_eq.groupby("strategy"):
            t = monthly_tr[monthly_tr.strategy == name]
            rows.append(metrics("monthly_" + name, g, t, cost))
        for label, hybrid in (("weekly", False), ("hybrid", True)):
            eq, tr, _ = backtest_weekly(raw, cost=cost, hybrid=hybrid)
            rows.append(metrics(label, eq, tr, cost))
    result = pd.DataFrame(rows)
    result.to_csv(out / "cost_sensitivity.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
