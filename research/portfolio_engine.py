import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("research_output")
INITIAL_CAPITAL = 100_000.0
COST = 0.005
EXIT_RULE = "60d"
STRATEGIES = [
    "breakout_retest",
    "early_momentum",
    "trend_pullback",
    "breakout_volume",
]


def load_prices():
    prices = {}
    for path in glob.glob(str(ROOT / "*_daily_history.csv")):
        symbol = Path(path).name.replace("_daily_history.csv", "")
        df = pd.read_csv(path)
        df.columns = df.columns.str.lower()
        if not {"date", "close"}.issubset(df.columns):
            continue
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df.dropna(subset=["date", "close"]).sort_values("date")
        df = df.drop_duplicates("date", keep="last")
        # Keep only positive closes. The entry engine separately excludes symbols
        # with invalid OHLC rows, so this is a defensive check for marking positions.
        df = df[df["close"] > 0]
        if len(df) < 64:
            continue
        if "open" not in df.columns:
            continue
        df["open"] = pd.to_numeric(df["open"], errors="coerce")
        df = df.dropna(subset=["open"])
        df = df[df["open"] > 0]
        indexed = df.set_index("date")
        close = indexed["close"]
        momentum = close / close.shift(63) - 1.0
        prices[symbol] = {
            "close": close,
            "open": indexed["open"],
            "momentum": momentum,
        }
    return prices


def simulate(trades, prices, strategy, slots):
    candidates = trades[
        (trades["strategy"] == strategy)
        & (trades["exit_rule"] == EXIT_RULE)
    ].copy()
    if candidates.empty:
        return None, []

    candidates["rank_63d"] = [
        prices[symbol]["momentum"].get(pd.Timestamp(signal_date), np.nan)
        for symbol, signal_date in zip(candidates["symbol"], candidates["signal_date"])
    ]
    candidates = candidates.dropna(subset=["rank_63d"])
    if candidates.empty:
        return None, []
    candidates["entry_date"] = pd.to_datetime(candidates["entry_date"], errors="coerce").dt.normalize()
    candidates["entry_price"] = [
        prices[symbol]["open"].get(pd.Timestamp(entry_date), np.nan)
        for symbol, entry_date in zip(candidates["symbol"], candidates["entry_date"])
    ]
    candidates = candidates.dropna(subset=["entry_price"])
    if candidates.empty:
        return None, []
    candidates["exit_date"] = pd.to_datetime(candidates["exit_date"], errors="coerce").dt.normalize()
    candidates["signal_date"] = pd.to_datetime(candidates["signal_date"], errors="coerce").dt.normalize()
    candidates = candidates.sort_values(["entry_date", "rank_63d"], ascending=[True, False])

    events = {
        day: group.to_dict("records")
        for day, group in candidates.groupby("entry_date", sort=True)
    }
    first_entry = candidates["entry_date"].min()
    last_exit = candidates["exit_date"].max()
    calendar = sorted(
        set(
            day
            for symbol_data in prices.values()
            for day in symbol_data["close"].index
            if first_entry <= day <= last_exit
        )
    )
    if not calendar:
        return None, []

    stake = INITIAL_CAPITAL / slots
    cash = INITIAL_CAPITAL
    positions = []
    equity_rows = []
    completed_returns = []

    for day in calendar:
        # Fill at today's open. Positions scheduled to exit at today's close
        # still occupy their slots; exit proceeds cannot be reused today.
        for candidate in events.get(day, []):
            if len(positions) >= slots or cash < stake:
                break
            symbol = candidate["symbol"]
            if any(position["symbol"] == symbol for position in positions):
                continue
            positions.append({
                "symbol": symbol,
                "entry_date": day,
                "exit_date": candidate["exit_date"],
                "entry_price": float(candidate["entry_price"]),
                "net_return": float(candidate["net_return"]),
                "stake": stake,
            })
            cash -= stake

        # Exit at the close on the recorded exit date. Net trade return includes
        # the full round-trip cost assumption used by swing_engine.py.
        for position in positions[:]:
            if position["exit_date"] == day:
                cash += position["stake"] * (1.0 + position["net_return"])
                completed_returns.append(position["net_return"])
                positions.remove(position)

        # Mark remaining positions to close, reserving the full assumed round-trip
        # cost so drawdown is not understated by ignoring expected exit costs.
        equity = cash
        for position in positions:
            close_series = prices[position["symbol"]]["close"]
            available = close_series.loc[:day]
            if available.empty:
                mark = position["entry_price"]
            else:
                mark = float(available.iloc[-1])
            equity += position["stake"] * (
                mark / position["entry_price"] - COST
            )
        equity_rows.append((day, equity))

    # If any trade remains open at the end of the data, mark it to the last close.
    final_equity = cash
    for position in positions:
        close_series = prices[position["symbol"]]["close"]
        available = close_series.loc[:calendar[-1]]
        mark = float(available.iloc[-1]) if not available.empty else position["entry_price"]
        final_equity += position["stake"] * (
            mark / position["entry_price"] - COST
        )

    curve = pd.Series(
        [value for _, value in equity_rows],
        index=pd.to_datetime([day for day, _ in equity_rows]),
        name="equity",
    )
    curve = curve[~curve.index.duplicated(keep="last")]
    peak = curve.cummax()
    max_drawdown = float((curve / peak - 1.0).min())
    elapsed_years = max(
        (curve.index[-1] - curve.index[0]).days / 365.25,
        1 / 365.25,
    )
    cagr = (final_equity / INITIAL_CAPITAL) ** (1.0 / elapsed_years) - 1.0
    summary = {
        "strategy": strategy,
        "exit_rule": EXIT_RULE,
        "max_positions": slots,
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": final_equity,
        "total_return": final_equity / INITIAL_CAPITAL - 1.0,
        "cagr": cagr,
        "max_drawdown": max_drawdown,
        "closed_trades": len(completed_returns),
        "win_rate": float(np.mean(np.array(completed_returns) > 0))
        if completed_returns else np.nan,
        "ranking": "63-session price momentum at signal close",
        "cost_assumption": COST,
    }
    annual = (
        curve.resample("YE").last().pct_change()
        .rename("annual_return")
        .reset_index()
        .rename(columns={"index": "year_end"})
    )
    if not annual.empty:
        annual.loc[0, "annual_return"] = (
            curve.resample("YE").last().iloc[0] / INITIAL_CAPITAL - 1.0
        )
    annual["strategy"] = strategy
    annual["max_positions"] = slots
    return summary, annual.to_dict("records")


def main():
    trades_path = ROOT / "trades.csv"
    if not trades_path.exists():
        raise FileNotFoundError(f"Missing {trades_path}")
    trades = pd.read_csv(trades_path)
    required = {
        "symbol", "strategy", "exit_rule", "signal_date",
        "entry_date", "exit_date", "net_return",
    }
    missing = required - set(trades.columns)
    if missing:
        raise ValueError(f"trades.csv missing columns: {sorted(missing)}")

    prices = load_prices()
    summaries = []
    annual_rows = []
    for strategy in STRATEGIES:
        for slots in (3, 5):
            summary, annual = simulate(trades, prices, strategy, slots)
            if summary:
                summaries.append(summary)
                annual_rows.extend(annual)

    pd.DataFrame(summaries).to_csv(ROOT / "portfolio_summary.csv", index=False)
    pd.DataFrame(annual_rows).to_csv(ROOT / "portfolio_annual.csv", index=False)
    print(f"Portfolio simulations completed: {len(summaries)}")
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
