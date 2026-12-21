"""Research-only A/B test: monthly vs monthly+weekly momentum leadership."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from momentum_entry_backtest import (
    prepare, trigger, simulate, summary, METHODS, DAYS, DELAY, TOP_N,
    COST_PCT, connect_zerodha, get_historical_data, get_instrument_token,
    get_nifty200_stocks,
)

OUT = Path("monthly_weekly_momentum_results")
EXIT_MODELS = ("EMA20_2CLOSE", "SMA50_2CLOSE", "RSI14_BELOW_50_2CLOSE", "EMA20_OR_RSI50", "SUPERTREND_10_2")


def cross_sectional_rank(rows, key, score_cols, weights):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {}
    for col in score_cols:
        sd = frame[col].std(ddof=0)
        frame[col + "_z"] = 0.0 if not np.isfinite(sd) or sd == 0 else (frame[col] - frame[col].mean()) / sd
    frame["score"] = sum(w * frame[c + "_z"] for c, w in zip(score_cols, weights))
    frame = frame.sort_values(["score", "r12"], ascending=False).head(TOP_N)
    return {r.symbol: {"rank": n, "r6": r.r6, "r12": r.r12}
            for n, r in enumerate(frame.itertuples(), 1)}


def build_monthly(data):
    grouped = {}
    for sym, d in data.items():
        x = d.copy()
        x["period"] = x.date.dt.to_period("M")
        monthly = x.groupby("period").close.last()
        for p in monthly.index:
            if p - 6 not in monthly.index or p - 12 not in monthly.index:
                continue
            end = x[x.period == p]
            date, px = end.date.iloc[-1], float(end.close.iloc[-1])
            p6, p12 = float(monthly.loc[p-6]), float(monthly.loc[p-12])
            hist = x[x.date <= date].close.astype(float)
            lr = np.log(hist / hist.shift()).dropna().tail(252)
            if len(lr) < 252 or min(px, p6, p12) <= 0:
                continue
            vol = float(lr.std(ddof=1) * np.sqrt(252))
            if not np.isfinite(vol) or vol <= 0:
                continue
            r6, r12 = px / p6 - 1, px / p12 - 1
            grouped.setdefault(date, []).append({"symbol": sym, "r6": r6, "r12": r12,
                "a6": r6 / vol, "a12": r12 / vol})
    out = {}
    for date, rows in grouped.items():
        out[date] = cross_sectional_rank(rows, date, ("a6", "a12"), (.5, .5))
    return out


def build_weekly(data):
    grouped = {}
    for sym, d in data.items():
        x = d.copy()
        x["week"] = x.date.dt.to_period("W-FRI")
        for period, g in x.groupby("week"):
            date = g.date.iloc[-1]
            # Use completed Friday observations only; no future bars.
            hist = x[x.date <= date]
            if len(hist) < 253:
                continue
            px = float(hist.close.iloc[-1])
            p4, p12 = float(hist.close.iloc[-21]), float(hist.close.iloc[-61])
            lr = np.log(hist.close.astype(float) / hist.close.astype(float).shift()).dropna().tail(252)
            vol = float(lr.std(ddof=1) * np.sqrt(252)) if len(lr) >= 252 else np.nan
            if min(px, p4, p12) <= 0 or not np.isfinite(vol) or vol <= 0:
                continue
            r6, r12 = px / p4 - 1, px / p12 - 1
            grouped.setdefault(date, []).append({"symbol": sym, "r6": r6, "r12": r12,
                "a6": r6 / vol, "a12": r12 / vol})
    out = {}
    for date, rows in grouped.items():
        out[date] = cross_sectional_rank(rows, date, ("a6", "a12"), (.5, .5))
    return out


def latest_before(snapshots, date):
    dates = [d for d in snapshots if d < date]
    return snapshots[max(dates)] if dates else {}


def combined_rank(monthly, weekly):
    # Blend percentile ranks; monthly-only universe is retained, so weekly data cannot add
    # names that lack the 12-month history required by the baseline.
    names = set(monthly) & set(weekly)
    rows = []
    for sym in names:
        mr, wr = monthly[sym]["rank"], weekly[sym]["rank"]
        rows.append((sym, .5 * (1 - (mr - 1) / max(TOP_N - 1, 1)) +
                          .5 * (1 - (wr - 1) / max(TOP_N - 1, 1)),
                     monthly[sym]["r6"], monthly[sym]["r12"]))
    rows.sort(key=lambda x: x[1], reverse=True)
    return {sym: {"rank": i, "r6": r6, "r12": r12}
            for i, (sym, _, r6, r12) in enumerate(rows[:TOP_N], 1)}


def main():
    OUT.mkdir(exist_ok=True)
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha connection failed; verify GitHub Actions secrets.")
    symbols = list(get_nifty200_stocks())
    nfo = pd.DataFrame(kite.instruments("NFO"))
    eligible = set(nfo.loc[nfo.instrument_type.astype(str).str.upper().eq("FUT"), "name"].astype(str).str.upper())
    trade_symbols = {s for s in symbols if s.upper() in eligible}
    data, errors = {}, []
    for n, sym in enumerate(symbols, 1):
        try:
            token = get_instrument_token(kite, sym)
            d = prepare(get_historical_data(kite, token, interval="day", days=DAYS, symbol=sym) if token else [])
            if d.empty:
                errors.append({"Symbol": sym, "Error": "Missing token or insufficient history"})
            else:
                data[sym] = d
        except Exception as exc:
            errors.append({"Symbol": sym, "Error": str(exc)})
        print(f"Downloaded {n}/{len(symbols)}: {sym}")
        if n < len(symbols):
            time.sleep(DELAY)

    monthly = build_monthly(data)
    weekly = build_weekly(data)
    trades, rank_rows = [], []
    for sym, d in data.items():
        if sym not in trade_symbols:
            continue
        last_exit = {(system, method, ex): -1 for system in ("MONTHLY", "MONTHLY_WEEKLY")
                     for method in METHODS for ex in EXIT_MODELS}
        for i in range(250, len(d) - 1):
            date = pd.Timestamp(d.iloc[i].date)
            mdates = [x for x in monthly if x < date]
            if not mdates:
                continue
            mleaders = monthly[max(mdates)]
            wleaders = latest_before(weekly, date)
            leader = mleaders.get(sym)
            if not leader or leader["r6"] <= 0 or leader["r12"] <= 0:
                continue
            combined = combined_rank(mleaders, wleaders)
            systems = {"MONTHLY": leader, "MONTHLY_WEEKLY": combined.get(sym)}
            for system, selected in systems.items():
                if not selected:
                    continue
                rank_rows.append({"Date": date, "Symbol": sym, "System": system, "Rank": selected["rank"]})
                for method in METHODS:
                    if not trigger(method, d.iloc[i], d.iloc[i-1].rsi14):
                        continue
                    for exit_model in EXIT_MODELS:
                        key = (system, method, exit_model)
                        if i <= last_exit[key]:
                            continue
                        trade = simulate(sym, method, exit_model, d, i, selected)
                        if trade:
                            trade["System"] = system
                            trades.append(trade)
                            last_exit[key] = int(d.index[d.date == trade["Exit Date"]][0])

    td = pd.DataFrame(trades)
    if not td.empty:
        td["Signal Year"] = pd.to_datetime(td["Signal Date"]).dt.year
        summary(td, ["System", "Method", "Exit Model"]).to_csv(OUT / "summary.csv", index=False)
        summary(td, ["System", "Method", "Exit Model", "Signal Year"]).to_csv(OUT / "yearly_summary.csv", index=False)
        td.to_csv(OUT / "trades.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(OUT / "rank_history.csv", index=False)
    pd.DataFrame(errors).to_csv(OUT / "data_errors.csv", index=False)
    (OUT / "methodology.txt").write_text(
        "A/B research only. Same Nifty 200 universe, current F&O eligibility, daily entry triggers, stop/target/exit models and estimated 0.25% costs for both systems. "
        "Monthly baseline uses prior completed month-end 6M/12M risk-adjusted returns. Monthly+weekly blends monthly and most recent completed weekly cross-sectional rank 50/50. "
        "Weekly score uses 4-week and 12-week returns divided by annualised one-year daily volatility. Weekly snapshots are only available from the next trading day after the completed Friday. "
        "Only stocks in the monthly top 30 and weekly top 30 intersection are eligible for the blended system. Entries next session open; existing research simulator uses 2 ATR initial stop, 50% exit at +2R and the same runner exit models. "
        "Current constituents and current F&O eligibility applied historically cause survivorship/constituent bias. No historical constituent reconstruction, portfolio concurrency, taxes, market impact or liquidity modelling. "
        "Results are exploratory and not proof of future performance.\n", encoding="utf-8")
    print(summary(td, ["System", "Method", "Exit Model"]).to_string(index=False) if not td.empty else "No trades generated")
    print(f"Results: {OUT.resolve()}")


if __name__ == "__main__":
    main()
