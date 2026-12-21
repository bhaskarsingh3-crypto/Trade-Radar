"""Research-only A/B test: monthly leaders vs full-universe monthly+weekly blend.

Also evaluates weekly rank deterioration as a forward-return warning signal.
No production dashboard code is imported or changed.
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from momentum_entry_backtest import (
    prepare, trigger, simulate, summary, METHODS, DAYS, DELAY, TOP_N,
    connect_zerodha, get_historical_data, get_instrument_token,
    get_nifty200_stocks,
)

OUT = Path("monthly_weekly_momentum_results")
EXIT_MODELS = ("EMA20_2CLOSE", "SMA50_2CLOSE", "RSI14_BELOW_50_2CLOSE", "EMA20_OR_RSI50", "SUPERTREND_10_2")


def rank_all(rows, score_cols, weights):
    """Rank every eligible symbol, not just the top 30."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {}
    for col in score_cols:
        sd = frame[col].std(ddof=0)
        frame[col + "_z"] = 0.0 if not np.isfinite(sd) or sd == 0 else (frame[col] - frame[col].mean()) / sd
    frame["score"] = sum(w * frame[c + "_z"] for c, w in zip(score_cols, weights))
    frame = frame.sort_values(["score", "r12"], ascending=False)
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
    return {date: rank_all(rows, ("a6", "a12"), (.5, .5)) for date, rows in grouped.items()}


def build_weekly(data):
    grouped = {}
    for sym, d in data.items():
        x = d.copy()
        x["week"] = x.date.dt.to_period("W-FRI")
        for _, g in x.groupby("week"):
            date = g.date.iloc[-1]
            hist = x[x.date <= date]
            if len(hist) < 253:
                continue
            closes = hist.close.astype(float)
            px, p4, p12 = float(closes.iloc[-1]), float(closes.iloc[-21]), float(closes.iloc[-61])
            lr = np.log(closes / closes.shift()).dropna().tail(252)
            vol = float(lr.std(ddof=1) * np.sqrt(252)) if len(lr) >= 252 else np.nan
            if min(px, p4, p12) <= 0 or not np.isfinite(vol) or vol <= 0:
                continue
            r4, r12 = px / p4 - 1, px / p12 - 1
            grouped.setdefault(date, []).append({"symbol": sym, "r6": r4, "r12": r12,
                "a6": r4 / vol, "a12": r12 / vol})
    return {date: rank_all(rows, ("a6", "a12"), (.5, .5)) for date, rows in grouped.items()}


def latest_before(snapshots, date):
    dates = [d for d in snapshots if d < date]
    return snapshots[max(dates)] if dates else {}


def combined_rank(monthly, weekly):
    """50/50 percentile blend over the full common eligible universe."""
    names = set(monthly) & set(weekly)
    if not names:
        return {}
    mmax = max(monthly[s]["rank"] for s in names)
    wmax = max(weekly[s]["rank"] for s in names)
    rows = []
    for sym in names:
        mr, wr = monthly[sym]["rank"], weekly[sym]["rank"]
        m_pct = 1.0 - (mr - 1) / max(mmax - 1, 1)
        w_pct = 1.0 - (wr - 1) / max(wmax - 1, 1)
        rows.append((sym, .5 * m_pct + .5 * w_pct, monthly[sym]["r6"], monthly[sym]["r12"]))
    rows.sort(key=lambda x: (x[1], x[3]), reverse=True)
    return {sym: {"rank": i, "r6": r6, "r12": r12}
            for i, (sym, _, r6, r12) in enumerate(rows, 1)}


def weekly_warning_study(data, weekly):
    """Measure forward outcomes after rank deterioration; signal is known at snapshot close."""
    rows = []
    dates = sorted(weekly)
    previous = {}
    previous2 = {}
    for snap_date in dates:
        ranks = weekly[snap_date]
        for sym, current in ranks.items():
            prior = previous.get(sym)
            prior2 = previous2.get(sym)
            current_rank = current["rank"]
            two_week_out = (prior is not None and prior2 is not None
                            and prior > TOP_N and current_rank > TOP_N
                            and prior2 <= TOP_N)
            previous2[sym] = prior
            previous[sym] = current_rank
            if prior is None:
                continue
            drop = current_rank - prior
            crossed_out = prior <= TOP_N and current_rank > TOP_N
            if drop < 15 and not crossed_out and not two_week_out:
                continue
            d = data.get(sym)
            if d is None:
                continue
            idxs = np.flatnonzero(pd.to_datetime(d.date).to_numpy() == np.datetime64(pd.Timestamp(snap_date)))
            if not len(idxs):
                continue
            i = int(idxs[-1])
            entry_i = i + 1
            if entry_i >= len(d):
                continue
            entry = float(d.iloc[entry_i].open)
            if not np.isfinite(entry) or entry <= 0:
                continue
            for horizon, label in ((5, "1W"), (10, "2W"), (20, "4W")):
                end = entry_i + horizon - 1
                if end >= len(d):
                    continue
                future = d.iloc[entry_i:end+1]
                rows.append({
                    "Symbol": sym, "Snapshot Date": snap_date, "Prior Weekly Rank": prior,
                    "Current Weekly Rank": current["rank"], "Rank Deterioration": drop,
                    "Exited Top 30": crossed_out,
                    "Two Consecutive Weeks Outside Top 30": two_week_out,
                    "Horizon": label,
                    "Forward Return %": (float(d.iloc[end].close) / entry - 1) * 100,
                    "Forward Max Upside %": (float(future.high.max()) / entry - 1) * 100,
                    "Forward Max Drawdown %": (float(future.low.min()) / entry - 1) * 100,
                })
    return pd.DataFrame(rows)



def monthly_cohort_weekly_review_study(data, monthly, weekly):
    """Event study: weekly rank deterioration among the prior completed month's positive-return top 30."""
    rows = []
    previous_ranks = {}
    previous_warning_streak = {}
    for snap_date in sorted(weekly):
        mleaders = latest_before(monthly, snap_date)
        wranks = weekly[snap_date]
        cohort = {sym: rank for sym, rank in mleaders.items()
                  if rank["rank"] <= TOP_N and rank["r6"] > 0 and rank["r12"] > 0}
        next_streak = {}
        for sym, mr in cohort.items():
            current = wranks.get(sym)
            prior_rank = previous_ranks.get(sym)
            if current is None:
                next_streak[sym] = 0
                continue
            current_rank = current["rank"]
            deterioration = current_rank - prior_rank if prior_rank is not None else np.nan
            exited_top30 = prior_rank is not None and prior_rank <= TOP_N and current_rank > TOP_N
            alert = bool(prior_rank is not None and (deterioration >= 15 or exited_top30))
            streak = previous_warning_streak.get(sym, 0) + 1 if alert else 0
            next_streak[sym] = streak
            status = "SUSTAINED_2W" if streak >= 2 else ("ONE_WEEK_WARNING" if alert else "NO_WARNING")
            d = data.get(sym)
            if d is None:
                continue
            dates = pd.to_datetime(d.date)
            eligible = np.flatnonzero(dates.to_numpy() <= np.datetime64(pd.Timestamp(snap_date)))
            if not len(eligible):
                continue
            signal_i = int(eligible[-1])
            entry_i = signal_i + 1
            if entry_i >= len(d):
                continue
            entry = float(d.iloc[entry_i].open)
            if not np.isfinite(entry) or entry <= 0:
                continue
            for horizon, label in ((5, "1W"), (10, "2W"), (20, "4W")):
                end_i = entry_i + horizon - 1
                if end_i >= len(d):
                    continue
                future = d.iloc[entry_i:end_i+1]
                rows.append({
                    "Symbol": sym, "Snapshot Date": snap_date, "Monthly Rank": mr["rank"],
                    "Weekly Rank": current_rank, "Prior Weekly Rank": prior_rank,
                    "Rank Deterioration": deterioration, "Exited Weekly Top 30": exited_top30,
                    "Warning Streak": streak, "Review Status": status, "Horizon": label,
                    "Forward Return %": (float(d.iloc[end_i].close) / entry - 1) * 100,
                    "Forward Max Upside %": (float(future.high.max()) / entry - 1) * 100,
                    "Forward Max Drawdown %": (float(future.low.min()) / entry - 1) * 100,
                })
        previous_ranks = {sym: value["rank"] for sym, value in wranks.items()}
        previous_warning_streak = next_streak
    return pd.DataFrame(rows)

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
            candles = get_historical_data(kite, token, interval="day", days=DAYS, symbol=sym) if token else []
            d = prepare(candles)
            if d.empty:
                errors.append({"Symbol": sym, "Error": "Missing token or insufficient history"})
            else:
                data[sym] = d
        except Exception as exc:
            errors.append({"Symbol": sym, "Error": str(exc)})
        print(f"Downloaded {n}/{len(symbols)}: {sym}")
        if n < len(symbols):
            time.sleep(DELAY)

    monthly, weekly = build_monthly(data), build_weekly(data)
    warning = weekly_warning_study(data, weekly)
    cohort_review = monthly_cohort_weekly_review_study(data, monthly, weekly)
    trades, rank_rows = [], []
    for sym, d in data.items():
        if sym not in trade_symbols:
            continue
        last_exit = {(system, method, ex): -1 for system in ("MONTHLY", "FULL_UNIVERSE_BLEND")
                     for method in METHODS for ex in EXIT_MODELS}
        for i in range(250, len(d) - 1):
            date = pd.Timestamp(d.iloc[i].date)
            mleaders = latest_before(monthly, date)
            wleaders = latest_before(weekly, date)
            m = mleaders.get(sym)
            # Require valid positive 6M/12M momentum for both arms, but do not
            # pre-filter the blended arm to the monthly top 30.
            if not m or m["r6"] <= 0 or m["r12"] <= 0:
                continue
            blended = combined_rank(mleaders, wleaders)
            b = blended.get(sym)
            systems = {
                "MONTHLY": m if m["rank"] <= TOP_N else None,
                "FULL_UNIVERSE_BLEND": b if b and b["rank"] <= TOP_N else None,
            }
            for system, selected in systems.items():
                if not selected:
                    continue
                rank_rows.append({"Date": date, "Symbol": sym, "System": system,
                                  "Rank": selected["rank"], "Monthly Rank": m["rank"],
                                  "Weekly Rank": wleaders.get(sym, {}).get("rank", np.nan)})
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
    warning.to_csv(OUT / "weekly_warning_study.csv", index=False)
    cohort_review.to_csv(OUT / "monthly_cohort_weekly_review_study.csv", index=False)
    (OUT / "methodology.txt").write_text(
        "A/B research only. Monthly baseline retains its top 30 from prior completed month-end 6M/12M risk-adjusted return. "
        "The alternative ranks every stock with sufficient 12-month history, then blends full-universe monthly and completed-weekly percentile ranks 50/50 and selects the top 30. "
        "Weekly momentum uses 4-week and 12-week returns divided by annualised one-year daily volatility. Snapshots are only used from the next trading day onward. "
        "Both systems use identical daily entry triggers, next-session-open entries, 2 ATR initial stop, 50% profit-taking at +2R, runner exit models and estimated 0.25% round-trip costs. "
        "A separate warning study records weekly rank deterioration of at least 15 places or a fall from top 30 to below top 30, then measures 1/2/4-week forward returns and drawdowns. "" A separate monthly-cohort review study measures one-week versus two-consecutive-week rank deterioration only among prior completed month-end positive-return top-30 leaders. "
        "Current constituents and current F&O eligibility applied historically create survivorship/constituent bias. No portfolio concurrency, taxes, market impact or liquidity modelling. "
        "Results are exploratory, not proof of future performance.\n", encoding="utf-8")
    print(summary(td, ["System", "Method", "Exit Model"]).to_string(index=False) if not td.empty else "No trades generated")
    print(f"Results: {OUT.resolve()}")

if __name__ == "__main__":
    main()
