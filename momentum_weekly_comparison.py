"""Weekly and hybrid momentum research. Research-only; does not change the live scanner."""
import numpy as np
import pandas as pd
from momentum_ranking_comparison import prepare


def weekly_signals(raw):
    d = prepare(raw)
    out = []
    for sym, x in d.groupby("symbol"):
        w = x.set_index("date").close.resample("W-FRI").last().dropna().to_frame("close")
        w["ema50"] = w.close.ewm(span=50, adjust=False, min_periods=50).mean()
        w["ma10"] = w.close.rolling(10).mean()
        w["ma30"] = w.close.rolling(30).mean()
        w["ma40"] = w.close.rolling(40).mean()
        w["vol"] = np.log(w.close / w.close.shift()).rolling(52, min_periods=52).std() * np.sqrt(52)
        for h in (4, 13, 26, 52):
            w[f"r{h}"] = w.close / w.close.shift(h) - 1
            w[f"a{h}"] = w[f"r{h}"] / w.vol
        w["symbol"] = sym
        out.append(w.reset_index())

    d["weekly_ema50"] = np.nan
    for sym, x in d.groupby("symbol"):
        bars = x.set_index("date")["close"].resample("W-FRI").last().to_frame("close")
        bars["ema50"] = bars.close.ewm(span=50, adjust=False, min_periods=50).mean()
        d.loc[x.index, "weekly_ema50"] = bars.ema50.reindex(x.date, method="ffill").to_numpy()
    return pd.concat(out, ignore_index=True), d


def backtest_weekly(raw, cost=0.0025, hybrid=False):
    w, d = weekly_signals(raw)
    w["week"] = w.date
    weekly_bars = w.set_index(["date", "symbol"]).sort_index()
    ranks = []
    for dt, g in w.groupby("week"):
        g = g.dropna(subset=["a4", "a13", "a26", "a52"]).copy()
        if g.empty:
            continue
        for h in (4, 13, 26, 52):
            sd = g[f"a{h}"].std(ddof=0)
            g[f"z{h}"] = (g[f"a{h}"] - g[f"a{h}"].mean()) / sd if sd > 0 else 0.
        g["score"] = .10 * g.z4 + .25 * g.z13 + .35 * g.z26 + .30 * g.z52
        g = g.sort_values(["score", "r52", "symbol"], ascending=[False, False, True])
        g["rank"] = np.arange(1, len(g) + 1)
        ranks.append(g[["date", "symbol", "rank", "score", "r4", "r13", "r26", "r52", "close", "ema50", "ma10", "ma30", "ma40"]])
    if not ranks:
        raise ValueError("Insufficient weekly history for ranking")
    ranks = pd.concat(ranks)
    lookup = {dt: g for dt, g in ranks.groupby("date")}
    daily = d.set_index(["date", "symbol"]).sort_index()
    dates = pd.Index(sorted(d.date.unique()))
    cash = 1.
    pos = {}
    eq = []
    trades = []
    picks = []

    for i, dt in enumerate(dates):
        day = daily.xs(dt, level="date")
        if i:
            prevdt = dates[i - 1]
            new_week = dt.to_period("W-FRI") != prevdt.to_period("W-FRI")
            if new_week:
                # Exit only when the last completed weekly candle closed below
                # its own weekly EMA50; execute at this week's first daily open.
                prevweek = pd.Timestamp(prevdt).to_period("W-FRI").end_time.normalize()
                for sym in list(pos):
                    if sym not in day.index:
                        continue
                    key = (prevweek, sym)
                    if key not in weekly_bars.index:
                        continue
                    signal = weekly_bars.loc[key]
                    if pd.notna(signal.ema50) and signal.close < signal.ema50:
                        q, basis, entrydate = pos.pop(sym)
                        proceeds = q * day.loc[sym, "open"] * (1 - cost / 2)
                        cash += proceeds
                        trades.append((sym, entrydate, dt, proceeds / basis - 1))

                cohort = lookup.get(prevweek)
                if cohort is not None:
                    eligible = []
                    for r in cohort.itertuples():
                        if r.rank > 30 or min(r.r26, r.r52) <= 0:
                            continue
                        if not (r.close > r.ma10 > r.ma30 > r.ma40):
                            continue
                        eligible.append(r.symbol)
                    if hybrid:
                        # Hold current leaders unless they fall outside top 10; refill vacancies.
                        eligible = [s for s in eligible if s not in pos]
                        for sym in list(pos):
                            rr = cohort.loc[cohort.symbol == sym, "rank"]
                            if len(rr) and int(rr.iloc[0]) > 10:
                                q, basis, entrydate = pos.pop(sym)
                                proceeds = q * day.loc[sym, "open"] * (1 - cost / 2)
                                cash += proceeds
                                trades.append((sym, entrydate, dt, proceeds / basis - 1))
                    else:
                        # Weekly rebalance: retain only the current top-two eligible names.
                        keep = set(eligible[:2])
                        for sym in list(pos):
                            if sym not in keep:
                                q, basis, entrydate = pos.pop(sym)
                                proceeds = q * day.loc[sym, "open"] * (1 - cost / 2)
                                cash += proceeds
                                trades.append((sym, entrydate, dt, proceeds / basis - 1))
                    target = eligible[:2]
                    picks.extend((dt, s) for s in target)
                    for sym in target:
                        if sym in pos or len(pos) >= 2 or sym not in day.index:
                            continue
                        budget = cash / (2 - len(pos))
                        q = budget * (1 - cost / 2) / day.loc[sym, "open"]
                        cash -= budget
                        pos[sym] = (q, budget, dt)

        value = cash + sum(q * day.loc[s, "close"] for s, (q, _, _) in pos.items() if s in day.index)
        eq.append((dt, value))

    return (
        pd.DataFrame(eq, columns=["date", "equity"]),
        pd.DataFrame(trades, columns=["symbol", "entry", "exit", "return"]),
        pd.DataFrame(picks, columns=["date", "symbol"]),
    )


def main():
    import argparse
    from pathlib import Path
    from momentum_ranking_comparison import run

    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--cost", type=float, default=.0025)
    a = p.parse_args()
    raw = pd.read_csv(a.input)
    out = Path("momentum_weekly_results")
    out.mkdir(exist_ok=True)
    base, tr, sel, _ = run(raw, a.cost)
    rows = []
    for name, g in base.groupby("strategy"):
        years = (g.date.iloc[-1] - g.date.iloc[0]).days / 365.25
        rows.append(dict(strategy="monthly_" + name, cagr=(g.equity.iloc[-1] / g.equity.iloc[0]) ** (1 / years) - 1,
                         max_drawdown=(g.equity / g.equity.cummax() - 1).min(), trades=int((tr.strategy == name).sum())))
    for label, hybrid in [("weekly", False), ("hybrid", True)]:
        e, t, s = backtest_weekly(raw, a.cost, hybrid)
        years = (e.date.iloc[-1] - e.date.iloc[0]).days / 365.25
        rows.append(dict(strategy=label, cagr=(e.equity.iloc[-1] / e.equity.iloc[0]) ** (1 / years) - 1,
                         max_drawdown=(e.equity / e.equity.cummax() - 1).min(), trades=len(t)))
        e.to_csv(out / f"{label}_equity.csv", index=False)
        t.to_csv(out / f"{label}_trades.csv", index=False)
        s.to_csv(out / f"{label}_selections.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
