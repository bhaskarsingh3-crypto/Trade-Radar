"""Research-only historical rejection audit for selected Nifty 200 leaders."""
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks

OUT = Path("nifty200_rejection_audit")
TARGETS = {"LAURUSLABS", "DIVISLAB", "ICICIBANK", "BSE"}
DAYS, DELAY, TOP_N = 1900, 0.40, 30
IST = ZoneInfo("Asia/Kolkata")


def prepare(candles):
    d = pd.DataFrame(candles)
    if d.empty or "date" not in d:
        return pd.DataFrame()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].dt.tz is not None:
        d["date"] = d["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.dropna(subset=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    now = datetime.now(IST)
    if now.strftime("%H:%M") < "15:45":
        d = d[d["date"].dt.normalize() < pd.Timestamp(now.date())].reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close", "volume"])
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
    if len(d) < 253:
        return pd.DataFrame()
    c, p = d.close, d.close.shift(1)
    d["ma20"] = c.rolling(20).mean()
    d["ma50"] = c.rolling(50).mean()
    d["ma200"] = c.rolling(200).mean()
    d["prev_ma50"] = c.shift(1).rolling(50).mean()
    d["rising50"] = d.ma50 > d.prev_ma50
    d["trend"] = (c > d.ma50) & (d.ma50 > d.ma200) & d.rising50
    d["below50two"] = (c < d.ma50) & (c.shift(1) < d.prev_ma50)
    d["vol20"] = d.volume.shift(1).rolling(20).mean()
    d["high20"] = d.high.shift(1).rolling(20).max()
    d["breakout"] = (c > d.high20) & (d.vol20 > 0) & (d.volume >= 1.5*d.vol20)
    d["near_breakout"] = (d.high20 > 0) & ((d.high20-c)/d.high20).between(0, 0.03)
    d["near20"] = (d.ma20 > 0) & ((c/d.ma20-1).abs() <= 0.03)
    d["bullish"] = c > d.open
    d["pullback"] = d.near20 & d.bullish
    d["near_entry"] = (d.near_breakout | d.pullback) & d.trend
    d["period"] = d.date.dt.to_period("M")
    return d


def build_rankings(data, cohorts):
    # Rankings are rebuilt for every completed month, cross-sectionally.
    rows = []
    for sym, d in data.items():
        monthly = d.groupby("period").close.last()
        for period, px in monthly.items():
            p6, p12 = period-6, period-12
            if p6 not in monthly.index or p12 not in monthly.index:
                continue
            day = d.loc[d.period == period, "date"].iloc[-1]
            hist = d.loc[d.date <= day, "close"].astype(float)
            lr = np.log(hist / hist.shift(1)).dropna().tail(252)
            if len(lr) < 252 or min(float(px), float(monthly[p6]), float(monthly[p12])) <= 0:
                continue
            vol = float(lr.std(ddof=1) * np.sqrt(252))
            if not np.isfinite(vol) or vol <= 0:
                continue
            r6, r12 = float(px)/float(monthly[p6])-1, float(px)/float(monthly[p12])-1
            rows.append({"Symbol": sym, "Period": period, "R6": r6, "R12": r12,
                         "A6": r6/vol, "A12": r12/vol})
    raw = pd.DataFrame(rows)
    result = {}
    if raw.empty:
        return result
    for cohort_name, members in cohorts.items():
        part = raw[raw.Symbol.isin(members)].copy()
        for period, g in part.groupby("Period"):
            g = g.copy()
            for col in ("A6", "A12"):
                sd = g[col].std(ddof=0)
                g["Z"+col] = 0.0 if not np.isfinite(sd) or sd == 0 else (g[col]-g[col].mean())/sd
            z = .5*g.ZA6 + .5*g.ZA12
            g["Score"] = np.where(z >= 0, 1+z, 1/(1-z))
            g = g.sort_values(["Score", "R12"], ascending=False).reset_index(drop=True)
            result[(cohort_name, period)] = {
                r.Symbol: {"Rank": i+1, "Score": float(r.Score),
                           "R6": float(r.R6), "R12": float(r.R12)}
                for i, r in enumerate(g.itertuples())
            }
    return result


def main():
    OUT.mkdir(exist_ok=True)
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha connection failed; check Actions secrets.")
    universe = get_nifty200_stocks()
    if not TARGETS.issubset(set(universe)):
        raise RuntimeError("Target(s) missing from current Nifty 200 universe: " + str(TARGETS-set(universe)))
    nfo = pd.DataFrame(kite.instruments("NFO"))
    fno = set(nfo.loc[nfo.instrument_type.astype(str).str.upper().eq("FUT"), "name"].astype(str).str.upper())
    data, errors = {}, []
    for i, sym in enumerate(universe, 1):
        try:
            token = get_instrument_token(kite, sym)
            candles = get_historical_data(kite, token, interval="day", days=DAYS, symbol=sym) if token else []
            d = prepare(candles)
            if d.empty:
                errors.append({"Symbol": sym, "Error": "No token or less than 253 valid daily candles"})
            else:
                data[sym] = d
        except Exception as exc:
            errors.append({"Symbol": sym, "Error": str(exc)})
        print(f"Downloaded {i}/{len(universe)}: {sym}")
        if i < len(universe):
            time.sleep(DELAY)

    eligible = set(universe) & fno
    ranks = build_rankings(data, {"LIVE_FNO_COHORT": eligible, "ALL_NIFTY200": set(universe)})
    all_dates = sorted(set(pd.Timestamp(x) for d in data.values() for x in d.date))
    # Build exact live-dashboard category slots per day, using the live F&O cohort.
    target_rows = []
    for day in all_dates:
        daily_rows = []
        for sym in eligible:
            d = data.get(sym)
            if d is None:
                continue
            found = d[d.date == day]
            if found.empty:
                continue
            r = found.iloc[-1]
            anchor = day.to_period("M") - 1
            leader = ranks.get(("LIVE_FNO_COHORT", anchor), {}).get(sym)
            if leader is None:
                continue
            absolute = leader["R6"] > 0 and leader["R12"] > 0
            trend = bool(r.trend) if pd.notna(r.trend) else False
            breakout = bool(r.breakout) if pd.notna(r.breakout) else False
            near_entry = bool(r.near_entry) if pd.notna(r.near_entry) else False
            weak = bool(r.below50two) or (float(r.ma50) < float(r.ma200)) or (not bool(r.rising50))
            daily_rows.append({
                "Symbol": sym, "Rank": leader["Rank"], "Score": leader["Score"],
                "R6": leader["R6"], "R12": leader["R12"],
                "Absolute": absolute, "Trend": trend, "Breakout": breakout,
                "NearEntry": near_entry, "Weak": weak,
                "LatestClose": float(r.close), "MA20": float(r.ma20),
                "MA50": float(r.ma50), "MA200": float(r.ma200),
                "RSI": np.nan
            })
        daydf = pd.DataFrame(daily_rows)
        if daydf.empty:
            continue
        daydf["Status"] = "NOT DISPLAYED"
        eligible_df = daydf[(daydf.Rank <= TOP_N) & daydf.Absolute & daydf.Trend]
        ready_idx = eligible_df[eligible_df.Breakout].sort_values(["Rank", "Score"], ascending=[True, False]).head(3).index
        daydf.loc[ready_idx, "Status"] = "READY TO BUY"
        remaining = eligible_df.drop(index=ready_idx)
        near_idx = remaining[remaining.NearEntry].sort_values(["Rank", "Score"], ascending=[True, False]).head(3).index
        daydf.loc[near_idx, "Status"] = "NEAR BUY"
        remaining = remaining.drop(index=near_idx)
        strong_idx = remaining.sort_values(["Rank", "Score"], ascending=[True, False]).head(3).index
        daydf.loc[strong_idx, "Status"] = "STRONGEST MOMENTUM"
        weak_idx = daydf[(daydf.Rank <= 50) & daydf.Weak].sort_values(["Rank", "Score"], ascending=[True, False]).head(3).index
        daydf.loc[weak_idx, "Status"] = "TREND WEAKENING"

        for sym in TARGETS:
            if sym not in data or sym not in universe:
                continue
            found = data[sym][data[sym].date == day]
            if found.empty:
                continue
            r = found.iloc[-1]
            anchor = day.to_period("M") - 1
            live_rank = ranks.get(("LIVE_FNO_COHORT", anchor), {}).get(sym)
            all_rank = ranks.get(("ALL_NIFTY200", anchor), {}).get(sym)
            current = daydf[daydf.Symbol == sym]
            status = current.Status.iloc[0] if not current.empty else "EXCLUDED_BEFORE_RANKING"
            reasons = []
            if sym not in eligible:
                reasons.append("EXCLUDED_BY_CURRENT_FNO_FILTER")
            if live_rank is None:
                reasons.append("NO_LIVE_COHORT_MOMENTUM_RANK_OR_HISTORY")
            else:
                if live_rank["Rank"] > TOP_N: reasons.append("RANK_OUTSIDE_TOP_30")
                if live_rank["R6"] <= 0 or live_rank["R12"] <= 0: reasons.append("6M_OR_12M_RETURN_NOT_POSITIVE")
                if not bool(r.trend): reasons.append("DAILY_TREND_GATE_FAILED")
                if bool(r.trend) and live_rank["Rank"] <= TOP_N and live_rank["R6"] > 0 and live_rank["R12"] > 0 and status == "NOT DISPLAYED":
                    if not bool(r.breakout) and not bool(r.near_entry): reasons.append("NO_ENTRY_TRIGGER_AND_NOT_IN_TOP3_STRONGEST")
                    else: reasons.append("CATEGORY_TOP3_DISPLAY_CAP")
            target_rows.append({
                "Date": day.date(), "Rank Month": str(anchor),
                "Symbol": sym, "Current FNO Eligible": sym in eligible,
                "Live FNO Rank": live_rank["Rank"] if live_rank else np.nan,
                "Live FNO Score": live_rank["Score"] if live_rank else np.nan,
                "All Nifty200 Rank": all_rank["Rank"] if all_rank else np.nan,
                "6M Return %": live_rank["R6"]*100 if live_rank else np.nan,
                "12M Return %": live_rank["R12"]*100 if live_rank else np.nan,
                "Close": float(r.close), "20DMA": float(r.ma20),
                "50DMA": float(r.ma50), "200DMA": float(r.ma200),
                "Trend Confirmed": bool(r.trend), "Breakout": bool(r.breakout),
                "Near Breakout": bool(r.near_breakout), "Bullish Near 20DMA": bool(r.pullback),
                "Dashboard Status": status, "Rejection Reason": "; ".join(reasons) if reasons else "NONE"
            })

    hist = pd.DataFrame(target_rows)
    hist.to_csv(OUT/"target_daily_audit.csv", index=False)
    if not hist.empty:
        monthly = hist.groupby(["Symbol", "Rank Month"], dropna=False).agg(
            Days=("Date", "count"),
            Days_Top30=("Live FNO Rank", lambda x: int((x <= 30).sum())),
            Days_Trend_Confirmed=("Trend Confirmed", "sum"),
            Days_Breakout=("Breakout", "sum"),
            Days_Near_Breakout=("Near Breakout", "sum"),
            Days_Bullish_Near_20DMA=("Bullish Near 20DMA", "sum"),
            Days_Ready=("Dashboard Status", lambda x: int((x == "READY TO BUY").sum())),
            Days_Near_Buy=("Dashboard Status", lambda x: int((x == "NEAR BUY").sum())),
            Days_Strongest=("Dashboard Status", lambda x: int((x == "STRONGEST MOMENTUM").sum())),
            Days_Not_Displayed=("Dashboard Status", lambda x: int((x == "NOT DISPLAYED").sum())),
        ).reset_index()
        monthly.to_csv(OUT/"target_monthly_summary.csv", index=False)
        summary = hist.groupby("Symbol").agg(
            Observed_Days=("Date", "count"),
            Days_In_Top30=("Live FNO Rank", lambda x: int((x <= 30).sum())),
            Days_Trend_Confirmed=("Trend Confirmed", "sum"),
            Days_Ready=("Dashboard Status", lambda x: int((x == "READY TO BUY").sum())),
            Days_Near_Buy=("Dashboard Status", lambda x: int((x == "NEAR BUY").sum())),
            Days_Strongest=("Dashboard Status", lambda x: int((x == "STRONGEST MOMENTUM").sum())),
            Days_Not_Displayed=("Dashboard Status", lambda x: int((x == "NOT DISPLAYED").sum())),
        ).reset_index()
        summary.to_csv(OUT/"target_summary.csv", index=False)
    pd.DataFrame(errors).to_csv(OUT/"data_errors.csv", index=False)
    (OUT/"methodology.txt").write_text(
        "Research-only audit. Reconstructs the live Momentum Monitor's current Nifty 200 membership, current F&O futures filter, monthly 6M/12M volatility-adjusted cross-sectional rank, daily close>50DMA>200DMA with rising 50DMA, breakout and near-entry checks, top-30 cohort and top-3 category display caps. Also calculates an alternate all-current-Nifty200 rank without the F&O restriction. Current F&O membership is not historical F&O membership. Current constituents are used across history (survivorship bias). Monthly rank is the last completed calendar month available before each daily date. The audit identifies historical filter reasons; it is not a trading backtest and does not imply future performance. RSI is not a rejection filter in the live monitor and is not used as one here.\n",
        encoding="utf-8"
    )
    print("\nTARGET SUMMARY")
    if not hist.empty:
        print(hist.groupby("Symbol").agg(
            days=("Date","count"),
            top30=("Live FNO Rank",lambda x:int((x<=30).sum())),
            trend=("Trend Confirmed","sum"),
            ready=("Dashboard Status",lambda x:int((x=="READY TO BUY").sum())),
            near=("Dashboard Status",lambda x:int((x=="NEAR BUY").sum())),
            strongest=("Dashboard Status",lambda x:int((x=="STRONGEST MOMENTUM").sum())),
            hidden=("Dashboard Status",lambda x:int((x=="NOT DISPLAYED").sum()))
        ).to_string())
    print("Audit output:", OUT.resolve())


if __name__ == "__main__":
    main()
