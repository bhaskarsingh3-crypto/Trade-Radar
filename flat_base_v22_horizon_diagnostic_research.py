"""V22 partial-exit accounting audit for the combined portfolio. Research only."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from flat_base_quality_engine import prepare_quality_weekly_data, MIN_DAILY_HISTORY
from flat_base_backtest_v2 import prepare_stock_data, get_cached_daily_signal
import flat_base_ranking as ranking_module
from flat_base_ranking import add_flat_base_scores, classify_setup

WIDTH_LIMITS = (35,)
VOLUME_THRESHOLDS = (1.5, 2.0)
HORIZONS = (20, 40, 60, 120)
ROUND_TRIP_COST_PCT = 0.25
OUTPUT = Path("flat_base_v22_results")
FILTER_VARIANTS = ("BASELINE", "MARKET_TREND", "RELATIVE_STRENGTH", "BOTH_FILTERS")
CANDLE_FILTERS = ("NONE",)


def _simulate(symbol, row, daily, signal_index, horizon, exit_variant, volume_threshold):
    action = str(row["Action"]).upper()
    pivot = float(row["Base High"])
    segment = daily.iloc[signal_index]["_segment_id"]

    if action == "BUY":
        trigger_index = signal_index
    elif action == "STRONG WATCH":
        trigger_index = None
        search_end = min(signal_index + 20, len(daily) - 2)
        for j in range(signal_index + 1, search_end + 1):
            c = daily.iloc[j]
            if c["_segment_id"] != segment or bool(c.get("_data_gap_before", False)):
                return None
            prior = daily.iloc[max(0, j - 20):j]["Volume"]
            avg_volume = float(prior.mean()) if len(prior) >= 20 else np.nan
            ratio = float(c["Volume"]) / avg_volume if np.isfinite(avg_volume) and avg_volume > 0 else np.nan
            if float(c["Close"]) > pivot and np.isfinite(ratio) and ratio >= volume_threshold:
                trigger_index = j
                break
        if trigger_index is None:
            return None
    else:
        return None

    entry_index = trigger_index + 1
    if entry_index >= len(daily):
        return None
    entry = daily.iloc[entry_index]
    if entry["_segment_id"] != segment or bool(entry.get("_data_gap_before", False)):
        return None
    entry_price = float(entry["Open"])
    stop, t1, t2 = (float(row[k]) for k in ("Stop Loss", "T1 Target", "T2 Target"))
    if not all(np.isfinite(x) and x > 0 for x in (entry_price, stop, t1, t2)):
        return None
    if entry_price <= stop or t1 <= entry_price or t2 <= t1:
        return None
    risk = entry_price - stop
    if (t1 - entry_price) / risk < 2.0:
        return None

    trigger = daily.iloc[trigger_index]
    candle_range = float(trigger["High"]) - float(trigger["Low"])
    if not np.isfinite(candle_range) or candle_range <= 0:
        return None
    close_location = (float(trigger["Close"]) - float(trigger["Low"])) / candle_range
    body_ratio = abs(float(trigger["Close"]) - float(trigger["Open"])) / candle_range

    close = pd.to_numeric(daily["Close"], errors="coerce")
    ema20 = close.ewm(span=20, adjust=False).mean()
    prev_close = close.shift(1)
    tr = pd.concat([
        pd.to_numeric(daily["High"], errors="coerce") - pd.to_numeric(daily["Low"], errors="coerce"),
        (pd.to_numeric(daily["High"], errors="coerce") - prev_close).abs(),
        (pd.to_numeric(daily["Low"], errors="coerce") - prev_close).abs()
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    required_last_index = entry_index + horizon - 1
    if required_last_index >= len(daily):
        return None
    last_index = required_last_index
    remaining, realized = 1.0, 0.0
    t1_hit = t2_hit = False
    t1_date = None
    t1_fill_price = None
    runner_exit_price = None
    exit_reason, exit_index = "TIME_EXIT", last_index
    highest_high = entry_price

    for i in range(entry_index, last_index + 1):
        candle = daily.iloc[i]
        if candle["_segment_id"] != segment or (i > entry_index and bool(candle.get("_data_gap_before", False))):
            return None
        op, low, high = (float(candle[k]) for k in ("Open", "Low", "High"))
        if not all(np.isfinite(x) and x > 0 for x in (op, low, high)):
            return None

        if not t1_hit:
            active_stop = stop
        elif exit_variant == "EMA20_2CLOSE_PURE":
            # No breakeven floor after T1: test the user's intended momentum ride.
            # Exit only after two completed closes below EMA20, at next session open.
            active_stop = -np.inf
        elif exit_variant == "EMA20_TRAIL":
            prior_ema = float(ema20.iloc[i - 1]) if i > 0 and pd.notna(ema20.iloc[i - 1]) else entry_price
            active_stop = max(entry_price, prior_ema)
        elif exit_variant == "ATR_TRAIL":
            prior_atr = float(atr14.iloc[i - 1]) if i > 0 and pd.notna(atr14.iloc[i - 1]) else np.nan
            active_stop = max(entry_price, highest_high - 2.0 * prior_atr) if np.isfinite(prior_atr) else entry_price
        else:
            active_stop = entry_price

        # Conservative stop-first handling for daily OHLC ambiguity.
        if op <= active_stop:
            runner_exit_price = op
            realized += remaining * (runner_exit_price - entry_price)
            remaining, exit_reason, exit_index = 0.0, ("RUNNER_GAP" if t1_hit else "STOP_GAP"), i
            break
        if low <= active_stop:
            runner_exit_price = active_stop
            realized += remaining * (runner_exit_price - entry_price)
            remaining, exit_reason, exit_index = 0.0, ("RUNNER_TRAIL" if t1_hit else "STOP"), i
            break

        # Momentum ride: after the 50% T1 sale, exit the runner at the next
        # session open only after two consecutive completed closes below EMA20.
        if t1_hit and exit_variant in ("EMA20_2CLOSE_BE", "EMA20_2CLOSE_PURE") and i >= 2:
            c1, c2 = float(close.iloc[i-1]), float(close.iloc[i-2])
            e1, e2 = float(ema20.iloc[i-1]), float(ema20.iloc[i-2])
            if c1 < e1 and c2 < e2:
                runner_exit_price = op
                realized += remaining * (runner_exit_price - entry_price)
                remaining, exit_reason, exit_index = 0.0, "EMA20_TWO_CLOSES", i
                break

        if not t1_hit and high >= t1:
            t1_hit = True
            t1_date = pd.Timestamp(candle["Date"]).date().isoformat()
            t1_fill_price = t1
            realized += 0.5 * (t1 - entry_price)
            remaining = 0.5
            if exit_variant == "FIXED_T2" and high >= t2:
                runner_exit_price = t2
                realized += remaining * (runner_exit_price - entry_price)
                remaining, t2_hit = 0.0, True
                exit_reason, exit_index = "T1_AND_T2", i
                break
        elif t1_hit and exit_variant == "FIXED_T2" and high >= t2:
            runner_exit_price = t2
            realized += remaining * (runner_exit_price - entry_price)
            remaining, t2_hit = 0.0, True
            exit_reason, exit_index = "T2_AFTER_T1", i
            break

        highest_high = max(highest_high, high)

    if remaining > 0:
        runner_exit_price = float(daily.iloc[last_index]["Close"])
        realized += remaining * (runner_exit_price - entry_price)

    gross_pct = realized / entry_price * 100
    net_pct = gross_pct - ROUND_TRIP_COST_PCT
    net_r = (net_pct / 100) / (risk / entry_price)
    return {
        "Symbol": symbol, "Signal Date": row["Signal Date"],
        "Entry Date": entry["Date"], "Exit Date": daily.iloc[exit_index]["Date"],
        "Signal Category": action, "Base Category": row["Base Category"],
        "Filter Variant": row["Filter Variant"], "Candle Filter": row["Candle Filter"],
        "Volume Threshold": volume_threshold, "Exit Variant": exit_variant,
        "Breakout Close Location %": round(close_location * 100, 2),
        "Breakout Body/Range %": round(body_ratio * 100, 2),
        "Base Width %": float(row["Base Width %"]), "Width Limit %": row["Width Limit %"],
        "Base Duration Weeks": int(row["Base Duration Weeks"]),
        "Setup Score": float(row["Setup Score"]), "Holding Horizon": horizon,
        "Entry Price": entry_price, "Stop Loss": stop, "T1 Target": t1, "T2 Target": t2,
        "T1 Date": t1_date, "T1 Fill Price": t1_fill_price,
        "Runner Exit Price": round(float(runner_exit_price), 4),
        "Exit Price": round(entry_price + realized, 4), "Exit Reason": exit_reason,
        "Daily Close Path": "|".join("{}:{:.6f}".format(pd.Timestamp(daily.iloc[k]["Date"]).date(), float(daily.iloc[k]["Close"])) for k in range(entry_index, exit_index + 1)),
        "T1 Hit": t1_hit, "T2 Hit": t2_hit,
        "Max Favorable Excursion %": round((highest_high / entry_price - 1) * 100, 3),
        "Net Return %": net_pct, "Net R": net_r
    }


def _summarize(trades, include_year=False):
    if trades.empty:
        return pd.DataFrame()
    rows = []
    keys = ["Width Limit %", "Volume Threshold", "Filter Variant", "Candle Filter", "Exit Variant", "Signal Category", "Base Category", "Holding Horizon"]
    if include_year:
        keys = ["Signal Year"] + keys
    for key, g in trades.groupby(keys, dropna=False):
        r = g["Net Return %"].astype(float)
        wins, losses = r[r > 0], r[r < 0]
        gp, gl = wins.sum(), abs(losses.sum())
        # Equal-weight sequential trade curve; explicitly not a concurrent portfolio curve.
        curve = (1 + r / 100).cumprod()
        dd = (curve / curve.cummax() - 1).min() * 100
        rows.append(dict(zip(keys, key), Trades=len(g), Win_Rate_Pct=round((r > 0).mean()*100, 2),
            Avg_Net_Return_Pct=round(r.mean(), 3), Median_Net_Return_Pct=round(r.median(), 3),
            Profit_Factor=round(gp/gl, 3) if gl else (float("inf") if gp else 0),
            Avg_Net_R=round(g["Net R"].mean(), 3), T1_Hit_Rate_Pct=round(g["T1 Hit"].mean()*100, 2),
            T2_Hit_Rate_Pct=round(g["T2 Hit"].mean()*100, 2),
            Stop_Hit_Rate_Pct=round(g["Exit Reason"].isin(["STOP", "STOP_GAP"]).mean()*100, 2),
            Sequential_Trade_Drawdown_Pct=round(dd, 3)))
    return pd.DataFrame(rows)



def _combined_portfolio_simulation(trades, max_positions, risk_per_trade=0.01, cost_pct=ROUND_TRIP_COST_PCT, max_allocation=0.20):
    """Combined portfolio with transaction costs charged on entry and each actual exit leg."""
    if trades.empty:
        return pd.DataFrame()
    rows = []
    group_cols = ["Width Limit %", "Volume Threshold", "Filter Variant", "Exit Variant", "Holding Horizon"]
    side_rate = (cost_pct / 2.0) / 100.0  # split estimated round-trip rate across buy and sell turnover
    for group_key, group in trades.groupby(group_cols, dropna=False):
        g = group.copy()
        g["Entry Date"] = pd.to_datetime(g["Entry Date"]).dt.date
        g["Exit Date"] = pd.to_datetime(g["Exit Date"]).dt.date
        g["T1 Date Parsed"] = pd.to_datetime(g["T1 Date"], errors="coerce").dt.date
        g = g.sort_values(["Entry Date", "Setup Score"], ascending=[True, False])
        candidates, all_dates = {}, set()
        for _, t in g.iterrows():
            path = {}
            for item in str(t.get("Daily Close Path", "")).split("|"):
                if ":" in item:
                    ds, px = item.split(":", 1)
                    path[pd.Timestamp(ds).date()] = float(px)
            if path:
                candidates.setdefault(t["Entry Date"], []).append((t, path))
                all_dates.update(path)
                if pd.notna(t["T1 Date Parsed"]):
                    all_dates.add(t["T1 Date Parsed"])
        cash, active = 1.0, []
        accepted = skipped = 0
        total_costs = 0.0
        peak, max_dd = 1.0, 0.0
        for day in sorted(all_dates):
            seen = set()
            marked_before_entries = cash + sum(p["shares"] * p["last_price"] for p in active)
            for t, path in sorted(candidates.get(day, []), key=lambda x: float(x[0]["Setup Score"]), reverse=True):
                symbol = str(t["Symbol"])
                if symbol in seen:
                    continue
                seen.add(symbol)
                if len(active) >= max_positions or any(p["symbol"] == symbol for p in active):
                    skipped += 1
                    continue
                entry, stop = float(t["Entry Price"]), float(t["Stop Loss"])
                if entry <= stop or entry <= 0:
                    skipped += 1
                    continue
                risk_fraction = (entry - stop) / entry
                weight = min(max_allocation, risk_per_trade / risk_fraction)
                capital = min(marked_before_entries * weight, cash / (1.0 + side_rate))
                if capital <= 0:
                    skipped += 1
                    continue
                entry_fee = capital * side_rate
                cash -= capital + entry_fee
                total_costs += entry_fee
                t1_hit = bool(t["T1 Hit"])
                t1_date = t["T1 Date Parsed"] if t1_hit else None
                active.append({
                    "symbol": symbol, "shares": capital / entry, "exit_date": t["Exit Date"],
                    "runner_exit_price": float(t["Runner Exit Price"]),
                    "t1_hit": t1_hit, "t1_date": t1_date,
                    "t1_price": float(t["T1 Fill Price"]) if t1_hit else None,
                    "t1_sold": False, "path": path, "last_price": entry
                })
                accepted += 1

            still_active = []
            for p in active:
                if p["t1_hit"] and not p["t1_sold"] and p["t1_date"] == day:
                    sold_shares = p["shares"] * 0.5
                    proceeds = sold_shares * p["t1_price"]
                    exit_fee = proceeds * side_rate
                    cash += proceeds - exit_fee
                    total_costs += exit_fee
                    p["shares"] -= sold_shares
                    p["t1_sold"] = True
                if p["exit_date"] == day:
                    proceeds = p["shares"] * p["runner_exit_price"]
                    exit_fee = proceeds * side_rate
                    cash += proceeds - exit_fee
                    total_costs += exit_fee
                    p["shares"] = 0.0
                    continue
                if day in p["path"]:
                    p["last_price"] = p["path"][day]
                still_active.append(p)
            active = still_active
            marked = cash + sum(p["shares"] * p["last_price"] for p in active)
            peak = max(peak, marked)
            max_dd = min(max_dd, (marked / peak - 1.0) * 100.0)

        for p in active:
            proceeds = p["shares"] * p["runner_exit_price"]
            exit_fee = proceeds * side_rate
            cash += proceeds - exit_fee
            total_costs += exit_fee
        peak = max(peak, cash)
        max_dd = min(max_dd, (cash / peak - 1.0) * 100.0)
        rows.append({**dict(zip(group_cols, group_key)),
                     "Max Open Positions": max_positions,
                     "Risk Per Trade %": risk_per_trade * 100,
                     "Round Trip Cost Assumption %": cost_pct,
                     "Cost Model": "Entry + each actual exit leg",
                     "Max Allocation %": max_allocation * 100,
                     "Accepted Trades": accepted, "Skipped Trades": skipped,
                     "Total Transaction Costs (Start Equity %)": round(total_costs * 100, 4),
                     "Portfolio Return %": round((cash - 1.0) * 100.0, 3),
                     "Ending Equity (Start=1)": round(cash, 5),
                     "Daily Marked Max Drawdown %": round(max_dd, 3),
                     "Daily Marked Equity Observations": len(all_dates)})
    return pd.DataFrame(rows)



def _run_accounting_self_test():
    """Deterministic checks for entry, partial T1 and final runner exit transaction costs."""
    sample = pd.DataFrame([{
        "Width Limit %": 35, "Volume Threshold": 1.5, "Filter Variant": "BASELINE",
        "Holding Horizon": 3, "Exit Variant": "FIXED_T2", "Entry Date": "2024-01-02", "Exit Date": "2024-01-04",
        "T1 Date": "2024-01-03", "T1 Hit": True, "T1 Fill Price": 110.0,
        "Runner Exit Price": 120.0, "Daily Close Path":
            "2024-01-02:100|2024-01-03:110|2024-01-04:120",
        "Setup Score": 90.0, "Symbol": "TEST", "Entry Price": 100.0, "Stop Loss": 95.0,
        "Net Return %": 14.75
    }])
    result = _combined_portfolio_simulation(sample, 5, cost_pct=0.25)
    if result.empty:
        raise AssertionError("Per-leg cost self-test returned no portfolio row.")
    actual = float(result.iloc[0]["Ending Equity (Start=1)"])
    expected = 1.0294625
    if abs(actual - expected) > 0.000011:
        raise AssertionError(f"Per-leg cost mismatch: expected {expected}, got {actual}")
    if int(result.iloc[0]["Accepted Trades"]) != 1:
        raise AssertionError("Per-leg cost self-test did not accept exactly one trade.")
    charged = float(result.iloc[0]["Total Transaction Costs (Start Equity %)"])
    if abs(charged - 0.05375) > 0.00011:
        raise AssertionError(f"Expected 0.05375% total costs on starting equity, got {charged}%")
    print(f"V22 per-leg cost self-test passed: ending equity={actual:.6f}; costs={charged:.5f}%")



def _filter_passes(variant, symbol, daily, signal_index, market):
    if variant == "BASELINE":
        return True
    signal_date = pd.Timestamp(daily.iloc[signal_index]["Date"]).normalize()
    market_dates = market["Date"].to_numpy(dtype="datetime64[ns]")
    market_pos = int(np.searchsorted(market_dates, np.datetime64(signal_date), side="right") - 1)
    if market_pos < 200:
        return False
    m = market.iloc[market_pos]
    market_ok = float(m["Close"]) > float(m["EMA50"]) > float(m["EMA200"])
    if not market_ok and variant in ("MARKET_TREND", "BOTH_FILTERS"):
        return False
    if variant in ("RELATIVE_STRENGTH", "BOTH_FILTERS"):
        stock_segment = daily.iloc[signal_index]["_segment_id"]
        same = daily[(daily.index <= signal_index) & (daily["_segment_id"] == stock_segment)]
        if len(same) < 64 or market_pos < 63:
            return False
        stock_return = float(same.iloc[-1]["Close"]) / float(same.iloc[-64]["Close"]) - 1
        market_return = float(m["Close"]) / float(market.iloc[market_pos - 63]["Close"]) - 1
        if stock_return <= market_return:
            return False
    return True


def run_v22_research(stock_data, market_daily):
    prepared, weekly_cache, weekly_dates = {}, {}, {}
    failures = []
    for symbol, raw in stock_data.items():
        try:
            daily = prepare_stock_data(raw)
            if daily is None:
                continue
            weekly = prepare_quality_weekly_data(daily)
            if weekly is None or weekly.empty:
                continue
            prepared[symbol], weekly_cache[symbol] = daily, weekly
            weekly_dates[symbol] = weekly["Date"].to_numpy(dtype="datetime64[ns]")
        except Exception as exc:
            failures.append({"Symbol": symbol, "Error": str(exc)})
    if not prepared:
        raise RuntimeError("No stocks had sufficient valid daily and weekly history.")
    market = market_daily.copy().sort_values("Date").reset_index(drop=True)
    market["EMA50"] = market["Close"].ewm(span=50, adjust=False).mean()
    market["EMA200"] = market["Close"].ewm(span=200, adjust=False).mean()

    # Build all eligible historical signal dates; preserve V5's continuous-segment logic.
    events = {}
    for symbol, daily in prepared.items():
        for seg in daily["_segment_id"].drop_duplicates():
            idxs = daily.index[daily["_segment_id"] == seg].tolist()
            if len(idxs) < MIN_DAILY_HISTORY:
                continue
            for idx in idxs[MIN_DAILY_HISTORY - 1:]:
                dt = pd.Timestamp(daily.iloc[idx]["Date"])
                events.setdefault(dt, []).append((symbol, idx))

    trades = []
    # Each width/category/horizon has its own no-overlap guard.
    last_exit = {}
    for date, items in sorted(events.items()):
        observations = []
        for symbol, idx in items:
            try:
                obs = get_cached_daily_signal(symbol, prepared[symbol], weekly_cache[symbol],
                                              weekly_dates[symbol], idx)
                if not obs.empty:
                    observations.append(obs)
            except Exception as exc:
                failures.append({"Symbol": symbol, "Date": str(date), "Error": str(exc)})
        if not observations:
            continue
        raw_signals = pd.concat(observations, ignore_index=True)
        for volume_threshold in VOLUME_THRESHOLDS:
            ranking_module.MIN_BREAKOUT_VOLUME = volume_threshold
            scored = add_flat_base_scores(raw_signals)
            if scored.empty:
                continue
            for width in WIDTH_LIMITS:
                width_subset = scored[pd.to_numeric(scored["Base Width %"], errors="coerce") <= width].copy()
                if width_subset.empty:
                    continue
                classified = width_subset.apply(classify_setup, axis=1)
                width_subset["Action"] = classified.apply(lambda x: x[0])
                width_subset["Action Reason"] = classified.apply(lambda x: x[1])
                width_subset = width_subset[width_subset["Action"].isin(["BUY", "STRONG WATCH"])].copy()
                if width_subset.empty:
                    continue
                width_subset["Base Category"] = np.where(
                    width_subset["Base Duration Weeks"].between(20, 39), "SWING",
                    np.where(width_subset["Base Duration Weeks"].between(40, 100), "POSITIONAL", "OTHER"))
                width_subset = width_subset[width_subset["Base Category"].isin(["SWING", "POSITIONAL"])]
                # Cross the V8 market filters with independent breakout-candle tests.
                for variant in FILTER_VARIANTS:
                    market_subset = width_subset.copy()
                    keep = []
                    for _, candidate in market_subset.iterrows():
                        symbol = candidate["Symbol"]
                        match = prepared[symbol].index[prepared[symbol]["Date"] == date]
                        keep.append(bool(len(match) and _filter_passes(variant, symbol, prepared[symbol], int(match[-1]), market)))
                    market_subset = market_subset.loc[keep].copy()
                    if market_subset.empty:
                        continue
                    for candle_filter in CANDLE_FILTERS:
                        subset = market_subset.copy()
                        subset = subset.sort_values(["Setup Score", "Base Width %"],
                                                    ascending=[False, True]).drop_duplicates(
                                                        ["Symbol", "Base Category"], keep="first")
                        for _, signal in subset.iterrows():
                            symbol = signal["Symbol"]
                            match = prepared[symbol].index[prepared[symbol]["Date"] == date]
                            if len(match) == 0:
                                continue
                            sig_idx = int(match[-1])
                            signal_dict = signal.to_dict()
                            signal_dict["Width Limit %"] = width
                            signal_dict["Filter Variant"] = variant
                            signal_dict["Candle Filter"] = candle_filter
                            signal_dict["Volume Threshold"] = volume_threshold
                            for horizon in HORIZONS:
                                for exit_variant in ("FIXED_T2", "EMA20_2CLOSE_BE", "EMA20_2CLOSE_PURE"):
                                    key = (width, volume_threshold, variant, candle_filter, exit_variant, signal["Action"], signal["Base Category"], horizon, symbol)
                                    prev = last_exit.get(key)
                                    if prev is not None and date <= prev:
                                        continue
                                    trade = _simulate(symbol, signal_dict, prepared[symbol], sig_idx, horizon, exit_variant, volume_threshold)
                                    if trade is not None:
                                        trades.append(trade)
                                        last_exit[key] = pd.Timestamp(trade["Exit Date"])

    trade_df = pd.DataFrame(trades)
    if not trade_df.empty:
        trade_df["Signal Year"] = pd.to_datetime(trade_df["Signal Date"], errors="coerce").dt.year
    summary = _summarize(trade_df)
    yearly = _summarize(trade_df, include_year=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    trade_df.to_csv(OUTPUT / "v22_trades.csv", index=False)
    summary.to_csv(OUTPUT / "v22_summary.csv", index=False)
    yearly.to_csv(OUTPUT / "v22_yearly_results.csv", index=False)
    # Stress-test the same combined signal stream across risk budgets, capacity and costs.
    portfolio_rows = []
    for max_positions in (5, 10):
        for risk_per_trade in (0.005, 0.0075, 0.01):
            for cost_pct in (0.25, 0.50, 1.00):
                result = _combined_portfolio_simulation(
                    trade_df, max_positions,
                    risk_per_trade=risk_per_trade,
                    cost_pct=cost_pct,
                    max_allocation=0.20
                )
                if not result.empty:
                    portfolio_rows.append(result)
    portfolio = pd.concat(portfolio_rows, ignore_index=True) if portfolio_rows else pd.DataFrame()
    portfolio.to_csv(OUTPUT / "v22_combined_portfolio_results.csv", index=False)
    pd.DataFrame(failures).to_csv(OUTPUT / "v22_failures.csv", index=False)
    pd.DataFrame({"Symbol": list(prepared)}).to_csv(OUTPUT / "v22_stocks_prepared.csv", index=False)
    return trade_df, summary, pd.DataFrame(failures), portfolio


def main():
    _run_accounting_self_test()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    symbols = get_nifty200_stocks()
    if len(symbols) < 180:
        raise RuntimeError(f"Incomplete Nifty 200 universe: {len(symbols)}")
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha connection failed.")
    market_token = get_instrument_token(kite, "NIFTY 200")
    if market_token is None:
        raise RuntimeError("NIFTY 200 index token not found in NSE instrument master.")
    market_raw = get_historical_data(kite, market_token, interval="day", days=1825, symbol="NIFTY 200")
    market_daily = prepare_stock_data(pd.DataFrame(market_raw))
    if market_daily is None or len(market_daily) < 250:
        raise RuntimeError("Insufficient NIFTY 200 benchmark history for regime and relative-strength filters.")
    stock_data, failures = {}, []
    for i, symbol in enumerate(symbols, 1):
        try:
            token = get_instrument_token(kite, symbol)
            if token is None:
                failures.append({"Symbol": symbol, "Error": "Instrument token not found"})
                continue
            candles = get_historical_data(kite, token, interval="day", days=1825)
            frame = pd.DataFrame(candles)
            if not frame.empty:
                stock_data[symbol] = frame
            else:
                failures.append({"Symbol": symbol, "Error": "No historical candles"})
        except Exception as exc:
            failures.append({"Symbol": symbol, "Error": str(exc)})
        finally:
            time.sleep(0.40)
        print(f"[{i}/{len(symbols)}] {symbol}: {len(stock_data)} stocks downloaded")
    if len(stock_data) < 150:
        raise RuntimeError(f"Only {len(stock_data)} stocks downloaded; minimum 150 required.")
    trades, summary, sim_failures, portfolio = run_v22_research(stock_data, market_daily)
    if not sim_failures.empty:
        failures.extend(sim_failures.to_dict("records"))
    pd.DataFrame(failures).to_csv(OUTPUT / "v22_download_and_run_failures.csv", index=False)
    yearly = _summarize(trades, include_year=True)
    yearly.to_csv(OUTPUT / "v22_yearly_results.csv", index=False)
    print("V22 complete. Prepared:", len(stock_data), "Trades:", len(trades), "Benchmark: NIFTY 200")
    print("Portfolio simulation:\\n", portfolio.to_string(index=False) if not portfolio.empty else "No portfolio results.")
    print(summary.to_string(index=False) if not summary.empty else "No qualifying trades.")
    print("Yearly comparison:\\n", yearly.to_string(index=False) if not yearly.empty else "No yearly results.")


if __name__ == "__main__":
    main()
