import io
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_long_term_stocks
from ui_theme import apply_dashboard_theme
from long_term_entry_filters import quality_entry_metrics
from long_term_engine import build_long_term_scan

IST = ZoneInfo("Asia/Kolkata")
HISTORY_DAYS = 1900
REQUEST_DELAY_SECONDS = 0.40
HOLDINGS_COLUMNS = ["Symbol", "Purchase Date", "Purchase Price", "Quantity"]


st.set_page_config(page_title="Long-Term Stock Tracker", page_icon="📈", layout="wide")
apply_dashboard_theme()
st.sidebar.page_link("app.py", label="Daily Overview", icon="🏠")
st.sidebar.page_link("pages/1_Swing_Positional_Scanner.py", label="Short-Term", icon="📈")
st.sidebar.page_link("pages/3_Momentum_Monitor.py", label="Momentum", icon="🚀")
st.sidebar.page_link("pages/4_Long_Term_Stock_Tracker.py", label="Long-Term", icon="📊")
st.title("📈 Long-Term Stock Tracker")
st.caption("Weekly EMA21 reclaim · Fresh BUY signals · Manually recorded long-term holdings · No automatic orders")

if isinstance(st.session_state.get("lt_signals"), pd.DataFrame) and st.session_state.get("lt_scan_time"):
    st.info("Long-Term results from the latest Scan All are loaded. Run a separate scan only if you want an independent refresh.")


with st.expander("Strategy rules and important timing", expanded=False):
    st.markdown(
        """
        - **Setup:** a completed weekly close reclaims EMA21 after the previous completed week closed at or below its EMA21.
        - **Confirmation:** the next completed weekly candle closes above the setup candle's close.
        - **Entry reference:** the following week's open. A signal is only actionable once that week's open is available.
        - **Hold:** remain invested while the exit condition is absent; no fixed profit target or partial selling.
        - **Exit:** two consecutive completed weekly closes below their respective EMA21 values; exit reference is the next week's open.
        - RSI, ADX, EMA20/EMA50, relative strength and entry extension are ranking inputs only. They do not remove otherwise valid signals.
        """
    )
    st.warning("Historical testing used weekly bars and next-week-open execution. Live signals are evaluated only on completed weekly candles; intraday prices are display-only.")

def _completed_daily(candles):
    if not candles:
        return pd.DataFrame()
    d = pd.DataFrame(candles)
    if d.empty or "date" not in d:
        return pd.DataFrame()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].dt.tz is not None:
        d["date"] = d["date"].dt.tz_convert(IST).dt.tz_localize(None)
    d = d.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    now = datetime.now(IST)
    if (now.hour, now.minute) < (15, 45):
        d = d[d["date"].dt.date < now.date()]
    for c in ["open", "high", "low", "close", "volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=["open", "high", "low", "close"]).query("close > 0").reset_index(drop=True)

def _weekly_bars(daily):
    x = daily.set_index("date").sort_index()
    w = x.resample("W-FRI").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum")
    ).dropna(subset=["open", "high", "low", "close"])
    now = datetime.now(IST)
    monday = pd.Timestamp(now.date() - timedelta(days=now.weekday()))
    # After Friday close and throughout the weekend, advance to next week's entry window.
    if now.weekday() >= 5 or (now.weekday() == 4 and (now.hour, now.minute) >= (15, 45)):
        monday += pd.Timedelta(days=7)
    completed = w[w.index < monday].copy()
    if len(completed) < 60:
        return completed, pd.DataFrame()
    completed["EMA21"] = completed["close"].ewm(span=21, adjust=False).mean()
    completed["EMA20"] = completed["close"].ewm(span=20, adjust=False).mean()
    completed["EMA50"] = completed["close"].ewm(span=50, adjust=False).mean()
    tr = pd.concat([
        completed["high"] - completed["low"],
        (completed["high"] - completed["close"].shift()).abs(),
        (completed["low"] - completed["close"].shift()).abs()
    ], axis=1).max(axis=1)
    completed["ATR14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    current_daily = x[x.index >= monday]
    current_open = float(current_daily.iloc[0]["open"]) if not current_daily.empty else np.nan
    current_close = float(current_daily.iloc[-1]["close"]) if not current_daily.empty else np.nan
    current_date = current_daily.index[-1].date() if not current_daily.empty else None
    current = pd.DataFrame([{"Week Open": current_open, "Current Close": current_close, "Current Date": current_date}])
    return completed, current

def _signal_for_symbol(symbol, daily, entry_mode="Existing EMA21"):

    weekly, current = _weekly_bars(daily)
    if len(weekly) < 60:
        return None, {"Symbol": symbol, "Error": "Insufficient completed weekly history"}
    w = weekly.reset_index().rename(columns={"date": "Week"})
    i = len(w) - 1
    # Most recent completed week must be the confirmation candle; older signals are not fresh BUYs.
    setup = i - 1
    if setup < 1:
        return None, None
    reclaimed = (
        float(w.loc[setup, "close"]) > float(w.loc[setup, "EMA21"])
        and float(w.loc[setup - 1, "close"]) <= float(w.loc[setup - 1, "EMA21"])
    )
    confirmed = float(w.loc[i, "close"]) > float(w.loc[setup, "close"])
    if not (reclaimed and confirmed):
        return None, None

    # Optional research entry filter. Existing production rules remain the default.
    setup_close = float(w.loc[setup, "close"])
    ema21_now = float(w.loc[i, "EMA21"])
    ema21_four_weeks_ago = float(w.loc[i-4, "EMA21"]) if i >= 4 else np.nan
    prior_20w_volumes = (
        pd.to_numeric(w.loc[i-20:i-1, "volume"], errors="coerce").tolist()
        if i >= 20 else []
    )
    filter_metrics = quality_entry_metrics(
        ema21_now=ema21_now,
        ema21_four_weeks_ago=ema21_four_weeks_ago,
        candle_high=float(w.loc[i, "high"]),
        candle_low=float(w.loc[i, "low"]),
        confirmation_close=float(w.loc[i, "close"]),
        confirmation_volume=float(w.loc[i, "volume"]) if pd.notna(w.loc[i, "volume"]) else None,
        prior_20_week_volumes=prior_20w_volumes,
    )
    close_position = filter_metrics["close_position"]
    volume_ratio = filter_metrics["volume_ratio"]
    if entry_mode == "Research: EMA21 rising only" and not filter_metrics["ema_rising"]:
        return None, None
    if entry_mode == "Research: EMA21 + candle + volume" and not filter_metrics["passes"]:
        return None, None
    confirm_close = float(w.loc[i, "close"])
    ema21 = float(w.loc[i, "EMA21"])
    atr = float(w.loc[i, "ATR14"]) if pd.notna(w.loc[i, "ATR14"]) else np.nan
    week_open = float(current.iloc[0]["Week Open"])
    cmp = float(current.iloc[0]["Current Close"])
    recovery_atr = (setup_close - float(w.loc[setup, "EMA21"])) / atr if np.isfinite(atr) and atr > 0 else np.nan
    ema21_slope = (ema21 / float(w.loc[i-4, "EMA21"]) - 1) * 100 if i >= 4 and float(w.loc[i-4, "EMA21"]) > 0 else np.nan
    ret13 = (confirm_close / float(w.loc[i-13, "close"]) - 1) * 100 if i >= 13 else np.nan
    ret26 = (confirm_close / float(w.loc[i-26, "close"]) - 1) * 100 if i >= 26 else np.nan
    ext = (cmp / week_open - 1) * 100 if np.isfinite(week_open) and week_open > 0 and np.isfinite(cmp) else np.nan
    return {
        "Symbol": symbol, "Setup Week": pd.Timestamp(w.loc[setup, "Week"]).date(),
        "Confirmation Week": pd.Timestamp(w.loc[i, "Week"]).date(),
        "Confirmation Close": confirm_close, "Entry Week Open": week_open,
        "Current Price": cmp, "EMA21": ema21,
        "Recovery Strength (ATR)": recovery_atr,
        "Confirmation Strength %": (confirm_close / setup_close - 1) * 100,
        "EMA21 Slope 4W %": ema21_slope, "Confirmation Close Position %": close_position * 100 if np.isfinite(close_position) else np.nan,
        "Confirmation Volume / Prior 20W Avg": volume_ratio,
        "13W Return %": ret13, "26W Return %": ret26,
        "Entry Extension %": ext,
        "Entry Status": "BUY - NEXT WEEK OPEN" if np.isfinite(week_open) else "BUY SIGNAL - WAIT FOR NEXT WEEK OPEN",
    }, None

def _rank_signals(df):
    if df.empty:
        return df
    # Cross-sectional percentile ranks: every valid signal remains in the output.
    specs = [
        ("Recovery Strength (ATR)", True, 0.20),
        ("Confirmation Strength %", True, 0.20),
        ("EMA21 Slope 4W %", True, 0.20),
        ("Relative Strength Score", True, 0.20),
        ("Entry Extension %", False, 0.20),
    ]
    for col, ascending, weight in specs:
        vals = pd.to_numeric(df[col], errors="coerce")
        pct = vals.rank(pct=True, ascending=ascending).fillna(0.5) * 100
        df[col + " Rank"] = pct
    df["Rank Score"] = sum(df[col + " Rank"] * weight for col, _, weight in specs)
    return df.sort_values(["Rank Score", "Confirmation Strength %"], ascending=[False, False]).reset_index(drop=True)

def scan_universe(kite, progress, status, entry_mode="Existing EMA21", universe="Nifty 500"):
    symbols = get_long_term_stocks(universe)
    rows, errors, universe_returns = [], [], []
    for idx, symbol in enumerate(symbols, 1):
        status.write(f"Scanning weekly EMA21 setup: {symbol} ({idx}/{len(symbols)})")
        try:
            token = get_instrument_token(kite, symbol)
            if not token:
                raise ValueError("NSE instrument token not found")
            candles = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS, symbol=symbol)
            daily = _completed_daily(candles)
            if len(daily) < 300:
                raise ValueError("Insufficient daily history")
            weekly_all, _current_all = _weekly_bars(daily)
            if len(weekly_all) >= 27:
                c_all = weekly_all["close"]
                universe_returns.append({
                    "Symbol": symbol,
                    "13W Return %": (float(c_all.iloc[-1]) / float(c_all.iloc[-14]) - 1) * 100,
                    "26W Return %": (float(c_all.iloc[-1]) / float(c_all.iloc[-27]) - 1) * 100,
                })
            signal, error = _signal_for_symbol(symbol, daily, entry_mode=entry_mode)
            if signal:
                rows.append(signal)
            if error:
                errors.append(error)
        except Exception as exc:
            errors.append({"Symbol": symbol, "Error": str(exc)})
        progress(idx / len(symbols))
        if idx < len(symbols):
            import time
            time.sleep(REQUEST_DELAY_SECONDS)
    df = pd.DataFrame(rows)
    if not df.empty:
        # Relative strength is measured against the selected universe median,
        # avoiding a dependency on an unavailable benchmark feed.
        universe_df = pd.DataFrame(universe_returns)
        for horizon in ["13W", "26W"]:
            col = horizon + " Return %"
            median = pd.to_numeric(universe_df[col], errors="coerce").median() if not universe_df.empty else 0.0
            df[horizon + f" Excess vs {universe} Median %"] = pd.to_numeric(df[col], errors="coerce") - median
        df["Relative Strength Score"] = (
            df[f"13W Excess vs {universe} Median %"].rank(pct=True).fillna(0.5) * 50
            + df[f"26W Excess vs {universe} Median %"].rank(pct=True).fillna(0.5) * 50
        )
        df = _rank_signals(df)
        df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df, pd.DataFrame(errors), len(symbols)

def normalize_holdings(frame):
    if frame is None or frame.empty:
        return pd.DataFrame(columns=HOLDINGS_COLUMNS)
    x = frame.copy()
    for c in HOLDINGS_COLUMNS:
        if c not in x:
            x[c] = np.nan
    x = x[HOLDINGS_COLUMNS]
    x["Symbol"] = x["Symbol"].astype(str).str.strip().str.upper()
    x["Purchase Date"] = pd.to_datetime(x["Purchase Date"], errors="coerce").dt.date
    x["Purchase Price"] = pd.to_numeric(x["Purchase Price"], errors="coerce")
    x["Quantity"] = pd.to_numeric(x["Quantity"], errors="coerce")
    x = x[(x["Symbol"] != "") & x["Purchase Date"].notna() & (x["Purchase Price"] > 0)]
    return x.reset_index(drop=True)

def holding_review(holdings, kite):
    if holdings.empty:
        return pd.DataFrame()
    rows = []
    for _, h in holdings.iterrows():
        symbol = h["Symbol"]
        try:
            token = get_instrument_token(kite, symbol)
            candles = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS, symbol=symbol)
            daily = _completed_daily(candles)
            weekly, current = _weekly_bars(daily)
            if weekly.empty:
                raise ValueError("Insufficient weekly data")
            last = weekly.iloc[-1]
            two_below = bool(len(weekly) >= 2 and weekly["close"].iloc[-1] < weekly["EMA21"].iloc[-1]
                             and weekly["close"].iloc[-2] < weekly["EMA21"].iloc[-2])
            cmp = float(current.iloc[0]["Current Close"]) if not current.empty else float(last["close"])
            entry_open = float(current.iloc[0]["Week Open"]) if not current.empty else np.nan
            pnl = (cmp / float(h["Purchase Price"]) - 1) * 100
            rows.append({
                "Symbol": symbol, "Purchase Date": h["Purchase Date"],
                "Purchase Price": float(h["Purchase Price"]), "Quantity": h["Quantity"],
                "Current Price": cmp, "P&L %": pnl,
                "Latest Weekly Close": float(last["close"]), "Weekly EMA21": float(last["EMA21"]),
                "Two Weekly Closes Below EMA21": two_below,
                "Status": "EXIT - NEXT WEEK OPEN" if two_below and np.isfinite(entry_open) else
                          ("EXIT TRIGGERED - WAIT FOR NEXT OPEN" if two_below else "HOLD / RUNNING"),
            })
        except Exception as exc:
            rows.append({"Symbol": symbol, "Purchase Date": h["Purchase Date"],
                         "Purchase Price": h["Purchase Price"], "Quantity": h["Quantity"],
                         "Status": "DATA ERROR", "Error": str(exc)})
    return pd.DataFrame(rows)

st.subheader("1. Fresh BUY signals")
st.write("A new signal appears only when the latest completed weekly candle confirms the EMA21 reclaim. All qualifying stocks are displayed; ranking never caps the list.")
selected_universe = st.selectbox(
    "Long-Term universe",
    ["Nifty 500", "Nifty 200"],
    index=0 if st.session_state.get("lt_universe", "Nifty 500") == "Nifty 500" else 1,
    help="This selection affects only Long-Term. Swing & Positional remains Nifty 200 and Momentum remains F&O."
)
has_scan_all_long_term = (
    isinstance(st.session_state.get("lt_signals"), pd.DataFrame)
    and bool(st.session_state.get("lt_scan_time"))
    and st.session_state.get("combined_scan_complete")
    and st.session_state.get("lt_universe", "Nifty 200") == selected_universe
)
if has_scan_all_long_term:
    entry_mode = st.session_state.get("lt_entry_mode", "Existing EMA21")
    st.caption(f"Using Scan All results · Universe: {selected_universe} · Entry strategy: {entry_mode}")
    st.info("These results match the selected Long-Term universe. Run Scan All from Daily Overview to refresh all scanners.")
else:
    entry_mode = st.radio(
        "Entry strategy",
        ["Existing EMA21", "Research: EMA21 rising only", "Research: EMA21 + candle + volume"],
        index=0,
        horizontal=True,
        help=("Existing EMA21 is the current default. Research modes are experimental and can reduce signals.")
    )
    if entry_mode.startswith("Research:"):
        st.warning("Experimental research mode. It may reduce signals or miss valid long-term winners. Existing exit rules are unchanged.")
    if st.button("Run Long-Term Scan", type="primary", use_container_width=True):
        kite, profile = connect_zerodha()
        if kite is None:
            st.error("Zerodha is not connected or the access token has expired. Reconnect from Trade Radar.")
        else:
            p = st.progress(0)
            s = st.empty()
            try:
                signals, errors, total = scan_universe(kite, p.progress, s, entry_mode=entry_mode, universe=selected_universe)
                st.session_state["lt_entry_mode"] = entry_mode
                st.session_state["lt_universe"] = selected_universe
                st.session_state["lt_signals"] = signals
                st.session_state["lt_errors"] = errors
                st.session_state["lt_scan_count"] = total
                st.session_state["lt_scan_time"] = datetime.now(IST).strftime("%d-%b-%Y %I:%M %p")
                s.success(f"Completed weekly EMA21 scan: {total} stocks checked; {len(signals)} fresh BUY signals.")
            except Exception as exc:
                st.error(f"Scan failed: {exc}")

signals = st.session_state.get("lt_signals", pd.DataFrame())
signals_match_universe = st.session_state.get("lt_universe", selected_universe) == selected_universe
if isinstance(signals, pd.DataFrame) and not signals.empty and signals_match_universe:
    st.success(f"{len(signals)} qualifying BUY signal(s) — all shown, ranked by strength.")
    st.caption(f"Entry strategy used: {st.session_state.get('lt_entry_mode', 'Existing EMA21')}")
    display_cols = ["Rank", "Symbol", "Entry Status", "Entry Week Open", "Current Price",
                    "Confirmation Strength %", "Recovery Strength (ATR)", "EMA21 Slope 4W %",
                    "Confirmation Close Position %", "Confirmation Volume / Prior 20W Avg",
                    "13W Return %", "26W Return %", "Entry Extension %", "Rank Score"]
    st.dataframe(signals[[c for c in display_cols if c in signals]], use_container_width=True, hide_index=True)
elif "lt_signals" in st.session_state and signals_match_universe:
    st.info("No fresh EMA21 BUY signals currently qualify. The result is intentionally empty; no quota is filled.")
elif "lt_signals" in st.session_state:
    st.info("The loaded results belong to a different Long-Term universe. Run Scan All or Run Long-Term Scan to refresh this selection.")
if "lt_scan_time" in st.session_state:
    st.caption(f"Last scan: {st.session_state['lt_scan_time']} · {st.session_state.get('lt_scan_count', 0)} stocks checked")
errors = st.session_state.get("lt_errors", pd.DataFrame())
if isinstance(errors, pd.DataFrame) and not errors.empty:
    with st.expander(f"Data issues ({len(errors)})"):
        st.dataframe(errors, use_container_width=True, hide_index=True)

st.divider()
st.subheader("2. LONG-TERM HOLD / RUNNING and EXIT")
st.write("Add only stocks you actually purchased. Holdings are reviewed independently of the fresh BUY list, so a strong runner remains visible even after moving far above EMA21.")
uploaded = st.file_uploader("Import your holdings CSV (to restore/update your tracker)", type=["csv"], key="lt_holdings_upload")
if uploaded is not None:
    try:
        st.session_state["lt_holdings"] = normalize_holdings(pd.read_csv(uploaded))
    except Exception as exc:
        st.error(f"Could not read holdings CSV: {exc}")
if "lt_holdings" not in st.session_state:
    st.session_state["lt_holdings"] = pd.DataFrame(columns=HOLDINGS_COLUMNS)
edited = st.data_editor(
    st.session_state["lt_holdings"], num_rows="dynamic", use_container_width=True,
    hide_index=True, key="lt_holdings_editor",
    column_config={
        "Symbol": st.column_config.TextColumn("Symbol", help="NSE trading symbol"),
        "Purchase Date": st.column_config.DateColumn("Purchase Date"),
        "Purchase Price": st.column_config.NumberColumn("Purchase Price", min_value=0.01, format="%.2f"),
        "Quantity": st.column_config.NumberColumn("Quantity (optional)", min_value=0.0, format="%.2f"),
    }
)
st.session_state["lt_holdings"] = normalize_holdings(edited)
csv_bytes = st.session_state["lt_holdings"].to_csv(index=False).encode("utf-8")
st.download_button("Download / save holdings CSV", data=csv_bytes, file_name="long_term_stock_holdings.csv", mime="text/csv", use_container_width=True)
st.caption("Persistence note: this app does not currently have a durable user database. Download the CSV after editing and upload it again in a later session; session memory alone is not permanent.")

if st.button("Review My Holdings", use_container_width=True):
    holdings = st.session_state["lt_holdings"]
    if holdings.empty:
        st.info("Add at least one purchased stock above before reviewing holdings.")
    else:
        kite, profile = connect_zerodha()
        if kite is None:
            st.error("Zerodha is not connected or the access token has expired.")
        else:
            p = st.progress(0)
            s = st.empty()
            results = []
            for idx, (_, h) in enumerate(holdings.iterrows(), 1):
                s.write(f"Reviewing holding: {h['Symbol']} ({idx}/{len(holdings)})")
                try:
                    token = get_instrument_token(kite, h["Symbol"])
                    candles = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS, symbol=h["Symbol"])
                    daily = _completed_daily(candles)
                    weekly, current = _weekly_bars(daily)
                    if weekly.empty:
                        raise ValueError("Insufficient weekly data")
                    last = weekly.iloc[-1]
                    exit_signal = bool(len(weekly) >= 2 and weekly["close"].iloc[-1] < weekly["EMA21"].iloc[-1]
                                       and weekly["close"].iloc[-2] < weekly["EMA21"].iloc[-2])
                    current_price = float(current.iloc[0]["Current Close"]) if not current.empty else float(last["close"])
                    next_open = float(current.iloc[0]["Week Open"]) if not current.empty else np.nan
                    results.append({
                        "Symbol": h["Symbol"], "Purchase Date": h["Purchase Date"],
                        "Purchase Price": float(h["Purchase Price"]), "Quantity": h["Quantity"],
                        "Current Price": current_price,
                        "P&L %": (current_price / float(h["Purchase Price"]) - 1) * 100,
                        "Latest Weekly Close": float(last["close"]), "Weekly EMA21": float(last["EMA21"]),
                        "Two Weekly Closes Below EMA21": exit_signal,
                        "Exit Reference (Next Open)": next_open,
                        "Status": ("EXIT - NEXT WEEK OPEN" if exit_signal and np.isfinite(next_open)
                                   else ("EXIT TRIGGERED - WAIT FOR NEXT OPEN" if exit_signal else "HOLD / RUNNING"))
                    })
                except Exception as exc:
                    results.append({"Symbol": h["Symbol"], "Status": "DATA ERROR", "Error": str(exc)})
                p.progress(idx / len(holdings))
            review = pd.DataFrame(results)
            st.session_state["lt_review"] = review
            s.success("Holdings review completed.")
review = st.session_state.get("lt_review", pd.DataFrame())
if isinstance(review, pd.DataFrame) and not review.empty:
    st.dataframe(review, use_container_width=True, hide_index=True)
    st.caption("Exit status is a rule-based alert, not an order. Confirm the next-week opening price and liquidity before acting.")
