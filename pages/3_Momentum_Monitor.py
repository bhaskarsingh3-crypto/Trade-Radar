import io
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from ui_theme import apply_dashboard_theme
from momentum_engine import (
    completed_daily_data,
    calculate_stock_metrics,
    build_momentum_ranking,
    TOP_LEADERS,
    MAX_ENTRY_EXTENSION_PCT,
    IST,
)
from scan_state import hydrate_scan_results, publish_scan_results


PAGE_TITLE = "Nifty 200 Momentum Monitor"
HISTORY_DAYS = 1900
REQUEST_DELAY_SECONDS = 0.40
VOLATILITY_DAYS = 252


st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🚀",
    layout="wide"
)

apply_dashboard_theme()
hydrate_scan_results()
st.sidebar.markdown("[🏠 Daily Overview](/)")
st.sidebar.page_link("pages/1_Swing_Positional_Scanner.py", label="Short-Term", icon="📈")
st.sidebar.page_link("pages/3_Momentum_Monitor.py", label="Momentum", icon="🚀")
st.sidebar.page_link("pages/4_Long_Term_Stock_Tracker.py", label="Long-Term", icon="📊")

st.title("🚀 Momentum Monitor")
st.caption("Nifty 200 · Monthly relative and absolute strength · Completed prior-month prices")


with st.expander("About this scanner and its limitations", expanded=False):
    st.write("Monitoring only — no automatic orders or guaranteed BUY signals. Each monthly review selects up to two of the strongest qualified momentum leaders. Existing holdings are reviewed for trend deterioration. The ranking uses a Nifty 200 F&O universe and is not an official NSE index replication. New BUY entries require a completed daily close no more than 10% above the daily 20 EMA. A completed daily close below the 200 DMA is the SELL trigger; 50 DMA weakness is REVIEW only.")



def build_emerging_leaders(daily_history, current_ranked):
    """Rank improving stocks outside the established top-30 cohort.

    Uses completed month-end cross-sectional ranks; no look-ahead data.
    This is a watchlist only, never a BUY signal.
    """
    if current_ranked.empty or not daily_history:
        return pd.DataFrame()

    monthly_rows = []
    monthly_by_symbol = {}
    for symbol, daily in daily_history.items():
        data = daily[["date", "close"]].copy()
        data["date"] = pd.to_datetime(data["date"])
        data = data.sort_values("date").drop_duplicates("date", keep="last")
        monthly = data.groupby(data["date"].dt.to_period("M"))["close"].last().dropna()
        monthly_by_symbol[symbol] = (data, monthly)

    all_periods = sorted(set(p for _, monthly in monthly_by_symbol.values() for p in monthly.index))
    for period in all_periods:
        for symbol, (data, monthly) in monthly_by_symbol.items():
            if period not in monthly.index or period - 6 not in monthly.index or period - 12 not in monthly.index:
                continue
            anchor_rows = data.loc[data["date"].dt.to_period("M") == period, "date"]
            if anchor_rows.empty:
                continue
            anchor_date = anchor_rows.max()
            closes = data.loc[data["date"] <= anchor_date, "close"].astype(float)
            log_returns = np.log(closes / closes.shift(1)).dropna().tail(VOLATILITY_DAYS)
            if len(log_returns) < VOLATILITY_DAYS:
                continue
            volatility = float(log_returns.std(ddof=1) * np.sqrt(252))
            if not np.isfinite(volatility) or volatility <= 0:
                continue
            p0, p6, p12 = float(monthly[period]), float(monthly[period-6]), float(monthly[period-12])
            if min(p0, p6, p12) <= 0:
                continue
            r6, r12 = p0 / p6 - 1, p0 / p12 - 1
            monthly_rows.append({
                "Symbol": symbol, "Period": period,
                "A6": r6 / volatility, "A12": r12 / volatility
            })

    raw = pd.DataFrame(monthly_rows)
    if raw.empty:
        return pd.DataFrame()

    ranked_periods = {}
    for period, group in raw.groupby("Period"):
        g = group.copy()
        for source, target in [("A6", "Z6"), ("A12", "Z12")]:
            sd = g[source].std(ddof=0)
            g[target] = 0.0 if not np.isfinite(sd) or sd == 0 else (g[source] - g[source].mean()) / sd
        z = 0.5 * g["Z6"] + 0.5 * g["Z12"]
        g["Score"] = np.where(z >= 0, 1 + z, 1 / (1 - z))
        g = g.sort_values(["Score", "A12"], ascending=False).reset_index(drop=True)
        g["Historical Rank"] = np.arange(1, len(g) + 1)
        ranked_periods[period] = g.set_index("Symbol")[["Historical Rank", "A6"]]

    latest_date = max(pd.Timestamp(d["date"].iloc[-1]) for d in daily_history.values() if not d.empty)
    anchor = latest_date.to_period("M") - 1
    current = ranked_periods.get(anchor)
    one_month = ranked_periods.get(anchor - 1)
    three_month = ranked_periods.get(anchor - 3)
    if current is None or one_month is None or three_month is None:
        return pd.DataFrame()

    rows = []
    live = current_ranked.set_index("Symbol")
    for symbol in current.index:
        if symbol not in live.index or symbol not in one_month.index or symbol not in three_month.index:
            continue
        stock = live.loc[symbol]
        rank_now = int(current.loc[symbol, "Historical Rank"])
        rank_1m = int(one_month.loc[symbol, "Historical Rank"])
        rank_3m = int(three_month.loc[symbol, "Historical Rank"])
        change_1m = rank_1m - rank_now
        change_3m = rank_3m - rank_now
        acceleration_6m = float(current.loc[symbol, "A6"] - one_month.loc[symbol, "A6"])
        close = float(stock["Close"])
        above_50 = close > float(stock["50 DMA"])
        rising_50 = bool(stock["Rising 50 DMA"])
        positive_6m = float(stock["6M Return %"]) > 0
        if rank_now <= TOP_LEADERS or not positive_6m or not above_50 or not rising_50:
            continue
        if change_1m <= 0 and change_3m <= 0 and acceleration_6m <= 0:
            continue
        rows.append({
            "Symbol": symbol, "Current Rank": rank_now,
            "Rank 1M Ago": rank_1m, "Rank 3M Ago": rank_3m,
            "Rank Gain 1M": change_1m, "Rank Gain 3M": change_3m,
            "6M Momentum Acceleration": acceleration_6m,
            "6M Return %": float(stock["6M Return %"]),
            "12M Return %": float(stock["12M Return %"]),
            "Close": close, "50 DMA": float(stock["50 DMA"]),
            "Momentum Score": float(stock["Momentum Score"])
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    # Percentile components are cross-sectional and do not alter the established rank.
    result["Momentum Percentile"] = result["Momentum Score"].rank(pct=True)
    result["1M Rank Percentile"] = result["Rank Gain 1M"].rank(pct=True)
    result["3M Rank Percentile"] = result["Rank Gain 3M"].rank(pct=True)
    result["Acceleration Percentile"] = result["6M Momentum Acceleration"].rank(pct=True)
    result["Emerging Score"] = 100 * (
        0.40 * result["Momentum Percentile"]
        + 0.25 * result["1M Rank Percentile"]
        + 0.20 * result["3M Rank Percentile"]
        + 0.15 * result["Acceleration Percentile"]
    )
    return result.sort_values(
        ["Emerging Score", "Rank Gain 1M", "Rank Gain 3M"],
        ascending=False
    ).head(10).reset_index(drop=True)



def build_momentum_holding_status(holdings, daily_history, ranked):
    """Weekly HOLD / REVIEW / SELL assessment for manually tracked momentum holdings."""
    rows = []
    if holdings is None or holdings.empty:
        return pd.DataFrame()

    rank_map = {}
    if isinstance(ranked, pd.DataFrame) and not ranked.empty:
        rank_map = ranked.set_index("Symbol")["Rank"].to_dict()

    for _, holding in holdings.iterrows():
        symbol = str(holding.get("Symbol", "")).strip().upper()
        if not symbol:
            continue

        daily = daily_history.get(symbol)
        if daily is None or len(daily) < 220:
            rows.append({
                "Symbol": symbol, "Current Rank": rank_map.get(symbol, np.nan),
                "Action": "DATA NEEDED",
                "Reason": "Run a scan with this holding included; 220 sessions are needed."
            })
            continue

        close_series = daily["close"].astype(float).reset_index(drop=True)
        close = float(close_series.iloc[-1])
        ma50 = float(close_series.tail(50).mean())
        ma200 = float(close_series.tail(200).mean())
        ma50_20_sessions_ago = float(close_series.iloc[-70:-20].mean())
        rising_50 = ma50 > ma50_20_sessions_ago
        previous_50 = float(close_series.iloc[-51:-1].mean())
        below_50_twice = bool(
            close < ma50 and float(close_series.iloc[-2]) < previous_50
        )
        current_rank = rank_map.get(symbol, np.nan)

        # Do not sell on RSI or one weak candle. Require structural deterioration.
        if close < ma200:
            action = "SELL"
            reason = "Completed daily close below the 200 DMA: long-term trend breakdown."
        elif below_50_twice:
            action = "REVIEW"
            reason = "Two closes below the 50 DMA: monitor closely; SELL only on a completed close below the 200 DMA."
        elif not np.isfinite(current_rank) or current_rank > TOP_LEADERS:
            action = "REVIEW"
            reason = "No longer in the top-30 momentum leadership group; check next weekly review."
        else:
            action = "HOLD"
            reason = "Long-term trend remains intact; continue riding the momentum."

        entry_price = pd.to_numeric(
            pd.Series([holding.get("Entry Price", np.nan)]), errors="coerce"
        ).iloc[0]
        pnl_pct = (
            (close / float(entry_price) - 1.0) * 100
            if pd.notna(entry_price) and float(entry_price) > 0 else np.nan
        )
        rows.append({
            "Symbol": symbol,
            "Entry Price": entry_price,
            "Close": close,
            "P/L %": pnl_pct,
            "Current Rank": current_rank,
            "50 DMA": ma50,
            "200 DMA": ma200,
            "50 DMA Rising": rising_50,
            "Action": action,
            "Reason": reason
        })
    return pd.DataFrame(rows)


def fmt_pct(value):
    return f"{value:+.1f}%"


def show_table(df):
    if df.empty:
        st.info("No stocks in this group on the latest scan.")
        return

    view = df.copy()
    for col in ["Close", "20 EMA", "50 DMA", "150 DMA", "200 DMA"]:
        view[col] = view[col].map(lambda x: f"₹{x:,.2f}")
    if "20 EMA Distance %" in view.columns:
        view["20 EMA Distance %"] = view["20 EMA Distance %"].map(fmt_pct)
    for col in ["1M Return %", "6M Return %", "12M Return %", "Annual Volatility %"]:
        view[col] = view[col].map(fmt_pct)
    if "Supertrend 10,2" in view.columns:
        view["Supertrend 10,2"] = view["Supertrend 10,2"].map(lambda x: f"₹{x:,.2f}")
    if "RSI 14" in view.columns:
        view["RSI 14"] = view["RSI 14"].map(lambda x: f"{x:.1f}")
    view["Momentum Score"] = view["Momentum Score"].map(lambda x: f"{x:.2f}")
    view["Rank"] = view["Rank"].astype(int)

    columns = [
        "Rank", "Symbol", "Status", "Trend Status", "Close", "6M Return %",
        "12M Return %", "Momentum Score", "1M Return %", "20 EMA Distance %", "Entry Risk", "RSI 14", "Runner Trend",
        "Supertrend 10,2", "20 EMA", "50 DMA", "150 DMA", "200 DMA",
        "200 DMA Rising", "Momentum As Of", "Momentum Price Date", "Latest Date"
    ]
    st.dataframe(
        view[[c for c in columns if c in view.columns]],
        use_container_width=True,
        hide_index=True
    )


def make_momentum_excel_export(buy, leaders, holdings, scan_time):
    """Create a multi-sheet Excel workbook from the weekly momentum review."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame({"Last Review": [scan_time]}).to_excel(
            writer, sheet_name="Review Info", index=False
        )
        for sheet_name, frame in [
            ("Weekly BUY", buy), ("Rising Leaders", leaders), ("Holdings", holdings)
        ]:
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
    output.seek(0)
    return output.getvalue()


# A completed Scan All already contains the Momentum ranking. Show that snapshot
# first and do not invite the user to run the same Momentum scan a second time.
has_saved_momentum_snapshot = (
    isinstance(st.session_state.get("momentum_results"), pd.DataFrame)
    and bool(st.session_state.get("momentum_scan_time"))
)

review_month = pd.Timestamp(datetime.now(IST).date()).to_period("M") - 1
if has_saved_momentum_snapshot:
    snapshot = st.session_state["momentum_results"]
    fresh = (not snapshot.empty and "Momentum As Of" in snapshot
             and "Momentum Price Date" in snapshot
             and pd.to_datetime(snapshot["Momentum As Of"]).dt.to_period("M").eq(review_month).all())
    if fresh:
        st.success(f"FRESH {review_month} momentum ranking · Price data through {snapshot['Momentum Price Date'].max()}")
    else:
        st.warning(f"OLD / UNVERIFIED snapshot — not confirmed for {review_month}. Do not treat it as this month's selection.")
    if st.button("Force fresh Momentum ranking", use_container_width=True):
        for key in ("momentum_results", "momentum_scan_time", "momentum_daily_history", "momentum_errors"):
            st.session_state.pop(key, None)
        st.session_state["momentum_force_refresh"] = True
        st.rerun()

if has_saved_momentum_snapshot:
    st.success(
        f"Momentum results from Scan All are loaded · "
        f"Last scan: {st.session_state['momentum_scan_time']}. "
        "No separate Momentum scan is required."
    )
else:
    st.subheader("Scan universe")
    if st.session_state.get("momentum_force_refresh") and not st.session_state.get("momentum_universe"):
        try:
            st.session_state["momentum_universe"] = get_nifty200_stocks()
        except Exception as exc:
            st.error(f"Unable to load universe: {exc}")
            st.session_state.pop("momentum_force_refresh", None)
    if st.button("Load Nifty 200 universe"):
        try:
            st.session_state["momentum_universe"] = get_nifty200_stocks()
            st.success(
                f'{len(st.session_state["momentum_universe"])} Nifty 200 symbols loaded.'
            )
        except Exception as exc:
            st.error(f"Unable to load Nifty 200: {exc}")

    symbols = st.session_state.get("momentum_universe", [])
    if symbols:
        st.caption(f"{len(symbols)} Nifty 200 symbols loaded. F&O eligibility is checked from Zerodha's current NFO instrument master when the scan starts.")
    else:
        st.caption("Load the Nifty 200 universe to begin.")

    st.caption(
        "Scoring follows the published NSE Nifty200 Momentum 30 formula: month-end "
        "6M and 12M returns divided by one-year annualised daily log-return volatility; "
        "cross-sectional z-scores combined 50/50 and converted to a Normalized Momentum "
        "Score. Current Nifty 200 F&O eligibility and one-year history are checked. "
        "The monthly review selects up to two leaders from the top-30 qualified momentum cohort; it is not an official index reconstitution or weight calculation."
    )

    scan_clicked = st.button(
        "Run Momentum Scan",
        type="primary",
        use_container_width=True,
        disabled=not bool(symbols)
    )

    scan_clicked = scan_clicked or (bool(st.session_state.get("momentum_force_refresh")) and bool(symbols))
    if scan_clicked:
        st.session_state.pop("momentum_force_refresh", None)
        kite, profile = connect_zerodha()
        if kite is None:
            st.error("Zerodha connection failed. Check API key and access token.")
        else:
            metrics = []
            daily_history = {}
            errors = []
            progress = st.progress(0)
            status = st.empty()

            try:
                nfo_master = pd.DataFrame(kite.instruments("NFO"))
                required_nfo = {"name", "instrument_type"}
                if not required_nfo.issubset(nfo_master.columns):
                    raise ValueError("NFO instrument master is missing underlying or instrument type fields")
                fno_symbols = set(
                    nfo_master.loc[
                        nfo_master["instrument_type"].astype(str).str.upper().eq("FUT"),
                        "name"
                    ].astype(str).str.strip().str.upper()
                )
                ranked_universe_symbols = set(s for s in symbols if s in fno_symbols)
                eligible_symbols = list(ranked_universe_symbols)
                held = st.session_state.get("momentum_holdings", pd.DataFrame())
                held_symbols = []
                if held is not None and not held.empty and "Symbol" in held.columns:
                    held_symbols = [
                        str(value).strip().upper()
                        for value in held["Symbol"].dropna().tolist()
                        if str(value).strip()
                    ]
                eligible_symbols = list(dict.fromkeys(eligible_symbols + held_symbols))
            except Exception as exc:
                st.error(f"Could not verify NSE F&O eligibility. Scan stopped rather than using an incomplete universe: {exc}")
                eligible_symbols = []

            if not eligible_symbols:
                st.error("No eligible Nifty 200 F&O underlyings were found. Check Zerodha's NFO instrument master.")
            else:
                st.info(f"Scanning {len(eligible_symbols)} symbols: current Nifty 200 F&O candidates plus manually tracked holdings. Held stocks remain monitored even if they leave the scanner universe.")

            for i, symbol in enumerate(eligible_symbols, start=1):
                status.write(f"Scanning {symbol} ({i}/{len(eligible_symbols)})...")
                try:
                    token = get_instrument_token(kite, symbol)
                    if token is None:
                        errors.append({"Symbol": symbol, "Error": "NSE instrument token not found"})
                    else:
                        candles = get_historical_data(
                            kite,
                            token,
                            interval="day",
                            days=HISTORY_DAYS,
                            symbol=symbol
                        )
                        daily = completed_daily_data(candles)
                        if daily.empty:
                            errors.append({"Symbol": symbol, "Error": "No usable daily history"})
                        else:
                            daily_history[symbol] = daily.copy()
                            if symbol in ranked_universe_symbols:
                                result, reason = calculate_stock_metrics(symbol, daily)
                                if result is not None:
                                    metrics.append(result)
                                else:
                                    errors.append({"Symbol": symbol, "Error": reason})
                except Exception as exc:
                    errors.append({"Symbol": symbol, "Error": str(exc)})

                progress.progress(i / len(eligible_symbols))
                if i < len(eligible_symbols):
                    time.sleep(REQUEST_DELAY_SECONDS)

            ranked = build_momentum_ranking(metrics)
            st.session_state["momentum_daily_history"] = daily_history
            st.session_state["momentum_results"] = ranked
            st.session_state["momentum_errors"] = pd.DataFrame(errors)
            st.session_state["momentum_scan_time"] = datetime.now(IST).strftime(
                "%d-%b-%Y %I:%M %p"
            )
            publish_scan_results({
                "momentum_daily_history": daily_history,
                "momentum_results": ranked,
                "momentum_errors": pd.DataFrame(errors),
                "momentum_scan_time": st.session_state["momentum_scan_time"],
            })
            status.success("Momentum scan completed.")

if "momentum_results" in st.session_state:
    df = st.session_state["momentum_results"]
    errors = st.session_state.get("momentum_errors", pd.DataFrame())
    emerging = st.session_state.get("emerging_leaders", pd.DataFrame())

    st.divider()
    st.subheader("Latest momentum monitor")
    st.caption(f"Last scan: {st.session_state.get('momentum_scan_time', 'N/A')}")

    buy = df[df["Status"] == "BUY"].head(2).copy() if not df.empty else pd.DataFrame()
    leaders = df[df["Status"] == "RISING LEADER"].head(TOP_LEADERS).copy() if not df.empty else pd.DataFrame()

    c1, c2 = st.columns(2)
    c1.metric("Monthly BUY candidates", len(buy))
    c2.metric("Other qualified leaders", len(leaders))

    buy_tab, leaders_tab = st.tabs(["MONTHLY BUY", "TOP 30 RANKINGS"])
    with buy_tab:
        st.caption("Up to two highest-ranked qualified leaders. Breakout is not compulsory; candidates more than 10% above the daily 20 EMA are held back from BUY to avoid chasing an extended move.")
        show_table(buy)
    with leaders_tab:
        st.caption("Other top-30 stocks with positive 6M/12M momentum and a confirmed rising trend. These remain on watch for future weekly reviews.")
        show_table(df.head(30))

    excel_data = make_momentum_excel_export(
        buy, leaders, pd.DataFrame(), st.session_state.get("momentum_scan_time", "N/A")
    )
    st.download_button(
        "Download Momentum Scan Excel",
        data=excel_data,
        file_name="momentum_monitor.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

    st.divider()
    st.divider()
    st.subheader("Momentum Holdings — HOLD / REVIEW / SELL")
    st.caption("Add the stocks you actually own. The list is saved between sessions by downloading the CSV and uploading it at your next review. Exit alerts are based on completed daily closes; this tracker does not place orders.")
    if "momentum_holdings" not in st.session_state:
        st.session_state["momentum_holdings"] = pd.DataFrame(
            columns=["Symbol", "Added Date", "Entry Price"]
        )

    uploaded_holdings = st.file_uploader(
        "Load saved momentum holdings CSV", type=["csv"], key="momentum_holdings_csv_upload"
    )
    if uploaded_holdings is not None:
        try:
            loaded = pd.read_csv(uploaded_holdings)
            required = ["Symbol"]
            if not all(column in loaded.columns for column in required):
                st.error("CSV must contain a Symbol column.")
            else:
                if "Added Date" not in loaded.columns:
                    loaded["Added Date"] = ""
                if "Entry Price" not in loaded.columns:
                    loaded["Entry Price"] = np.nan
                st.session_state["momentum_holdings"] = loaded[
                    ["Symbol", "Added Date", "Entry Price"]
                ].copy()
                st.success("Momentum holdings loaded.")
        except Exception as exc:
            st.error(f"Could not read holdings CSV: {exc}")

    edited_holdings = st.data_editor(
        st.session_state["momentum_holdings"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="momentum_holdings_editor",
        column_config={
            "Symbol": st.column_config.TextColumn("Symbol"),
            "Added Date": st.column_config.TextColumn("Added Date (YYYY-MM-DD)"),
            "Entry Price": st.column_config.NumberColumn("Entry Price (optional)", min_value=0.0, format="%.2f")
        }
    )
    st.session_state["momentum_holdings"] = edited_holdings
    holding_status = build_momentum_holding_status(
        st.session_state["momentum_holdings"],
        st.session_state.get("momentum_daily_history", {}),
        st.session_state.get("momentum_results", pd.DataFrame())
    )
    if holding_status.empty:
        st.info("Add your current momentum holdings above. Their HOLD / REVIEW / SELL status will appear after the next scan.")
    else:
        st.dataframe(holding_status, use_container_width=True, hide_index=True)
        sells = holding_status[holding_status["Action"] == "SELL"]["Symbol"].tolist()
        reviews = holding_status[holding_status["Action"] == "REVIEW"]["Symbol"].tolist()
        if sells:
            st.error("SELL — confirmed trend deterioration: " + ", ".join(sells))
        if reviews:
            st.warning("REVIEW — momentum leadership or trend is weakening: " + ", ".join(reviews))

    st.download_button(
        "Download momentum holdings CSV",
        data=st.session_state["momentum_holdings"].to_csv(index=False).encode("utf-8"),
        file_name="momentum_holdings.csv",
        mime="text/csv"
    )


    if not errors.empty:
        with st.expander(f"Data issues ({len(errors)})"):
            st.dataframe(errors, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Method reference: NSE Indices, Methodology Document for Equity Indices "
    "(March 2026), Nifty200 Momentum 30. Scores use month-end observations and "
    "the published 1-year daily-volatility formula. The monitor applies current F&O "
    "underlying eligibility and a one-year history check, but does not calculate official "
    "free-float weights, stock caps, corporate-action adjustments, or June/December "
    "rank-buffer reconstitution. Zerodha historical closes may not match NSE's official "
    "corporate-action-adjusted index data exactly. Historical results do not guarantee future returns."
)
