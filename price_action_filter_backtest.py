"""Independent market-regime and relative-strength test for the strong-close setup."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from zerodha_data import connect_zerodha, get_historical_data
from price_action_backtest import (PILOT_STOCKS, HISTORY_DAYS, SETUP_NAMES, normalize_ohlc, add_daily_indicators, build_signals, backtest_stock)

OUT = Path('price_action_filter_results')
SETUP = SETUP_NAMES[2]
INDEX_CANDIDATES = {'NIFTY 200', 'NIFTY200'}

def completed_candles(df):
    now = pd.Timestamp.now(tz='Asia/Kolkata')
    if now.hour < 15 or (now.hour == 15 and now.minute < 45):
        return df[df.index.date < now.date()]
    return df

def summarize(trades):
    cols = ['Filter', 'Holding Sessions', 'Trades', 'Win Rate %', 'Average Net Return %', 'Profit Factor', 'Stopped Out']
    if not trades:
        return pd.DataFrame(columns=cols)
    d = pd.DataFrame(trades)
    out = []
    for (f, h), g in d.groupby(['Filter', 'Holding Sessions']):
        wins = g.loc[g['Net Return %'] > 0, 'Net Return %']
        losses = g.loc[g['Net Return %'] < 0, 'Net Return %']
        loss_sum = abs(losses.sum())
        out.append({'Filter': f, 'Holding Sessions': h, 'Trades': len(g),
                    'Win Rate %': round((g['Net Return %'] > 0).mean() * 100, 2),
                    'Average Net Return %': round(g['Net Return %'].mean(), 4),
                    'Profit Factor': round(wins.sum() / loss_sum, 3) if loss_sum else np.nan,
                    'Stopped Out': int(g['Stopped Out'].sum())})
    return pd.DataFrame(out, columns=cols).sort_values(['Holding Sessions', 'Filter'])

def main():
    OUT.mkdir(exist_ok=True)
    kite, profile = connect_zerodha()
    if kite is None:
        raise RuntimeError('Zerodha authentication failed; stopping before stock loop')
    instruments = kite.instruments('NSE')
    by_symbol = {str(x.get('tradingsymbol', '')).strip().upper(): x for x in instruments}
    benchmark = next((by_symbol[x] for x in INDEX_CANDIDATES if x in by_symbol), None)
    if benchmark is None:
        raise RuntimeError('NIFTY 200 index instrument not found in Zerodha NSE instrument master')
    index_symbol = benchmark['tradingsymbol']
    raw = get_historical_data(kite, int(benchmark['instrument_token']), interval='day', days=HISTORY_DAYS, symbol=index_symbol)
    b = completed_candles(normalize_ohlc(raw))
    if len(b) < 100:
        raise RuntimeError('Insufficient NIFTY 200 benchmark history')
    b['ema50'] = b['close'].ewm(span=50, adjust=False).mean()
    b['market_ok'] = (b['close'] > b['ema50']) & (b['ema50'] > b['ema50'].shift(10))
    b['benchmark_ret20'] = b['close'].pct_change(20)
    all_rows, failures = [], []
    for n, symbol in enumerate(PILOT_STOCKS, 1):
        print(f'[{n}/{len(PILOT_STOCKS)}] {symbol}', flush=True)
        try:
            item = by_symbol.get(symbol.upper())
            if item is None:
                failures.append({'Symbol': symbol, 'Reason': 'Instrument token not found'}); continue
            raw_stock = get_historical_data(kite, int(item['instrument_token']), interval='day', days=HISTORY_DAYS, symbol=symbol)
            d = completed_candles(normalize_ohlc(raw_stock))
            if len(d) < 100:
                failures.append({'Symbol': symbol, 'Reason': 'Insufficient history'}); continue
            d = build_signals(add_daily_indicators(d))
            bm = b[['market_ok', 'benchmark_ret20']].reindex(d.index).ffill()
            d['market_ok'] = bm['market_ok'].fillna(False).astype(bool)
            d['stock_ret20'] = d['close'].pct_change(20)
            d['rs_ok'] = d['stock_ret20'] > bm['benchmark_ret20']
            base_signal = d[SETUP].fillna(False).astype(bool)
            cohorts = {'BASELINE': base_signal, 'MARKET_FILTER': base_signal & d['market_ok'],
                       'RS_FILTER': base_signal & d['rs_ok'].fillna(False),
                       'MARKET_AND_RS': base_signal & d['market_ok'] & d['rs_ok'].fillna(False)}
            for label, mask in cohorts.items():
                tmp = d.copy()
                for setup_name in SETUP_NAMES:
                    tmp[setup_name] = False
                tmp[SETUP] = mask
                for row in backtest_stock(symbol, tmp):
                    row['Filter'] = label
                    all_rows.append(row)
        except Exception as e:
            failures.append({'Symbol': symbol, 'Reason': str(e)[:250]})
        time.sleep(0.35)
    trades = pd.DataFrame(all_rows)
    if not trades.empty:
        trades.to_csv(OUT / 'filter_trades.csv', index=False)
    summary = summarize(all_rows)
    summary.to_csv(OUT / 'filter_summary.csv', index=False)
    pd.DataFrame(failures).to_csv(OUT / 'failed_stocks.csv', index=False)
    print('\nBENCHMARK:', index_symbol)
    print('Stocks:', len(PILOT_STOCKS), '| failures:', len(failures), '| trade rows:', len(trades))
    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()
