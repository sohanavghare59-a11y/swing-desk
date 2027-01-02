#!/usr/bin/env python3
"""
Indian Equity Swing Scanner  --  NSE / Nifty 500
================================================
Scans the Nifty 500 for three swing setups (breakout, pullback, momentum),
scores each one, and writes a self-contained HTML dashboard you open in a browser.

Usage:
    python swing_scan.py                 # scan Nifty 500, rebuild dashboard
    python swing_scan.py --universe 200  # use Nifty 200 instead (faster)
    python swing_scan.py --out my.html   # custom dashboard path

Data: Yahoo Finance daily candles (free, no API key). Nothing is uploaded anywhere.
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone, timedelta

import pandas as pd
import numpy as np

IST = timezone(timedelta(hours=5, minutes=30))
HERE = os.path.dirname(os.path.abspath(__file__))

UNIVERSE_FILES = {
    50: "ind_nifty50list.csv",
    100: "ind_nifty100list.csv",
    200: "ind_nifty200list.csv",
    500: "ind_nifty500list.csv",
}
UNIVERSE_URL = "https://archives.nseindia.com/content/indices/{f}"

def is_live_session(now=None):
    """True while the NSE cash session is running (Mon-Fri, 09:15-15:35 IST)."""
    now = now or datetime.now(IST)
    hm = (now.hour, now.minute)
    return now.weekday() < 5 and (9, 15) <= hm < (15, 35)


MIN_TURNOVER_CR = 5.0      # 20-day average traded value in crore rupees
MIN_HISTORY = 130          # bars needed before we trust the indicators
CHUNK = 100


# ----------------------------------------------------------------------------
# universe
# ----------------------------------------------------------------------------
def load_universe(n):
    fname = UNIVERSE_FILES[n]
    path = os.path.join(HERE, fname)
    if not os.path.exists(path):
        import urllib.request
        req = urllib.request.Request(
            UNIVERSE_URL.format(f=fname),
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as r, open(path, "wb") as f:
            f.write(r.read())
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    sym_col = "Symbol" if "Symbol" in df.columns else df.columns[2]
    ind_col = "Industry" if "Industry" in df.columns else None
    name_col = "Company Name" if "Company Name" in df.columns else None
    out = []
    for _, row in df.iterrows():
        sym = str(row[sym_col]).strip()
        if not sym or sym.lower() == "nan":
            continue
        out.append({
            "symbol": sym,
            "name": str(row[name_col]).strip() if name_col else sym,
            "sector": str(row[ind_col]).strip() if ind_col else "—",
        })
    return out


# ----------------------------------------------------------------------------
# indicators (pure pandas, Wilder smoothing like TradingView)
# ----------------------------------------------------------------------------
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    au = up.ewm(alpha=1 / n, adjust=False).mean()
    ad = dn.ewm(alpha=1 / n, adjust=False).mean()
    rs = au / ad.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def atr(df, n=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    up = h.diff()
    dn = -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_s
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_s
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0.0), pdi.fillna(0.0), mdi.fillna(0.0)


def enrich(df):
    df = df.dropna(subset=["Close"]).copy()
    c = df["Close"]
    df["sma20"] = c.rolling(20).mean()
    df["sma50"] = c.rolling(50).mean()
    df["sma200"] = c.rolling(200).mean()
    df["rsi"] = rsi(c)
    df["atr"] = atr(df)
    df["adx"], df["pdi"], df["mdi"] = adx(df)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = macd - sig
    df["vol_avg20"] = df["Volume"].rolling(20).mean()
    df["turnover_cr"] = (c * df["Volume"]).rolling(20).mean() / 1e7
    df["hi20"] = df["High"].rolling(20).max()
    df["lo20"] = df["Low"].rolling(20).min()
    df["hi52"] = df["High"].rolling(252, min_periods=60).max()
    df["lo52"] = df["Low"].rolling(252, min_periods=60).min()
    return df


# ----------------------------------------------------------------------------
# setups
# ----------------------------------------------------------------------------
def detect(df, meta):
    """Return a signal dict if any setup fires today, else None."""
    if len(df) < MIN_HISTORY:
        return None
    last, prev = df.iloc[-1], df.iloc[-2]
    c = float(last["Close"])
    if c < 20 or not np.isfinite(last["sma50"]):
        return None
    if not np.isfinite(last["turnover_cr"]) or last["turnover_cr"] < MIN_TURNOVER_CR:
        return None

    vol_ratio = float(last["Volume"] / last["vol_avg20"]) if last["vol_avg20"] else 0.0
    hi20_prior = float(df["High"].iloc[-21:-1].max())
    lo20_prior = float(df["Low"].iloc[-21:-1].min())
    rng_pct = (hi20_prior - lo20_prior) / lo20_prior * 100
    hi52 = float(last["hi52"])
    from_hi = (c / hi52 - 1) * 100 if hi52 else 0.0
    ret5 = (c / float(df["Close"].iloc[-6]) - 1) * 100 if len(df) > 6 else 0.0
    ret20 = (c / float(df["Close"].iloc[-21]) - 1) * 100 if len(df) > 21 else 0.0
    pos_in_range = (c - lo20_prior) / (hi20_prior - lo20_prior) if hi20_prior > lo20_prior else 0.5
    day_chg = (c / float(prev["Close"]) - 1) * 100 if float(prev["Close"]) else 0.0
    rsi_v = float(last["rsi"])
    hist = float(last["macd_hist"])
    hist_prev = float(prev["macd_hist"])
    sma20, sma50, sma200 = float(last["sma20"]), float(last["sma50"]), float(last["sma200"])
    above200 = np.isfinite(sma200) and c > sma200
    atr_v = float(last["atr"])
    atr_pct = atr_v / c * 100

    setups, notes = [], []

    # --- 1. BREAKOUT: close above a tight 20-day range on heavy volume
    if (c > hi20_prior and vol_ratio >= 1.4 and rng_pct <= 20
            and c > sma50 and from_hi > -15):
        setups.append("Breakout")
        notes.append(f"closed {((c/hi20_prior-1)*100):+.1f}% above the 20-day high "
                     f"of ₹{hi20_prior:,.0f} on {vol_ratio:.1f}× average volume")

    # --- 2. PULLBACK: uptrend that dipped to the 20/50 DMA and is turning back up
    if (above200 and sma20 > sma50 * 0.995
            and (min(df["Low"].iloc[-5:]) <= sma20 * 1.03 or min(df["Low"].iloc[-5:]) <= sma50 * 1.03)
            and c >= sma50 * 0.96 and c > float(prev["Close"])
            and 33 <= rsi_v <= 62 and from_hi > -18):
        setups.append("Pullback")
        notes.append(f"held the {('20-DMA' if abs(c-sma20) < abs(c-sma50) else '50-DMA')} "
                     f"(₹{(sma20 if abs(c-sma20) < abs(c-sma50) else sma50):,.0f}) and closed up, "
                     f"RSI {rsi_v:.0f}")

    # --- 3. MOMENTUM: RSI/MACD turning up out of a dip
    rsi_cross = any(df["rsi"].iloc[-4 + i] < 45 <= df["rsi"].iloc[-3 + i] for i in range(3))
    macd_cross = hist > 0 >= hist_prev or any(
        df["macd_hist"].iloc[-4 + i] < 0 <= df["macd_hist"].iloc[-3 + i] for i in range(3))
    if (rsi_cross or macd_cross) and c > sma50 * 0.98 and -14 <= from_hi <= -1.5 and above200:
        setups.append("Momentum")
        notes.append(("RSI crossed back above 45" if rsi_cross else "MACD histogram flipped positive")
                     + f" after a {abs(from_hi):.0f}% dip from the 52-week high")

    if not setups:
        return None

    # ---- stop loss: ATR-based, tightened to the 10-day swing low when that is closer
    swing_low = float(df["Low"].iloc[-10:].min())
    stop = max(swing_low * 0.995, c - 2.0 * atr_v)
    stop = min(stop, c * 0.985)          # never tighter than 1.5%
    if stop >= c:
        stop = c - 1.5 * atr_v
    risk_pct = (c - stop) / c * 100
    if risk_pct > 9.0:
        return None                       # stop too wide for a 3-15 day swing
    if risk_pct < 1.2:
        stop = c - 1.2 * atr_v
        risk_pct = (c - stop) / c * 100

    rr_target = 2.6 if "Breakout" in setups else (2.2 if "Pullback" in setups else 2.4)
    target = c + rr_target * (c - stop)
    exp_hold = max(2.0, min(30.0, (target - c) / max(atr_v * 0.55, 1e-9)))

    # ---- score 0-100, transparent components
    s_trend = (5 if c > sma20 else 0) + (5 if sma20 > sma50 else 0) + (5 if above200 else 0) \
              + (5 if last["adx"] > 20 else 0) + (5 if last["adx"] > 30 else 0)
    s_mom = (5 if 50 <= rsi_v <= 72 else (3 if 42 <= rsi_v < 50 else 0)) \
            + (5 if hist > 0 else 0) + (5 if ret5 > 0 else 0) + (5 if pos_in_range > 0.5 else 0)
    s_vol = min(20, round(4 * min(vol_ratio, 3.0) + (6 if vol_ratio >= 1.5 else 0)))
    s_rr = min(20, round(20 * min(rr_target / 2.6, 1.0) * (1 - max(0, risk_pct - 4) / 10)))
    s_hi = min(15, max(0, round(15 * (1 + from_hi / 15))))
    score = int(min(100, s_trend + s_mom + s_vol + s_rr + s_hi))

    spark = [round(float(x), 2) for x in df["Close"].iloc[-60:].tolist()]

    return {
        "symbol": meta["symbol"],
        "name": meta["name"],
        "sector": meta["sector"],
        "setup": " + ".join(setups),
        "setups": setups,
        "close": round(c, 2),
        "entry": round(c, 2),
        "stop": round(stop, 2),
        "target": round(target, 2),
        "rr": round(rr_target, 1),
        "risk_pct": round(risk_pct, 2),
        "exp_hold": round(exp_hold, 1),
        "atr_pct": round(atr_pct, 2),
        "score": score,
        "score_parts": {"trend": s_trend, "momentum": s_mom, "volume": s_vol,
                        "risk_reward": s_rr, "near_high": s_hi},
        "rsi": round(rsi_v, 1),
        "adx": round(float(last["adx"]), 1),
        "vol_ratio": round(vol_ratio, 2),
        "turnover_cr": round(float(last["turnover_cr"]), 1),
        "from_high": round(from_hi, 1),
        "ret5": round(ret5, 1),
        "day_chg": round(day_chg, 2),
        "ret20": round(ret20, 1),
        "sma20": round(sma20, 1),
        "sma50": round(sma50, 1),
        "sma200": round(sma200, 1) if np.isfinite(sma200) else None,
        "hi52": round(hi52, 1),
        "why": notes,
        "spark": spark,
    }


def fetch_earnings(symbols):
    """Next earnings date per NSE symbol, from Yahoo. {symbol: {date, estimate}}"""
    import yfinance as yf

    def one(sym):
        try:
            cal = yf.Ticker(sym + ".NS").calendar
            ds = cal.get("Earnings Date") if isinstance(cal, dict) else None
            if ds:
                d = ds[0] if isinstance(ds, (list, tuple)) else ds
                return sym, {"date": str(d)[:10], "estimate": bool(cal.get("Is Earnings Date Estimate"))}
        except Exception:
            pass
        return sym, None

    out = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for sym, v in ex.map(one, symbols):
            if v:
                out[sym] = v
    return out


# ----------------------------------------------------------------------------
# market context
# ----------------------------------------------------------------------------
def market_context(all_df):
    ctx = {"breadth50": None, "breadth200": None, "nifty": None, "nifty_1d": None,
           "nifty_1w": None, "scanned": len(all_df), "advancing": 0, "declining": 0}
    above50 = above200 = tot = 0
    for df in all_df:
        if len(df) < 60:
            continue
        tot += 1
        c = float(df["Close"].iloc[-1])
        if np.isfinite(df["sma50"].iloc[-1]) and c > df["sma50"].iloc[-1]:
            above50 += 1
        if np.isfinite(df["sma200"].iloc[-1]) and c > df["sma200"].iloc[-1]:
            above200 += 1
        if len(df) > 2:
            if df["Close"].iloc[-1] > df["Close"].iloc[-2]:
                ctx["advancing"] += 1
            else:
                ctx["declining"] += 1
    if tot:
        ctx["breadth50"] = round(above50 / tot * 100, 1)
        ctx["breadth200"] = round(above200 / tot * 100, 1)
    return ctx


def fetch_index():
    try:
        import yfinance as yf
        d = yf.download("^NSEI", period="1mo", interval="1d", progress=False, auto_adjust=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        cl = d["Close"].dropna()
        if len(cl) >= 6:
            return {
                "nifty": round(float(cl.iloc[-1]), 1),
                "nifty_1d": round((cl.iloc[-1] / cl.iloc[-2] - 1) * 100, 2),
                "nifty_1w": round((cl.iloc[-1] / cl.iloc[-6] - 1) * 100, 2),
            }
    except Exception as e:
        print(f"  index fetch skipped: {e}")
    return {}


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", type=int, default=500, choices=[50, 100, 200, 500])
    ap.add_argument("--out", default=os.path.join(HERE, "swing_dashboard.html"))
    ap.add_argument("--min-score", type=int, default=0, help="drop signals below this score")
    ap.add_argument("--period", default="2y", help="Yahoo history to pull, e.g. 1y or 2y")
    ap.add_argument("--include-live", action="store_true",
                    help="keep the in-progress candle during market hours")
    args = ap.parse_args()

    import yfinance as yf

    t0 = time.time()
    uni = load_universe(args.universe)
    print(f"Nifty {args.universe}: {len(uni)} symbols", flush=True)

    tickers = [u["symbol"] + ".NS" for u in uni]
    frames, failed, live_info = {}, [], {}
    for i in range(0, len(tickers), CHUNK):
        batch = tickers[i:i + CHUNK]
        try:
            raw = yf.download(batch, period=args.period, interval="1d", group_by="ticker",
                              progress=False, threads=True, auto_adjust=False, timeout=30)
        except Exception as e:
            print(f"  batch {i//CHUNK} failed: {e}")
            failed.extend(batch)
            continue
        for t in batch:
            try:
                sub = raw[t].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
                sub = sub.dropna(subset=["Close"])
                # the newest bar may be today's half-formed candle: keep it for the
                # current price, but never score it
                live = None
                if len(sub) and sub.index[-1].date() == datetime.now(IST).date():
                    live = {"price": float(sub["Close"].iloc[-1]),
                            "prev": float(sub["Close"].iloc[-2]) if len(sub) > 1 else None,
                            "date": str(sub.index[-1])[:10]}
                if (not args.include_live and is_live_session() and live):
                    sub = sub.iloc[:-1]
                if len(sub) >= MIN_HISTORY:
                    frames[t] = enrich(sub)
                    live_info[t] = live
                else:
                    failed.append(t)
            except Exception:
                failed.append(t)
        print(f"  fetched {min(i+CHUNK, len(tickers))}/{len(tickers)}", flush=True)

    if is_live_session():
        print("market open: scoring the last completed session", flush=True)
    print(f"usable series: {len(frames)}  (skipped {len(failed)})", flush=True)

    signals = []
    meta_by_t = {u["symbol"] + ".NS": u for u in uni}
    for t, df in frames.items():
        try:
            sig = detect(df, meta_by_t[t])
            if sig and sig["score"] >= args.min_score:
                lv = live_info.get(t)
                today = str(datetime.now(IST).date())
                if lv:
                    sig["price"] = round(lv["price"], 2)
                    sig["price_date"] = lv["date"]
                    sig["price_live"] = bool(is_live_session() and lv["date"] == today)
                    sig["chg_pct"] = (round((lv["price"] / lv["prev"] - 1) * 100, 2)
                                      if lv.get("prev") else sig["day_chg"])
                else:
                    sig["price"] = sig["close"]
                    sig["price_date"] = None
                    sig["price_live"] = False
                    sig["chg_pct"] = sig["day_chg"]
                sig["vs_entry"] = round((sig["price"] / sig["entry"] - 1) * 100, 2)
                signals.append(sig)
        except Exception as e:
            print(f"  {t}: {e}")
    # never hold a swing through results: drop signals whose holding window
    # covers the next earnings date
    today = datetime.now(IST).date()
    earn = fetch_earnings([x["symbol"] for x in signals])
    kept, skipped = [], []
    for sig in signals:
        e = earn.get(sig["symbol"])
        if e:
            ed = date.fromisoformat(e["date"])
            horizon = today + timedelta(days=int(sig["exp_hold"] * 1.45) + 1)
            if today <= ed <= horizon:
                skipped.append({"symbol": sig["symbol"], "date": e["date"], "estimate": e["estimate"]})
                continue
            sig["earnings"] = e["date"]
            sig["earnings_estimate"] = e["estimate"]
        kept.append(sig)
    signals = kept
    if skipped:
        print(f"skipped {len(skipped)} for results inside the holding window: "
              f"{', '.join(x['symbol'] for x in skipped[:8])}", flush=True)

    signals.sort(key=lambda s: -s["score"])

    ctx = market_context([df for df in frames.values()])
    ctx.update(fetch_index())
    ctx["asof"] = str(max(df.index[-1] for df in frames.values()))[:10] if frames else None

    payload = {
        "generated": datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST"),
        "universe": f"Nifty {args.universe}",
        "universe_size": len(uni),
        "scanned": len(frames),
        "context": ctx,
        "prices": {
            "asof": max((s["price_date"] for s in signals if s.get("price_date")), default=None),
            "live": any(s.get("price_live") for s in signals),
            "stamp": datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST"),
        },
        "skipped_earnings": skipped,
        "signals": signals,
    }

    with open(os.path.join(HERE, "scan_data.json"), "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    tpl = os.path.join(HERE, "dashboard_template.html")
    if os.path.exists(tpl):
        with open(tpl) as f:
            html = f.read()
        html = html.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
        with open(args.out, "w") as f:
            f.write(html)
        print(f"dashboard -> {args.out}")
    else:
        print("dashboard_template.html missing; wrote scan_data.json only")

    print(f"{len(signals)} signals in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
