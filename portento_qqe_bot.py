#!/usr/bin/env python3
"""
Portento QQE Bot
Scans Bitunix futures for QQE MOD signals on 1H. Sends alerts to Telegram.
Sends alerts to Telegram. Runs every 5 minutes.
"""

import time
import logging
import requests
import numpy as np
from datetime import datetime, timezone
from typing import Optional

# ─── CONFIG ────────────────────────────────────────────────────────────────────
TELEGRAM_TOKEN = "7485710268:AAEh38bwb1SFoU2HMWe8evybq-prCwkt7Cc"
CHAT_ID        = "-1002292552413"
THREAD_ID      = 92109
SCAN_INTERVAL  = 300            # 5 min between scans

BASE_URL       = "https://fapi.bitunix.com"
KLINE_LIMIT    = 250            # candles fetched per symbol/tf

TF_MAP = {
    "1H":  "1h",
    "1h":  "1h",
    "15M": "15m",
    "15m": "15m",
}

# ── QQE MOD (1H) ──
RSI_PERIOD  = 6
RSI_SF      = 5        # EMA smoothing period for RSI → smoothedRSI
QQE_FACTOR  = 3.0      # ATR multiplier — primary QQE trailing band
QQE_FACTOR2 = 1.61803  # ATR multiplier — secondary QQE (golden ratio)
QQE_THRESH  = 3.0      # secondary_delta threshold for signal confirmation
BB_LENGTH   = 50       # Bollinger Bands length on primary_delta
BB_MULT     = 0.35     # Bollinger Bands multiplier


# ─── LOGGING ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("portento")

# ─── STATE ─────────────────────────────────────────────────────────────────────
sent_signals: dict          = {}   # {symbol: "LONG" | "SHORT"}
last_evaluated_1h_bar: dict = {}   # {symbol: closed_bar_ts}  — skip same 1H bar


# ═══════════════════════════════════════════════════════════════════════════════
#  API
# ═══════════════════════════════════════════════════════════════════════════════

def _get(url: str, params: dict = None) -> dict:
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def fetch_symbols() -> list:
    body = _get(f"{BASE_URL}/api/v1/futures/market/tickers")
    tickers = body.get("data", [])
    return [t["symbol"] for t in tickers if "symbol" in t]


def _parse_candle(raw) -> dict:
    """Normalize a candle that may be a list/tuple or a dict."""
    if isinstance(raw, (list, tuple)):
        # common format: [ts, open, high, low, close, volume, ...]
        return {
            "ts":    int(float(raw[0])),
            "open":  float(raw[1]),
            "high":  float(raw[2]),
            "low":   float(raw[3]),
            "close": float(raw[4]),
        }
    # dict – try multiple key names used by various exchanges
    def _f(keys):
        for k in keys:
            if k in raw:
                return float(raw[k])
        return 0.0

    return {
        "ts":    int(float(raw.get("ts", raw.get("t", raw.get("time", raw.get("openTime", 0)))))),
        "open":  _f(("open",  "o")),
        "high":  _f(("high",  "h")),
        "low":   _f(("low",   "l")),
        "close": _f(("close", "c")),
    }


def fetch_klines(symbol: str, interval: str, _debug: bool = False) -> list:
    """Return candles oldest-first (API sends newest-first)."""
    url = f"{BASE_URL}/api/v1/futures/market/kline"
    interval = TF_MAP.get(interval, interval)
    params = {"symbol": symbol, "interval": interval, "limit": KLINE_LIMIT}

    if _debug:
        log.info("[FETCH] %s tf=%s url=%s params=%s", symbol, interval, url, params)

    r = requests.get(url, params=params, timeout=15)

    if _debug:
        log.info("[FETCH] %s tf=%s status=%s", symbol, interval, r.status_code)

    r.raise_for_status()
    body = r.json()
    data = body.get("data", [])

    if _debug and not data:
        log.info("[FETCH] EMPTY %s tf=%s body=%s", symbol, interval, r.text[:300])
    elif _debug:
        log.info("[FETCH] %s tf=%s len=%d sample=%s", symbol, interval, len(data), str(data[0])[:120])

    candles = [_parse_candle(c) for c in data]
    candles.reverse()   # oldest → newest
    return candles


# ═══════════════════════════════════════════════════════════════════════════════
#  Indicator helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _ema(series: np.ndarray, period: int) -> np.ndarray:
    """Standard EMA, alpha = 2 / (period + 1)."""
    k = 2.0 / (period + 1)
    out = np.empty_like(series)
    out[0] = series[0]
    for i in range(1, len(series)):
        out[i] = series[i] * k + out[i - 1] * (1.0 - k)
    return out


def _wilder_ema(series: np.ndarray, period: int) -> np.ndarray:
    """Wilder smoothing: alpha = 1 / period."""
    k = 1.0 / period
    out = np.empty_like(series)
    # Seed with simple average of first `period` values
    out[0] = np.mean(series[:period]) if len(series) >= period else series[0]
    for i in range(1, len(series)):
        out[i] = series[i] * k + out[i - 1] * (1.0 - k)
    return out


def _rsi(close: np.ndarray, period: int) -> np.ndarray:
    """Wilder RSI."""
    delta  = np.diff(close, prepend=close[0])
    gain   = np.where(delta > 0,  delta, 0.0)
    loss   = np.where(delta < 0, -delta, 0.0)
    ag     = _wilder_ema(gain, period)
    al     = _wilder_ema(loss, period)
    rs     = np.where(al == 0, np.inf, ag / al)
    return np.where(al == 0, 100.0, 100.0 - 100.0 / (1.0 + rs))


def _bollinger(series: np.ndarray, length: int, mult: float):
    """Returns (upper, lower) Bollinger Bands arrays."""
    n     = len(series)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    for i in range(length - 1, n):
        w         = series[i - length + 1: i + 1]
        mid       = np.mean(w)
        std       = np.std(w, ddof=0)
        upper[i]  = mid + mult * std
        lower[i]  = mid - mult * std
    return upper, lower


# ═══════════════════════════════════════════════════════════════════════════════
#  QQE MOD  (1H)
# ═══════════════════════════════════════════════════════════════════════════════

def _qqe_trendline(srsi: np.ndarray, factor: float) -> np.ndarray:
    """Compute QQE trailing-stop trendline for a given factor.
    dar uses double standard EMA (not Wilder), matching Pine Script original."""
    p = RSI_PERIOD * 2 - 1                                   # 11
    tr  = np.abs(np.diff(srsi, prepend=srsi[0]))
    dar = _ema(_ema(tr, p), p) * factor

    n  = len(srsi)
    tl = np.empty(n)
    tl[0] = srsi[0] - dar[0] if srsi[0] >= 50.0 else srsi[0] + dar[0]

    for i in range(1, n):
        lb = srsi[i] - dar[i]
        sb = srsi[i] + dar[i]

        tl[i] = max(tl[i - 1], lb) if srsi[i - 1] >= tl[i - 1] else min(tl[i - 1], sb)

        if srsi[i] > tl[i] and srsi[i - 1] <= tl[i - 1]:
            tl[i] = lb
        elif srsi[i] < tl[i] and srsi[i - 1] >= tl[i - 1]:
            tl[i] = sb

    return tl


def qqe_signal_1h(candles: list, symbol: str = "") -> Optional[str]:
    """
    QQE MOD logic on 1H candles.  Returns 'LONG', 'SHORT', or None.

    Steps:
      1. RSI(6) → EMA(5) = srsi  (primary smoothed RSI)
      2. primary_delta   = srsi          − 50
         secondary_delta = secondary_srsi − 50  (trendline of secondary QQE)
      3. dar uses double standard EMA (period=11) × factor  — NOT Wilder EMA
      4. Bollinger Bands on primary_delta (length=50, mult=0.35)
      5. LONG  : secondary_delta > QQE_THRESH  AND primary_delta > bb_upper
         SHORT : secondary_delta < −QQE_THRESH AND primary_delta < bb_lower
    """
    min_bars = BB_LENGTH + RSI_PERIOD + RSI_SF + 30
    if len(candles) < min_bars:
        if symbol:
            log.info("[QQE EARLY] %s candles insuficientes: %d < %d", symbol, len(candles), min_bars)
        return None

    close = np.array([c["close"] for c in candles], dtype=float)
    n     = len(close)

    # 1 – smoothed RSI (shared base for both QQEs)
    srsi = _ema(_rsi(close, RSI_PERIOD), RSI_SF)

    # 2 – primary and secondary QQE trendlines
    _tl1           = _qqe_trendline(srsi, QQE_FACTOR)
    secondary_srsi = _qqe_trendline(srsi, QQE_FACTOR2)

    # 3 – Bollinger Bands on primary_delta = srsi − 50
    primary_delta_arr = srsi - 50.0
    bb_up, bb_dn = _bollinger(primary_delta_arr, BB_LENGTH, BB_MULT)

    last = n - 1
    prev = n - 2
    if np.isnan(bb_up[last]) or np.isnan(bb_dn[last]) or np.isnan(bb_up[prev]) or np.isnan(bb_dn[prev]):
        if symbol:
            log.info("[QQE EARLY] %s NaN detectado: srsi=%s secondary=%s bb_up=%s bb_dn=%s",
                     symbol, srsi[last], secondary_srsi[last], bb_up[last], bb_dn[last])
        return None

    def _state(i: int) -> Optional[str]:
        pd = primary_delta_arr[i]
        sd = secondary_srsi[i] - 50.0
        if sd >  QQE_THRESH and pd > bb_up[i]:
            return "LONG"
        if sd < -QQE_THRESH and pd < bb_dn[i]:
            return "SHORT"
        return None

    # Use only closed candles: n-2 = last closed, n-3 = previous closed
    prev_sig = _state(n - 3)
    curr_sig = _state(n - 2)

    if symbol:
        log.info(
            "[QQE DEBUG] %s len=%d pd=%.4f sd=%.4f bb_up=%.4f bb_dn=%.4f prev=%s curr=%s",
            symbol, len(candles),
            primary_delta_arr[n - 2], secondary_srsi[n - 2] - 50.0,
            bb_up[n - 2], bb_dn[n - 2],
            prev_sig, curr_sig,
        )

    # Signal ONLY on the first closed bar of a color change
    if curr_sig == "LONG" and prev_sig != "LONG":
        return "LONG"
    if curr_sig == "SHORT" and prev_sig != "SHORT":
        return "SHORT"
    return None



# ═══════════════════════════════════════════════════════════════════════════════
#  Telegram
# ═══════════════════════════════════════════════════════════════════════════════

def telegram_send(signal: str, symbol: str, ts: str) -> None:
    emoji = "🟢" if signal == "LONG" else "🔴"
    text  = (
        f"{emoji} {signal} | {symbol}\n"
        f"📐 QQE MOD 1H\n"
        f"🕐 {ts}"
    )
    r = requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
        json={
            "chat_id":           CHAT_ID,
            "text":              text,
            "message_thread_id": THREAD_ID,
        },
        timeout=10,
    )
    r.raise_for_status()


# ═══════════════════════════════════════════════════════════════════════════════
#  Scan loop
# ═══════════════════════════════════════════════════════════════════════════════

def scan_once(warmup: bool = False) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    log.info("── scan start%s ──", " (WARMUP)" if warmup else "")

    try:
        symbols = fetch_symbols()
    except Exception as exc:
        log.error("fetch_symbols: %s", exc)
        return

    log.info("%d symbols", len(symbols))
    fired = 0
    qqe_long = 0
    qqe_short = 0

    for i, symbol in enumerate(symbols):
        try:
            fetch_debug  = i < 3
            c1h          = fetch_klines(symbol, "1h", _debug=fetch_debug)

            if len(c1h) < 2:
                continue

            closed_ts    = c1h[-2]["ts"]
            debug_symbol = symbol if i < 10 else ""

            # ── WARMUP: seed state, never send ──────────────────────────────
            if warmup:
                last_evaluated_1h_bar[symbol] = closed_ts
                sig_1h = qqe_signal_1h(c1h, debug_symbol)
                if sig_1h is not None:
                    sent_signals[symbol] = sig_1h
                continue

            # ── NORMAL SCAN ─────────────────────────────────────────────────
            # Skip if we already evaluated this closed 1H bar
            if last_evaluated_1h_bar.get(symbol) == closed_ts:
                continue

            last_evaluated_1h_bar[symbol] = closed_ts

            sig_1h = qqe_signal_1h(c1h, debug_symbol)

            if sig_1h == "LONG":
                qqe_long += 1
            elif sig_1h == "SHORT":
                qqe_short += 1

            if sig_1h is None:
                continue

            if sent_signals.get(symbol) == sig_1h:
                continue

            telegram_send(sig_1h, symbol, ts)
            sent_signals[symbol] = sig_1h
            fired += 1
            log.info("▶ %s  %s", sig_1h, symbol)
            time.sleep(0.3)

        except requests.HTTPError as exc:
            log.debug("HTTP %s: %s", symbol, exc)
        except Exception as exc:
            log.debug("skip %s: %s", symbol, exc)

    if warmup:
        log.info("WARMUP done: %d barras 1H cargadas, sin señales enviadas",
                 len(last_evaluated_1h_bar))
    else:
        log.info("QQE LONG=%d SHORT=%d SIGNALS=%d", qqe_long, qqe_short, fired)


def main() -> None:
    log.info("Portento QQE Bot — interval %ds", SCAN_INTERVAL)
    try:
        test = fetch_klines("BTCUSDT", "1h", _debug=True)
        log.info("[STARTUP TEST] BTCUSDT 1h candles=%d", len(test))
    except Exception as exc:
        log.error("[STARTUP TEST] FAILED: %s", exc)

    first_scan = True
    while True:
        scan_once(warmup=first_scan)
        first_scan = False
        log.info("sleep %ds …", SCAN_INTERVAL)
        time.sleep(SCAN_INTERVAL)


if __name__ == "__main__":
    main()
