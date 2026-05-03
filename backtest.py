#!/usr/bin/env python3
"""
XAUUSD (gold) backtest for the MMA Indicator — Trend Filtered logic (Pine v6).

- Supply/demand zones from pivot high/low (zone strength) and ATR(14) width.
- Retest: price must fully leave the zone (all OHLC beyond boundary), then re-enter.
- Trend filter (optional): matches Pine SMC swing bias — BOS/CHoCH-style updates from
  leg() pivots at `swings_length` (default 50). BUY only in bullish bias (+1), SELL only
  in bearish bias (-1).
- Stops: BUY SL = zone bottom; SELL SL = zone top. Target = 1:2 risk/reward (default RR=2).
"""

from __future__ import annotations

import argparse
import math
import os
import re
import statistics
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import polars as pl

BEARISH_LEG = 0
BULLISH_LEG = 1
BIAS_BULL = 1
BIAS_BEAR = -1


@dataclass
class Config:
    ticker: str = "XAUUSD/XAUUSD_M5_2024.csv"
    interval: str = "5m"
    start: str = "2000-01-01"
    end: str = "2099-12-31"

    swing_len: int = 7
    zone_width: float = 1.2
    max_zones: int = 20
    atr_period: int = 14

    swings_length: int = 50
    use_trend_filter: bool = True

    risk_reward: float = 2.0
    initial_capital: float = 10_000.0
    risk_per_trade_pct: float = 2.0
    risk_sizing: str = "initial"
    max_leverage: float = 1.0
    max_trades_per_session: int = 3

    output_dir: str = "gold_mma_results"


def _normalize_tf(tf: str) -> str:
    tf = tf.strip().lower().replace("min", "m")
    m = re.fullmatch(r"(\d+)([mhdw])", tf)
    if not m:
        raise ValueError(f"Unsupported timeframe: {tf}")
    return f"{int(m.group(1))}{m.group(2)}"


def _tf_to_minutes(tf: str) -> int:
    t = _normalize_tf(tf)
    num, unit = int(t[:-1]), t[-1]
    if unit == "m":
        return num
    if unit == "h":
        return num * 60
    if unit == "d":
        return num * 1440
    if unit == "w":
        return num * 10080
    raise ValueError(t)


def detect_native_timeframe(csv_path: str) -> Optional[str]:
    """Infer bar size from filenames like XAUUSD_M5_2024.csv or XAUUSD-M5-2024.csv."""
    base = os.path.basename(csv_path).upper()
    for pat in (r"_M(\d+)_", r"_M(\d+)\.", r"-(\d+)M-", r"_(\d+)M_"):
        m = re.search(pat, base)
        if m:
            return f"{int(m.group(1))}m"
    return None


def infer_native_timeframe_from_df(df: pl.DataFrame) -> Optional[str]:
    """Median gap between consecutive bars → 1m / 5m / 15m / … (best effort)."""
    if df.height < 5 or "date" not in df.columns:
        return None
    d = df
    if d["date"].dtype == pl.Utf8:
        d = d.with_columns(
            pl.col("date").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("_dt")
        )
    else:
        d = d.with_columns(pl.col("date").cast(pl.Datetime).alias("_dt"))
    d = d.drop_nulls("_dt").sort("_dt").head(500)
    if d.height < 3:
        return None
    deltas = d["_dt"].diff().dt.total_minutes().drop_nulls()
    if deltas.is_empty():
        return None
    med = float(deltas.median())
    if med <= 0 or med != med:
        return None
    candidates = (1, 2, 3, 4, 5, 10, 15, 30, 60, 120, 240, 1440)
    best = min(candidates, key=lambda c: abs(float(c) - med))
    if abs(best - med) > 0.35 * max(best, 1):
        return None
    return f"{int(best)}m"


def dataframe_for_target_tf(
    df_native: pl.DataFrame, native_tf: str, target_tf: str
) -> Tuple[Optional[pl.DataFrame], str]:
    """
    Returns (df, source_tag). None if target is finer than native (cannot upsample).
    """
    nat = _normalize_tf(native_tf)
    tgt = _normalize_tf(target_tf)
    if nat == tgt:
        return df_native, "native"
    if _tf_to_minutes(tgt) < _tf_to_minutes(nat):
        return None, "unavailable_finer_than_source"
    if _tf_to_minutes(tgt) > _tf_to_minutes(nat):
        out = resample_ohlcv(df_native, tgt)
        return out, f"resampled_{nat}_to_{tgt}"
    return df_native, "native"


def _tf_to_polars_every(tf: str) -> str:
    return _normalize_tf(tf.strip().lower().replace("min", "m"))


def resample_ohlcv(df: pl.DataFrame, timeframe: str) -> pl.DataFrame:
    tf = timeframe.strip().lower()
    if tf in ("1m", "1min", "1minute"):
        return df
    every = _tf_to_polars_every(tf)
    d = df
    if d["date"].dtype == pl.Utf8:
        d = d.with_columns(
            pl.col("date").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("dt")
        )
    elif d["date"].dtype == pl.Datetime:
        d = d.with_columns(pl.col("date").alias("dt"))
    else:
        d = d.with_columns(pl.col("date").cast(pl.Datetime).alias("dt"))
    d = d.drop_nulls(["dt"]).sort("dt")
    return (
        d.group_by_dynamic("dt", every=every, closed="left", label="left")
        .agg(
            pl.col("open").first().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("volume").sum().alias("volume"),
        )
        .drop_nulls()
        .with_columns(pl.col("dt").dt.strftime("%Y-%m-%d %H:%M:%S").alias("date"))
        .select(["date", "open", "high", "low", "close", "volume"])
    )


def _assert_gold_csv(path: str) -> None:
    u = path.upper()
    if "XAU" not in u and "GOLD" not in u:
        raise SystemExit(
            "This script only accepts gold data. Use a CSV path containing 'XAU' or 'GOLD' "
            f"(got: {path!r})."
        )


def _load_single_csv_ohlcv(path: str) -> pl.DataFrame:
    df = pl.read_csv(path)
    col_map: Dict[str, str] = {}
    vol_candidates: List[str] = []
    for c in df.columns:
        lc = c.lower()
        if "date" in lc or "time" in lc:
            col_map[c] = "date"
        elif lc.startswith("open"):
            col_map[c] = "open"
        elif lc.startswith("high"):
            col_map[c] = "high"
        elif lc.startswith("low"):
            col_map[c] = "low"
        elif lc.startswith("close") or lc.startswith("adj"):
            col_map[c] = "close"
        elif lc.startswith("vol") or "tick_volume" in lc:
            vol_candidates.append(c)
    if vol_candidates:
        preferred = next((c for c in vol_candidates if c.lower() == "volume"), vol_candidates[0])
        col_map[preferred] = "volume"
    if col_map:
        df = df.rename(col_map)
    keep = [c for c in ("date", "open", "high", "low", "close", "volume") if c in df.columns]
    if len(keep) < 5:
        raise ValueError(f"CSV missing OHLC columns: {path}")
    return df.select(keep).drop_nulls()


def load_gold_csv(path: str) -> pl.DataFrame:
    _assert_gold_csv(path)
    return _load_single_csv_ohlcv(path)


def filter_date_range(df: pl.DataFrame, start: str, end: str) -> pl.DataFrame:
    if df.is_empty():
        return df
    d = df
    if d["date"].dtype != pl.Utf8:
        d = d.with_columns(pl.col("date").cast(pl.Utf8))
    return d.filter((pl.col("date") >= start) & (pl.col("date") <= end + " 23:59:59"))


def compute_atr(high: List[float], low: List[float], close: List[float], period: int) -> List[float]:
    n = len(high)
    tr: List[float] = [0.0] * n
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )
    atr = [float("nan")] * n
    if n < period:
        return atr
    atr[period - 1] = float(sum(tr[:period]) / period)
    k = 1.0 / period
    for i in range(period, n):
        atr[i] = atr[i - 1] + k * (tr[i] - atr[i - 1])
    return atr


def compute_pivot_high(high: List[float], length: int) -> List[float]:
    n = len(high)
    ph = [float("nan")] * n
    for i in range(length, n - length):
        window = high[i - length : i + length + 1]
        if high[i] >= max(window):
            ph[i] = high[i]
    return ph


def compute_pivot_low(low: List[float], length: int) -> List[float]:
    n = len(low)
    pl_arr = [float("nan")] * n
    for i in range(length, n - length):
        window = low[i - length : i + length + 1]
        if low[i] <= min(window):
            pl_arr[i] = low[i]
    return pl_arr


def _advance_leg(prev_leg: int, i: int, high: List[float], low: List[float], length: int) -> int:
    if i < length:
        return prev_leg
    h_at = float(high[i - length])
    win_high = float(max(high[i - length + 1 : i + 1]))
    l_at = float(low[i - length])
    win_low = float(min(low[i - length + 1 : i + 1]))
    if h_at > win_high:
        return BEARISH_LEG
    if l_at < win_low:
        return BULLISH_LEG
    return prev_leg


@dataclass
class _SmcSwingState:
    prev_leg: int = BEARISH_LEG
    swing_high: Optional[float] = None
    swing_low: Optional[float] = None
    swing_high_crossed: bool = False
    swing_low_crossed: bool = False
    bias: int = 0


def _step_smc_swing(
    i: int,
    high: List[float],
    low: List[float],
    close: List[float],
    swing_len: int,
    st: _SmcSwingState,
) -> None:
    """Pine: getCurrentStructure(swings_length) + displayStructure() for swing only."""
    new_leg = _advance_leg(st.prev_leg, i, high, low, swing_len)
    leg_ch = new_leg - st.prev_leg
    st.prev_leg = new_leg

    new_pivot = leg_ch != 0
    pivot_low = leg_ch == +1
    pivot_high = leg_ch == -1

    if new_pivot and pivot_low:
        st.swing_low = float(low[i - swing_len])
        st.swing_low_crossed = False

    if new_pivot and pivot_high:
        st.swing_high = float(high[i - swing_len])
        st.swing_high_crossed = False

    if i == 0:
        return

    c, c1 = float(close[i]), float(close[i - 1])

    if st.swing_high is not None and not st.swing_high_crossed:
        if c > st.swing_high and c1 <= st.swing_high:
            st.swing_high_crossed = True
            st.bias = BIAS_BULL

    if st.swing_low is not None and not st.swing_low_crossed:
        if c < st.swing_low and c1 >= st.swing_low:
            st.swing_low_crossed = True
            st.bias = BIAS_BEAR


def _session_key(date_str: str) -> str:
    if len(date_str) >= 10 and date_str[4] == "-" and date_str[7] == "-":
        return date_str[:10]
    return date_str.split()[0] if date_str else "unknown"


def _is_nan(x: float) -> bool:
    return isinstance(x, float) and math.isnan(x)


def generate_signals(df: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    high = [float(x) for x in df["high"].to_list()]
    low = [float(x) for x in df["low"].to_list()]
    close = [float(x) for x in df["close"].to_list()]
    op = [float(x) for x in df["open"].to_list()]
    n = len(close)
    if n < cfg.swing_len + 5:
        return pl.DataFrame()

    atr = compute_atr(high, low, close, cfg.atr_period)
    ph_arr = compute_pivot_high(high, cfg.swing_len)
    pl_arr = compute_pivot_low(low, cfg.swing_len)

    smc = _SmcSwingState()
    supply: List[dict] = []
    demand: List[dict] = []
    signals: List[dict] = []
    seen_ph: set = set()
    seen_pl: set = set()

    def safe_atr(idx: int) -> float:
        a = atr[idx]
        if _is_nan(a) or a <= 0:
            for j in range(idx, -1, -1):
                if not _is_nan(atr[j]) and atr[j] > 0:
                    return float(atr[j])
            return 1.0
        return float(a)

    for i in range(n):
        swing_bias = smc.bias
        allow_buy = (not cfg.use_trend_filter) or swing_bias == BIAS_BULL
        allow_sell = (not cfg.use_trend_filter) or swing_bias == BIAS_BEAR

        pb = i - cfg.swing_len

        if i >= cfg.swing_len and pb >= 0 and not _is_nan(ph_arr[pb]) and pb not in seen_ph:
            seen_ph.add(pb)
            za = safe_atr(pb)
            ztop = float(ph_arr[pb])
            zbot = ztop - za * cfg.zone_width
            exited = bool(op[i] < zbot and high[i] < zbot and low[i] < zbot and close[i] < zbot)
            supply.append(
                dict(
                    confirm_bar=i,
                    top=ztop,
                    bottom=zbot,
                    exited=exited,
                    signaled=False,
                )
            )
            if len(supply) > cfg.max_zones:
                supply.pop(0)

        if i >= cfg.swing_len and pb >= 0 and not _is_nan(pl_arr[pb]) and pb not in seen_pl:
            seen_pl.add(pb)
            za = safe_atr(pb)
            zbot = float(pl_arr[pb])
            ztop = zbot + za * cfg.zone_width
            exited = bool(op[i] > ztop and high[i] > ztop and low[i] > ztop and close[i] > ztop)
            demand.append(
                dict(
                    confirm_bar=i,
                    top=ztop,
                    bottom=zbot,
                    exited=exited,
                    signaled=False,
                )
            )
            if len(demand) > cfg.max_zones:
                demand.pop(0)

        dead_s: List[int] = []
        if i < cfg.swing_len:
            _step_smc_swing(i, high, low, close, cfg.swings_length, smc)
            continue

        for j, z in enumerate(supply):
            if i <= z["confirm_bar"] or z["signaled"]:
                continue
            ztop, zbot = z["top"], z["bottom"]
            if close[i] > ztop:
                dead_s.append(j)
                continue
            if not z["exited"]:
                if op[i] < zbot and high[i] < zbot and low[i] < zbot and close[i] < zbot:
                    z["exited"] = True
            else:
                if high[i] >= zbot and allow_sell:
                    entry = float(close[i])
                    sl = ztop
                    risk = abs(sl - entry)
                    if risk > 1e-12:
                        tp = entry - cfg.risk_reward * risk
                        signals.append(
                            dict(
                                bar_idx=i,
                                direction="SELL",
                                entry=entry,
                                sl=sl,
                                tp=tp,
                                zone_top=ztop,
                                zone_bottom=zbot,
                                zone_kind="supply",
                            )
                        )
                        z["signaled"] = True
        for j in sorted(dead_s, reverse=True):
            supply.pop(j)

        dead_d: List[int] = []
        for j, z in enumerate(demand):
            if i <= z["confirm_bar"] or z["signaled"]:
                continue
            ztop, zbot = z["top"], z["bottom"]
            if close[i] < zbot:
                dead_d.append(j)
                continue
            if not z["exited"]:
                if op[i] > ztop and high[i] > ztop and low[i] > ztop and close[i] > ztop:
                    z["exited"] = True
            else:
                if low[i] <= ztop and allow_buy:
                    entry = float(close[i])
                    sl = zbot
                    risk = abs(entry - sl)
                    if risk > 1e-12:
                        tp = entry + cfg.risk_reward * risk
                        signals.append(
                            dict(
                                bar_idx=i,
                                direction="BUY",
                                entry=entry,
                                sl=sl,
                                tp=tp,
                                zone_top=ztop,
                                zone_bottom=zbot,
                                zone_kind="demand",
                            )
                        )
                        z["signaled"] = True
        for j in sorted(dead_d, reverse=True):
            demand.pop(j)

        _step_smc_swing(i, high, low, close, cfg.swings_length, smc)

    if not signals:
        print("No signals generated for this data/parameters.")
        return pl.DataFrame()

    sig_df = pl.DataFrame(signals)
    print(
        f"Signals: {len(sig_df)} total "
        f"({sig_df.filter(pl.col('direction') == 'BUY').height} BUY, "
        f"{sig_df.filter(pl.col('direction') == 'SELL').height} SELL)"
    )
    return sig_df


def run_backtest(df: pl.DataFrame, signals_df: pl.DataFrame, cfg: Config) -> Tuple[pl.DataFrame, List[float]]:
    high = [float(x) for x in df["high"].to_list()]
    low = [float(x) for x in df["low"].to_list()]
    close = [float(x) for x in df["close"].to_list()]
    n = len(close)
    eq_curve = [cfg.initial_capital] * n
    if signals_df.is_empty():
        return pl.DataFrame(), eq_curve

    dates = [str(x) for x in df["date"].to_list()] if "date" in df.columns else [""] * n
    sig_by_bar: Dict[int, List[dict]] = {}
    for row in signals_df.iter_rows(named=True):
        sig_by_bar.setdefault(int(row["bar_idx"]), []).append(row)

    equity = cfg.initial_capital
    trades: List[dict] = []
    in_trade = False
    t_entry = t_sl = t_tp = t_size = 0.0
    t_dir = ""
    t_bar = 0
    t_zt = t_zb = 0.0
    session_opens: Dict[str, int] = {}
    max_sess = max(1, cfg.max_trades_per_session)

    def try_open(i: int) -> bool:
        nonlocal in_trade, t_entry, t_sl, t_tp, t_size, t_dir, t_bar, t_zt, t_zb, equity
        if i not in sig_by_bar:
            return False
        sk = _session_key(dates[i] if i < len(dates) else "")
        if session_opens.get(sk, 0) >= max_sess:
            return False
        for sig in sig_by_bar[i]:
            entry = float(sig["entry"])
            sl = float(sig["sl"])
            tp = float(sig["tp"])
            risk_pts = abs(entry - sl)
            if risk_pts <= 0 or equity <= 0:
                continue
            base = cfg.initial_capital if cfg.risk_sizing == "initial" else equity
            risk_amt = base * (cfg.risk_per_trade_pct / 100.0)
            sz = risk_amt / risk_pts
            cap = (equity * max(cfg.max_leverage, 1e-9)) / max(abs(entry), 1e-12)
            sz = min(sz, cap)
            if sz <= 0:
                continue
            in_trade = True
            t_entry, t_sl, t_tp, t_size = entry, sl, tp, sz
            t_dir = str(sig["direction"])
            t_bar = i
            t_zt = float(sig["zone_top"])
            t_zb = float(sig["zone_bottom"])
            session_opens[sk] = session_opens.get(sk, 0) + 1
            return True
        return False

    for i in range(n):
        if in_trade:
            hit_sl = hit_tp = False
            exit_px = 0.0
            if t_dir == "BUY":
                if low[i] <= t_sl:
                    hit_sl = True
                    exit_px = t_sl
                elif high[i] >= t_tp:
                    hit_tp = True
                    exit_px = t_tp
            else:
                if high[i] >= t_sl:
                    hit_sl = True
                    exit_px = t_sl
                elif low[i] <= t_tp:
                    hit_tp = True
                    exit_px = t_tp
            if hit_sl or hit_tp:
                pnl = ((exit_px - t_entry) if t_dir == "BUY" else (t_entry - exit_px)) * t_size
                equity += pnl
                trades.append(
                    dict(
                        entry_bar=t_bar,
                        exit_bar=i,
                        direction=t_dir,
                        entry=t_entry,
                        sl=t_sl,
                        tp=t_tp,
                        exit_price=exit_px,
                        pnl=pnl,
                        result="WIN" if hit_tp else "LOSS",
                        equity_after=equity,
                        size=t_size,
                        zone_top=t_zt,
                        zone_bottom=t_zb,
                    )
                )
                in_trade = False
        if not in_trade:
            try_open(i)
        eq_curve[i] = equity

    if in_trade:
        exit_px = float(close[-1])
        pnl = ((exit_px - t_entry) if t_dir == "BUY" else (t_entry - exit_px)) * t_size
        equity += pnl
        trades.append(
            dict(
                entry_bar=t_bar,
                exit_bar=n - 1,
                direction=t_dir,
                entry=t_entry,
                sl=t_sl,
                tp=t_tp,
                exit_price=exit_px,
                pnl=pnl,
                result="OPEN",
                equity_after=equity,
                size=t_size,
                zone_top=t_zt,
                zone_bottom=t_zb,
            )
        )
        eq_curve[-1] = equity

    if not trades:
        return pl.DataFrame(), eq_curve
    print(f"Trades executed: {len(trades)}")
    return pl.DataFrame(trades), eq_curve


def compute_metrics(trades_df: pl.DataFrame, eq_curve: List[float], cfg: Config) -> Dict[str, float]:
    if trades_df.is_empty():
        return {}
    ec = [float(x) if not _is_nan(float(x)) else cfg.initial_capital for x in eq_curve]
    closed = trades_df.filter(pl.col("result") != "OPEN")
    if closed.is_empty():
        return {"total_trades": 0, "final_equity": float(ec[-1])}
    wins = closed.filter(pl.col("result") == "WIN")
    losses = closed.filter(pl.col("result") == "LOSS")
    nw, nl = wins.height, losses.height
    tot = closed.height
    gw = float(wins["pnl"].sum() or 0)
    gl = abs(float(losses["pnl"].sum() or 0))
    rets = [(ec[i] - ec[i - 1]) / max(ec[i - 1], 1e-9) for i in range(1, len(ec))]
    sharpe = 0.0
    if len(rets) > 2:
        sd = statistics.pstdev(rets)
        if sd > 0:
            sharpe = float(statistics.mean(rets) / sd * math.sqrt(252 * 24 * 12))
    peak = 0.0
    max_dd = 0.0
    for x in ec:
        peak = max(peak, x)
        max_dd = min(max_dd, (x - peak) / max(peak, 1e-9))
    return {
        "total_trades": float(tot),
        "wins": float(nw),
        "losses": float(nl),
        "win_rate": float(nw / tot) if tot else 0.0,
        "total_pnl": float(closed["pnl"].sum() or 0),
        "gross_profit": gw,
        "gross_loss": gl,
        "profit_factor": (gw / gl) if gl > 1e-9 else 0.0,
        "final_equity": float(ec[-1]),
        "total_return_pct": float((ec[-1] - cfg.initial_capital) / max(cfg.initial_capital, 1e-9) * 100),
        "max_drawdown_pct": max_dd * 100,
        "sharpe_ratio": float(max(-50.0, min(50.0, sharpe))),
        "expectancy": float((closed["pnl"].mean() or 0)),
    }


def print_metrics(m: Dict[str, float], cfg: Config) -> None:
    if not m:
        print("No metrics (no closed trades).")
        return
    print(f"\n{'=' * 56}\n  MMA Trend-Filtered — XAUUSD backtest\n  {cfg.ticker} | {cfg.interval}\n{'=' * 56}")
    print(
        f"  Trades: {int(m['total_trades'])}  |  Win rate: {m['win_rate'] * 100:.1f}%  "
        f"|  PF: {m['profit_factor']:.2f}"
    )
    print(
        f"  Return: {m['total_return_pct']:.2f}%  |  Final equity: {m['final_equity']:.2f}  "
        f"|  Max DD: {m['max_drawdown_pct']:.2f}%"
    )
    print(f"  Sharpe (approx): {m['sharpe_ratio']:.2f}  |  Expectancy: {m['expectancy']:.2f}\n")


def _parse_timeframe_list(s: str) -> List[str]:
    out: List[str] = []
    for part in s.split(","):
        p = part.strip()
        if p:
            out.append(_normalize_tf(p))
    return out


def resolve_native_tf(csv_path: str, df: pl.DataFrame, override: Optional[str]) -> str:
    if override:
        return _normalize_tf(override)
    t = detect_native_timeframe(csv_path)
    if t:
        return t
    t2 = infer_native_timeframe_from_df(df)
    if t2:
        return t2
    print(
        "⚠️  Could not infer bar size from filename or timestamps; assuming 1m. "
        "Use --base-tf (e.g. --base-tf 5m) if this is wrong."
    )
    return "1m"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Gold (XAUUSD) MMA + SMC trend-filter backtest (1m / 5m / 15m by default)"
    )
    ap.add_argument(
        "--csv",
        default="XAUUSD/XAUUSD_M1_2024.csv",
        help="Gold OHLCV CSV (1m recommended so 1m/5m/15m can all run)",
    )
    ap.add_argument(
        "--timeframes",
        default="1m,5m,15m",
        help="Comma-separated timeframes to run (each gets its own subfolder)",
    )
    ap.add_argument(
        "--base-tf",
        default="",
        help="Override native bar size if filename inference is wrong (e.g. 5m)",
    )
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default="2099-12-31")
    ap.add_argument("--swing-len", type=int, default=7, help="Zone strength (pivot left/right)")
    ap.add_argument("--zone-width", type=float, default=1.2, help="ATR multiplier for zone height")
    ap.add_argument("--max-zones", type=int, default=20)
    ap.add_argument("--atr", type=int, default=14)
    ap.add_argument("--swings-length", type=int, default=50, help="SMC swing leg length (Pine default)")
    ap.add_argument("--no-trend-filter", action="store_true", help="Disable Strong High/Low filter")
    ap.add_argument("--rr", type=float, default=2.0, help="Take-profit R multiple (1:2 => 2)")
    ap.add_argument("--capital", type=float, default=10_000.0)
    ap.add_argument("--risk-pct", type=float, default=2.0)
    ap.add_argument("--risk-sizing", choices=("initial", "equity"), default="initial")
    ap.add_argument("--max-leverage", type=float, default=1.0)
    ap.add_argument("--max-trades-per-session", type=int, default=3)
    ap.add_argument("--output-dir", default="gold_mma_results")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    targets = _parse_timeframe_list(args.timeframes)
    if not targets:
        raise SystemExit("No timeframes in --timeframes")

    base_cfg = Config(
        ticker=args.csv,
        interval="",
        start=args.start,
        end=args.end,
        swing_len=args.swing_len,
        zone_width=args.zone_width,
        max_zones=args.max_zones,
        atr_period=args.atr,
        swings_length=args.swings_length,
        use_trend_filter=not args.no_trend_filter,
        risk_reward=args.rr,
        initial_capital=args.capital,
        risk_per_trade_pct=args.risk_pct,
        risk_sizing=args.risk_sizing,
        max_leverage=args.max_leverage,
        max_trades_per_session=args.max_trades_per_session,
        output_dir=args.output_dir,
    )

    t0 = time.perf_counter()
    df0 = load_gold_csv(args.csv)
    df0 = filter_date_range(df0, args.start, args.end)
    if df0.is_empty():
        raise SystemExit("No rows after date filter.")

    native = resolve_native_tf(args.csv, df0, args.base_tf.strip() or None)
    print(f"\n📊  Source data: {args.csv}\n    Inferred native timeframe: {native}\n    Running: {', '.join(targets)}")

    summary_rows: List[dict] = []

    for tf in targets:
        df_tf, source_tag = dataframe_for_target_tf(df0, native, tf)
        tf_dir = os.path.join(args.output_dir, tf)
        os.makedirs(tf_dir, exist_ok=True)

        if df_tf is None:
            print(f"\n⏭️  Skip {tf}: finer than source ({native}); need a finer CSV for this TF.")
            summary_rows.append(
                dict(
                    timeframe=tf,
                    status="skipped",
                    source="",
                    bars=0,
                    native_tf=native,
                )
            )
            continue

        if df_tf.is_empty():
            print(f"\n⏭️  Skip {tf}: no bars after resample.")
            summary_rows.append(
                dict(
                    timeframe=tf,
                    status="no_bars",
                    source=source_tag,
                    bars=0,
                    native_tf=native,
                )
            )
            continue

        cfg = Config(
            ticker=f"{args.csv} [{source_tag}]",
            interval=tf,
            start=base_cfg.start,
            end=base_cfg.end,
            swing_len=base_cfg.swing_len,
            zone_width=base_cfg.zone_width,
            max_zones=base_cfg.max_zones,
            atr_period=base_cfg.atr_period,
            swings_length=base_cfg.swings_length,
            use_trend_filter=base_cfg.use_trend_filter,
            risk_reward=base_cfg.risk_reward,
            initial_capital=base_cfg.initial_capital,
            risk_per_trade_pct=base_cfg.risk_per_trade_pct,
            risk_sizing=base_cfg.risk_sizing,
            max_leverage=base_cfg.max_leverage,
            max_trades_per_session=base_cfg.max_trades_per_session,
            output_dir=tf_dir,
        )

        print(f"\n── {tf}  ({len(df_tf):,} bars, {source_tag}) ──")
        sig = generate_signals(df_tf, cfg)
        trades, eq = run_backtest(df_tf, sig, cfg)
        metrics = compute_metrics(trades, eq, cfg)
        print_metrics(metrics, cfg)

        if not trades.is_empty():
            trades.write_csv(os.path.join(tf_dir, "trades.csv"))
        if not sig.is_empty():
            sig.write_csv(os.path.join(tf_dir, "signals.csv"))

        mpath = os.path.join(tf_dir, "metrics.txt")
        with open(mpath, "w", encoding="utf-8") as f:
            for k, v in sorted(metrics.items()):
                f.write(f"{k}={v}\n")

        row = dict(
            timeframe=tf,
            status="ok",
            source=source_tag,
            bars=len(df_tf),
            native_tf=native,
        )
        for k, v in metrics.items():
            row[k] = v
        summary_rows.append(row)
        print(f"💾  {tf_dir}/  (trades.csv, signals.csv, metrics.txt)")

    summary_path = os.path.join(args.output_dir, "timeframe_summary.csv")
    pl.DataFrame(summary_rows).write_csv(summary_path)
    print(f"\n📑  Combined summary → {summary_path}  [{time.perf_counter() - t0:.2f}s total]\n")


if __name__ == "__main__":
    main()
