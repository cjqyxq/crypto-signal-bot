"""
majors_live.py — PAPER trading of the majors module (BTC/ETH/SOL/BNB daily trend-following).
Rules: majors.py (same code as the backtest).
Live differences, set by the user on 2026-12-03:
  * fixed $300 notional per trade (no risk-based sizing, no total money cap); one trade per coin.
Flow (called from crypto_signal_bot.py on every run):
  * hourly(): checks each open position's stop against the closed 1h candles
    (stop order fills at the stop, or at the candle open if it gapped through).
  * daily(): after each 00:00 UTC close: trail stops (3 ATR behind the best close), then new
    entries on 20-day closing breakouts in the SMA100 direction, filled at the current price.
  * close(): manual close from the tracker (exit reason MANUAL).
State lives in bot_state.json["majors"]; trades go to signals_log.json with strategy "majors-trend".
"""

from datetime import datetime, timezone
import hl_data as H
import majors as MJ
from majors import M

VERSION = "majors-trend"
NOTIONAL = 300.0
DAY_MS, HOUR_MS = 86_400_000, 3_600_000


def _iso(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def _fmt(p):
    return f"{p:.6g}"


def _format_v12_positions(st, marks=None):
    v12_pos = st.get("positions") or {}
    if not v12_pos:
        return "\nv12 当前持仓：无"
    marks_map = marks or {}
    v12_lines = []
    for coin, p in v12_pos.items():
        side = p.get("side")
        side_cn = "做多" if side == "LONG" else "做空"
        entry = p.get("entry")
        entry_str = f"入场 {_fmt(entry)}" if entry is not None else "持仓中"
        stop_val = p.get("stop") if p.get("stop") is not None else p.get("sl")
        stop_str = f" · 止损 {_fmt(stop_val)}" if stop_val is not None else ""

        pnl_str = ""
        mark = marks_map.get(coin)
        if entry is not None and mark is not None:
            entry_f, mark_f = float(entry), float(mark)
            if entry_f > 0 and mark_f > 0:
                ch = ((mark_f - entry_f) / entry_f if side == "LONG" else (entry_f - mark_f) / entry_f) * 100.0
                notional = p.get("notional")
                if notional is not None:
                    pnl_usd = float(notional) * ch / 100.0
                    pnl_str = f" · 浮盈 {ch:+.1f}%（{pnl_usd:+.2f} USD）"
                else:
                    pnl_str = f" · 浮盈 {ch:+.1f}%"

        v12_lines.append(f"  · {side_cn}（{side}） {coin}：{entry_str}{pnl_str}{stop_str}")
    return "\nv12 当前持仓：\n" + "\n".join(v12_lines)


def state(st, now_ms):
    m = st.setdefault("majors", {})
    m.setdefault("strategy", VERSION)
    m.setdefault("positions", {})
    m.setdefault("realized", 0.0)
    m.setdefault("last_hour_t", (now_ms // HOUR_MS) * HOUR_MS)
    m.setdefault("last_daily_t", (now_ms // DAY_MS) * DAY_MS)  # first scan after the next daily close
    return m


def _pnl(pos, px, days):
    n, e = pos["notional"], pos["entry"]
    gross = n * ((px - e) / e if pos["side"] == "LONG" else (e - px) / e)
    side_cost = (M.TAKER_FEE_PCT + M.SLIPPAGE_PCT) / 100
    cost = n * side_cost + n * px / e * side_cost + n * M.FUNDING_PCT_PER_DAY / 100 * max(days, 1)
    net = gross - cost
    return net, net / n * 100, net / pos["risk_usd"], cost


def _close(m, log, coin, px, reason, t, tg):
    p = m["positions"].pop(coin)
    days = int((t - p["fill_t"]) // DAY_MS)
    net, pct, r, cost = _pnl(p, px, days)
    m["realized"] += net
    won = net > 0
    for rec in log:
        if rec.get("id") == p["id"]:
            rec.update({
                "status": "WIN" if won else "LOSS",
                "result": "WIN" if won else "LOSS",
                "exit_reason": reason,
                "exit_price": px,
                "closed_at": _iso(t),
                "exit_time": _iso(t),
                "days_held": days,
                "pnl_usd": round(net, 2),
                "pnl_pct": round(pct, 3),
                "cost_usd": round(cost, 2),
                "r_multiple": round(r, 2),
                "sl": p["stop"],
            })
    side_cn = "做多" if p["side"] == "LONG" else "做空"
    tg(
        f"{'✅' if won else '❌'} <b>主流币已平仓（{side_cn} · {p['side']}）</b> <code>{coin}</code>（模拟盘）\n"
        f"平仓原因：{reason} · 持仓 {days} 天\n"
        f"入场价 <code>{_fmt(p['entry'])}</code> → 出场价 <code>{_fmt(px)}</code>\n"
        f"扣费后净盈亏：<b>{net:+.2f} USD</b>（{pct:+.2f}%，{r:+.2f}R）\n"
        f"主流币累计已实现盈亏：${m['realized']:+,.2f}"
    )


def hourly(st, log, hour_end, tg):
    m = state(st, hour_end)
    for coin in list(m["positions"]):
        try:
            bars = H.closed_only(H.candles(coin, "1h", m["last_hour_t"], hour_end), HOUR_MS, hour_end)
        except Exception as e:
            print(f"[majors 1h] {coin}: {e}")
            continue
        p = m["positions"][coin]
        for _, b in bars[bars["t"] >= max(m["last_hour_t"], p["fill_t"])].iterrows():
            hit = b["low"] <= p["stop"] if p["side"] == "LONG" else b["high"] >= p["stop"]
            if hit:
                px = min(b["open"], p["stop"]) if p["side"] == "LONG" else max(b["open"], p["stop"])
                if b["t"] <= p["fill_t"]:  # the candle the entry happened in: fill at the stop
                    px = p["stop"]
                _close(m, log, coin, float(px), "STOP", int(b["t"]) + HOUR_MS, tg)
                break
    m["last_hour_t"] = hour_end


def daily(st, log, day_t, marks, tg):
    m = state(st, day_t)
    if day_t <= m["last_daily_t"]:
        return
    lines, new = [], []
    for coin in MJ.COINS:
        try:
            d = H.closed_only(H.candles(coin, "1d", day_t - 400 * DAY_MS, day_t), DAY_MS, day_t)
        except Exception as e:
            print(f"[majors 1d] {coin}: {e}")
            continue
        if len(d) < M.TREND_SMA + 5 or int(d["t"].iloc[-1]) != day_t - DAY_MS:
            continue
        f = MJ.features(d)
        row = f.iloc[-1]
        close, atr = float(row["close"]), float(row["atr"])
        p = m["positions"].get(coin)
        if p:  # trail the stop after the close (only ever tightens)
            if p["side"] == "LONG":
                p["best"] = max(p["best"], close)
                p["stop"] = max(p["stop"], p["best"] - M.TRAIL_ATR * atr)
                ch = (close / p["entry"] - 1) * 100
            else:
                p["best"] = min(p["best"], close)
                p["stop"] = min(p["stop"], p["best"] + M.TRAIL_ATR * atr)
                ch = (p["entry"] / close - 1) * 100
            for rec in log:
                if rec.get("id") == p["id"]:
                    rec["sl"] = p["stop"]
            side_cn = "做多" if p["side"] == "LONG" else "做空"
            lines.append(
                f"• {side_cn}（{p['side']}） {coin}：{ch:+.1f}%（${p['notional'] * ch / 100:+.2f}）· 入场 {_fmt(p['entry'])}"
                f" · 移动止损 {_fmt(p['stop'])} · 第 {int((day_t - p['fill_t']) // DAY_MS)} 天"
            )
            continue
        if not (row["long_sig"] or row["short_sig"]):
            trend_cn = "向上" if close > row["sma"] else "向下"
            lines.append(
                f"• {coin}：暂不入场（趋势{trend_cn}；20日区间 {_fmt(row['lo'])}–{_fmt(row['hi'])}，收盘价 {_fmt(close)}）"
            )
            continue
        side = "LONG" if row["long_sig"] else "SHORT"
        side_cn = "做多" if side == "LONG" else "做空"
        px = float(marks.get(coin) or close)
        dist = M.INIT_STOP_ATR * atr
        stop = px - dist if side == "LONG" else px + dist
        pos = {
            "side": side,
            "entry": px,
            "stop": stop,
            "notional": NOTIONAL,
            "risk_usd": NOTIONAL * dist / px,
            "best": px,
            "fill_t": day_t,
            "id": f"{datetime.fromtimestamp(day_t / 1000, tz=timezone.utc):%Y%m%d}-{coin}-M{side[0]}",
        }
        m["positions"][coin] = pos
        log.append({
            "id": pos["id"],
            "strategy": VERSION,
            "time": _iso(day_t),
            "pair": f"{coin}/USD",
            "exchange": "Hyperliquid (paper)",
            "direction": side,
            "style": "MAJORS_TREND",
            "entry": px,
            "sl": stop,
            "tp1": None,
            "tp_main": None,
            "notional": NOTIONAL,
            "risk_pct": round(dist / px * 100, 2),
            "capital": NOTIONAL,
            "status": "OPEN",
            "result": None,
            "exit_price": None,
            "pnl_usd": None,
            "closed_at": None,
            "exit_time": None,
        })
        new.append(coin)
        breakout_cn = "突破 20 日高点" if side == "LONG" else "跌破 20 日低点"
        sma_cn = "位于 SMA100 上方" if side == "LONG" else "位于 SMA100 下方"
        tg(
            f"🏛️ <b>主流币已开仓（{side_cn} · {side}）</b>（模拟盘 · 趋势跟踪）\n"
            f"交易对：<code>{coin}</code> 永续合约（Hyperliquid）\n"
            f"入场价：<code>{_fmt(px)}</code>（日线收盘后市价成交）\n"
            f"初始止损：<code>{_fmt(stop)}</code>（{(stop - px) / px * 100:+.1f}%），随后按最佳收盘价回撤 {M.TRAIL_ATR:g} ATR 移动止损\n"
            f"止盈：无固定止盈 — 由移动止损离场；无持仓时间限制\n"
            f"仓位规模：${NOTIONAL:,.0f} = {NOTIONAL / px:.6g} {coin} · 触发初始止损预估亏损：${NOTIONAL * dist / px:,.2f}\n"
            f"触发原因：收盘价{breakout_cn}"
            f"（{_fmt(row['hi'] if side == 'LONG' else row['lo'])}），趋势{sma_cn}（{_fmt(row['sma'])}）"
        )
    unreal = 0.0
    for coin, p in m["positions"].items():
        px = float(marks.get(coin) or p["entry"])
        unreal += p["notional"] * ((px - p["entry"]) / p["entry"] if p["side"] == "LONG" else (p["entry"] - px) / p["entry"])
    tg(
        f"🏛️ <b>主流币日报</b>（{_iso(day_t)[:10]}，模拟盘 · 单笔 ${NOTIONAL:,.0f}）\n"
        f"当前持仓：{len(m['positions'])}/4 · 浮动盈亏 ${unreal:+,.2f} · 已实现盈亏 ${m['realized']:+,.2f}\n"
        + "\n".join(lines)
        + (f"\n今日新增：{', '.join(new)}" if new else "")
        + _format_v12_positions(st, marks)
    )
    m["last_daily_t"] = day_t


def close(st, log, coin, px, t, tg):
    m = state(st, t)
    if coin not in m["positions"]:
        return False
    _close(m, log, coin, float(px), "MANUAL", t, tg)
    return True
