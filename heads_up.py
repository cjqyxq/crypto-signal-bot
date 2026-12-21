"""
heads_up.py — "setup forming" alerts. INFORMATION ONLY: never opens, changes or closes a trade.
Every 4 hours (04, 08, 12, 16, 20 UTC; 00 UTC is skipped because the real daily scan runs then)
it looks at the still-forming daily candle and tells you which coins would trigger, or are
close to triggering, at the next 00:00 UTC close. Trades are still only placed by the tested
rules at the daily close. The only state it keeps is st["heads_up"] (which alerts were
already sent today).
"""

import hl_data as H
import majors as MJ
import strategy_daily as S

HOUR_MS, DAY_MS = 3_600_000, 86_400_000
SLOT_MS = 4 * HOUR_MS
NEAR_PCT = 2.0          # majors: "close to the 20-day breakout" if within 2%
V12_SCAN = 40           # v12: coins checked (top by 24h volume)
MAX_ITEMS = 8


def _fmt(p):
    return f"{p:.6g}"


def _marks_from_uni(uni):
    if uni is None:
        return {}
    try:
        if getattr(uni, "empty", False):
            return {}
        coins = uni["coin"]
        marks = uni["mark"]
        out = {}
        for c, m in zip(coins, marks):
            if c is not None and m is not None:
                val = float(m)
                if val > 0:
                    out[str(c)] = val
        return out
    except Exception:
        return {}


def _pnl_pct(pos, mark):
    entry = pos.get("entry")
    if entry is None or mark is None:
        return None
    entry_f = float(entry)
    mark_f = float(mark)
    if entry_f <= 0 or mark_f <= 0:
        return None
    if pos.get("side") == "LONG":
        return (mark_f / entry_f - 1.0) * 100.0
    return (entry_f / mark_f - 1.0) * 100.0


def _format_open_positions(st, uni=None):
    marks = _marks_from_uni(uni)
    lines = []
    for coin, p in (st.get("positions") or {}).items():
        side_cn = "做多" if p.get("side") == "LONG" else "做空"
        entry_str = f"入场 {_fmt(p['entry'])}" if p.get("entry") is not None else "持仓中"
        stop_str = f" | 止损 {_fmt(p['stop'])}" if p.get("stop") is not None else ""
        pnl = _pnl_pct(p, marks.get(coin))
        pnl_str = f" | 浮盈 {pnl:+.1f}%" if pnl is not None else ""
        lines.append(f"  · v12 {side_cn} {coin}：{entry_str}{pnl_str}{stop_str}")
    for coin, p in ((st.get("majors") or {}).get("positions") or {}).items():
        side_cn = "做多" if p.get("side") == "LONG" else "做空"
        entry_str = f"入场 {_fmt(p['entry'])}" if p.get("entry") is not None else "持仓中"
        pnl = _pnl_pct(p, marks.get(coin))
        pnl_str = f" | 浮盈 {pnl:+.1f}%" if pnl is not None else ""
        stop_val = p.get("stop")
        stop_str = f" | 移动止损 {_fmt(stop_val)}" if stop_val is not None else ""
        lines.append(f"  · 主流 {side_cn} {coin}：{entry_str}{pnl_str}{stop_str}")
    if not lines:
        return "\n\n📌 当前持仓：无"
    return "\n\n📌 当前持仓：\n" + "\n".join(lines)


def due(st, now_ms):
    hu = st.get("heads_up") or {}
    slot = now_ms // SLOT_MS
    return slot > hu.get("slot", -1) and (slot * SLOT_MS // HOUR_MS) % 24 != 0


def run(st, now_ms, uni, tg):
    hu = st.setdefault("heads_up", {})
    slot = now_ms // SLOT_MS
    if not due(st, now_ms):
        return
    hu["slot"] = slot

    day = now_ms // DAY_MS
    if hu.get("day") != day:
        hu["day"], hu["sent"] = day, []
    sent = set(hu.get("sent", []))
    hours_left = ((day + 1) * DAY_MS - now_ms) / HOUR_MS

    items = []

    # majors: provisional 20-day breakout on the forming daily candle
    held = (st.get("majors") or {}).get("positions", {})
    for coin in MJ.COINS:
        if coin in held:
            continue
        try:
            d = H.candles(coin, "1d", now_ms - 400 * DAY_MS, now_ms)
        except Exception as e:
            print(f"[heads-up] {coin}: {e}")
            continue
        if len(d) < MJ.M.TREND_SMA + 5:
            continue
        r = MJ.features(d).iloc[-1]
        c = float(r["close"])
        if r["long_sig"] or r["short_sig"]:
            side = "LONG" if r["long_sig"] else "SHORT"
            side_cn = "做多" if side == "LONG" else "做空"
            lvl = r["hi"] if side == "LONG" else r["lo"]
            pos_cn = "突破上方" if side == "LONG" else "跌破下方"
            txt = f"🏛️ {coin} {side_cn} ({side})：若按当前价格收盘将触发信号（当前 {_fmt(c)}，{pos_cn} {_fmt(lvl)}）"
        elif c > r["sma"] and (r["hi"] - c) / c * 100 <= NEAR_PCT:
            side, txt = "LONG", f"🏛️ {coin} 做多 (LONG)：距离 20 日高点 {_fmt(r['hi'])} 仅差 {(r['hi'] - c) / c * 100:.1f}%（上升趋势）"
        elif c < r["sma"] and (c - r["lo"]) / c * 100 <= NEAR_PCT:
            side, txt = "SHORT", f"🏛️ {coin} 做空 (SHORT)：距离 20 日低点 {_fmt(r['lo'])} 仅差 {(c - r['lo']) / c * 100:.1f}%（下降趋势）"
        else:
            continue
        key = f"M:{coin}:{side}"
        if key not in sent:
            items.append(txt)
            sent.add(key)

    # v12: dip-in-trend setup on the forming daily candle (most liquid coins only)
    if uni is not None:
        live = uni[~uni["delisted"]].sort_values("day_ntl_vlm", ascending=False).head(V12_SCAN)
        for coin in live["coin"]:
            if coin in st.get("positions", {}) or any(o["coin"] == coin for o in st.get("orders", [])):
                continue
            try:
                d = H.candles(coin, "1d", now_ms - 300 * DAY_MS, now_ms)
            except Exception as e:
                print(f"[heads-up] {coin}: {e}")
                continue
            if len(d) < S.D.MIN_HISTORY:
                continue
            r = S.features(d).iloc[-1]
            if not (r["long_setup"] or r["short_setup"]):
                continue
            side = "LONG" if r["long_setup"] else "SHORT"
            side_cn = "做多" if side == "LONG" else "做空"
            trend_cn = "位于 SMA100 上方" if side == "LONG" else "位于 SMA100 下方"
            key = f"V:{coin}:{side}"
            if key not in sent:
                items.append(
                    f"📉 v12 {coin} {side_cn} ({side})：趋势回调形态酝酿中（RSI-3 {r['rsi']:.0f}，{trend_cn}）"
                )
                sent.add(key)
            if len(items) >= MAX_ITEMS:
                break

    hu["sent"] = sorted(sent)
    if items:
        tg(
            "🔔 <b>潜在交易机会预警</b>（仅供观察，不会自动下单）\n"
            + "\n".join(items[:MAX_ITEMS])
            + f"\n\n仅当形态在下一个 00:00 UTC 日线收盘时依然成立，机器人才会在收盘后挂单"
            f"（距下次收盘约 {hours_left:.0f} 小时）。"
            + _format_open_positions(st, uni)
        )
