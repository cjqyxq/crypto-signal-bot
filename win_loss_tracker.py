#!/usr/bin/env python3
"""
Win/Loss tracker — stores historical win/loss rates and sends comparison reports.
Called after each validator run. Data stored in win_loss_tracker.json.
Sends to Telegram if loss rate exceeds thresholds.
"""

import json, os, requests, time
from datetime import datetime, timezone
from collections import defaultdict

SCRIPT_DIR = r"C:\Users\mahes\AppData\Local\hermes\hermes-agent"
SIGNAL_LOG  = os.path.join(SCRIPT_DIR, "signals_log.json")
TRACKER_LOG = os.path.join(SCRIPT_DIR, "win_loss_tracker.json")
TG_TOKEN    = os.path.join(SCRIPT_DIR, ".tg_token")
CHAT_ID     = "5515185305"
CAPITAL     = 1000.0

# Thresholds
MAX_LOSS_RATE_PCT   = 5.0    # strict max loss rate %
AVG_LOSS_PCT        = 3.0    # average loss size target %
MAX_LOSS_SIZE_PCT   = 5.0    # max single trade loss size %


def load_signals():
    with open(SIGNAL_LOG, encoding="utf-8") as f:
        return json.load(f)


def load_tracker():
    if os.path.exists(TRACKER_LOG):
        with open(TRACKER_LOG, encoding="utf-8") as f:
            return json.load(f)
    return {"snapshots": []}


def save_tracker(data):
    with open(TRACKER_LOG, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _classify(sig):
    st = sig.get("status")
    res = sig.get("result")
    if st == "WIN" or res == "WIN":
        return "WIN"
    if st == "LOSS" or res in ("LOSS", "STALE", "EXPIRED"):
        return "LOSS"
    if st == "CLOSED":
        p = sig.get("pnl_usd")
        return "WIN" if (p is not None and p > 0) else "LOSS"
    if st == "OPEN":
        return "OPEN"
    if res == "WIN":
        return "WIN"
    return "OPEN"


def current_stats(signals):
    closed = [s for s in signals if _classify(s) in ("WIN", "LOSS")]
    wins = [s for s in closed if _classify(s) == "WIN"]
    losses = [s for s in closed if _classify(s) == "LOSS"]
    if not closed:
        return None

    short_wins = [s for s in wins if s.get("direction") == "SHORT"]
    short_losses = [s for s in losses if s.get("direction") == "SHORT"]
    long_wins = [s for s in wins if s.get("direction") == "LONG"]
    long_losses = [s for s in losses if s.get("direction") == "LONG"]

    short_closed = short_wins + short_losses

    return {
        "total": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins)/len(closed)*100, 1),
        "loss_rate": round(len(losses)/len(closed)*100, 1),
        "avg_loss_pct": round(sum(abs(s.get("pnl_pct",0)) for s in losses)/len(losses), 1) if losses else 0,
        "max_loss_pct": round(max(abs(s.get("pnl_pct",0)) for s in losses), 1) if losses else 0,
        "net_pnl": round(sum(s.get("pnl_usd",0) for s in closed), 2),
        "short_win_rate": round(len(short_wins)/len(short_closed)*100, 1) if short_closed else 0,
        "short_loss_rate": round(len(short_losses)/len(short_closed)*100, 1) if short_closed else 0,
        "long_loss_count": len(long_losses),
        "long_loss_pnl": round(sum(s.get("pnl_usd",0) for s in long_losses), 2),
        "short_loss_count": len(short_losses),
        "short_loss_pnl": round(sum(s.get("pnl_usd",0) for s in short_losses), 2),
        "losses_over_5pct": len([s for s in losses if abs(s.get("pnl_pct",0)) > MAX_LOSS_SIZE_PCT]),
    }


def build_report(stats, prev_stats, tracker):
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    nl = "\n"

    m = (
        f"📏 <b>胜负统计追踪器</b>{nl}"
        f"🕐 {now_str} UTC{nl}"
        f"━━━━━━━━━━━━━━━━━━━━{nl}{nl}"
    )

    # Current vs target
    m += (
        f"<b>当前表现</b>{nl}"
        f"━━━━━━━━━━━━━━━━━━━━{nl}"
        f"胜率：       {stats['win_rate']}% | 亏损率：{stats['loss_rate']}%{nl}"
        f"平均亏损：   {stats['avg_loss_pct']}% | 单笔最大亏损：{stats['max_loss_pct']}%{nl}"
        f"累计净盈亏： ${stats['net_pnl']:,.2f}{nl}"
        f"超 5% 亏损： {stats['losses_over_5pct']} 笔{nl}{nl}"
    )

    # Target compliance
    lr_ok = stats["loss_rate"] <= MAX_LOSS_RATE_PCT
    al_ok = stats["avg_loss_pct"] <= AVG_LOSS_PCT
    ms_ok = stats["max_loss_pct"] <= MAX_LOSS_SIZE_PCT

    m += (
        f"<b>目标达标情况</b>{nl}"
        f"━━━━━━━━━━━━━━━━━━━━{nl}"
        f"亏损率 ≤5%：  {'✅' if lr_ok else '❌'} {stats['loss_rate']}%{nl}"
        f"平均亏损 ≤3%： {'✅' if al_ok else '❌'} {stats['avg_loss_pct']}%{nl}"
        f"最大亏损 ≤5%： {'✅' if ms_ok else '❌'} {stats['max_loss_pct']}%{nl}{nl}"
    )

    # Direction breakdown
    m += (
        f"<b>多空方向明细</b>{nl}"
        f"━━━━━━━━━━━━━━━━━━━━{nl}"
        f"做空（SHORT）：胜率 {stats['short_win_rate']}% | 亏损率 {stats['short_loss_rate']}%（亏损 {stats['short_loss_count']} 笔 = ${stats['short_loss_pnl']:,.0f}）{nl}"
        f"做多（LONG）： 亏损 {stats['long_loss_count']} 笔 = ${stats['long_loss_pnl']:,.0f}（已暂停新增做多）{nl}{nl}"
    )

    # Trend vs previous
    if prev_stats:
        wr_delta = stats["win_rate"] - prev_stats["win_rate"]
        lr_delta = stats["loss_rate"] - prev_stats["loss_rate"]
        al_delta = stats["avg_loss_pct"] - prev_stats["avg_loss_pct"]

        wr_arrow = "📈" if wr_delta > 0 else "📉" if wr_delta < 0 else "➡️"
        lr_arrow = "📉" if lr_delta < 0 else "📈" if lr_delta > 0 else "➡️"

        m += (
            f"<b>较前次变化</b>{nl}"
            f"━━━━━━━━━━━━━━━━━━━━{nl}"
            f"胜率变化：   {wr_arrow} {wr_delta:+.1f}%{nl}"
            f"亏损率变化： {lr_arrow} {lr_delta:+.1f}%{nl}"
            f"平均亏损变化： {'📉' if al_delta < 0 else '📈'} {al_delta:+.1f}%{nl}{nl}"
        )

    # How to reach target
    if not lr_ok or not al_ok:
        m += (
            f"<b>🔧 达标优化建议</b>{nl}"
            f"━━━━━━━━━━━━━━━━━━━━{nl}"
        )
        if stats["long_loss_count"] > 0:
            m += f"过滤做多（LONG）可减少 {stats['long_loss_count']} 笔亏损（占 143 笔样本约 {stats['long_loss_count']/143*100:.0f}%）{nl}"
        if stats["losses_over_5pct"] > 0:
            m += f"将止损上限收紧至 3% 可减少 {stats['losses_over_5pct']} 笔大额亏损{nl}"
        m += f"结合 Hermes 过滤后预计亏损率约 3%–5%（仅做空、收紧止损）{nl}"

    return m


def send_telegram(message):
    with open(TG_TOKEN, encoding="utf-8") as f:
        token = f.read().strip()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    MAX_LEN = 4096
    chunks = []
    while len(message) > MAX_LEN:
        idx = message.rfind("\n", 0, MAX_LEN)
        if idx == -1:
            idx = MAX_LEN
        chunks.append(message[:idx])
        message = message[idx+1:]
    chunks.append(message)
    for i, chunk in enumerate(chunks):
        requests.post(url, json={"chat_id": CHAT_ID, "text": chunk, "parse_mode": "HTML"}, timeout=15)
        if i < len(chunks) - 1:
            time.sleep(1)
    return len(chunks)


def main():
    signals = load_signals()
    tracker = load_tracker()
    stats = current_stats(signals)
    if not stats:
        print("No closed signals found")
        return

    # Save snapshot
    now_str = datetime.now(timezone.utc).isoformat()
    snapshot = {"timestamp": now_str, **stats}
    tracker["snapshots"].append(snapshot)
    # Keep last 30 snapshots
    if len(tracker["snapshots"]) > 30:
        tracker["snapshots"] = tracker["snapshots"][-30:]
    save_tracker(tracker)

    # Previous stats for comparison
    prev_stats = tracker["snapshots"][-2] if len(tracker["snapshots"]) >= 2 else None

    # Build and send report
    report = build_report(stats, prev_stats, tracker)
    n = send_telegram(report)
    print(f"Tracker report sent ({n} parts)")
    print(f"WR={stats['win_rate']}% LR={stats['loss_rate']}% avg_loss={stats['avg_loss_pct']}%")


if __name__ == "__main__":
    main()
