#!/usr/bin/env python3
"""
hermes_hourly_report.py
Fetches signals from GitHub, runs the validator, then sends a formatted summary report to Telegram
matching the expected output format.

Usage:
    python hermes_hourly_report.py [--dry-run] [--skip-prices]
"""

import json
import os
import sys
import time
import base64
import urllib.request
from datetime import datetime, timezone
from collections import defaultdict
import requests

# ── Config ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
GH_TOKEN_FILE = os.path.join(SCRIPT_DIR, ".gh_token")
TG_TOKEN_FILE = os.path.join(SCRIPT_DIR, ".tg_token")

# Fallback to the shared hermes-agent token dir (single source of truth)
_HERMES_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "AppData", "Local", "hermes", "hermes-agent")
if not os.path.exists(GH_TOKEN_FILE) and os.path.exists(os.path.join(_HERMES_DIR, ".gh_token")):
    GH_TOKEN_FILE = os.path.join(_HERMES_DIR, ".gh_token")
if not os.path.exists(TG_TOKEN_FILE) and os.path.exists(os.path.join(_HERMES_DIR, ".tg_token")):
    TG_TOKEN_FILE = os.path.join(_HERMES_DIR, ".tg_token")

SIGNAL_LOG_FILE = os.path.join(SCRIPT_DIR, "signals_log.json")
GH_API_URL = "https://api.github.com/repos/maheshwetlit/crypto-signal-bot/contents/signals_log.json"
CHAT_ID = "5515185305"
CAPITAL = 1000.0

EXCHANGE_APIS = {
    "Binance": {
        "url": "https://api.binance.com/api/v3/ticker/price?symbol={symbol}",
        "price_key": "price",
    },
    "KuCoin": {
        "url": "https://api.kucoin.com/api/v1/market/orderbook/level1?symbol={symbol}",
        "price_key": "price",
    },
    "Bybit": {
        "url": "https://api.bybit.com/v5/market/tickers?category=linear&symbol={symbol}",
        "price_key": "lastPrice",
    },
}


def load_token(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    return ""


def gh_fetch_signals():
    token = load_token(GH_TOKEN_FILE)
    if not token:
        print("[ERROR] No GitHub token found")
        sys.exit(1)
    req = urllib.request.Request(
        GH_API_URL,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github.v3+json",
        },
    )
    resp = urllib.request.urlopen(req, timeout=15)
    data = json.loads(resp.read())
    raw = base64.b64decode(data["content"]).decode()
    return json.loads(raw)


def gh_commit_signals(signals):
    token = load_token(GH_TOKEN_FILE)
    content = json.dumps(signals, indent=2)
    encoded = base64.b64encode(content.encode()).decode()
    req = urllib.request.Request(
        GH_API_URL,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github.v3+json",
        },
    )
    resp = urllib.request.urlopen(req, timeout=15)
    sha = json.loads(resp.read())["sha"]
    payload = json.dumps(
        {
            "message": "Signal update " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "content": encoded,
            "sha": sha,
        }
    ).encode()
    req2 = urllib.request.Request(
        GH_API_URL,
        data=payload,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github.v3+json",
            "Content-Type": "application/json",
        },
        method="PUT",
    )
    resp2 = urllib.request.urlopen(req2, timeout=15)
    return resp2.status == 200


def format_symbol(pair, exchange):
    pair = pair.strip()
    if exchange == "KuCoin":
        if "/" in pair:
            return pair.replace("/", "-")
        for quote in ["USDT", "USDC", "BTC", "ETH", "DAI", "TUSD"]:
            if pair.endswith(quote) and len(pair) > len(quote):
                return pair[: -len(quote)] + "-" + quote
        return pair
    if exchange in ("Binance", "Bybit"):
        return pair.replace("/", "").replace("-", "")
    return pair


def get_price(symbol, exchange):
    if exchange not in EXCHANGE_APIS:
        exchange = "Binance"
    api = EXCHANGE_APIS[exchange]
    formatted = format_symbol(symbol, exchange)
    try:
        r = requests.get(api["url"].format(symbol=formatted), timeout=5)
        r.raise_for_status()
        data = r.json()
        if exchange == "KuCoin" and "data" in data:
            data = data["data"]
        elif exchange == "Bybit" and "result" in data:
            tickers = data["result"].get("list", [])
            data = tickers[0] if tickers else {}
        price = float(data.get(api["price_key"], 0))
        if price > 0:
            return price
    except Exception:
        pass
    return None


def send_telegram(message):
    """Send message to Telegram, splitting into chunks if > 4096 chars."""
    token = load_token(TG_TOKEN_FILE)
    if not token:
        print("[ERROR] No Telegram token")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    max_len = 4096
    chunks = []
    while len(message) > max_len:
        idx = message.rfind("\n", 0, max_len)
        if idx == -1:
            idx = max_len
        chunks.append(message[:idx])
        message = message[idx + 1 :]
    chunks.append(message)
    all_ok = True
    for i, chunk in enumerate(chunks):
        try:
            r = requests.post(
                url,
                json={"chat_id": CHAT_ID, "text": chunk, "parse_mode": "HTML"},
                timeout=15,
            )
            if not r.json().get("ok", False):
                print(f"[ERROR] Telegram part {i+1} failed: {r.text}")
                all_ok = False
            if i < len(chunks) - 1:
                time.sleep(1)
        except Exception as e:
            print(f"[ERROR] Telegram: {e}")
            all_ok = False
    return all_ok


def _save_report_state(total_closed, wins, losses, net_pnl):
    """Save current report state so the next run can compute period delta."""
    state = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_closed": total_closed,
        "wins": wins,
        "losses": losses,
        "net_pnl": net_pnl,
    }
    state_file = os.path.join(SCRIPT_DIR, "last_report_state.json")
    try:
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception:
        pass


def load_last_snapshot():
    """Load the last report state for period delta calculation."""
    state_file = os.path.join(SCRIPT_DIR, "last_report_state.json")
    if not os.path.exists(state_file):
        return None
    try:
        with open(state_file, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        pass
    return None


def _classify(sig):
    """Robustly classify a signal as 'WIN' / 'LOSS' / 'OPEN' regardless of whether the bot used status or result fields.
    Fixes the old bug where STALE/CLOSED-loss signals (status='CLOSED', result='STALE') were excluded from
    BOTH win and loss counts, inflating the reported win rate."""
    st = sig.get("status")
    res = sig.get("result")
    if st == "WIN" or res == "WIN":
        return "WIN"
    if st == "LOSS" or res in ("LOSS", "STALE", "EXPIRED"):
        return "LOSS"
    if st == "CLOSED":
        pnl = sig.get("pnl_usd")
        if pnl is not None:
            return "WIN" if pnl > 0 else "LOSS"
        return "LOSS"
    if st == "OPEN":
        return "OPEN"
    if res == "WIN":
        return "WIN"
    return "OPEN"


def build_report(signals, fetch_failures=0, skip_prices=False):
    wins = [s for s in signals if _classify(s) == "WIN"]
    losses = [s for s in signals if _classify(s) == "LOSS"]
    opens = [s for s in signals if _classify(s) == "OPEN"]
    closed = wins + losses
    total = len(signals)
    wr = (len(wins) / len(closed) * 100) if closed else 0
    lr = (len(losses) / len(closed) * 100) if closed else 0
    net_pnl = sum(s.get("pnl_usd") or 0 for s in closed)
    capital_return = (net_pnl / (len(closed) * CAPITAL) * 100) if closed else 0

    prev = load_last_snapshot()
    period_pnl = None
    period_closed = None
    period_wins = None
    period_losses = None
    if prev:
        prev_pnl = prev.get("net_pnl", 0)
        prev_total = prev.get("total_closed", 0)
        period_pnl = round(net_pnl - prev_pnl, 2)
        period_closed = len(closed) - prev_total
        period_wins = len(wins) - prev.get("wins", 0)
        period_losses = len(losses) - prev.get("losses", 0)

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    L = []
    L.append("📊 <b>信号验证器小时报</b>")
    L.append(f"🕐 {now_str} UTC")
    L.append("━━━━━━━━━━━━━━━━━━━━")
    L.append("")
    L.append("📈 <b>核心汇总</b>")
    L.append(f"信号总数：{total} | ✅ {len(wins)} | ❌ {len(losses)} | ⏳ {len(opens)}")
    if fetch_failures:
        L.append(f"⚠️ 行情拉取失败：{fetch_failures} 次")
    L.append(f"🎯 胜率：{wr:.1f}%")
    L.append(f"📉 亏损率：{lr:.1f}%")
    pnl_sign = "+" if net_pnl >= 0 else ""
    L.append(f"💰 净盈亏：{pnl_sign}${net_pnl:,.2f}（按单笔 ${CAPITAL:,.0f} 测算）")
    L.append(f"💵 资金回报率：{pnl_sign}{capital_return:.1f}%")

    if period_pnl is not None:
        pd_sign = "+" if period_pnl >= 0 else ""
        L.append("")
        L.append(f"📅 自上次报告以来：新增平仓 {period_closed} 笔（{period_wins}胜/{period_losses}负）→ {pd_sign}${period_pnl:,.2f}")
        L.append(f"   ↳ 累计：{pnl_sign}${net_pnl:,.2f}（共 {len(closed)} 笔已平仓信号）")

    pair_dir_stats = defaultdict(lambda: {"w": 0, "l": 0, "o": 0, "pnl": 0.0, "n": 0})
    for s in signals:
        pair = s.get("pair", "?")
        direction = s.get("direction", "?")
        key = (pair, direction)
        pair_dir_stats[key]["n"] += 1
        pair_dir_stats[key]["pnl"] += s.get("pnl_usd") or 0
        c = _classify(s)
        if c == "WIN":
            pair_dir_stats[key]["w"] += 1
        elif c == "LOSS":
            pair_dir_stats[key]["l"] += 1
        elif c == "OPEN":
            pair_dir_stats[key]["o"] += 1

    sorted_pd = sorted(pair_dir_stats.items(), key=lambda x: (-x[1]["n"], -x[1]["pnl"]))
    L.append("")
    L.append("📋 <b>各币种方向明细</b>")
    L.append("━━━━━━━━━━━━━━━━━━━━")
    for (pair, direction), ps in sorted_pd:
        parts = []
        if ps["w"]:
            parts.append("✅" + str(ps["w"]))
        if ps["l"]:
            parts.append("❌" + str(ps["l"]))
        if ps["o"]:
            parts.append("⏳" + str(ps["o"]))
        status_str = " ".join(parts) if parts else "—"
        pnl_s = ("+" if ps["pnl"] >= 0 else "") + f"${ps['pnl']:,.2f}"
        L.append(f"🔹 {pair} ({direction}) → {ps['n']} 笔 | {status_str} | {pnl_s}")

    L.append("")
    L.append("🏆 <b>盈利最佳前 5</b>")
    for s in sorted(wins, key=lambda x: x.get("pnl_usd") or 0, reverse=True)[:5]:
        pct = s.get("pnl_pct") or 0
        pnl = s.get("pnl_usd") or 0
        L.append(f"  ✅ {s['pair']} {s['direction']} → +${pnl:,.2f} (+{pct:.1f}%)")

    L.append("")
    L.append("🔻 <b>亏损最多前 5</b>")
    for s in sorted(losses, key=lambda x: x.get("pnl_usd") or 0)[:5]:
        pct = s.get("pnl_pct") or 0
        pnl = s.get("pnl_usd") or 0
        L.append(f"  ❌ {s['pair']} {s['direction']} → -${abs(pnl):,.2f} ({pct:.1f}%)")

    L.append("")
    L.append(f"⏳ <b>当前持仓中 ({len(opens)})</b>")
    if not skip_prices:
        for s in opens:
            entry = s.get("entry", 0)
            direction = s.get("direction", "")
            exchange = s.get("exchange", "KuCoin")
            pair = s.get("pair", "")
            current = get_price(pair, exchange)
            if current and entry:
                if direction == "LONG":
                    upnl_pct = (current - entry) / entry * 100
                else:
                    upnl_pct = (entry - current) / entry * 100
                upnl_usd = round(CAPITAL * upnl_pct / 100, 2)
                L.append(
                    f"  ⏳ {pair} {direction} | 现价：{current:.6f} | "
                    f"浮盈亏：{upnl_pct:+.2f}% ({upnl_usd:+,.0f})"
                )
            else:
                L.append(f"  ⏳ {pair} {direction} | 入场价：{entry:.6f} | 现价暂无")
    else:
        for s in opens:
            L.append(f"  ⏳ {s['pair']} {s.get('direction','')} | 入场价：{s.get('entry',0):.6f}")

    try:
        _save_report_state(len(closed), len(wins), len(losses), net_pnl)
    except Exception:
        pass
    return "\n".join(L)


def get_last_run_time():
    """Read the last successful run time from the tracker log."""
    tracker_file = os.path.join(SCRIPT_DIR, "win_loss_tracker.json")
    if os.path.exists(tracker_file):
        try:
            with open(tracker_file, encoding="utf-8") as f:
                data = json.load(f)
            snaps = data.get("snapshots", [])
            if snaps:
                return datetime.fromisoformat(snaps[-1]["timestamp"])
        except Exception:
            pass
    return None


def run_gap_recovery(last_run):
    """If we were offline for >2 hours, run extra validator passes to catch up."""
    if last_run is None:
        return
    now = datetime.now(timezone.utc)
    gap_hours = (now - last_run).total_seconds() / 3600
    if gap_hours <= 2:
        return
    print(f"[RECOVERY] Offline gap detected: {gap_hours:.1f}h since last run")
    print("[RECOVERY] Running extra validation passes...")
    import hermes_validator as _val
    for pass_num in range(min(int(gap_hours), 6)):
        print(f"[RECOVERY] Validation pass {pass_num+1}...")
        try:
            _val.validate_signals()
        except Exception as e:
            print(f"[RECOVERY] Pass {pass_num+1} error: {e}")
        if pass_num < int(gap_hours) - 1:
            time.sleep(5)
    print("[RECOVERY] Gap recovery complete")


def main():
    dry_run = "--dry-run" in sys.argv
    skipPrices = "--skip-prices" in sys.argv or dry_run

    if not dry_run:
        last_run = get_last_run_time()
        if last_run:
            gap_h = (datetime.now(timezone.utc) - last_run).total_seconds() / 3600
            if gap_h > 2:
                run_gap_recovery(last_run)

    print("[1/5] Fetching signals from GitHub...")
    signals = gh_fetch_signals()
    open_count = len([s for s in signals if _classify(s) == "OPEN"])
    print(f"       {len(signals)} signals ({open_count} OPEN)")
    with open(SIGNAL_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(signals, f, indent=2)

    print("[2/5] Running validator...")
    import hermes_validator as _val
    import io, contextlib
    val_buf = io.StringIO()
    with contextlib.redirect_stdout(val_buf), contextlib.redirect_stderr(val_buf):
        _val.validate_signals()
    val_output = val_buf.getvalue()
    fetch_failures = val_output.count("[ERROR] All attempts failed")
    val_lines = [l for l in val_output.strip().split("\n") if l]
    if val_lines:
        for l in val_lines[-5:]:
            print(f"       {l}")
    print(f"       Fetch failures: {fetch_failures}")

    print("[3/5] Reading updated signals...")
    with open(SIGNAL_LOG_FILE, encoding="utf-8") as f:
        updated = json.load(f)

    print("[4/5] Committing to GitHub...")
    if os.environ.get("HERMES_REPORT_WRITE") == "1" and not dry_run:
        try:
            if gh_commit_signals(updated):
                print("       Committed OK")
            else:
                print("       WARN: commit returned False — signals not synced to GitHub")
        except Exception as e:
            print(f"       WARN: GitHub commit failed ({e}) — signals not synced to GitHub")
        print("       The validator still updated the local signals_log.json")
    else:
        print("       READ-ONLY: report does not write the log (bot is sole writer)")

    print("[5/5] Building report...")
    report = build_report(updated, fetch_failures, skipPrices)
    if dry_run:
        print("\n" + "=" * 50)
        print("REPORT PREVIEW:")
        print("=" * 50)
        print(report)
    else:
        if send_telegram(report):
            print("       Sent to Telegram OK")
        else:
            print("       ERROR: Telegram send failed")
        with open(os.path.join(SCRIPT_DIR, "last_hourly_report.txt"), "w", encoding="utf-8") as f:
            f.write(report)

    print("[6/6] Running win/loss tracker...")
    try:
        import subprocess as sp
        tracker_result = sp.run(
            [sys.executable, os.path.join(SCRIPT_DIR, "win_loss_tracker.py")],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if tracker_result.stdout:
            print(tracker_result.stdout.strip())
    except Exception as e:
        print(f"       Tracker error (non-fatal): {e}")
    print("[DONE]")


if __name__ == "__main__":
    main()
