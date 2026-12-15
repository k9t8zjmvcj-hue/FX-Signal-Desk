
"""Multi-timeframe workflow: 15m plans, 5m setups, 1m entry confirmation.

    plan()      15m -> trend, regime, swing levels, directional bias
    setups()     5m -> enabled strategies, fresh valid setups
    execute()    1m -> entry confirmation; stop refined from 5m structure
    evaluate()  all -> bias -> setup -> trigger -> risk -> final signal

Only CLOSED candles are used. A bias alone never triggers a trade.
WAIT and NO TRADE are valid outcomes. No orders are ever placed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import trend_state
from .backtest import pip_size
from .confluence import combine
from .config import load as load_config, enabled_strategies
from .indicators import atr, pivot_idx
from .news import upcoming_high
from .regime import current_regime
from .risk import dedupe, invalidated, position_size, validate
from .sessions import session_labels
from .strategies import STRATEGIES, FAMILIES

BAR_MIN_WF = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "4h": 240, "1d": 1440
}

NEUTRAL_OK = {"mean_reversion", "price_action", "ict"}
MIN_BARS = {"plan": 260, "setup": 300, "execute": 40}
WINDOW = 1500


def _dec(symbol: str) -> int:
    p = pip_size(symbol)
    return 3 if p == 0.01 else 2 if p == 0.1 else 5


# ------------------------------------------------------------------
# 1. PLAN: 15m directional bias
# ------------------------------------------------------------------
def plan(df: pd.DataFrame, symbol: str, timeframe: str = "15m") -> dict:
    """Directional bias from the planning timeframe."""
    if df is None or len(df) < MIN_BARS["plan"]:
        return dict(
            bias="NO TRADE", trend=None, regime=None, levels=[],
            reasons=[f"not enough {timeframe} candles to plan"]
        )

    tr, rg = trend_state(df), current_regime(df)
    a = float(atr(df).iloc[-1])
    price = float(df["close"].iloc[-1])

    hi = pivot_idx(df["high"].to_numpy(), 3, "max")[-3:]
    lo = pivot_idx(df["low"].to_numpy(), 3, "min")[-3:]

    levels = [
        dict(kind="resistance", price=float(df["high"].iloc[i]),
             t=df.index[i].isoformat())
        for i in hi if df["high"].iloc[i] > price
    ] + [
        dict(kind="support", price=float(df["low"].iloc[i]),
             t=df.index[i].isoformat())
        for i in lo if df["low"].iloc[i] < price
    ]

    for level in levels:
        level["zone"] = [
            level["price"] - 0.25 * a,
            level["price"] + 0.25 * a
        ]

    reasons = [
        f"{timeframe} trend is {tr['label'].lower()} ({tr['structure']})",
        f"{timeframe} regime is {rg['label']}"
        + (f" (ADX {rg['adx']})" if rg["adx"] is not None else "")
    ]

    if rg["label"] == "volatile":
        bias = "NO TRADE"
        reasons.append("volatility is far above normal: stand aside")
    elif tr["label"] == "Bullish" and rg["label"] in ("trending", "transition"):
        bias = "BUY"
    elif tr["label"] == "Bearish" and rg["label"] in ("trending", "transition"):
        bias = "SELL"
    else:
        bias = "NEUTRAL"
        reasons.append(
            "no clear direction: only range / price-action ideas are allowed"
        )

    return dict(
        bias=bias, trend=tr, regime=rg, levels=levels,
        atr=a, reasons=reasons
    )


# ------------------------------------------------------------------
# 2. SETUP: 5m strategies
# ------------------------------------------------------------------
def setups(
    df: pd.DataFrame,
    symbol: str,
    bias: str,
    cfg: dict,
    enabled: list[str] | None = None,
    mode: str = "scalp"
):
    """Return fresh valid setups and rejected setup explanations."""
    enabled = enabled or enabled_strategies(cfg)
    age = cfg["workflow"]["setup_max_age_bars"]
    d = df.iloc[-WINDOW:]
    last = len(d) - 1
    found, rejected = [], []

    for name in enabled:
        cls = STRATEGIES[name]
        if mode not in cls.PRESETS:
            continue

        try:
            sigs = cls(mode).generate(d, symbol)
        except Exception as e:
            rejected.append(f"{name}: error {type(e).__name__}")
            continue

        for sig in dedupe(sigs, cfg["risk"]["dedupe_bars"]):
            if sig.idx < last - age + 1:
                continue

            why = invalidated(sig, d)
            if why:
                rejected.append(f"{cls.label} {sig.direction}: {why}")
                continue

            if bias == "NO TRADE":
                continue

            if (bias == "BUY" and sig.side == -1) or (
                bias == "SELL" and sig.side == 1
            ):
                rejected.append(
                    f"{cls.label} {sig.direction}: against the 15m {bias.lower()} bias"
                )
                continue

            if bias == "NEUTRAL" and sig.family not in NEUTRAL_OK:
                rejected.append(
                    f"{cls.label} {sig.direction}: "
                    f"{FAMILIES.get(sig.family, sig.family)} needs a clear 15m direction"
                )
                continue

            found.append(sig)

    return found, rejected


# ------------------------------------------------------------------
# 3. EXECUTE: 1m entry confirmation, 5m stop structure
# ------------------------------------------------------------------
def execute(
    df1: pd.DataFrame,
    sig,
    a_setup: float,
    cfg: dict,
    df_setup: pd.DataFrame | None = None
) -> dict:
    """Confirm entry on 1m candles and refine stop using 5m structure."""
    side = sig.side
    wf = cfg["workflow"]

    risk0 = (sig.entry - sig.sl) * side
    if risk0 <= 0:
        return dict(
            ready=False,
            wait="invalid setup risk: stop is on the wrong side",
            notes=[]
        )

    if df1 is None or len(df1) < MIN_BARS["execute"]:
        return dict(
            ready=False,
            wait="not enough closed 1m candles for entry confirmation",
            notes=[]
        )

    o, h, l, c = (
        df1[k].to_numpy() for k in ("open", "high", "low", "close")
    )

    a1 = float(atr(df1).iloc[-1])
    notes = []
    sig_time = pd.Timestamp(sig.time)
    after = df1.index > sig_time
    px = float(c[-1])

    if sig.entry_type == "limit":
        touched = (
            bool(
                (l[after] <= sig.entry).any()
                if side == 1
                else (h[after] >= sig.entry).any()
            )
            if after.any()
            else False
        )

        if not touched:
            return dict(
                ready=False,
                wait=f"limit entry {sig.entry:.{_dec(sig.symbol)}f} not reached yet",
                notes=notes
            )

        notes.append("price has reached the 5m setup limit zone")
        entry = float(sig.entry)

    else:
        moved = (px - sig.entry) * side / risk0
        if moved > wf["chase_r"]:
            return dict(
                ready=False,
                wait=f"price already ran {moved:.1f}R from setup entry: wait for a pullback",
                notes=notes
            )
        entry = px

    # 1m confirmation: the last closed candle must move in our
    # direction and close beyond the previous 1m candle extreme.
    ok = (
        c[-1] > o[-1] and c[-1] > h[-2]
        if side == 1
        else c[-1] < o[-1] and c[-1] < l[-2]
    )

    if not ok:
        return dict(
            ready=False,
            wait="waiting for a 1m candle to close in the trade direction through the previous high/low",
            notes=notes
        )

    notes.append(
        "1m entry confirmed: candle closed "
        + ("up through the previous high" if side == 1
           else "down through the previous low")
    )

    if sig.entry_type == "market":
        entry = px

    # Refine the stop from 5m structure, not noisy 1m swings.
    sl = float(sig.sl)
    structure = df_setup if df_setup is not None else df1

    if structure is not None and len(structure) >= 30:
        seg = structure.iloc[-30:]
        piv = pivot_idx(
            seg["low"].to_numpy() if side == 1 else seg["high"].to_numpy(),
            2,
            "min" if side == 1 else "max"
        )

        if piv:
            j = piv[-1]
            if side == 1:
                cand = float(seg["low"].iloc[j] - 0.2 * a_setup)
                tighter = cand > sl
            else:
                cand = float(seg["high"].iloc[j] + 0.2 * a_setup)
                tighter = cand < sl

            if (
                tighter
                and (entry - cand) * side >= 1.0 * a_setup
                and (entry - cand) * side > 0
            ):
                notes.append(
                    f"stop refined to the last 5m swing "
                    f"({cand:.{_dec(sig.symbol)}f}) instead of "
                    f"{sl:.{_dec(sig.symbol)}f}"
                )
                sl = cand

    if (entry - sl) * side <= 0:
        return dict(
            ready=False,
            wait="stop would be on the wrong side after refinement",
            notes=notes
        )

    return dict(ready=True, entry=entry, sl=sl, notes=notes, wait=None)


# ------------------------------------------------------------------
# 4. EVALUATE: 15m bias -> 5m setup -> 1m trigger -> risk
# ------------------------------------------------------------------
def evaluate(
    symbol: str,
    frames: dict,
    cfg: dict | None = None,
    events: list | None = None,
    now: pd.Timestamp | None = None,
    enabled: list[str] | None = None
) -> dict:
    """Return BUY / SELL / WAIT / NO TRADE from closed candle frames."""
    cfg = cfg or load_config()
    wf = cfg["workflow"]
    now = now or pd.Timestamp.now(tz="UTC")

    dec = _dec(symbol)
    tf = dict(
        plan=wf["plan"],
        setup=wf["setup"],
        execute=wf["execute"]
    )

    out = dict(
        symbol=symbol,
        state="NO TRADE",
        timeframes=tf,
        stages={},
        reasons=[],
        rejected=[],
        signal=None,
        bias=None
    )
    stages = out["stages"]

    def finish(state, reason=None):
        out["state"] = state
        if reason:
            out["reasons"].append(reason)
        return out

    df_p = frames.get(tf["plan"])
    df_s = frames.get(tf["setup"])
    df_e = frames.get(tf["execute"])

    missing = [
        tf[k]
        for k, d in (
            ("plan", df_p),
            ("setup", df_s),
            ("execute", df_e)
        )
        if d is None or len(d) < MIN_BARS[k]
    ]

    if missing:
        stages["plan"] = dict(
            status="fail",
            text=f"missing or too short: {', '.join(missing)}"
        )
        return finish(
            "NO TRADE",
            f"not enough data on {', '.join(missing)}"
        )

    warn = upcoming_high(events or [], symbol, now) if events else None
    if warn:
        stages["news"] = dict(status="fail", text=warn)

    # 1. 15m directional plan
    pl = plan(df_p, symbol, tf["plan"])
    out["bias"] = pl["bias"]
    out["plan"] = dict(
        bias=pl["bias"],
        trend=pl["trend"],
        regime=pl["regime"],
        reasons=pl["reasons"],
        levels=pl["levels"][:6]
    )

    stages["plan"] = dict(
        status=(
            "pass" if pl["bias"] in ("BUY", "SELL")
            else "wait" if pl["bias"] == "NEUTRAL"
            else "fail"
        ),
        text=f"{tf['plan']} bias {pl['bias']}: "
             + "; ".join(pl["reasons"])
    )

    if warn:
        return finish("NO TRADE", warn)

    if pl["bias"] == "NO TRADE":
        return finish("NO TRADE", "; ".join(pl["reasons"]))

    # 2. 5m setup
    found, rejected = setups(
        df_s, symbol, pl["bias"], cfg, enabled
    )
    out["rejected"] = rejected

    reg_setup = current_regime(df_s)
    sess = str(session_labels(df_s.index)[-1])
    in_kz = sess in ("London KZ", "NY AM KZ", "NY PM KZ")

    best = combine(
        found,
        reg_setup["label"],
        pl["bias"] if pl["bias"] in ("BUY", "SELL") else "",
        in_kz
    )

    if not best["side"]:
        stages["setup"] = dict(
            status="wait",
            text=f"no valid {tf['setup']} setup right now"
        )
        return finish(
            "WAIT",
            f"no valid setup on {tf['setup']} yet"
        )

    sig = max(best["signals"], key=lambda s: s.rr)

    stages["setup"] = dict(
        status="pass",
        text=f"{tf['setup']} setup: "
             + ", ".join(sorted({
                 STRATEGIES[s.strategy].label
                 for s in best["signals"]
             }))
    )

    # 3. 1m entry confirmation
    a_setup = float(atr(df_s).iloc[-1])
    ex = execute(
        df_e,
        sig,
        a_setup,
        cfg,
        df_setup=df_s
    )

    if not ex["ready"]:
        stages["trigger"] = dict(
            status="wait",
            text=ex["wait"]
        )
        out["setup"] = dict(
            strategy=sig.strategy,
            direction=sig.direction,
            entry=sig.entry,
            sl=sig.sl,
            tp=sig.tp
        )
        return finish("WAIT", ex["wait"])

    stages["trigger"] = dict(
        status="pass",
        text="; ".join(ex["notes"]) or "1m entry confirmed"
    )

    # 4. Risk validation
    entry, sl = ex["entry"], ex["sl"]
    risk = (entry - sl) * sig.side

    rr_final = (
        (sig.tp - entry) * sig.side / risk
        if risk > 0 else 0
    )

    ok, why = validate(
        dict(side=sig.side, entry=entry, sl=sl, tp=sig.tp),
        a_setup,
        symbol,
        cfg,
        sess,
        reg_setup["vol_ratio"],
        sig.family
    )

    if not ok:
        stages["risk"] = dict(
            status="fail",
            text="; ".join(why)
        )
        out["rejected"] = out["rejected"] + [
            f"{sig.direction} {STRATEGIES[sig.strategy].label}: {w}"
            for w in why
        ]
        return finish(
            "NO TRADE",
            "risk check failed: " + "; ".join(why)
        )

    stages["risk"] = dict(
        status="pass",
        text=f"risk {risk / pip_size(symbol):.1f} pips, RR {rr_final:.2f}"
    )

    # 5. Final signal
    size = position_size(
        cfg["risk"]["account"],
        cfg["risk"]["risk_pct"],
        entry,
        sl,
        symbol
    )

    cls = STRATEGIES[sig.strategy]

    expl = [
        sig.reason,
        f"{tf['plan']} bias is {pl['bias']} "
        f"({pl['trend']['label'].lower()}, {pl['regime']['label']})",
        *best["notes"],
        *ex["notes"]
    ]

    expl += [
        f"also supported by {STRATEGIES[s.strategy].label}"
        for s in best["signals"] if s is not sig
    ][:3]

    if best["opposing"]:
        expl.append(
            "note: " + ", ".join(best["opposing"])
            + " ideas point the other way"
        )

    signal = dict(
        instrument=symbol,
        direction=sig.direction,
        strategy=cls.label,
        strategy_key=sig.strategy,
        family=sig.family,
        timeframe=(
            f"{tf['setup']} setup, {tf['execute']} entry "
            f"(plan {tf['plan']})"
        ),
        entry=round(entry, dec),
        entry_zone=[
            round(min(entry, sig.entry), dec),
            round(max(entry, sig.entry), dec)
        ],
        stop_loss=round(sl, dec),
        take_profit=[
            round(float(entry + sig.side * risk), dec),
            round(float(sig.tp), dec)
        ],
        risk_reward=round(rr_final, 2),
        risk_pips=round(risk / pip_size(symbol), 1),
        confidence=best["score"],
        confidence_note=(
            "confluence score (how much independent evidence lines up), "
            "not a win probability"
        ),
        regime=reg_setup["label"],
        timestamp=pd.Timestamp(df_e.index[-1]).isoformat(),
        invalidation=sig.invalidation,
        entry_type=sig.entry_type,
        expiry=int(getattr(sig, "expiry", 0) or 0),
        dec=dec,
        exec_min=BAR_MIN_WF.get(tf["execute"], 1),
        setup_min=BAR_MIN_WF.get(tf["setup"], 5),
        explanation=expl,
        position=size,
        rejection_reasons=out["rejected"][:5]
    )

    out["signal"] = signal
    out["setup"] = dict(
        strategy=sig.strategy,
        direction=sig.direction,
        entry=sig.entry,
        sl=sig.sl,
        tp=sig.tp
    )

    return finish(sig.direction)
