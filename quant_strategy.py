"""
EMA TREND RIDER — Indian Market Quant Strategy
=====================================================
Market   : NSE India (Nifty 50 or any .NS stock)
Capital  : ₹10,000
Timeframe: 1H
Style    : Trend Following (Multi-factor)

STRATEGY RULES
--------------
Entry (Long only):
  1. EMA9 > EMA21 > EMA50   — bullish trend alignment
  2. ADX > 25               — market is in a trend (not ranging)
  3. RSI between 45–65      — momentum without being overbought
  4. Volume > 1.5x 20-bar avg — institutional participation
  5. Candle closed above EMA21 after touching it (pullback + bounce)

Exit:
  - Stop Loss  : Entry − 1.5 × ATR(14)
  - Take Profit: Entry + 3.0 × ATR(14)   [2:1 R:R minimum]
  - Trailing   : Once +1.5x ATR in profit, trail stop by 1x ATR

Position Sizing:
  - Risk per trade = 1.5% of capital (~₹150 on ₹10k)
  - Qty = Risk / (Entry − SL)

Edge / Why it works:
  - EMA9/21/50 alignment filters out choppy/ranging markets
  - ADX ensures we only trade when price has directional conviction
  - RSI 45–65 zone = momentum without extended overbuying
  - Volume filter = smart money is driving the move
  - Pullback entry = better R:R vs chasing breakouts
"""

import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# CONFIGURATION  (edit these)
# ─────────────────────────────────────────────
SYMBOL      = "^NSEI"      # Nifty 50 index. Use "RELIANCE.NS", "TCS.NS", etc. for stocks
CAPITAL     = 10_000       # Starting capital in INR
RISK_PCT    = 0.015        # 1.5% risk per trade  →  ₹150 on ₹10k
PERIOD      = "1y"         # History to fetch
INTERVAL    = "1h"         # 1-hour bars

# Indicator params
EMA_FAST    = 9
EMA_MID     = 21
EMA_SLOW    = 50
RSI_PERIOD  = 14
ATR_PERIOD  = 14
ADX_PERIOD  = 14
VOL_MULT    = 1.5          # volume must exceed 1.5× 20-bar average
SL_MULT     = 1.5          # stop-loss  = entry − SL_MULT  × ATR
TP_MULT     = 3.0          # take-profit = entry + TP_MULT × ATR
TRAIL_MULT  = 1.0          # trailing stop kicks in at SL_MULT profit, trails by TRAIL_MULT×ATR

MC_SIMS     = 1_000        # Monte Carlo simulations


# ─────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────
def _synthetic_nifty_data(n_bars: int = 1500) -> pd.DataFrame:
    """Generate realistic synthetic Nifty 50 1H OHLCV data when live feed unavailable."""
    np.random.seed(42)
    start_price = 21_500.0
    mu    = 0.00012          # ~30% annualised drift on 1H bars
    sigma = 0.0042           # ~26% annualised vol
    log_returns = np.random.normal(mu, sigma, n_bars)

    closes = start_price * np.exp(np.cumsum(log_returns))
    highs  = closes * (1 + np.abs(np.random.normal(0, 0.0025, n_bars)))
    lows   = closes * (1 - np.abs(np.random.normal(0, 0.0025, n_bars)))
    opens  = np.roll(closes, 1)
    opens[0] = start_price
    volume = np.random.randint(500_000, 3_000_000, n_bars).astype(float)

    idx = pd.bdate_range(start="2024-01-01", periods=n_bars, freq="h")
    df  = pd.DataFrame({"Open": opens, "High": highs, "Low": lows,
                        "Close": closes, "Volume": volume}, index=idx)
    return df


def fetch_data(symbol: str, period: str, interval: str) -> pd.DataFrame:
    try:
        df = yf.download(symbol, period=period, interval=interval, progress=False)
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df.dropna(inplace=True)
        if len(df) < 100:
            raise ValueError("insufficient data")
        print(f"  Loaded {len(df)} live bars for {symbol}")
    except Exception as e:
        print(f"  Live data unavailable ({e}). Using synthetic Nifty 50 data.")
        df = _synthetic_nifty_data()
    return df


# ─────────────────────────────────────────────
# 2. INDICATORS
# ─────────────────────────────────────────────
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    # EMAs
    df["ema_fast"] = df["Close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_mid"]  = df["Close"].ewm(span=EMA_MID,  adjust=False).mean()
    df["ema_slow"] = df["Close"].ewm(span=EMA_SLOW, adjust=False).mean()

    # RSI
    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).rolling(RSI_PERIOD).mean()
    loss  = (-delta.clip(upper=0)).rolling(RSI_PERIOD).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    # ATR
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    df["atr"] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(ATR_PERIOD).mean()

    # ADX (Wilder smoothed)
    plus_dm  = df["High"].diff().clip(lower=0)
    minus_dm = (-df["Low"].diff()).clip(lower=0)
    plus_dm[plus_dm  <= minus_dm] = 0
    minus_dm[minus_dm <= plus_dm] = 0
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    plus_di  = 100 * (plus_dm.rolling(ADX_PERIOD).mean()  / tr.rolling(ADX_PERIOD).mean())
    minus_di = 100 * (minus_dm.rolling(ADX_PERIOD).mean() / tr.rolling(ADX_PERIOD).mean())
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    df["adx"] = dx.rolling(ADX_PERIOD).mean()

    # Volume MA
    df["vol_ma"] = df["Volume"].rolling(20).mean()

    return df


# ─────────────────────────────────────────────
# 3. MULTI-FACTOR SIGNAL
# ─────────────────────────────────────────────
def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    df["signal"] = 0

    bull_alignment = (df["ema_fast"] > df["ema_mid"]) & (df["ema_mid"] > df["ema_slow"])
    trend_strength = df["adx"] > 25
    rsi_zone       = (df["rsi"] > 45) & (df["rsi"] < 65)
    volume_surge   = df["Volume"] > (df["vol_ma"] * VOL_MULT)
    pullback       = df["Low"]   < df["ema_mid"]    # bar touched EMA21
    bounce         = df["Close"] > df["ema_mid"]    # closed back above EMA21

    long_condition = (
        bull_alignment & trend_strength & rsi_zone &
        volume_surge & pullback & bounce
    )
    df.loc[long_condition, "signal"] = 1

    signal_count = df["signal"].sum()
    print(f"  Signals generated: {int(signal_count)}")
    return df


# ─────────────────────────────────────────────
# 4. BACKTEST
# ─────────────────────────────────────────────
def run_backtest(df: pd.DataFrame):
    capital       = float(CAPITAL)
    equity_curve  = [capital]
    trades        = []
    position      = None

    for i in range(1, len(df)):
        row  = df.iloc[i]
        prev = df.iloc[i - 1]

        # ── Manage open position ──────────────────
        if position is not None:
            # Update trailing stop once profit >= SL_MULT×ATR
            unrealised = row["Close"] - position["entry"]
            trail_threshold = SL_MULT * position["atr"]
            if unrealised >= trail_threshold:
                new_trail = row["Close"] - TRAIL_MULT * position["atr"]
                position["sl"] = max(position["sl"], new_trail)

            hit_sl = row["Low"]  <= position["sl"]
            hit_tp = row["High"] >= position["tp"]

            if hit_sl or hit_tp:
                exit_price = position["sl"] if hit_sl else position["tp"]
                pnl = (exit_price - position["entry"]) * position["qty"]
                capital += pnl
                trades.append({
                    "entry_time": position["entry_time"],
                    "exit_time":  row.name,
                    "entry":      position["entry"],
                    "exit":       exit_price,
                    "sl":         position["sl"],
                    "tp":         position["tp"],
                    "qty":        round(position["qty"], 4),
                    "pnl":        round(pnl, 2),
                    "result":     "WIN" if pnl > 0 else "LOSS",
                })
                position = None

        # ── New entry ─────────────────────────────
        if position is None and prev["signal"] == 1 and prev["atr"] > 0:
            entry = float(row["Open"])
            atr   = float(prev["atr"])
            sl    = entry - SL_MULT * atr
            tp    = entry + TP_MULT * atr
            risk  = capital * RISK_PCT
            qty   = risk / (entry - sl) if (entry - sl) > 0 else 0

            if qty > 0:
                position = {
                    "entry_time": row.name,
                    "entry": entry,
                    "sl":    sl,
                    "tp":    tp,
                    "qty":   qty,
                    "atr":   atr,
                }

        equity_curve.append(capital)

    return pd.Series(equity_curve, dtype=float), pd.DataFrame(trades)


# ─────────────────────────────────────────────
# 5. PERFORMANCE METRICS
# ─────────────────────────────────────────────
def compute_metrics(equity: pd.Series, trades: pd.DataFrame) -> dict:
    returns  = equity.pct_change().dropna()
    total_ret = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
    n_periods = len(equity)
    cagr      = ((equity.iloc[-1] / equity.iloc[0]) ** (252 * 6.25 / n_periods) - 1) * 100
    sharpe    = (returns.mean() / returns.std() * np.sqrt(252 * 6.25)) if returns.std() > 0 else 0

    drawdown  = (equity - equity.cummax()) / equity.cummax()
    max_dd    = drawdown.min() * 100

    recovery  = 0
    if len(trades) > 0:
        win_rate      = (trades["result"] == "WIN").mean() * 100
        avg_win       = trades.loc[trades["result"] == "WIN", "pnl"].mean() if (trades["result"] == "WIN").any() else 0
        avg_loss      = trades.loc[trades["result"] == "LOSS","pnl"].mean() if (trades["result"] == "LOSS").any() else 0
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")
        rr_ratio      = abs(avg_win / avg_loss) if avg_loss != 0 else 0
    else:
        win_rate = profit_factor = rr_ratio = avg_win = avg_loss = 0

    return {
        "Total Return (%)":    round(total_ret, 2),
        "CAGR (%)":            round(cagr, 2),
        "Sharpe Ratio":        round(sharpe, 2),
        "Max Drawdown (%)":    round(max_dd, 2),
        "Win Rate (%)":        round(win_rate, 2),
        "Total Trades":        len(trades),
        "Profit Factor":       round(profit_factor, 2),
        "Avg Win  (INR)":      round(avg_win,  2),
        "Avg Loss (INR)":      round(avg_loss, 2),
        "Reward:Risk Ratio":   round(rr_ratio, 2),
        "Final Capital (INR)": round(float(equity.iloc[-1]), 2),
    }


# ─────────────────────────────────────────────
# 6. MONTE CARLO SIMULATION
# ─────────────────────────────────────────────
def monte_carlo(trades: pd.DataFrame, capital: float = CAPITAL, n_sims: int = MC_SIMS):
    if len(trades) == 0:
        print("  No trades — skipping Monte Carlo.")
        return None

    pnl_arr  = trades["pnl"].values
    finals   = []

    for _ in range(n_sims):
        sim = capital + np.cumsum(np.random.choice(pnl_arr, size=len(pnl_arr), replace=True))
        finals.append(sim[-1])

    finals = np.array(finals)
    prob_loss  = (finals < capital).mean() * 100
    p5, p50, p95 = np.percentile(finals, [5, 50, 95])

    print("\n=== MONTE CARLO SIMULATION ===")
    print(f"  Simulations        : {n_sims:,}")
    print(f"  Probability of Loss: {prob_loss:.1f}%")
    print(f"  5th  Percentile    : ₹{p5:,.0f}")
    print(f"  Median Outcome     : ₹{p50:,.0f}")
    print(f"  95th Percentile    : ₹{p95:,.0f}")
    print(f"  Worst Case         : ₹{finals.min():,.0f}")
    print(f"  Best Case          : ₹{finals.max():,.0f}")
    print(f"  Verdict            : {'ROBUST' if prob_loss < 35 else 'MODERATE' if prob_loss < 50 else 'FRAGILE'}")

    return finals


# ─────────────────────────────────────────────
# 7. REGIME DETECTION  (for live use)
# ─────────────────────────────────────────────
def detect_regime(df: pd.DataFrame) -> str:
    last = df.iloc[-1]
    if last["ema_fast"] > last["ema_mid"] > last["ema_slow"] and last["adx"] > 25:
        return "BULLISH TREND — favour longs, avoid shorts"
    if last["ema_fast"] < last["ema_mid"] < last["ema_slow"] and last["adx"] > 25:
        return "BEARISH TREND — stay out (long-only strategy), or flip short"
    return "SIDEWAYS / LOW ADX — avoid trading, wait for breakout"


# ─────────────────────────────────────────────
# 8. CHARTS
# ─────────────────────────────────────────────
def plot_results(df: pd.DataFrame, equity: pd.Series, trades: pd.DataFrame, mc_results):
    fig, axes = plt.subplots(4, 1, figsize=(15, 14))
    fig.suptitle(f"EMA Trend Rider — {SYMBOL} (1H) | Capital ₹{CAPITAL:,}", fontsize=14, fontweight="bold")

    # — Price + EMAs
    ax = axes[0]
    ax.plot(df.index, df["Close"], color="white", linewidth=0.8, label="Close")
    ax.plot(df.index, df["ema_fast"], color="cyan",   linewidth=1.0, label=f"EMA{EMA_FAST}")
    ax.plot(df.index, df["ema_mid"],  color="orange",  linewidth=1.0, label=f"EMA{EMA_MID}")
    ax.plot(df.index, df["ema_slow"], color="magenta", linewidth=1.0, label=f"EMA{EMA_SLOW}")
    buys = df[df["signal"] == 1]
    ax.scatter(buys.index, buys["Close"], marker="^", color="lime", s=40, zorder=5, label="Entry Signal")
    ax.set_facecolor("#111111")
    ax.legend(fontsize=7)
    ax.set_title("Price & EMA Alignment")
    ax.grid(alpha=0.15)

    # — Equity curve
    ax = axes[1]
    ax.plot(equity.values, color="limegreen", linewidth=1.2)
    ax.axhline(CAPITAL, color="gray", linestyle="--", linewidth=0.8, label="Start Capital")
    ax.fill_between(range(len(equity)), CAPITAL, equity.values,
                    where=(equity.values >= CAPITAL), color="green", alpha=0.15)
    ax.fill_between(range(len(equity)), CAPITAL, equity.values,
                    where=(equity.values <  CAPITAL), color="red",   alpha=0.15)
    ax.set_facecolor("#111111")
    ax.set_title("Equity Curve (₹)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.15)

    # — Per-trade P&L
    ax = axes[2]
    if len(trades) > 0:
        colors = ["limegreen" if r == "WIN" else "crimson" for r in trades["result"]]
        ax.bar(range(len(trades)), trades["pnl"], color=colors, edgecolor="none")
        ax.axhline(0, color="white", linewidth=0.6)
        ax.set_title(f"Per-Trade P&L ({len(trades)} trades | Win rate {(trades['result']=='WIN').mean()*100:.1f}%)")
    else:
        ax.set_title("No Trades")
    ax.set_facecolor("#111111")
    ax.grid(alpha=0.15)

    # — Monte Carlo
    ax = axes[3]
    if mc_results is not None:
        ax.hist(mc_results, bins=60, color="steelblue", edgecolor="none", alpha=0.85)
        ax.axvline(CAPITAL, color="red",    linestyle="--", linewidth=1.2, label="Break-even")
        ax.axvline(np.percentile(mc_results, 5),  color="orange", linestyle="--", linewidth=1.0, label="5th pct")
        ax.axvline(np.percentile(mc_results, 95), color="lime",   linestyle="--", linewidth=1.0, label="95th pct")
        ax.set_title("Monte Carlo — Final Capital Distribution (1,000 simulations)")
        ax.set_xlabel("Final Capital (INR)")
        ax.legend(fontsize=8)
    ax.set_facecolor("#111111")
    ax.grid(alpha=0.15)

    plt.style.use("dark_background")
    plt.tight_layout()
    out_path = "/home/user/shop/quant_strategy_result.png"
    plt.savefig(out_path, dpi=150, facecolor="#0d0d0d")
    plt.close()
    print(f"\n  Chart saved → {out_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  EMA TREND RIDER — Indian Market Quant Strategy")
    print("=" * 55)

    df = fetch_data(SYMBOL, PERIOD, INTERVAL)
    df = add_indicators(df)
    df = generate_signals(df)

    equity, trades = run_backtest(df)
    metrics = compute_metrics(equity, trades)
    regime  = detect_regime(df)

    print("\n=== BACKTEST RESULTS ===")
    for k, v in metrics.items():
        print(f"  {k:<25}: {v}")

    print(f"\n=== CURRENT MARKET REGIME ===")
    print(f"  {regime}")

    mc_results = monte_carlo(trades)
    plot_results(df, equity, trades, mc_results)

    print("\n=== LIVE TRADE RULES (Quick Reference) ===")
    print(f"  Market    : {SYMBOL} | 1H")
    print(f"  Capital   : ₹{CAPITAL:,}")
    print(f"  Risk/Trade: {RISK_PCT*100:.1f}% = ₹{CAPITAL*RISK_PCT:.0f}")
    print(f"  Entry     : EMA{EMA_FAST}>EMA{EMA_MID}>EMA{EMA_SLOW} + ADX>25 + RSI 45-65 + Volume>{VOL_MULT}x + Pullback to EMA{EMA_MID}")
    print(f"  Stop Loss : Entry - {SL_MULT}×ATR")
    print(f"  Target    : Entry + {TP_MULT}×ATR  (R:R = {int(TP_MULT/SL_MULT)}:1)")
    print(f"  Trail     : Activate at +{SL_MULT}×ATR profit, trail by {TRAIL_MULT}×ATR")
    print("=" * 55)
