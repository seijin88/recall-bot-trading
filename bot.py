import os
import ccxt
import pandas as pd
from datetime import datetime

from recall import MemoryStore, serialize_for_openai
from openai import OpenAI

from memory.writers import write_market_observation

# =====================
# PATH & MEMORY
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

memory = MemoryStore(
    db_path=os.path.join(DATA_DIR, "recall_memory.db")
)

# =====================
# CONFIG
# =====================
PAIR = "BTC/USDT"
TIMEFRAME = "4h"
MODE = "paper"
MIN_CONFIDENCE = 0.65

# =====================
# INIT
# =====================
exchange = ccxt.binance()

llm = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# =====================
# MARKET DATA
# =====================
def fetch_ohlcv():
    ohlcv = exchange.fetch_ohlcv(PAIR, TIMEFRAME, limit=120)
    return pd.DataFrame(
        ohlcv,
        columns=["ts", "open", "high", "low", "close", "volume"]
    )

# =====================
# FEATURE ENGINE
# =====================
def build_features(df):
    last = df.iloc[-1]

    trend = "bullish" if last.close > df.close.mean() else "bearish"
    pullback = last.close < df.close.iloc[-5]

    return {
        "trend": trend,
        "setup": "pullback" if pullback else "none",
        "volume_trend": "down" if last.volume < df.volume.mean() else "up"
    }

# =====================
# LLM DECISION
# =====================
def ask_llm_decision(context):
    memory_context = serialize_for_openai(memory)

    messages = [
        {
            "role": "system",
            "content": (
                "Kamu adalah AI trading assistant yang konservatif. "
                "Utamakan risk management dan survival."
            )
        },
        {
            "role": "user",
            "content": f"MEMORY:\n{memory_context}"
        },
        {
            "role": "user",
            "content": f"""
Market sekarang:
Pair: {context['pair']}
TF: {context['tf']}
Trend: {context['trend']}
Setup: {context['setup']}
Volume: {context['volume_trend']}

Jawab HANYA JSON:
{{
  "action": "entry atau wait",
  "confidence": 0.0-1.0,
  "reason": "singkat"
}}
"""
        }
    ]

    resp = llm.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    return resp.choices[0].message.content

# =====================
# DECISION CLAMP
# =====================
def normalize(decision_json):
    import json

    try:
        decision = json.loads(decision_json)
    except Exception:
        return {"action": "wait", "confidence": 0.0}

    if decision.get("confidence", 0) < MIN_CONFIDENCE:
        decision["action"] = "wait"

    return decision

# =====================
# EXECUTION (PAPER)
# =====================
def execute(decision, price):
    if decision["action"] == "entry":
        print(f"🧪 PAPER ENTRY @ {price}")
    else:
        print("⏸ WAIT")

# =====================
# MAIN
# =====================
def run():
    df = fetch_ohlcv()
    price = df.close.iloc[-1]

    features = build_features(df)

    context = {
        "pair": PAIR.replace("/", ""),
        "tf": TIMEFRAME.upper(),
        **features
    }

    # ✅ WRITE MEMORY VIA WRITER
    write_market_observation(
        memory=memory,
        symbol=PAIR,
        tf=TIMEFRAME,
        price=price,
        indicators=features
    )

    raw_decision = ask_llm_decision(context)
    final = normalize(raw_decision)

    print("🤖 LLM RAW:", raw_decision)
    print("✅ FINAL:", final)

    execute(final, price)

if __name__ == "__main__":
    run()
