
from datetime import datetime, timezone

def write_market_observation(memory, symbol, tf, price, indicators: dict):
    memory.add(
        role="observation",
        content={
            "type": "market_observation",
            "symbol": symbol,
            "tf": tf,
            "price": price,
            "indicators": indicators,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )

def write_trade_decision(memory, symbol, side, size, confidence, tags):
    memory.add(
        role="decision",
        content={
            "type": "trade_decision",
            "symbol": symbol,
            "side": side,
            "size": size,
            "confidence": confidence,
            "tags": tags,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )

def write_trade_execution(memory, order_id, symbol, entry, sl, tp):
    memory.add(
        role="execution",
        content={
            "type": "trade_execution",
            "order_id": order_id,
            "symbol": symbol,
            "entry_price": entry,
            "sl": sl,
            "tp": tp,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )

def write_trade_outcome(memory, order_id, exit_price, pnl_pct, holding_min, result):
    memory.add(
        role="outcome",
        content={
            "type": "trade_outcome",
            "order_id": order_id,
            "exit_price": exit_price,
            "pnl_pct": pnl_pct,
            "holding_time_min": holding_min,
            "result": result,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )
