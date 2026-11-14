
def calculate_trade_risk(entry, stop_loss, target, max_risk=3000):
    if entry <= 0 or stop_loss <= 0 or target <= 0:
        raise ValueError("Prices must be positive")

    if stop_loss >= entry:
        raise ValueError("Stop loss must be below entry")

    if target <= entry:
        raise ValueError("Target must be above entry")

    risk_per_share = entry - stop_loss
    reward_per_share = target - entry

    quantity = int(max_risk / risk_per_share)

    return {
        "entry": round(entry, 2),
        "stop_loss": round(stop_loss, 2),
        "target": round(target, 2),
        "quantity": quantity,
        "capital_required": round(quantity * entry, 2),
        "maximum_risk": round(quantity * risk_per_share, 2),
        "reward": round(quantity * reward_per_share, 2),
        "risk_reward": round(reward_per_share / risk_per_share, 2)
    }
