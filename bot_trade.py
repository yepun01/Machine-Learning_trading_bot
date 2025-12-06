"""
Bot Trading Phase 3 - Pure ML (optimized thresholds)
=====================================================
Trust ML completely, especially when confident (81% accuracy at high conf)
"""
import numpy as np
from typing import Dict, List
import ml_weights

FEATURE_MEAN = ml_weights.FEATURE_MEAN
FEATURE_STD = ml_weights.FEATURE_STD

weights = []
biases = []
i = 0
while hasattr(ml_weights, f'W{i}'):
    weights.append(getattr(ml_weights, f'W{i}'))
    biases.append(getattr(ml_weights, f'b{i}'))
    i += 1
N_LAYERS = len(weights)

WARMUP = 30
history_a: List[float] = []
history_b: List[float] = []
ema_5_b = 0.0
ema_10_b = 0.0
consec_up = 0
consec_down = 0

def relu(x): return np.maximum(0, x)
def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def mlp_predict(features):
    x = (features - FEATURE_MEAN) / FEATURE_STD
    for i in range(N_LAYERS - 1):
        x = relu(x @ weights[i] + biases[i])
    return float(sigmoid(x @ weights[-1] + biases[-1]).flatten()[0])

def compute_features():
    n_b, n_a = len(history_b), len(history_a)
    ret_1 = (history_b[-1] - history_b[-2]) / history_b[-2] if n_b >= 2 else 0
    ret_2 = (history_b[-1] - history_b[-3]) / history_b[-3] if n_b >= 3 else 0
    ret_3 = (history_b[-1] - history_b[-4]) / history_b[-4] if n_b >= 4 else 0
    ret_5 = (history_b[-1] - history_b[-6]) / history_b[-6] if n_b >= 6 else 0
    
    if n_b >= 5:
        rets = [(history_b[i] - history_b[i-1]) / history_b[i-1] for i in range(-4, 0)]
        rets.append(ret_1)
        vol_5 = np.std(rets)
    else:
        vol_5 = 0
    
    if n_b >= 20:
        recent = history_b[-20:]
        bb_20 = (history_b[-1] - np.mean(recent)) / (2 * np.std(recent) + 1e-8)
    else:
        bb_20 = 0
    
    ema_ratio_5 = history_b[-1] / (ema_5_b + 1e-8) if ema_5_b > 0 else 1.0
    ema_ratio_10 = history_b[-1] / (ema_10_b + 1e-8) if ema_10_b > 0 else 1.0
    ret_1_a = (history_a[-1] - history_a[-2]) / history_a[-2] if n_a >= 2 else 0
    
    if n_a >= 20:
        recent_a = history_a[-20:]
        z_a = (history_a[-1] - np.mean(recent_a)) / (np.std(recent_a) + 1e-8)
    else:
        z_a = 0
    
    return np.array([ret_1, ret_2, ret_3, ret_5, vol_5, bb_20,
                     ema_ratio_5, ema_ratio_10, consec_up/10, consec_down/10, ret_1_a, z_a])

def make_decision(epoch: int, price_a: float, price_b: float) -> Dict[str, float]:
    global history_a, history_b, ema_5_b, ema_10_b, consec_up, consec_down

    history_a.append(price_a)
    history_b.append(price_b)

    if len(history_b) == 1:
        ema_5_b = ema_10_b = price_b
    else:
        ema_5_b = 2/6 * price_b + (1 - 2/6) * ema_5_b
        ema_10_b = 2/11 * price_b + (1 - 2/11) * ema_10_b

    if len(history_b) >= 2:
        ret = (history_b[-1] - history_b[-2]) / history_b[-2]
        if ret > 0:
            consec_up += 1
            consec_down = 0
        elif ret < 0:
            consec_down += 1
            consec_up = 0

    if len(history_b) < WARMUP:
        return {'Asset A': 0.0, 'Asset B': 0.5, 'Cash': 0.5}

    features = compute_features()
    prob = mlp_predict(features)
    z_a = features[-1]
    
    # Pure ML decision - aggressive when confident
    if prob > 0.6:      # Very confident bullish (81% acc)
        alloc_b = 1.0
    elif prob > 0.55:   # Confident bullish
        alloc_b = 0.9
    elif prob > 0.5:    # Mildly bullish
        alloc_b = 0.7
    elif prob < 0.4:    # Very confident bearish (81% acc)
        alloc_b = 0.0
    elif prob < 0.45:   # Confident bearish
        alloc_b = 0.1
    elif prob < 0.5:    # Mildly bearish
        alloc_b = 0.3
    else:               # Neutral
        alloc_b = 0.5

    # Asset A when B is bearish and A oversold
    if alloc_b < 0.15 and z_a < -0.5:
        alloc_a = 0.8
        alloc_b = 0.0
    else:
        alloc_a = 0.0

    return {
        'Asset A': round(alloc_a, 6),
        'Asset B': round(alloc_b, 6),
        'Cash': round(1.0 - alloc_a - alloc_b, 6)
    }
