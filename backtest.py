"""
Backtest du bot ML sur des données CSV.

Usage:
    python backtest.py data.csv
"""
import sys
import numpy as np
import pandas as pd
from bot_trade import make_decision

# Reset le bot pour chaque backtest
import bot_trade
def reset_bot():
    bot_trade.history_a = []
    bot_trade.history_b = []
    bot_trade.ema_5_b = 0.0
    bot_trade.ema_10_b = 0.0
    bot_trade.consec_up = 0
    bot_trade.consec_down = 0


def backtest(csv_path: str):
    """Lance un backtest sur un fichier CSV."""

    # Charger les données
    df = pd.read_csv(csv_path)

    if 'Asset A' not in df.columns or 'Asset B' not in df.columns:
        print("Erreur: Le CSV doit contenir les colonnes 'Asset A' et 'Asset B'")
        return

    reset_bot()

    # Simuler le trading
    portfolio = 1.0
    portfolio_history = [1.0]

    for i in range(len(df) - 1):
        price_a = df['Asset A'].iloc[i]
        price_b = df['Asset B'].iloc[i]

        # Décision du bot
        alloc = make_decision(i, price_a, price_b)

        # Calculer les returns
        ret_a = (df['Asset A'].iloc[i+1] - price_a) / price_a
        ret_b = (df['Asset B'].iloc[i+1] - price_b) / price_b

        # PnL du portefeuille
        pnl = alloc['Asset A'] * ret_a + alloc['Asset B'] * ret_b
        portfolio *= (1 + pnl)
        portfolio_history.append(portfolio)

    # Calculer les métriques
    returns = np.diff(portfolio_history) / portfolio_history[:-1]
    sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)

    # Max drawdown
    running_max = np.maximum.accumulate(portfolio_history)
    drawdowns = (np.array(portfolio_history) - running_max) / running_max
    max_dd = abs(min(drawdowns)) * 100

    # Afficher les résultats
    print("=" * 50)
    print("RÉSULTATS DU BACKTEST")
    print("=" * 50)
    print(f"Fichier: {csv_path}")
    print(f"Périodes: {len(df)}")
    print("-" * 50)
    print(f"PnL Total: {(portfolio - 1) * 100:.2f}%")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Max Drawdown: {max_dd:.2f}%")
    print("=" * 50)

    return portfolio, sharpe, max_dd


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python backtest.py <fichier.csv>")
        print("Le CSV doit contenir les colonnes 'Asset A' et 'Asset B'")
        sys.exit(1)

    backtest(sys.argv[1])
