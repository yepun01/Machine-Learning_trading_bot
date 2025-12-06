# ML Trading Bot

Bot de trading algorithmique basé sur le Machine Learning, développé en 24h lors du **Hackathon Trading Algorithmique** (Décembre 2024).

## Contexte du Projet

### Le Hackathon

Ce projet a été réalisé dans le cadre d'un hackathon de trading algorithmique organisé en décembre 2024. L'objectif était de concevoir un bot capable de trader automatiquement sur deux actifs financiers simulés, en maximisant la performance tout en gérant le risque.

### Le Défi

- **Durée** : 24 heures de développement intensif
- **Données** : Deux datasets de prix historiques (~2500 points chacun)
- **Contrainte** : Code Python pur, évaluation sur un dataset inconnu
- **Évaluation** : Score composite basé sur le PnL, Sharpe Ratio, Max Drawdown et diversité des stratégies

### Résultat : 5ème place

Parmi les participants, j'ai terminé **5ème** en choisissant une approche **Machine Learning** plutôt que des règles algorithmiques classiques, ce qui m'a permis de me démarquer par l'originalité et la robustesse de la solution.

---

## L'Approche

Plutôt que de coder manuellement des règles de trading (moyennes mobiles, RSI, etc.), j'ai entraîné un **réseau de neurones** à apprendre directement les patterns prédictifs depuis les données historiques.

### Pourquoi le Machine Learning ?

1. **Capture de patterns non-linéaires** : Les marchés ont des dynamiques complexes qu'un simple "if/else" ne peut pas capturer
2. **Adaptabilité** : Le modèle apprend ce qui fonctionne plutôt que d'appliquer des règles figées
3. **Objectivité** : Pas de biais humain dans la sélection des indicateurs

---

## Architecture Technique

### Le Modèle

| Composant | Détail |
|-----------|--------|
| **Type** | Perceptron Multicouche (MLP) |
| **Architecture** | 12 → 64 → 32 → 16 → 1 |
| **Activation** | ReLU + Sigmoid |
| **Implémentation** | Pure NumPy |

L'implémentation en NumPy pur (sans PyTorch/TensorFlow) était un choix délibéré pour garantir la portabilité et éviter les dépendances lourdes.

### Features d'Entrée (12 indicateurs)

```
Momentum        : ret_1, ret_2, ret_3, ret_5 (returns multi-horizons)
Volatilité      : vol_5 (écart-type 5 jours)
Position        : bb_20 (z-score Bollinger 20 jours)
Tendance        : ema_ratio_5, ema_ratio_10 (prix vs moyennes mobiles)
Séquences       : consec_up, consec_down (jours consécutifs)
Cross-Asset     : ret_1_a, z_a (signaux de l'autre actif)
```

### Logique de Décision

Le modèle produit une probabilité P ∈ [0,1] que le prix monte le lendemain :

```python
if P > 0.60:   allocation = 100%  # Très confiant haussier
if P > 0.55:   allocation = 90%
if P > 0.50:   allocation = 70%
if P < 0.40:   allocation = 0%    # Très confiant baissier
if P < 0.45:   allocation = 10%
if P < 0.50:   allocation = 30%
```

Cette approche **graduelle** permet de moduler le risque selon le niveau de confiance du modèle.

---

## Performances

| Métrique | Valeur | Interprétation |
|----------|--------|----------------|
| **Sharpe Ratio** | ~4.0 | Excellent ratio rendement/risque |
| **Max Drawdown** | ~7% | Perte maximale contenue |
| **Précision globale** | 73-74% | Meilleur qu'un coin flip |
| **Précision (haute conf.)** | 81% | Très fiable sur signaux forts |

---

## Insights Découverts

L'analyse des données a révélé un **fort biais momentum** dans le marché simulé :

| Situation | Probabilité de hausse |
|-----------|----------------------|
| Après une journée +2% | **95%** |
| Après une journée +1.5% | 86% |
| Après 5 jours consécutifs de hausse | 69% |
| Après une journée -3% | 17% |

Le modèle ML a appris ces patterns automatiquement et les exploite de manière systématique.

---

## Installation

```bash
git clone https://github.com/votre-username/ml-trading-bot.git
cd ml-trading-bot
pip install -r requirements.txt
```

## Utilisation

### Intégration dans un système de trading

```python
from bot_trade import make_decision

# À chaque période
allocation = make_decision(epoch=42, price_a=100.5, price_b=150.3)
# Retourne: {'Asset A': 0.0, 'Asset B': 0.9, 'Cash': 0.1}
```

### Backtest sur vos données

```bash
python backtest.py votre_fichier.csv
```

---

## Structure du Projet

```
ml_trading_bot/
├── bot_trade.py      # Bot principal avec la logique de décision
├── ml_weights.py     # Poids du réseau de neurones entraîné
├── backtest.py       # Script de backtesting
├── requirements.txt  # Dépendances (numpy, pandas)
├── LICENSE           # MIT License
└── README.md
```

---

## Compétences Mobilisées

- **Machine Learning** : Conception et entraînement de réseaux de neurones
- **Finance quantitative** : Indicateurs techniques, gestion du risque, backtesting
- **Python** : NumPy, Pandas, implémentation from scratch
- **Data Analysis** : Feature engineering, analyse de patterns

---

## Améliorations Futures

- [ ] Ajouter plus de features (volume, sentiment, cross-correlations)
- [ ] Tester d'autres architectures (LSTM, Transformer)
- [ ] Implémenter un système de gestion du risque dynamique
- [ ] Connecter à une API de trading réel (paper trading)

---

## Auteur

Développé par **Sofiane Chardonnay** - Étudiant en Informatique

*5ème place - Hackathon Trading Algorithmique - Décembre 2024*

---

## License

MIT License - Libre d'utilisation et de modification.
