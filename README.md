# GLD Quant Lab

**Master IDLD · Trading Intelligent · Projet B06 · 2026–2027**  
Université Mohammed V de Rabat, Faculté des Sciences · Encadrement du Pr. Tawfik Masrour

GLD Quant Lab est une application Streamlit qui simule un investissement dans **GLD**, un fonds coté qui suit le cours de l’or. L’utilisateur dispose de **100 000 USD virtuels** pour tester des stratégies, suivre son portefeuille et examiner les décisions séance par séance.

**Application déployée sur un serveur externe** — [`<URL_DE_L_APPLICATION>`](http://176.97.122.98:8501/)

[Étude expérimentale](#étude-expérimentale) · [Application](#application) · [Résultats](#résultats) · [Installation locale](#installation-locale) · [Équipe](#équipe)

## Question de recherche

**À signal identique, adapter la part investie au risque estimé par GARCH protège-t-il mieux le capital qu’une exposition fixe ?**

Nous comparons deux portefeuilles qui partent du même capital et supportent les mêmes coûts. Le critère principal est le **repli maximal**, la plus forte baisse du capital entre un sommet et le creux qui suit. Nous examinons aussi le rendement net, l’exposition moyenne et le ratio de Sharpe.

## Étude expérimentale

Les livrables D01 à D05b retracent les expériences qui ont guidé le développement de l’application. Les notebooks conservent leurs propres périodes, paramètres et résultats.

| Livrable | Fichier ou support | Travail réalisé |
|---|---|---|
| D01 | Cadrage du projet | Choix de GLD, question de recherche, répartition des tâches et règles de simulation. |
| D02 | [02_data_audit.ipynb](notebooks/02_data_audit.ipynb) | Collecte des prix et volumes, sauvegarde d’une copie datée, contrôle de la provenance, recherche d’anomalies et de séances manquantes. |
| D03 | [03_econometrie_moyenne.ipynb](notebooks/03_econometrie_moyenne.ipynb) | Étude des rendements, stationnarité, saisonnalité, comparaison des prévisions et diagnostic des résidus d’ARIMA. |
| D04 | [04_risque_garch.ipynb](notebooks/04_risque_garch.ipynb) | Test ARCH-LM, prévision de la volatilité avec GARCH, calcul et vérification de la VaR et de l’ES à 95 %. |
| D05 | [05_machine_learning.ipynb](notebooks/05_machine_learning.ipynb) | Comparaison de Ridge, Random Forest, MLP, RNN, LSTM et GRU sur les mêmes dates. |
| D05b | [05b_modeles_optimise.ipynb](notebooks/05b_modeles_optimise.ipynb) | Ajout de BiLSTM, Prophet et XGBoost, optimisation avec Optuna et évaluation conjointe du rendement et du risque. |

Pour reprendre les expériences, commencer par D02 et suivre l’ordre des notebooks. Vérifier les chemins vers les données et conserver les modules du dossier `src/` utilisés par les notebooks. La démonstration Streamlit peut démarrer directement avec les données et les prévisions fournies.

## Application

### Première utilisation

1. Choisir **Démo**, puis **Investisseur** et le profil **Modéré**.
2. Dans **Vue d’ensemble**, relever la dernière clôture, la séance visée et la part du capital proposée.
3. Dans **Laboratoire** et **Gestion du risque**, examiner les prévisions et les dépassements de la VaR.
4. Dans **Backtest**, comparer les stratégies sur **Validation**, puis sur **Test**. Les onglets affichent le capital, le repli et l’exposition.
5. Dans **Trading Terminal**, accepter le signal ou simuler un ordre manuel. Ouvrir **Paper trading** pour consulter et exporter le journal.

### Modes d’utilisation

| Mode | Fonctionnement |
|---|---|
| Investisseur | L’utilisateur choisit un profil de risque. L’application propose une configuration et une exposition pour la prochaine séance. |
| Expert | L’utilisateur règle les périodes, les variables, les modèles, les paramètres de risque, les seuils et les coûts. Il peut lancer un entraînement ou une recherche Optuna dans le laboratoire. |

### Données et calendrier

- **Démo** utilise une copie fixe de 2 220 séances du 2 janvier 2018 au 30 octobre 2026. Le terminal permet de rejouer les cinq dernières séances sans attendre la prochaine clôture.
- **Connecté** actualise l’historique via Yahoo Finance et `yfinance`, ou accepte un CSV de prix ajustés. La séance devient admissible 20 minutes après la clôture prévue à New York, si le fournisseur a publié les données et si les contrôles sont satisfaits.

L’audit vérifie le calendrier, la cohérence des prix et les volumes. L’application conserve les données brutes et isole les lignes rejetées. Les données connectées peuvent être différées ou corrigées par le fournisseur.

### Simulation des ordres

Les décisions sont prises après la clôture. Les ordres sont simulés au plus tôt à l’ouverture suivante, en parts entières, sans emprunt ni vente à découvert. Par défaut, la commission et le glissement sont chacun de 0,05 %.

Le **backtest** rejoue toute une période à partir d’un capital initial de 100 000 USD. Le **terminal** et le **paper trading** partagent un portefeuille qui évolue séance par séance. Dans le journal, la colonne *Cible* indique la part du capital souhaitée et la colonne *Exposition* indique la part réellement investie à la clôture.

En mode connecté, l’utilisateur actualise les données après la clôture suivante, puis comptabilise la séance. L’application reprend le prix d’ouverture de cette séance pour simuler l’exécution. Aucun ordre réel n’est transmis à un courtier.

> **Démonstration mono-utilisateur.** Le serveur conserve les portefeuilles Démo et Connecté dans deux fichiers distincts. Plusieurs visiteurs d’une même instance peuvent agir sur le même portefeuille. Exporter le journal avant de réinitialiser une simulation.

## Méthode de prévision et de sélection

L’application prévoit le rendement logarithmique de GLD entre deux clôtures ajustées, exprimé en pourcentage. Pour prévoir mercredi, elle utilise uniquement les informations disponibles mardi après la clôture.

Les quatre variables de départ sont le dernier rendement connu, la volatilité sur cinq séances, l’amplitude logarithmique entre le plus haut et le plus bas du jour et le volume relatif à la médiane des vingt séances précédentes.

| Période de la démo | Utilisation |
|---|---|
| 2018–2021 | Entraîner les modèles de rendement et ajuster la standardisation. |
| 2022 | Mesurer l’erreur de prévision et sélectionner la meilleure époque des réseaux par arrêt anticipé. |
| 2023 | Utiliser les erreurs de prévision pour estimer les paramètres des modèles de volatilité. |
| 2024 | Comparer les configurations et sélectionner celle qui prévoit le mieux le risque selon les critères du projet. |
| Janvier 2025 – octobre 2026 | Évaluer la configuration retenue et comparer les stratégies sur 459 séances. |

Le classement par défaut porte sur **36 combinaisons** de six modèles de rendement (RNN, LSTM, GRU, BiLSTM, Prophet et XGBoost), trois modèles de volatilité (GARCH, GJR-GARCH et EGARCH) et deux lois (normale et Student).

La MAE et la RMSE mesurent les erreurs de prévision du rendement. Pour le choix final, la VaR estime un seuil de perte et l’ES estime la perte moyenne au-delà de ce seuil.

1. Vérifier les tests de Kupiec et de Christoffersen sur la validation. Les deux p-valeurs doivent atteindre 0,05 et le score VaR–ES doit être fini.
2. Parmi les configurations admises, retenir le score VaR–ES le plus faible.
3. En cas d’égalité, retenir le QLIKE le plus faible.

La démo retient **GRU + GARCH(1,1) avec une loi de Student**. En 2024, la perte a dépassé la VaR à 95 % lors de 13 séances sur 252, soit 5,16 %. Le notebook D05b explorait d’autres paramètres avec Optuna. La démo utilise des paramètres prédéfinis et conserve l’arrêt anticipé des réseaux.

## Résultats

Quand le signal est actif, la stratégie **fixe** vise 50 % du portefeuille. La stratégie **dynamique** adapte la position au risque prévu, avec un budget journalier de 1 % pour le profil Modéré et un plafond de 100 %. Sans signal, les deux stratégies visent une position en liquidités.

### Test exploratoire du 2 janvier 2025 au 30 octobre 2026

Les deux portefeuilles ont reçu les mêmes 95 signaux positifs sur 459 séances.

| Indicateur | Fixe | Dynamique |
|---|---:|---:|
| Capital final | 118 351 USD | 125 383 USD |
| Rendement net cumulé | +18,35 % | +25,38 % |
| Repli maximal | −9,43 % | −7,57 % |
| Ratio de Sharpe | 1,53 | 1,96 |
| Exposition moyenne | 10,33 % | 12,72 % |

Sur cette période, la stratégie dynamique a réduit la baisse maximale de **1,86 point** et amélioré le rendement net de **7,03 points**. En validation en 2024, la stratégie fixe avait mieux limité la baisse, avec 1,83 % contre 2,35 %.

Ces résultats dépendent de la période et de l’exposition moyenne. Les premières expériences avaient déjà exploré la période de test. Une comparaison sur de nouvelles séances, à exposition moyenne comparable, permettrait de mieux isoler l’effet du dimensionnement des positions.

## Organisation du dépôt

| Chemin | Contenu |
|---|---|
| `requirements.txt` | Dépendances communes aux notebooks, à Streamlit, aux modèles et aux tests. |
| `notebooks/` | Études expérimentales D02 à D05b. |
| `configs/`, `src/`, `data/`, `reports/` | Paramètres, code, données et résultats des premiers livrables. |
| `application/app.py`, `application/views/` | Point d’entrée Streamlit et pages de l’interface. |
| `application/configs/config.yaml` | Capital, périodes, frais et profils de risque. |
| `application/src/data/` | Collecte, calendrier boursier et contrôles de qualité. |
| `application/src/models/`, `application/src/experiments.py` | Variables, entraînement, prévisions et comparaison des configurations. |
| `application/src/risk/` | Volatilité, VaR, ES et tests de couverture. |
| `application/src/trading/` | Règles de stratégie, simulation des ordres et suivi du portefeuille. |
| `application/data/demo/`, `application/artifacts/` | Données historiques et prévisions précalculées nécessaires à la démo. |
| `application/tests/` | Tests du calendrier, des prévisions, des ordres et de l’interface. |

## Installation locale

Le fichier **`requirements.txt` à la racine du dépôt** réunit les dépendances des notebooks, de Streamlit, des modèles avancés et des tests. Python 3.12 64 bits est recommandé. Prévoir du temps et de l’espace disque pour PyTorch et ses dépendances.

### Windows avec PowerShell

Ouvrir PowerShell à la racine du dépôt. Si un environnement virtuel existe déjà à cet emplacement, passer la première commande.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location application
..\.venv\Scripts\python.exe -m streamlit run app.py
```

### Linux et macOS

Depuis la racine du dépôt, exécuter les commandes suivantes.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd application
python -m streamlit run app.py
```

Ouvrir l’adresse locale indiquée dans le terminal, généralement [http://localhost:8501](http://localhost:8501). Pour réentraîner les modèles, ouvrir **Expert → Laboratoire**. Les prévisions de la démo sont déjà fournies.

### Notebooks et tests

Les commandes ci-dessous partent de la racine du dépôt avec l’environnement virtuel actif. Sous PowerShell, on peut remplacer `python` par `.\.venv\Scripts\python.exe`.

Pour ouvrir les notebooks dans JupyterLab, lancer la commande suivante et sélectionner le noyau du projet.

```bash
python -m jupyterlab
```

Pour exécuter les tests de l’application, ouvrir le dossier `application/` avec l’environnement actif. Sous PowerShell, si l’environnement est inactif, utiliser `..\.venv\Scripts\python.exe` à la place de `python` après le changement de dossier.

```bash
cd application
python -m pytest -q
```

Conserver dans Git les données de démonstration et les prévisions d’origine. Exclure `.venv/` à la racine du dépôt. Le fichier `application/.gitignore` exclut les secrets Streamlit, les portefeuilles locaux et les données connectées.

## Équipe

| Membre | Contribution principale |
|---|---|
| Rida ALAOUI | Collecte, audit, économétrie du rendement et visualisation des données de marché. |
| Ilyass ELBENNANI | Machine learning, réseaux de neurones, laboratoire de modèles et intégration Streamlit. |
| Walid KIRAJ | Volatilité, VaR, ES, stratégies et moteur de simulation. |

L’équipe a assuré en commun le suivi du portefeuille, les tests, la rédaction et la préparation de la soutenance.

## Références et outils

- T. Masrour, *Quant Lab — Cahier de projet commun*, variante B06, Université Mohammed V de Rabat.
- [SPDR Gold Shares](https://www.ssga.com/us/en/intermediary/etfs/spdr-gold-shares-gld) et [yfinance](https://github.com/ranaroussi/yfinance) pour les données de marché.
- R. Engle (1982), [Autoregressive Conditional Heteroscedasticity](https://doi.org/10.2307/1912773).
- T. Bollerslev (1986), [Generalized Autoregressive Conditional Heteroskedasticity](https://doi.org/10.1016/0304-4076%2886%2990063-1).
- A. Moreira et T. Muir (2017), [Volatility-Managed Portfolios](https://doi.org/10.1111/jofi.12513).
- [statsmodels](https://www.statsmodels.org/), [arch](https://arch.readthedocs.io/), [PyTorch](https://pytorch.org/), [Optuna](https://optuna.org/) et [Streamlit](https://docs.streamlit.io/).
- GPT Astra 6.3, outil d’aide au développement utilisé par l’équipe.
