# GLD Quant Lab

**Trading Intelligent · Variante B06 · GLD, exposition à l’or**

> À signal de trading identique, adapter la part du portefeuille investie sur GLD à la volatilité prévue par GARCH protège-t-il mieux le capital qu’une exposition fixe ?

Nous étudions cette question avec **100 000 USD virtuels**. Après chaque clôture, un modèle prévoit le rendement de GLD pour la séance suivante. Une règle détermine ensuite s’il faut investir et quelle part du portefeuille engager. Les ordres simulés peuvent être exécutés au plus tôt à l’ouverture suivante, sans emprunt ni vente à découvert.

**Avancement — D06 en préparation.** Le D05b optimisé a comparé 36 combinaisons de prévision du rendement et du risque. Le choix en validation est **RNN + GARCH(3,2) avec innovations de Student**. En test, les pertes ont dépassé la VaR à 95 % plus souvent que prévu. Le D06 devra mesurer l’effet du dimensionnement des positions sur les pertes et le rendement net.

[Reproduire les analyses](#reproduire-les-analyses) · [Résultats du D05b](#résultats-du-d05b) · [Stratégie et backtest](#d06--stratégie-et-backtest) · [Références](#références)

## D01 — Équipe et répartition proposée

| Membre | Responsabilités | Vues Streamlit prévues |
|---|---|---|
| **ELBENNANI Ilyass** | Collecte et audit, rendements, découpage temporel, modèles économétriques et diagnostic des résidus | Market Data et partie économétrique du Model Laboratory |
| **KIRAJ WALID** | ARCH-LM, GARCH, VaR et ES, règles de décision, exposition, coûts et simulation des ordres | Risk Management, Trading Strategy et Backtesting |
| **ALAOUI Rida** | Modèles ML et DL, comparaison des configurations, intégration des vues et démonstration hors connexion | Partie ML et DL du Model Laboratory et navigation |
| **Toute l’équipe** | Formats communs, contrôle des dates, tests, documentation, suivi du portefeuille, rapport et soutenance | Paper Trading |

## Diagramme de l’application

![Parcours prévu dans GLD Quant Lab, des données de marché au suivi du portefeuille simulé](images/DiagrammeApplication.png)

## Protocole commun

**GLD** (SPDR Gold Shares) est l’actif étudié. **SPY** est une référence de marché complémentaire prévue pour le projet. Pour le backtest, les deux références principales seront l’achat et la conservation de GLD et un portefeuille entièrement en liquidités.

Le découpage ci-dessous concerne les expériences initiales du D03 au D05. Le D05b optimisé réserve deux années distinctes au réglage des modèles de rendement et à la calibration du risque. Son calendrier figure dans la section [Résultats du D05b](#résultats-du-d05b).

| Période | Dates incluses | Utilisation |
|---|---|---|
| Apprentissage | 01/01/2018 – 31/12/2022 | Estimer les paramètres et ajuster les transformations des variables |
| Validation | 01/01/2023 – 31/12/2024 | Comparer les modèles et choisir les réglages |
| Test final | 01/01/2025 – 30/10/2026 | Évaluer les choix arrêtés en validation |

Nous prévoyons le rendement logarithmique journalier de GLD, en pourcentage. Avec $C_t$ la clôture ajustée de la séance $t$, la cible est

$$
r_t = 100 \ln\left(\frac{C_t}{C_{t-1}}\right).
$$

Une ligne datée du mercredi contient les informations disponibles **mardi après la clôture**. Le rendement réel du mercredi est connu mercredi soir. Les modèles sont comparés sur les mêmes dates cibles. La **MAE** mesure l’écart absolu moyen entre prévision et observation. La **RMSE** donne plus de poids aux grandes erreurs. Les deux s’expriment en points de pourcentage de rendement.

## Reproduire les analyses

Depuis la racine du dépôt, installer les dépendances dans l’environnement Python utilisé par Jupyter ou VS Code.

```powershell
python -m pip install -r requirements.txt
python -m pip install statsmodels pmdarima arch scikit-learn torch
```

1. **Choisir les données.** Pour reproduire une expérience, reprendre le même dossier daté dans `data/raw/`. Pour une nouvelle collecte, vérifier `configs/data_config.json`, puis exécuter `python -m src.data`.
2. **Vérifier la copie locale.** Remplacer `GLD_<horodatage>` par le nom exact du dossier dans la commande ci-dessous. Le CSV et son fichier `metadata.json` doivent se trouver ensemble. L’audit fonctionne hors connexion une fois les dépendances installées.

   ```powershell
   python -m src.audit_d02 "data/raw/GLD_<horodatage>/GLD_daily.csv"
   ```

3. **Exécuter les notebooks dans l’ordre.** Ouvrir `notebooks/02_data_audit.ipynb`, régler `SNAPSHOT`, puis lancer `notebooks/03_econometrie_moyenne.ipynb`. Le D03 sélectionne le dernier dossier par ordre de nom. Vérifier le chemin affiché avant de continuer.
4. **Reprendre le même CSV pour D04, D05 et D05b.** Dans `05_machine_learning.ipynb`, vérifier le chemin de la variable `fichier`. Pour le D05b optimisé, ouvrir `05b_modeles_optimise.ipynb`, exécuter la cellule d’installation et sélectionner le CSV dans Colab ou renseigner `FICHIER_CSV` en local. Exécuter les cellules dans l’ordre et récupérer l’archive des résultats.

## D02 — Collecte et audit des données

Nous utilisons `yfinance` pour récupérer les données journalières de Yahoo Finance. Chaque ligne représente une séance de New York. Les prix d’ouverture, le plus haut, le plus bas et la clôture sont ajustés avec `auto_adjust=True` et exprimés en USD par part. Le volume correspond au nombre de parts échangées.

| Fichier | Rôle |
|---|---|
| `configs/data_config.json` | Symbole, source, fréquence, ajustement et dates. La borne de fin exclusive `2026-10-31` inclut le 30 octobre. |
| `src/data.py` | Collecte, sauvegarde, rechargement avec `load_snapshot()` et premiers contrôles avec `audit_data()`. |
| `src/audit_d02.py` | Vérification de l’empreinte SHA-256, contrôle des séances et identification des lignes à examiner. |
| `data/README.md` | Dictionnaire des colonnes, unités, provenance et disponibilité des données. |
| `data/raw/GLD_<horodatage>/` | Copie du fichier `GLD_daily.csv` et de ses métadonnées dans `metadata.json`. L’horodatage indique l’acquisition en UTC. |

Le calendrier NYSE utilisé dans le D02 indique **2 220 séances attendues** sur la période. L’audit vérifie chaque date pour repérer les doublons et les séances manquantes. Il contrôle aussi l’ordre des lignes, les valeurs absentes, les prix non positifs, les volumes et la cohérence entre les prix. Par exemple, une clôture supérieure au plus haut de la séance déclenche un signalement.

Dans `reports/GLD_<horodatage>/`, la collecte écrit `quality_checks.csv`. L’audit détaillé ajoute `anomalies.csv`, `seances_manquantes.csv` et `conclusion_audit.md`. Le graphique des prix et des volumes est enregistré dans `reports/figures/GLD_<horodatage>/gld_price_volume.png`.

## D03 — Prévision économétrique du rendement

Le notebook compare cinq méthodes. Le modèle naïf reprend le dernier rendement connu. Pour ARIMA, le test ADF guide le choix de la différenciation et les graphiques ACF et PACF aident à proposer les ordres candidats.

| Méthode | Hypothèse étudiée |
|---|---|
| Naïf | Le dernier rendement connu fournit une référence simple. |
| ARIMA classique | Comparer les ordres `(0,d,0)`, `(1,d,0)`, `(0,d,1)` et `(1,d,1)` selon l’AIC sur l’apprentissage. |
| Auto-ARIMA | Vérifier quel ordre retient une recherche automatique limitée. |
| SARIMA | Tester une éventuelle saisonnalité de cinq séances. |
| SARIMAX | Mesurer l’apport de la variation retardée de `log(1 + Volume)`. |

Nous produisons une prévision par séance avec les informations disponibles la veille. Le test de Ljung–Box et l’ACF des résidus permettent de rechercher une dépendance temporelle encore inexpliquée. Le choix final repose sur la **MAE de validation**.

Le notebook écrit dans `reports/d03/` les prévisions datées (`previsions_d03.csv`), les scores (`comparaison_d03.csv`), les diagnostics (`diagnostics_d03.csv`) et cinq prévisions ARIMA avec intervalles à 95 % (`previsions_futures_arima.csv`). Pour cette dernière illustration, les dates sont des jours ouvrés approximatifs. Le calendrier boursier doit être vérifié avant toute simulation d’ordre.

## D04 — Volatilité et risque de perte

Nous appliquons le test **ARCH-LM** aux erreurs de prévision d’ARIMA, puis étudions la volatilité conditionnelle avec **GARCH(1,1)**. Chaque prévision de risque est comparée à la perte de la séance suivante.

- La **VaR à 95 %** est un seuil de perte que le modèle prévoit de dépasser dans environ 5 % des séances.
- L’**Expected Shortfall (ES)** estime la perte moyenne lorsque ce seuil est dépassé.

| Période | Dépassements de VaR | Taux observé | ES moyenne prévue sur ces séances | Perte moyenne observée |
|---|---:|---:|---:|---:|
| Validation | 22 sur 502 | 4,4 % | 1,827 | 2,045 |
| Test | 28 sur 459 | 6,1 % | 2,560 | 3,284 |

Les deux dernières colonnes sont en points de rendement logarithmique. Sur le test, les pertes observées lors des dépassements excèdent en moyenne l’ES prévue de **0,724 point**. Le modèle a donc sous-estimé la gravité moyenne de ces pertes dans cet échantillon.

## D05 et D05b — Apprentissage automatique

Le D05 compare Ridge, Random Forest et MLP, puis RNN, LSTM et GRU. La première expérience utilise le rendement de la veille et la volatilité sur cinq séances. Les réseaux récurrents lisent cinq séances successives. Leur entraînement utilise une couche de huit unités, des lots de 32 exemples et un maximum de 40 époques. Les poids retenus correspondent à la meilleure MAE de validation.

Le D05b étend l’expérience à **RNN, LSTM, GRU, BiLSTM, Prophet et XGBoost**. Pour prévoir mercredi, les quatre variables disponibles mardi soir sont les suivantes.

| Variable | Calcul |
|---|---|
| `rendement_veille` | Rendement logarithmique entre les clôtures de lundi et de mardi |
| `volatilite_5_seances` | Écart-type des cinq derniers rendements connus mardi |
| `amplitude_veille` | $100 \ln(High/Low)$ pour mardi |
| `volume_relatif_veille` | Volume de mardi divisé par la médiane des volumes des 20 séances précédant mardi |

### Résultats du D05b

Dans `05b_modeles_optimise.ipynb`, nous estimons la volatilité **sur les erreurs propres à chacun des six modèles**. Pour une même date, le résidu du LSTM est le rendement réel moins la prévision du LSTM. Nous répétons ce calcul pour le RNN, le BiLSTM, le GRU, Prophet et XGBoost.

| Période | Rôle dans le D05b optimisé |
|---|---|
| 2018–2021 | Entraîner les six modèles de rendement |
| 2022 | Régler leurs hyperparamètres avec Optuna selon la MAE |
| 2023 | Calculer les résidus hors apprentissage, les diagnostiquer et ajuster les modèles de volatilité |
| 2024 | Choisir les ordres de volatilité et comparer les 36 combinaisons |
| Janvier 2025 – 30 octobre 2026 | Évaluer la combinaison retenue sur 459 séances |

#### Du rendement au risque

Pour chaque série de résidus, nous ajustons **GARCH, GJR-GARCH et EGARCH**, chacun avec deux lois possibles pour les innovations, normale ou Student. Les **6 × 3 × 2 = 36 combinaisons** ont produit des résultats valides lors de cette exécution. Optuna dispose de 10 essais par modèle de rendement puis de 10 essais par combinaison de risque, avec la graine `42`.

Le test ARCH-LM à 12 retards sert de diagnostic. Pour le RNN, la p-valeur brute sur les résidus de 2023 vaut **0,12408**. Au seuil de 5 %, les données apportent peu d’indices d’un effet ARCH. Le protocole conserve les six modèles pour comparer leurs prévisions de risque sur les séances suivantes.

#### Choix et évaluation

Nous utilisons la perte QLIKE pour choisir les ordres de volatilité. En validation, nous privilégions les combinaisons qui passent les contrôles de couverture de la VaR de Kupiec et de Christoffersen au seuil de 5 %. Parmi elles, nous retenons le score conjoint VaR–ES le plus faible. QLIKE départage les égalités.

**Combinaison retenue en 2024 — RNN + GARCH(3,2) avec loi de Student** (`RNN__GARCH__t`). Le RNN prévoit le rendement. GARCH estime la volatilité de ses erreurs. La loi de Student intervient dans le calcul de la VaR et de l’ES à 95 %.

| Indicateur | Validation 2024 | Test 2025–2026 |
|---|---:|---:|
| Score conjoint VaR–ES | −0,12833 | −0,00433 |
| QLIKE | 0,88904 | 1,93306 |
| Contrôles de couverture de la VaR à 5 % | Satisfaits | Rejet de la couverture attendue |

En test, **42 pertes sur 459 dépassent la VaR à 95 %**, soit **9,15 %** pour 5 % attendus. Les p-valeurs de Kupiec (0,0002) et de Christoffersen CC (0,0009) confirment le problème de couverture. La combinaison retenue en validation a donc sous-estimé la fréquence des dépassements sur cette période. L’évaluation reste exploratoire, car le D05 initial avait déjà utilisé cette période de test.

#### Sorties et première simulation

Le dossier `reports/d05b_36_combinaisons/<horodatage>/` regroupe les diagnostics (`diagnostic_residus.csv`), les paramètres (`parametres_volatilite.csv`), le classement (`scores_validation_36_combinaisons.csv`), les scores de test (`scores_test.csv`), les prévisions par période, les essais Optuna et `configuration.json`.

Le D05b contient aussi une première simulation. Un rendement prévu positif autorise une position acheteuse dont le poids est limité par un budget de VaR. Le signal est exécuté à la clôture suivante avec un coût de 0,05 % sur la variation de poids. Ce décalage fait de la VaR un indicateur de dimensionnement. Les contrôles de couverture ci-dessus portent sur GLD. Le fichier `bilan_backtest.csv` résume cette simulation.

## D06 — Stratégie et backtest

**Protocole prévu.** Nous comparerons deux stratégies avec les mêmes signaux, dates, prix et coûts. Seule la proportion de capital investie lorsque le signal est actif changera.

| Stratégie | Règle de dimensionnement prévue |
|---|---|
| Exposition fixe | Viser une proportion constante du portefeuille lorsque le signal est actif. |
| Exposition dynamique | Réduire la proportion investie quand la volatilité prévue augmente, selon une règle fixée en validation. |

1. **Après la clôture**, aligner la prévision du RNN et la volatilité du GARCH(3,2) ajusté sur ses résidus pour la même séance cible. Appliquer une règle écrite tenant compte du seuil d’entrée, du risque, des coûts et de la position actuelle.
2. **À l’ouverture suivante**, simuler uniquement la quantité nécessaire pour atteindre l’exposition cible, entre 0 % et 100 %. Une position achetée mercredi matin ne bénéficie pas de la hausse éventuelle entre mardi soir et mercredi matin.
3. **À chaque achat ou vente**, appliquer 0,05 % de frais et 0,05 % de glissement, soit 0,10 % par côté. Répéter le test avec des coûts doublés.
4. **Après chaque séance**, enregistrer la décision, son motif, l’ordre éventuel, les coûts, les liquidités, les parts détenues et la valeur du portefeuille.

Le critère principal proposé est le **drawdown maximal**, soit la plus forte baisse du portefeuille depuis un sommet. Nous comparerons également le rendement net, la volatilité annualisée, le ratio de Sharpe avec son taux sans risque explicité, l’exposition moyenne, la rotation du portefeuille, les coûts, le nombre de transactions et les pertes extrêmes. Les résultats seront confrontés à ceux de GLD acheté et conservé et du portefeuille en liquidités.

## Suite du projet

| Livrable | Fonctionnalités prévues |
|---|---|
| **D07 — Application Streamlit** | Six vues, de Market Data à Paper Trading. L’utilisateur pourra reprendre l’expérience de référence ou choisir ses variables, son modèle et ses règles. Un mode de démonstration utilisera les données sauvegardées hors connexion. |
| **D08 — Paper trading** | Suivre au moins cinq nouvelles séances après avoir fixé la stratégie. Exporter les signaux datés, les ordres fictifs éventuels et l’état du portefeuille. |
| **D09 — Reproductibilité** | Documenter l’environnement, les paramètres, les graines et les commandes. Tester notamment le calendrier, les coûts, les limites d’exposition et l’absence de données futures dans les décisions. |
| **D10 — Rapport et soutenance** | Présenter les résultats, les limites, la réponse à la question de recherche et une démonstration du parcours utilisateur. |

Dans l’application prévue, modifier les variables d’entrée demandera un nouvel entraînement ou le chargement d’un modèle compatible. Modifier uniquement le seuil de décision permettra de rejouer le backtest avec les prévisions déjà enregistrées.

## Références

### Cadrage et données

- Masrour, T. (2026). *Quant Lab — De la donnée de marché à une application de trading quantitatif*. Cahier de projet commun, édition étudiant, novembre 2026. Université Mohammed V, Rabat. Variante B06.
- State Street Investment Management. [SPDR Gold Shares (GLD) — fiche du fonds](https://www.ssga.com/us/en/intermediary/etfs/spdr-gold-shares-gld).
- [yfinance — accès aux données historiques de Yahoo Finance](https://github.com/ranaroussi/yfinance).

### Modèles et gestion du risque

- Hyndman, R. J. et Athanasopoulos, G. (2021). [*Forecasting: Principles and Practice*, 3ᵉ éd., chapitre 9 — ARIMA models](https://otexts.com/fpp3/arima.html). OTexts.
- Engle, R. F. (1982). [Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation](https://doi.org/10.2307/1912773). *Econometrica*, 50(4), 987–1007.
- Bollerslev, T. (1986). [Generalized Autoregressive Conditional Heteroskedasticity](https://doi.org/10.1016/0304-4076%2886%2990063-1). *Journal of Econometrics*, 31(3), 307–327.
- Moreira, A. et Muir, T. (2017). [Volatility-Managed Portfolios](https://doi.org/10.1111/jofi.12513). *The Journal of Finance*, 72(4), 1611–1644.

### Documentation technique

- [statsmodels — test ARCH-LM](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_arch.html) et [arch — prévision de volatilité et VaR](https://arch.readthedocs.io/en/latest/univariate/univariate_volatility_forecasting.html).
- [scikit-learn — prévention des fuites de données](https://scikit-learn.org/stable/common_pitfalls.html), [PyTorch — réseaux récurrents](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html), [Prophet — prévision de séries temporelles](https://github.com/meta/prophet) et [XGBoost — arbres de décision renforcés](https://xgboost.readthedocs.io/en/stable/tutorials/model.html).
- [Optuna — recherche d’hyperparamètres](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/001_first.html) et [Streamlit — gestion des sessions](https://docs.streamlit.io/develop/concepts/architecture/session-state).
