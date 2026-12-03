# prix-carburants-fm

Prévoir le prix du gazole et de l'essence, station par station, avec un *foundation model* de séries temporelles (Chronos‑2) utilisé tel quel, sans entraînement, et le confronter à des méthodes simples.

Repo d'illustration de la série d'articles Veltia Consulting :
1. **Prévoir 10 000 prix sans rien entraîner** : Chronos‑2 zero‑shot (+ Brent) face à « demain = aujourd'hui », et l'effet fusée/plume.
2. **La station trop chère** : détection automatique des prix anormaux.

## Démarrage

```bash
uv venv && uv pip install -e .
carbu data 2022 2026      # télécharge prix par station, Brent, EUR/USD -> data/*.parquet (~2 min)
carbu clean               # série quotidienne propre par station (~10 s)
carbu backtest            # baselines sur 2025-2026 (~10 s)
uv pip install -e ".[forecast]"
carbu fm                  # Timestral, t0-gamma, Chronos-2 en zero-shot (~75 min sur 4 CPU)
carbu compare             # tableau comparatif
carbu asymetrie           # effet fusée/plume
```

Une année ≈ 30 Mo zippés, 4,6 M de changements de prix, ~14 000 stations ; environ 30 s de traitement.

## Données et licences

| Donnée | Source | Licence |
|---|---|---|
| Prix par station | [prix-carburants.gouv.fr](https://www.prix-carburants.gouv.fr/rubrique/opendata/) (donnees.roulez-eco.fr) | Licence Ouverte Etalab 2.0 |
| Brent (USD/baril) | FRED, série `DCOILBRENTEU` | domaine public (source EIA) |
| EUR/USD | BCE, taux de référence | réutilisation libre avec mention |

## Premiers résultats (baselines)

Backtest : 99 origines hebdomadaires (janv. 2025 → nov. 2026), prévision à 1-7 jours, 5 672 stations gazole et 4 409 stations E10 (≈ 10 000 séries) présentes au moins 90 % des jours depuis 2022.

Erreur absolue moyenne, gazole, en centimes/L :

| Horizon | Naïve | Naïve + Brent | Bat la naïve |
|---|---|---|---|
| J+1 | 0,97 | 1,11 | 31 % |
| J+7 | 4,01 | 3,88 | 53 % |
| J+7, Brent agité (> 8 % sur 14 j) | 5,75 | 5,29 | 56 % |
| J+7, Brent calme | 2,90 | 2,98 | 51 % |

« Demain = aujourd'hui » est très dur à battre à court terme ; l'information du Brent ne paie qu'à quelques jours et quand le marché bouge. C'est la barre que Chronos-2 doit franchir.

## Foundation models vs baselines

Échantillon : 300 stations tirées au hasard par carburant, 50 origines (une toutes les deux semaines, janv. 2025 → nov. 2026), 180 jours d'historique en entrée. Les modèles sont utilisés tels quels, sans entraînement. Variante « + Brent » : le cours du Brent en €/L est donné comme covariable passée (t0-gamma : prévu conjointement, faute de covariable passée dans son API).

Erreur absolue moyenne, gazole, en centimes/L :

| Méthode | J+1 | J+7 | J+7 Brent agité | J+7 Brent calme |
|---|---|---|---|---|
| Naïve (« demain = aujourd'hui ») | **0,96** | 4,43 | 7,38 | 3,37 |
| Naïve + Brent (régression, 20 lignes) | 1,07 | **4,20** | **6,54** | 3,36 |
| Timestral-209M | 1,01 | 4,43 | 7,27 | 3,41 |
| Timestral-209M + Brent | 1,00 | 4,31 | 7,18 | **3,27** |
| t0-gamma | 1,03 | 4,54 | 7,83 | 3,36 |
| t0-gamma + Brent | 1,03 | 4,54 | 7,57 | 3,45 |
| Chronos-2 | 1,19 | 4,57 | 7,60 | 3,48 |
| Chronos-2 + Brent | 1,16 | 4,44 | 7,37 | 3,39 |

Même tendance sur l'E10. À retenir : aucun foundation model ne bat la naïve à J+1 ; à J+7, le meilleur (Timestral + Brent) gagne 3 %, quand une régression métier de 20 lignes gagne 5 % — et 11 % quand le Brent s'agite. Le modèle généraliste ne « sait » pas comment le pétrole se répercute à la pompe ; la connaissance métier, si.

## Effet fusée/plume

Régression de la variation quotidienne du prix médian national sur 42 jours de hausses et de baisses passées du Brent (€/L), 2022-2026.

| | Gazole hausse | Gazole baisse | E10 hausse | E10 baisse |
|---|---|---|---|---|
| Répercussion après 1 jour | 30 % | 6 % | 14 % | 13 % |
| Répercussion après 7 jours | 92 % | 86 % | 73 % | 85 % |
| Jours pour 80 % | 6 | 7 | 8 | 7 |

Le gazole démarre plus vite à la hausse, mais au bout d'une semaine hausses et baisses sont passées à peu près autant : pas de « plume » durable sur la période. L'E10 ne montre pas d'asymétrie.

Et les modèles ? Variation prévue à 7 jours (médiane nationale) par centime de variation du Brent sur les 14 jours précédents :

| | Après une hausse du Brent | Après une baisse |
|---|---|---|
| Réel (gazole) | 0,61 | 0,15 |
| Régression Brent | 0,41 | 0,25 |
| Timestral + Brent | 0,04 | 0,11 |
| t0-gamma + Brent | 0,00 | 0,06 |
| Chronos-2 + Brent | 0,05 | 0,12 |

Les foundation models ne réagissent quasiment pas au Brent, même quand on le leur donne : ils prolongent la tendance du prix, sans « comprendre » la chaîne pétrole → pompe.

## Et si on aidait les modèles ?

Gazole, 300 stations, 50 dates. Écart d'erreur à J+7 par rapport à « demain, même prix », avec intervalle de confiance à 95 % (bootstrap sur les dates) :

| Méthode | J+7 (cts/L) | Écart vs naïve | IC 95 % |
|---|---|---|---|
| Naïve | 4,43 | — | — |
| Régression Brent | 4,20 | −5,2 % | [−12,0 ; +2,2] |
| Timestral + Brent passé | 4,31 | −2,8 % | [−6,3 ; +0,2] |
| Moyenne régression + Timestral | 4,19 | −5,6 % | [−10,6 ; −0,6] |
| **Timestral + trajectoire de la régression (hybride)** | **3,99** | **−10,1 %** | **[−18,1 ; −2,2]** |
| Timestral + vrai Brent futur (oracle, irréaliste) | — | −15,6 % | [−24,2 ; −5,0] |
| t0-gamma hybride | 4,24 | −4,4 % | [−11,2 ; +1,7] |

Le modèle ne sait pas tirer parti du Brent passé, mais sait très bien utiliser une trajectoire future qu'on lui fournit : donner à Timestral la prévision de la régression comme covariable « connue dans le futur » en fait la meilleure méthode. IA + connaissance métier > chacun séparément.

## Cas transporteur

50 poids lourds, 30 000 L/an chacun. À chaque date, chaque camion choisit le jour de plein (J0 à J+7) où la méthode prévoit le prix le plus bas.

| Méthode | Économie (cts/L) | Économie (€/an) |
|---|---|---|
| Oracle (meilleur jour connu d'avance) | 2,46 | 36 900 |
| Régression Brent | 0,75 | 11 300 |
| Timestral hybride | 0,72 | 10 800 |
| Timestral + Brent passé | 0,39 | 5 800 |
| t0-gamma + Brent passé | −0,42 | −6 200 |

## Avancement

- [x] Ingestion (prix, stations, marchés)
- [x] Nettoyage et série quotidienne par station
- [x] Baselines et backtest
- [x] Timestral, t0-gamma, Chronos‑2 zero‑shot, avec et sans Brent
- [x] Asymétrie hausse/baisse
- [ ] Détection des stations anormalement chères

## La station trop chère (article 2)

```bash
carbu anomalies --sans-fm   # juges « voisines » et « passé » (quelques secondes)
carbu anomalies             # + juge foundation model (Timestral, ~30 min sur 4 CPU)
```

Trois juges notent chaque jour l'écart d'une station à la médiane de ses voisines (< 10 km) :
1. **Voisines** : l'écart brut ; 2. **Passé** : l'écart comparé à l'écart habituel de la station (90 jours) ;
3. **Foundation model** : Timestral prévoit l'écart à 1-7 jours avec un intervalle à 90 % ; alerte si le prix en sort.

Banc d'essai : 500 stations gazole, avril 2025 → nov. 2026, 1 000 hausses artificielles (+3 à +12 cts pendant 7 jours,
les voisines ne bougent pas). Tous les juges sont réglés au même budget de fausses alertes sur les données réelles.

| Budget de jours d'alerte | Voisines | Passé | Foundation model |
|---|---|---|---|
| 1 par station et par an | 1 % | 10 % | **24 %** |
| 1 par station et par trimestre | 5 % | 31 % | **48 %** |
| 1 par station et par mois | 15 % | 58 % | **71 %** |

L'intervalle à 90 % de Timestral est bien calibré sur ces écarts (88 % de couverture réelle).
