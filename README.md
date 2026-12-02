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

## Avancement

- [x] Ingestion (prix, stations, marchés)
- [x] Nettoyage et série quotidienne par station
- [x] Baselines et backtest
- [ ] Chronos‑2 zero‑shot, avec et sans Brent
- [ ] Asymétrie hausse/baisse
- [ ] Détection des stations anormalement chères
