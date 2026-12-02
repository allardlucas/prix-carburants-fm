# prix-carburants-fm

Prévoir le prix du gazole et de l'essence, station par station, avec un *foundation model* de séries temporelles (Chronos‑2) utilisé tel quel, sans entraînement, et le confronter à des méthodes simples.

Repo d'illustration de la série d'articles Veltia Consulting :
1. **Prévoir 10 000 prix sans rien entraîner** : Chronos‑2 zero‑shot (+ Brent) face à « demain = aujourd'hui », et l'effet fusée/plume.
2. **La station trop chère** : détection automatique des prix anormaux.

## Démarrage

```bash
uv venv && uv pip install -e .
carbu data 2022 2026      # télécharge prix par station, Brent, EUR/USD -> data/*.parquet
```

Une année ≈ 30 Mo zippés, 4,6 M de changements de prix, ~14 000 stations ; environ 30 s de traitement.

## Données et licences

| Donnée | Source | Licence |
|---|---|---|
| Prix par station | [prix-carburants.gouv.fr](https://www.prix-carburants.gouv.fr/rubrique/opendata/) (donnees.roulez-eco.fr) | Licence Ouverte Etalab 2.0 |
| Brent (USD/baril) | FRED, série `DCOILBRENTEU` | domaine public (source EIA) |
| EUR/USD | BCE, taux de référence | réutilisation libre avec mention |

## Avancement

- [x] Ingestion (prix, stations, marchés)
- [ ] Nettoyage et série quotidienne par station
- [ ] Baselines et backtest
- [ ] Chronos‑2 zero‑shot, avec et sans Brent
- [ ] Asymétrie hausse/baisse
- [ ] Détection des stations anormalement chères
