"""Point d'entrée : `carbu data 2022 2026` télécharge et met à plat les données."""

import argparse

from carbu import anomalies, asymmetry, clean, evaluate, forecast, ingest


def main() -> None:
    parser = argparse.ArgumentParser(prog="carbu")
    sub = parser.add_subparsers(dest="cmd", required=True)
    data = sub.add_parser("data", help="télécharge prix par station, Brent et EUR/USD")
    data.add_argument("debut", type=int)
    data.add_argument("fin", type=int)
    sub.add_parser("clean", help="construit la série quotidienne par station")
    sub.add_parser("backtest", help="backtest des baselines (naïve, Brent)")
    fm = sub.add_parser("fm", help="prévisions zero-shot des foundation models (~75 min sur 4 CPU)")
    fm.add_argument("--stations", type=int, default=300)
    sub.add_parser("compare", help="compare foundation models et baselines")
    sub.add_parser("asymetrie", help="effet fusée/plume : données réelles et modèles")
    ano = sub.add_parser("anomalies", help="la station trop chère : trois juges sur anomalies injectées (~30 min)")
    ano.add_argument("--sans-fm", action="store_true", help="sans le foundation model (quelques secondes)")
    args = parser.parse_args()

    if args.cmd == "data":
        for year in range(args.debut, args.fin + 1):
            print(f"prix {year} ->", ingest.ingest_year(year))
        print("marchés ->", ingest.ingest_marches())
    elif args.cmd == "clean":
        clean.build()
    elif args.cmd == "backtest":
        import polars as pl

        pl.Config.set_tbl_rows(20)
        for c in clean.CARBURANTS:
            res = evaluate.backtest(c)
            res.write_parquet(f"data/backtest_{c.lower()}.parquet")
            print(c, f"{res['station_id'].n_unique()} stations, {res['origine'].n_unique()} origines")
            print(evaluate.scores(res))
    elif args.cmd == "fm":
        modeles = forecast.charger_modeles()
        for c in clean.CARBURANTS:
            forecast.run(c, n_stations=args.stations, modeles=modeles)
    elif args.cmd == "compare":
        import polars as pl

        pl.Config.set_tbl_cols(12)
        for c in clean.CARBURANTS:
            print(f"== {c}")
            for nom, t in forecast.comparer(c).items():
                print(nom)
                print(t)
    elif args.cmd == "asymetrie":
        for c in clean.CARBURANTS:
            print(asymmetry.resume(c))
            print(asymmetry.asymetrie_modeles(c, forecast.METHODES[1:]))
    elif args.cmd == "anomalies":
        import polars as pl

        pl.Config.set_tbl_cols(12)
        print(anomalies.banc_essai("Gazole", fm=not args.sans_fm))


if __name__ == "__main__":
    main()

