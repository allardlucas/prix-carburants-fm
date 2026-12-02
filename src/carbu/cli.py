"""Point d'entrée : `carbu data 2022 2026` télécharge et met à plat les données."""

import argparse

from carbu import clean, evaluate, ingest


def main() -> None:
    parser = argparse.ArgumentParser(prog="carbu")
    sub = parser.add_subparsers(dest="cmd", required=True)
    data = sub.add_parser("data", help="télécharge prix par station, Brent et EUR/USD")
    data.add_argument("debut", type=int)
    data.add_argument("fin", type=int)
    sub.add_parser("clean", help="construit la série quotidienne par station")
    sub.add_parser("backtest", help="backtest des baselines (naïve, Brent)")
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


if __name__ == "__main__":
    main()
