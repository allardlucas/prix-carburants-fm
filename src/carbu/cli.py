"""Point d'entrée : `carbu data 2022 2026` télécharge et met à plat les données."""

import argparse

from carbu import ingest


def main() -> None:
    parser = argparse.ArgumentParser(prog="carbu")
    sub = parser.add_subparsers(dest="cmd", required=True)
    data = sub.add_parser("data", help="télécharge prix par station, Brent et EUR/USD")
    data.add_argument("debut", type=int)
    data.add_argument("fin", type=int)
    args = parser.parse_args()

    if args.cmd == "data":
        for year in range(args.debut, args.fin + 1):
            print(f"prix {year} ->", ingest.ingest_year(year))
        print("marchés ->", ingest.ingest_marches())


if __name__ == "__main__":
    main()
