"""Run the same local detector live and via a persistent snapshot, then query the rows."""

from argparse import ArgumentParser
from pathlib import Path

from framequery import Session, SSDLite


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--cache", type=Path, default=Path(".framequery"))
    args = p.parse_args()
    model = SSDLite()
    session = Session(args.cache, detector=model, identity=model.identity())
    q = session.scan(args.path).changed(8).detect()
    print("Physical plan", q.explain())
    live = q.collect(use_catalog=False)
    with session.snapshot(args.path, build=True) as db:
        print(
            db.sql(
                "SELECT label, count(*) AS boxes FROM detections GROUP BY label ORDER BY label"
            ).to_pylist()
        )
    cached = q.collect()
    if cached != live:
        raise RuntimeError("Check model batch invariance on this backend")
    print(len(cached), "matching predictions with a mean luma change of at least eight")


if __name__ == "__main__":
    main()
