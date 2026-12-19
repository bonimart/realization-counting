"""Measure pyrigi's realization counting on minimally 2-rigid graphs and save the results to a CSV."""

import argparse
import random
from functools import partial
from pathlib import Path

from realization_counting.biedge_selection import SELECTORS
from realization_counting.measure.experiment import measure_realization_counting
from realization_counting.measure.preprocess import (
    has_no_zero_extension,
    preprocess,
    shuffle_nodes,
)
from realization_counting.min_rigid_graphs.download import download_min_rigid_graphs
from realization_counting.min_rigid_graphs.load import read_min_rigid_graphs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--node-count",
        type=int,
        required=True,
        choices=range(6, 13),
        help="node count of the Laman graphs to measure",
    )
    parser.add_argument(
        "--selector",
        required=True,
        choices=SELECTORS,
        help="function picking the biedge to branch on",
    )
    parser.add_argument(
        "--shuffle",
        type=int,
        nargs="?",
        const=42,
        metavar="SEED",
        help="shuffle nodes, optionally with a given random seed (default: %(const)s)",
    )
    parser.add_argument("--memoize", action="store_true", help="apply memoization")
    parser.add_argument(
        "--remove-from-end",
        action="store_true",
        help="search for biedges to remove from the end of the edgelist",
    )
    parser.add_argument("--output", type=Path, help="CSV file to write results to")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_min_rigid_graphs()
    preprocessing = [partial(filter, has_no_zero_extension)]
    if args.shuffle is not None:
        preprocessing.append(
            partial(map, partial(shuffle_nodes, rng=random.Random(args.shuffle)))
        )
    graphs = list(
        preprocess(
            read_min_rigid_graphs(
                min_node_count=args.node_count, max_node_count=args.node_count
            ),
            *preprocessing,
        )
    )
    print(f"Measuring {len(graphs)} graphs with selector {args.selector}")
    results = measure_realization_counting(
        graphs,
        SELECTORS[args.selector],
        memoize=args.memoize,
        remove_from_end=args.remove_from_end,
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.write_csv(args.output)
        print(f"Saved measurements to {args.output}")


if __name__ == "__main__":
    main()
