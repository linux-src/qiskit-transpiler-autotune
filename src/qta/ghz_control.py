"""Isolate scheduling order on Fez while keeping BFS, edge weights and root search fixed."""

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
import rustworkx as rx

from qta.circuits import get_device, load_suite
from qta.ghz import prepare_ghz
from qta.ghz_check import check
from qta.runner import write_environment
from qta.selector import compile_candidate


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("wide", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    b = get_device("fez")
    graph = rx.PyGraph(multigraph=False)
    graph.add_nodes_from(range(b.num_qubits))
    for (a, v), props in b.target["cz"].items():
        if props.error < 1:
            graph.add_edge(a, v, props.error)
    components = sorted((sorted(c) for c in rx.connected_components(graph)), key=len, reverse=True)
    (args.out / "components.json").write_text(json.dumps(components))
    largest = len(components[0])
    rows = []
    for n in sorted({64, 80, 100, 127, largest, 156}):
        root = args.out if n == largest else args.wide
        q = load_suite(root / "circuits", [("ghz", n)])[f"ghz_{n}"]
        for mode, priority, slack in [("fifo", False, 0.), ("longest", True, 0.), ("relaxed", True, .25)]:
            tree, layout = prepare_ghz(q, b.target, slack=slack, prioritize=priority)
            candidate = compile_candidate(tree, b, 0, mode, layout)
            x, zz = check(candidate.circuit, n)
            rows.append(dict(n=n, mode=mode, root=layout[0], global_x=x, min_zz=zz,
                             **candidate.metrics.as_dict()))
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "control.csv", index=False)
    print(table.pivot(index="n", columns="mode", values="depth_2q"))
    write_environment(args.out, experiment="ghz_control", args=vars(args))


if __name__ == "__main__":
    main()
