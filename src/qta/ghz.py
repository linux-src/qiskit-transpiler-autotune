"""Opt-in preparation of a GHZ state on a scheduled hardware tree."""

from collections import defaultdict, deque
from math import log1p

from qiskit.circuit import Barrier, Measure
from qiskit.circuit.library import CXGate, HGate

from qta.path_layout import _error


def ghz_prefix(source):
    """Recognize H and a fanout tree from fresh zero wires, with an optional readout."""
    if source.num_qubits < 2 or not source.data or not isinstance(source.data[0].operation, HGate):
        return False
    active = set(source.data[0].qubits)
    for inst in source.data[1:source.num_qubits]:
        if not isinstance(inst.operation, CXGate) or inst.operation.ctrl_state != 1:
            return False
        a, b = inst.qubits
        if a not in active or b in active:
            return False
        active.add(b)
    return len(active) == source.num_qubits and all(
        isinstance(inst.operation, (Measure, Barrier)) for inst in source.data[source.num_qubits:])


def schedule(root, children, *, prioritize=True):
    """Start the slowest subtrees first; one child per parent per time slot."""
    rank, duration = {}, {}

    def length(u):
        order = list(children.get(u, ()))
        if prioritize:
            order.sort(key=duration.get, reverse=True)
        rank[u] = order
        return max((i + duration[v] for i, v in enumerate(order, 1)), default=0)

    def visit(u):
        for v in children.get(u, ()):
            visit(v)
        duration[u] = length(u)

    visit(root)
    times = {root: 0}
    queue, result = deque([root]), []
    while queue:
        u = queue.popleft()
        for i, v in enumerate(rank[u], 1):
            times[v] = times[u] + i
            result.append((times[v], u, v))
            queue.append(v)
    return sorted(result)


def tree_for(target, n, *, slack=0., measured=False, prioritize=True):
    """Search BFS roots. Avoid unusable edges when possible, then minimize depth and error."""
    edges = defaultdict(dict)
    for gate in ("cx", "cz", "ecr"):
        if gate not in target.operation_names:
            continue
        for pair, props in target[gate].items():
            if pair is None:
                continue
            u, v = pair
            p = props.error if props and props.error is not None else 0.
            cost = -log1p(-p) if 0 <= p < 1 else float("inf")
            edges[u][v] = edges[v][u] = min(cost, edges[u].get(v, float("inf")))
        if edges:
            break
    if not 0 <= slack <= 1:
        raise ValueError("Depth slack must be between zero and one")
    readout = {v: _error(target, "measure", v) if measured else 0. for v in edges}
    options = []
    for allow_bad in (False, True):
        for root in edges:
            children = defaultdict(list)
            order = [root]
            seen = {root}
            for u in order:
                for v in sorted(edges[u], key=edges[u].get):
                    if v in seen or (not allow_bad and edges[u][v] == float("inf")):
                        continue
                    seen.add(v)
                    order.append(v)
                    children[u].append(v)
            if len(seen) < n:
                continue
            plan = schedule(root, children, prioritize=prioritize)[:n - 1]
            costs = [edges[u][v] for _, u, v in plan]
            if slack:
                costs.extend(readout[v] for v in [root] + [v for _, _, v in plan])
            bad = costs.count(float("inf"))
            options.append((bad, plan[-1][0], sum(c for c in costs if c != float("inf")), root, plan))
        if options:
            failures, depth = min(options)[:2]
            short = [o for o in options if o[0] == failures and o[1] <= depth * (1 + slack)]
            return min(short, key=lambda x: (x[2], x[1], x[3]))[-1]
    return None


def prepare_ghz(source, target, *, slack=0., prioritize=True):
    """Only valid on |0...0>. The tree can change the root, never the output bit order."""
    if not ghz_prefix(source):
        return None
    measured = {g.qubits[0] for g in source.data if isinstance(g.operation, Measure)}
    plan = tree_for(target, source.num_qubits, slack=slack, measured=len(measured) == source.num_qubits,
                    prioritize=prioritize)
    if not plan:
        return None
    layout = [plan[0][1]] + [v for _, _, v in plan]
    logical = {v: i for i, v in enumerate(layout)}
    out = source.copy_empty_like()
    out.h(0)
    for _, u, v in plan:
        out.cx(logical[u], logical[v])
    for inst in source.data[source.num_qubits:]:
        out.append(inst)
    return out, layout
