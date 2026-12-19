"""Place a linear interaction graph on calibrated hardware without routing SWAPs."""

from collections import Counter, defaultdict
from math import log1p

from qiskit.circuit import Barrier, Measure
from qiskit.circuit.library import SwapGate
from qiskit.transpiler import generate_preset_pass_manager

from qta.rewrite import optimize


def measured_permutation(qc):
    """Fold a final SWAP layer into a complete measurement, preserving classical bits."""
    mapping = {q: q for q in qc.qubits}
    measured = set()
    end = len(qc.data)
    while end and isinstance(qc.data[end - 1].operation, (Measure, Barrier)):
        inst = qc.data[end - 1]
        if isinstance(inst.operation, Measure):
            measured.add(inst.qubits[0])
        end -= 1
    if len(measured) != qc.num_qubits:
        return qc
    start = end
    while start and isinstance(qc.data[start - 1].operation, SwapGate):
        start -= 1
    if start == end:
        return qc
    for inst in qc.data[start:end]:
        a, b = inst.qubits
        mapping[a], mapping[b] = mapping[b], mapping[a]
    out = qc.copy_empty_like()
    for inst in qc.data[:start]:
        out.append(inst)
    for inst in qc.data[end:]:
        out.append(inst.replace(qubits=tuple(mapping[q] for q in inst.qubits)))
    return out


def _error(target, name, qubit):
    if name not in target.operation_names:
        return 0.
    props = target[name].get((qubit,))
    if props is None or props.error is None:
        return 0.
    return -log1p(-props.error) if 0 <= props.error < 1 else float("inf")


def _node_costs(qc, target, vertices):
    """Estimate readout and pulse costs before basis translation."""
    reads, pulses = Counter(), Counter()
    for inst in qc.data:
        if len(inst.qubits) != 1:
            continue
        i = qc.find_bit(inst.qubits[0]).index
        if inst.name == "measure":
            reads[i] += 1
        elif inst.name in ("rx", "ry", "u", "u3"):
            pulses[i] += 2
        elif inst.name in ("x", "sx", "h", "u2"):
            pulses[i] += 1
    errors = {v: (_error(target, "measure", v), _error(target, "sx", v)) for v in vertices}
    return [{v: (reads[i] * r if reads[i] else 0.) + (pulses[i] * p if pulses[i] else 0.)
             for v, (r, p) in errors.items()} for i in range(qc.num_qubits)]


def line_layout(qc, target, width=512, *, calibrated=False):
    """Beam search for a simple path. Weight each edge by its logical interaction count."""
    weights = Counter()
    adj = defaultdict(set)
    for inst in qc.data:
        if len(inst.qubits) != 2 or isinstance(inst.operation, Barrier):
            continue
        a, b = sorted(qc.find_bit(q).index for q in inst.qubits)
        adj[a].add(b)
        adj[b].add(a)
        weights[a, b] += 1
    ends = [i for i in adj if len(adj[i]) == 1]
    if len(ends) != 2 or any(len(v) > 2 for v in adj.values()):
        return None
    order = [ends[0]]
    while order[-1] != ends[1]:
        order.append(next(iter(adj[order[-1]] - set(order))))
    if len(order) != qc.num_qubits:
        return None
    edges = defaultdict(dict)
    for name in ("cz", "ecr", "cx"):
        if name not in target.operation_names:
            continue
        for pair, props in target[name].items():
            if pair is None or props is None or props.error is None or not 0 <= props.error < 1:
                continue
            a, b = pair
            cost = -log1p(-props.error)
            edges[a][b] = edges[b][a] = min(edges[a].get(b, float("inf")), cost)
        if edges:
            break
    nodes = _node_costs(qc, target, edges) if calibrated else None
    beam = [(nodes[order[0]][i] if calibrated else 0., (i,)) for i in edges]
    for a, b in zip(order, order[1:]):
        weight = weights[tuple(sorted((a, b)))]
        beam = sorted((score + weight * error + (nodes[b][v] if calibrated else 0.), path + (v,))
                      for score, path in beam for v, error in edges[path[-1]].items()
                      if v not in path)[:width]
        if not beam or beam[0][0] == float("inf"):
            return None
    layout = dict(zip(order, beam[0][1]))
    return [layout[i] for i in range(len(order))]


def compile_line(source, backend, seed=0):
    """Compile a measured program. Fall back to O3 layout if no full path exists."""
    qc = measured_permutation(optimize(source))
    layout = line_layout(qc, backend.target)
    return generate_preset_pass_manager(3, backend=backend, initial_layout=layout,
                                        seed_transpiler=seed).run(qc)
