"""Exact CX block compression and optional specialization to the all-zero input."""

from collections import defaultdict

from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, CZGate, CPhaseGate, XGate, SwapGate

from qta.twine import twine


def linear_map(n, gates):
    """Row i is the parity mask of output i in terms of the inputs."""
    rows = [1 << i for i in range(n)]
    for control, target in gates:
        rows[target] ^= rows[control]
    return rows


def shorter(n, gates):
    """Try reducing either the map or its inverse by weight-decreasing row additions."""
    best = gates
    original = linear_map(n, gates)
    for inverse in (False, True):
        rows = linear_map(n, reversed(gates)) if inverse else original.copy()
        steps = []
        while len(steps) < len(best):
            if all(row == 1 << i for i, row in enumerate(rows)):
                candidate = steps if inverse else steps[::-1]
                if linear_map(n, candidate) == original:
                    best = candidate
                break
            # Prefer clearing a row completely while keeping its diagonal entry.
            moves = ((rows[t].bit_count() - (rows[t] ^ rows[c]).bit_count(),
                      (rows[t] ^ rows[c]) == 1 << t, c, t)
                     for t in range(n) if rows[t].bit_count() > 1
                     for c in range(n) if c != t and (rows[t] ^ rows[c]) & (1 << t))
            gain, _, c, t = max(moves, default=(0, False, 0, 0))
            if gain <= 0:
                break
            rows[t] ^= rows[c]
            steps.append((c, t))
    return best


def compress(qc: QuantumCircuit) -> QuantumCircuit:
    """Group CXs separated only by disjoint gates. Preserve order on each wire."""
    if qc.count_ops().get("cx", 0) < 2:
        return qc
    n = qc.num_qubits
    levels = [0] * n
    blocks, separators = defaultdict(list), defaultdict(list)
    for inst in qc.data:
        bits = tuple(qc.find_bit(q).index for q in inst.qubits)
        if inst.clbits or not isinstance(inst.operation, Gate):
            bits = tuple(range(n))
        level = max((levels[q] for q in bits), default=0)
        if isinstance(inst.operation, CXGate) and inst.operation.ctrl_state == 1:
            blocks[level].append(bits)
        else:
            separators[level].append(inst)
            level += 1
        for bit in bits:
            levels[bit] = level
    out = qc.copy_empty_like()
    changed = False
    for level in sorted(blocks.keys() | separators.keys()):
        gates = blocks[level]
        result = shorter(n, gates) if len(gates) >= 2 else gates
        changed |= len(result) < len(gates)
        for a, b in result:
            out.cx(a, b)
        for inst in separators[level]:
            out.append(inst)
    return out if changed else qc


def specialize_zero(qc: QuantumCircuit) -> QuantumCircuit:
    """Only for programs initialized to |0...0>. Keep unknown wires conservative."""
    known = dict.fromkeys(qc.qubits, 0)
    out = qc.copy_empty_like()
    for inst in qc.data:
        op, bits = inst.operation, inst.qubits
        if isinstance(op, (CZGate, CPhaseGate)) and op.ctrl_state == 1:
            a, b = bits
            if known[a] is not None or known[b] is not None:
                if known[a] is None:
                    a, b = b, a
                if known[a]:
                    if isinstance(op, CZGate):
                        out.z(b)
                    else:
                        out.p(op.params[0], b)
                continue
        if isinstance(op, CXGate) and known[bits[0]] is not None:
            a, b = bits
            if known[a] == op.ctrl_state:
                out.x(b)
                if known[b] is not None:
                    known[b] ^= 1
            continue
        if isinstance(op, XGate):
            if known[bits[0]] is not None:
                known[bits[0]] ^= 1
        elif isinstance(op, SwapGate):
            a, b = bits
            known[a], known[b] = known[b], known[a]
        elif inst.name != "barrier":
            for bit in bits:
                known[bit] = None
        out.append(inst)
    return out


def optimize(qc: QuantumCircuit, *, zero_input=False, complete_only=False) -> QuantumCircuit:
    """Preprocess before layout. By default preserve the full operator."""
    return compress(twine(specialize_zero(qc) if zero_input else qc, complete_only=complete_only))
