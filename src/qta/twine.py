"""Line synthesis for Hadamard/controlled-phase networks, after Dreier et al., arXiv:2501.14020."""

from math import pi

from qiskit import QuantumCircuit
from qiskit.circuit.library import CPhaseGate, HGate


def line_network(n, angles):
    """Apply H(i), then CP(i,j) for j>i, in ascending i. Restore logical wire order."""
    out = QuantumCircuit(n)
    before, after = [pi / 2] * n, [pi / 2] * n
    for (i, j), angle in angles.items():
        # 2xy = x + y - (x XOR y). Move single-wire phases up to the nearest H.
        after[i] += angle / 2
        before[j] += angle / 2
    for i, angle in enumerate(before):
        out.p(angle, i)
    for i in range(n):
        # The first wire carries x_i XOR x_(i-1). Flipping it implements logical X_i.
        out.rx(pi / 2, 0)
        for k in range(n - i - 1):
            out.cx(k + 1, k)
            angle = angles.get((i, i + k + 1))
            if angle is not None:
                out.p(-angle / 2, k)
            out.cx(k, k + 1)
    for k in range(n - 1, 0, -1):
        out.cx(k, k - 1)
    for i, angle in enumerate(after):
        out.p(angle, n - 1 - i)
    # O3 can elide this permutation before routing.
    for i in range(n // 2):
        out.swap(i, n - 1 - i)
    return out


def replace_block(out, block, complete_only):
    order, angles = {}, {}
    for inst in block:
        if isinstance(inst.operation, HGate):
            q, = inst.qubits
            if q in order:
                return False
            order[q] = len(order)
        else:
            a, b = inst.qubits
            if (a in order) == (b in order):
                return False
            pair = (a, b) if a in order else (b, a)
            angles[pair] = angles.get(pair, 0) + inst.operation.params[0]
    n = len(order)
    factor = 2 if complete_only else 4
    if n < 4 or factor * len(angles) < n * (n - 1) or any(b not in order for _, b in angles):
        return False
    network = line_network(n, {(order[a], order[b]): theta for (a, b), theta in angles.items()})
    out.compose(network, qubits=list(order), inplace=True)
    return True


def twine(qc, *, complete_only=False):
    """Match dense phase networks by gate types and dependencies, independent of circuit name."""
    if qc.count_ops().get("cp", 0) < 6:
        return qc
    out = qc.copy_empty_like()
    block = []
    changed = False
    for inst in qc.data:
        op = inst.operation
        if isinstance(op, HGate) or (isinstance(op, CPhaseGate) and op.ctrl_state == 1):
            block.append(inst)
            continue
        if replace_block(out, block, complete_only):
            changed = True
        else:
            for gate in block:
                out.append(gate)
        block.clear()
        out.append(inst)
    if replace_block(out, block, complete_only):
        changed = True
    else:
        for gate in block:
            out.append(gate)
    return out if changed else qc
