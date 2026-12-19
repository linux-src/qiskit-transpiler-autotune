"""Local readout correction for products of measured Pauli signs."""

from math import prod


def assignment(circuit, target):
    """Return P(1|0), P(0|1) in classical bit index order for terminal measurements."""
    rates = [None] * circuit.num_clbits
    for gate in circuit.data:
        if gate.name != "measure":
            continue
        q = circuit.find_bit(gate.qubits[0]).index
        c = circuit.find_bit(gate.clbits[0]).index
        if rates[c] is not None:
            raise ValueError("Repeated classical destination")
        prop = target["measure"].get((q,))
        if prop is None:
            raise ValueError("Missing readout calibration")
        a = getattr(prop, "prob_meas1_prep0", prop.error)
        b = getattr(prop, "prob_meas0_prep1", prop.error)
        if a is None or b is None or not (0 <= a <= 1 and 0 <= b <= 1) or abs(1 - a - b) < 1e-8:
            raise ValueError("Missing or singular readout calibration")
        rates[c] = (a, b)
    if None in rates:
        raise ValueError("Each classical bit must be measured")
    return rates


def pauli_mean(counts, terms, rates):
    """Estimate a weighted sum of sign products using independent readout channels.

    Each term is (weight, tuple of distinct classical bit indices). A Pauli X
    measurement requires the basis change to be included before measurement.
    """
    if not counts or sum(counts.values()) <= 0:
        raise ValueError("Expected nonempty counts")
    if any(not (0 <= a <= 1 and 0 <= b <= 1) or abs(1 - a - b) < 1e-8 for a, b in rates):
        raise ValueError("Invalid or singular assignment matrix")
    terms = list(terms)
    if any(len(set(bits)) != len(bits) or any(i < 0 or i >= len(rates) for i in bits)
           for _, bits in terms):
        raise ValueError("Invalid Pauli support")
    total = 0.
    for key, count in counts.items():
        bits = key.replace(" ", "")[::-1]
        if len(bits) != len(rates) or set(bits) - {"0", "1"}:
            raise ValueError("Expected binary counts matching the calibration")
        # E[observed sign] = (b-a) + (1-a-b) * true sign.
        signs = [((1 if bit == "0" else -1) + a - b) / (1 - a - b)
                 for bit, (a, b) in zip(bits, rates)]
        total += count * sum(w * prod(signs[i] for i in support) for w, support in terms)
    return total / sum(counts.values())
