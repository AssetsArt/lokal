"""NumPy supplement to Sections 2–3. Illustrative inputs only, no checkpoint required.

Each candidate encodes an m × n expert projection. Pass per-expert input rows X
and the matching router coefficients p. N is the number of visits to this layer
before routing, including visits assigned to other experts. The example uses
the identity basis and per-row scales. Its byte count applies to the payload
format below. Production deployments must also reserve an outer container.
"""

import struct
import numpy as np


def encode(w, bits):
    """Pack signed 2- or 4-bit codes with FP16 row scales and zero padding."""
    assert bits in (2, 4)
    lim = 1 << (bits - 1)
    s = np.maximum(np.abs(w).max(1) / (lim - 1), np.finfo(np.float16).tiny).astype("<f2")
    assert np.isfinite(s).all()
    q = np.clip(np.rint(w / s[:, None].astype(float)), -lim, lim - 1).astype(int)
    n = 8 // bits
    u = np.pad((q + lim).flatten(), (0, (-q.size) % n)).reshape(-1, n)
    return s.tobytes() + ((u << (bits * np.arange(n))).sum(1)).astype("u1").tobytes()


def decode(buf, m, n, bits):
    scale = np.frombuffer(buf, "<f2", count=m).astype(float)
    end = 2 * m + (m * n * bits + 7) // 8
    data = np.frombuffer(buf[2 * m : end], "u1")
    q = (data[:, None] >> (bits * np.arange(8 // bits))) & ((1 << bits) - 1)
    w = q.flatten()[: m * n].reshape(m, n) - (1 << (bits - 1))
    return w * scale[:, None], buf[end:]


def pack(w, bits, rank):
    m, n = w.shape
    assert 0 <= rank <= min(m, n)
    base = encode(w, bits)
    q, _ = decode(base, m, n, bits)
    buf = struct.pack("<4I", m, n, bits, rank) + base
    if rank:
        u, s, v = np.linalg.svd(w - q, full_matrices=False)
        a = np.sqrt(s[:rank, None]) * u[:, :rank].T
        b = np.sqrt(s[:rank, None]) * v[:rank]
        buf += encode(a, 4) + encode(b, 4)
    return buf


def unpack(buf):
    m, n, bits, r = struct.unpack("<4I", buf[:16])
    q, tail = decode(buf[16:], m, n, bits)
    a, tail = decode(tail, r, m, 4)
    b, tail = decode(tail, r, n, 4)
    assert not tail
    return q, a, b


def candidates(w, x, p, N):
    assert len(x) == len(p) and 0 < len(x) <= N and x.shape[1] == w.shape[1]
    for bits in (2, 4):
        for rank in (0, 1, 3, 6):
            if rank > min(w.shape):
                continue
            buf = pack(w, bits, rank)
            q, a, b = unpack(buf)
            y = x @ q.T + (x @ b.T) @ a
            np.testing.assert_allclose(y, x @ (q + a.T @ b).T, rtol=1e-9, atol=1e-9)
            error = np.sum(((x @ w.T - y) * p[:, None]) ** 2) / N
            yield len(buf), float(error), buf


def allocate(options, budget):
    current = [min(c, key=lambda u: u[:2]) for c in options]
    left = budget - sum(c[0] for c in current)
    if left < 0:
        raise ValueError(f"Minimum payload exceeds budget by {-left} bytes")
    while True:
        moves = []
        for i, group in enumerate(options):
            cost, loss, _ = current[i]
            for c in group:
                delta = c[0] - cost
                if 0 < delta <= left and c[1] < loss:
                    moves.append(((loss - c[1]) / delta, i, c))
        if not moves:
            return current
        _, i, c = max(moves, key=lambda m: m[0])
        left -= c[0] - current[i][0]
        current[i] = c


if __name__ == "__main__":
    rng = np.random.default_rng(20261220)
    N = 96
    x = rng.normal(size=(N, 65))
    # Two selected experts per token out of four, odd dimensions test padding.
    router = rng.normal(size=(N, 4))
    ids = router.argsort(axis=1)[:, -2:]
    weights = np.exp(np.take_along_axis(router, ids, axis=1))
    weights /= weights.sum(axis=1, keepdims=True)
    options = []
    for e in range(4):
        idx, pos = np.where(ids == e)
        w = rng.normal(size=(33, 65)) / np.sqrt(65)
        options.append(list(candidates(w, x[idx], weights[idx, pos], N)))
    base = sum(min(c[0] for c in group) for group in options)
    chosen = allocate(options, base + 500)
    assert sum(c[0] for c in chosen) <= base + 500
    try:
        allocate(options, base - 1)
    except ValueError:
        pass
    else:
        raise AssertionError("infeasible allocation accepted")
    for i, (cost, error, buf) in enumerate(chosen):
        print(i, struct.unpack("<4I", buf[:16]), cost, round(error, 6))
