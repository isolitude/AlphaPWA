"""SU(2) and SL(2,C) primitives with integer doubled-spin indexing.

Spin matrices use ascending magnetic quantum numbers. Fundamental SL(2,C)
matrices use the Pauli basis (up, down); ``representation`` converts the order.
Keeping the lifted matrices, rather than extracting SO(3) Euler angles, retains
the sign of half-integer rotations when comparing different decay chains.
"""
import math

try:
    from . import _backend as _B
except ImportError:
    import _backend as _B

xp = _B.xp


def twice(value):
    """Return 2j as an integer; reject negative or non-half-integer spins."""
    x = float(value)
    if not math.isfinite(x) or x < 0 or not (2 * x).is_integer():
        raise ValueError("spin must be a nonnegative integer or half-integer: %r" % value)
    return int(2 * x)


def slots(j):
    n = twice(j)
    return [m / 2 for m in range(-n, n + 1, 2)]


def adjoint(a):
    return xp.swapaxes(a.conj(), -1, -2)


def inverse(a):
    """Inverse of a determinant-one 2x2 matrix, preserving its lift."""
    return xp.stack((xp.stack((a[..., 1, 1], -a[..., 0, 1]), -1),
                     xp.stack((-a[..., 1, 0], a[..., 0, 0]), -1)), -2)


def rotation(phi, theta):
    """Lift Rz(phi) Ry(theta) to SU(2), with no angle wrapping."""
    c, s = xp.cos(theta / 2), xp.sin(theta / 2)
    e = xp.exp(-0.5j * phi)
    return xp.stack((xp.stack((e * c, -e * s), -1),
                     xp.stack((e.conj() * s, e.conj() * c), -1)), -2)


def momentum_matrix(p):
    e, x, y, z = (p[..., k] for k in range(4))
    return xp.stack((xp.stack((e + z, x - 1j * y), -1),
                     xp.stack((x + 1j * y, e - z), -1)), -2)


def transform(a, p):
    q = a @ momentum_matrix(p) @ adjoint(a)
    return xp.stack(((q[..., 0, 0] + q[..., 1, 1]).real / 2,
                     (q[..., 0, 1] + q[..., 1, 0]).real / 2,
                     (q[..., 1, 0] - q[..., 0, 1]).imag / 2,
                     (q[..., 0, 0] - q[..., 1, 1]).real / 2), -1)


def canonical_boost(p):
    """Rotation-free boost from rest to a timelike four-momentum (E,x,y,z)."""
    mass = xp.sqrt(xp.maximum(p[..., 0] ** 2 - xp.sum(p[..., 1:] ** 2, -1), 0))
    eye = xp.eye(2, dtype=xp.complex128)
    return (momentum_matrix(p) + mass[..., None, None] * eye) / xp.sqrt(
        2 * mass * (p[..., 0] + mass))[..., None, None]


def representation(u, j):
    """Spin-j representation of an SU(2) lift, in ascending m order.

    Evaluate the normalized symmetric power of the fundamental matrix. This
    avoids Euler-angle branch choices and works for both integer and half spins.
    """
    n = twice(j)
    a, b, c, d = (u[..., r, s] for r, s in ((0, 0), (0, 1), (1, 0), (1, 1)))
    rows = []
    for p in range(n, -1, -1):
        row = []
        for q in range(n, -1, -1):
            v = xp.zeros_like(a)
            for k in range(max(0, p - q), min(p, n - q) + 1):
                v = v + (math.comb(n - q, k) * math.comb(q, p - k)
                         * a ** (n - q - k) * c ** k
                         * b ** (q - p + k) * d ** (p - k))
            row.append(v * math.sqrt(math.comb(n, q) / math.comb(n, p)))
        rows.append(xp.stack(row, -1))
    return xp.stack(rows, -2)
