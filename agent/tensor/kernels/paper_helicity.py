"""PRL 131.031901 direct helicity-formula primitives; dual NumPy/JAX backend, E-first.

Implements Eqs. (1)–(3) and (8)–(10) of PRL 131.031901 supplementary material A,
with the three documented Ref. [2] (Mikhasenko et al., PRD 101, 034033) corrections:
  1. Common decay-plane normal y_psi = y_Lambda = unit(p_pbar x p_Lambda);
  2. Bra-alignment Wigner transpose d^j_{lambda, lambda'}(+-zeta);
  3. K* chain SU(2) 2*pi fermion sign (-1)^(2 j_pbar) = -1.

All operations use `_backend.xp` without in-place array mutation so emitted
scripts run on both NumPy and JAX (including `jax.jit`).
"""
from __future__ import annotations

import math

import numpy as onp

try:
    from . import _backend as _B
    from . import omega as _RT
except ImportError:
    import _backend as _B
    import runtime as _RT

xp = _B.xp

INPUT_KEYS = ("mup", "mum", "p", "pim", "pbar")
HALF = (-0.5, 0.5)
VECTOR = (-1.0, 0.0, 1.0)
DELTA_MU = (-1.0, 1.0)

_BARRIER_POLYS = (
    (1.0,),
    (1.0, 1.0),
    (1.0, 3.0, 9.0),
    (1.0, 6.0, 45.0, 225.0),
    (1.0, 10.0, 135.0, 1575.0, 11025.0),
)


def _is_concrete(arr):
    return isinstance(arr, onp.ndarray)


def _polyval(coeffs, z):
    out = xp.zeros_like(z)
    for c in coeffs:
        out = out * z + c
    return out


def mass(p):
    """Invariant mass for timelike E-first momenta."""
    squared = p[..., 0] ** 2 - xp.sum(p[..., 1:] ** 2, axis=-1)
    if _is_concrete(squared) and onp.any(squared <= 0):
        raise ValueError("paper frames require timelike particle momenta")
    return xp.sqrt(xp.maximum(squared, 0.0))


def rest(parent, p):
    """Rotation-free boost of p into the rest frame of parent."""
    m = mass(parent)
    beta = parent[:, 1:] / parent[:, :1]
    gamma = parent[:, 0] / m
    # (gamma - 1) / beta^2 = gamma^2 / (gamma + 1), regular at beta = 0.
    coefficient = gamma * gamma / (gamma + 1.0)
    bp = xp.sum(beta * p[:, 1:], axis=-1)
    e_new = gamma * (p[:, 0] - bp)
    v_new = p[:, 1:] + (coefficient * bp - gamma * p[:, 0])[:, None] * beta
    return xp.concatenate((e_new[:, None], v_new), axis=-1)


def unit(vector, label):
    length = xp.sqrt(xp.sum(vector * vector, axis=-1))
    if _is_concrete(length) and onp.any(length <= 1e-13):
        raise ValueError(f"undefined paper angle: {label} has zero direction")
    return vector / length[:, None]


def angle(a, b):
    """Unsigned angle in [0, pi]; Eq. (1) supplies the rotation signs."""
    a, b = unit(a, "first vector"), unit(b, "second vector")
    cross = xp.cross(a, b)
    sin_t = xp.sqrt(xp.sum(cross * cross, axis=-1))
    cos_t = xp.clip(xp.sum(a * b, axis=-1), -1.0, 1.0)
    return xp.arctan2(sin_t, cos_t)


def small_d(j, m, n, theta):
    """d^j_{m,n}(theta), ascending spin labels, explicit factorial sum."""
    theta = xp.asarray(theta, dtype=xp.float64)
    if abs(m) > j or abs(n) > j:
        return xp.zeros_like(theta)
    f = lambda x: math.factorial(int(round(x)))
    prefactor = math.sqrt(f(j + m) * f(j - m) * f(j + n) * f(j - n))
    c = xp.cos(theta / 2.0)
    s = xp.sin(theta / 2.0)
    out = xp.zeros_like(theta)
    for k in range(int(round(max(0, n - m))), int(round(min(j - m, j + n))) + 1):
        sign = (-1) ** int(round(k + m - n))
        denominator = f(j - m - k) * f(j + n - k) * f(k + m - n) * f(k)
        out = out + (sign * prefactor / denominator
                     * (c ** int(round(2 * j - 2 * k - m + n)))
                     * (s ** int(round(2 * k + m - n))))
    return out


def ls_helicity(ja, jb, jc, l, s, lb, lc):
    """Eq. (8), with one LS coefficient set to one."""
    return (math.sqrt((2 * l + 1) / (2 * ja + 1))
            * _RT.cg(jb, lb, jc, -lc, s, lb - lc)
            * _RT.cg(l, 0, s, lb - lc, ja, lb - lc))


def phase(j, helicity):
    return (-1) ** int(round(j - helicity))


def barrier(l, momentum, radius, reference=None):
    """Eq. (9) barrier; absent q0 removes a fixed LS-dependent constant.

    ``reference`` is the positive fixed momentum q0 in GeV, not an event mass.
    """
    if not math.isfinite(float(radius)) or float(radius) <= 0:
        raise ValueError("barrier radius must be positive and finite")
    coeffs = _BARRIER_POLYS[int(l)]
    z = (momentum * radius) ** 2
    value = (momentum ** int(l)) / xp.sqrt(_polyval(coeffs, z))
    if reference is not None:
        ref = float(reference)
        if not math.isfinite(ref) or ref <= 0:
            raise ValueError("barrier reference momentum must be positive and finite")
        p0 = 0.0
        z0 = (ref * float(radius)) ** 2
        for c in coeffs:
            p0 = p0 * z0 + c
        value = value * (math.sqrt(p0) / (ref ** int(l)))
    return value


class Geometry:
    """Reconstruct the Eq. (3) axes and Eq. (1) angles from five-body momenta."""

    def __init__(self, momenta):
        mom = xp.asarray(momenta, dtype=xp.float64)
        if mom.ndim != 3 or mom.shape[1:] != (5, 4):
            raise ValueError("momenta must be finite (event,5,4), ordered mup,mum,p,pim,pbar")
        if mom.shape[0] == 0:
            raise ValueError("at least one event is required")
        if _is_concrete(mom):
            if not onp.isfinite(mom).all():
                raise ValueError("momenta must be finite (event,5,4), ordered mup,mum,p,pim,pbar")
            if onp.any(mom[..., 0] <= 0):
                raise ValueError("particle energies must be positive")
        total = xp.sum(mom, axis=1)
        self.p = {name: rest(total, mom[:, i]) for i, name in enumerate(INPUT_KEYS)}
        self.p["psi"] = self.p["mup"] + self.p["mum"]
        self.p["Lambda"] = self.p["p"] + self.p["pim"]
        zero3 = xp.zeros((mom.shape[0], 3), dtype=xp.float64)
        self.p["B"] = xp.concatenate((mass(total)[:, None], zero3), axis=-1)
        for name in ("psi", "Lambda", "pbar"):
            mass(self.p[name])
        self.analysers = self._analysers()

    @classmethod
    def from_particles(cls, mup, mum, p, pim, pbar):
        return cls(xp.stack((mup, mum, p, pim, pbar), axis=1))

    def zeta(self, particle, other):
        """zeta^particle_{B,other}, evaluated in the particle rest frame."""
        p = self.p
        return angle(rest(p[particle], p["B"])[:, 1:],
                     rest(p[particle], p[other])[:, 1:])

    def resonance(self, first, second, spectator):
        """Helicity angle and production/decay momenta for B -> R spectator."""
        p = self.p
        resonance = p[first] + p[second]
        daughter = rest(resonance, p[first])[:, 1:]
        recoil = rest(resonance, p[spectator])[:, 1:]
        p_res = xp.sqrt(xp.sum(resonance[:, 1:] ** 2, axis=-1))
        q_dec = xp.sqrt(xp.sum(daughter ** 2, axis=-1))
        return angle(daughter, -recoil), p_res, q_dec

    def _decay_angles(self, particle, daughter):
        """Eq. (3) axes using a single common decay-plane normal."""
        p = self.p
        z = unit(p[particle][:, 1:], particle)
        y = unit(xp.cross(p["pbar"][:, 1:], p["Lambda"][:, 1:]), "decay-plane normal")
        x = xp.cross(y, z)
        direction = unit(rest(p[particle], p[daughter])[:, 1:], daughter)
        vx, vy, vz = (xp.sum(direction * axis, axis=-1) for axis in (x, y, z))
        return xp.arctan2(vy, vx), xp.arctan2(xp.sqrt(vx * vx + vy * vy), vz)

    def _analysers(self):
        """Eq. (2), explicitly using the mu-minus direction."""
        phi, theta = self._decay_angles("psi", "mum")
        psi = xp.stack(
            [xp.stack([xp.exp(1j * m * phi) * small_d(1, m, d, theta)
                       for d in DELTA_MU], axis=-1)
             for m in VECTOR],
            axis=1,
        )
        phi, theta = self._decay_angles("Lambda", "p")
        lam = xp.stack(
            [xp.stack([xp.exp(1j * m * phi) * small_d(0.5, m, h, theta)
                       for h in HALF], axis=-1)
             for m in HALF],
            axis=1,
        )
        return psi, lam


def finish(production, geometry, alpha=0.758, phi=-math.radians(6.5)):
    """Eq. (2) per wave, retaining pbar,p,Delta_mu axes; no external spin sum.

    Supports both single-wave `(N, 3, 2, 2) -> (N, 2, 2, 2)` and multi-wave
    `(W, N, 3, 2, 2) -> (W, N, 2, 2, 2)` arrays.
    """
    if not math.isfinite(float(alpha)) or abs(float(alpha)) > 1 or not math.isfinite(float(phi)):
        raise ValueError("hyperon alpha must be in [-1,1] and phi must be finite")
    h = xp.asarray([math.sqrt((1.0 - alpha) / 2.0) * complex(math.cos(-phi), math.sin(-phi)),
                    math.sqrt((1.0 + alpha) / 2.0) + 0j], dtype=xp.complex128)
    psi, lam = geometry.analysers
    if production.ndim == 4:
        return _B.einsum("eabc,ead,ebh,h->echd", production, psi, lam, h)
    return _B.einsum("weabc,ead,ebh,h->wechd", production, psi, lam, h)


def kstar_wave(mup, mum, p, pim, pbar, *, l, s, ell, spin,
               radius=3.0, q0=None, alpha=0.758, phi=-math.radians(6.5)):
    """Single K*-type wave: B -> NR(Lambda pbar) psi, NR -> Lambda pbar.

    Returns `(N, 2, 2, 2)` complex128 with axes `(event, pbar, p, delta_mu)`.
    """
    g = Geometry.from_particles(mup, mum, p, pim, pbar)
    theta, p_mom, q_mom = g.resonance("Lambda", "pbar", "psi")
    z_lam, z_pb = g.zeta("Lambda", "pbar"), g.zeta("pbar", "Lambda")
    refs = (None, None) if q0 is None else q0
    radial = barrier(l, p_mom, radius, refs[0]) * barrier(ell, q_mom, radius, refs[1])
    zero = xp.zeros_like(theta, dtype=xp.complex128)

    d_res = {(hp, hlp - hbp): small_d(1, hp, hlp - hbp, theta)
             for hp in VECTOR for hlp in HALF for hbp in HALF}
    d_lam = {(hl, hlp): small_d(0.5, hl, hlp, z_lam) for hl in HALF for hlp in HALF}
    d_pb = {(hb, hbp): small_d(0.5, hb, hbp, -z_pb) for hb in HALF for hbp in HALF}

    a_rows = []
    for hp in VECTOR:
        prod_c = ls_helicity(0, 1, 1, l, s, hp, hp)
        b_rows = []
        for hl in HALF:
            c_rows = []
            for hb in HALF:
                acc = zero
                for hlp in HALF:
                    for hbp in HALF:
                        coeff = (prod_c * ls_helicity(1, 0.5, 0.5, ell, spin, hlp, hbp)
                                 * phase(1, hp) * phase(0.5, hbp))
                        if coeff != 0.0:
                            acc = acc + coeff * d_res[(hp, hlp - hbp)] * d_lam[(hl, hlp)] * d_pb[(hb, hbp)]
                c_rows.append(acc)
            b_rows.append(xp.stack(c_rows, axis=-1))
        a_rows.append(xp.stack(b_rows, axis=-2))
    prod = xp.stack(a_rows, axis=-3)
    # Ref. [2] SU(2) 2*pi rotation sign (-1)^(2*j_pbar) = -1 for K* -> Lambda pbar.
    prod = prod * (-math.sqrt(3.0 / (4.0 * math.pi)) * radial)[:, None, None, None]
    return finish(prod, g, alpha=alpha, phi=phi)


def pn_wave(mup, mum, p, pim, pbar, *, l, s, ell, spin,
            radius=3.0, q0=None, alpha=0.758, phi=-math.radians(6.5)):
    """Single Pn-type wave: B -> NR(psi pbar) Lambda, NR -> pbar psi.

    Returns `(N, 2, 2, 2)` complex128 with axes `(event, pbar, p, delta_mu)`.
    """
    g = Geometry.from_particles(mup, mum, p, pim, pbar)
    theta, p_mom, q_mom = g.resonance("pbar", "psi", "Lambda")
    z_psi, z_pb = g.zeta("psi", "pbar"), g.zeta("pbar", "psi")
    refs = (None, None) if q0 is None else q0
    radial = barrier(l, p_mom, radius, refs[0]) * barrier(ell, q_mom, radius, refs[1])
    zero = xp.zeros_like(theta, dtype=xp.complex128)

    d_res = {(hl, hbp - hpp): small_d(0.5, hl, hbp - hpp, theta)
             for hl in HALF for hbp in HALF for hpp in VECTOR}
    d_psi = {(hp, hpp): small_d(1, hp, hpp, -z_psi) for hp in VECTOR for hpp in VECTOR}
    d_pb = {(hb, hbp): small_d(0.5, hb, hbp, z_pb) for hb in HALF for hbp in HALF}

    a_rows = []
    for hp in VECTOR:
        b_rows = []
        for hl in HALF:
            prod_c = ls_helicity(0, 0.5, 0.5, l, s, hl, hl)
            c_rows = []
            for hb in HALF:
                acc = zero
                for hpp in VECTOR:
                    for hbp in HALF:
                        coeff = (prod_c * ls_helicity(0.5, 0.5, 1, ell, spin, hbp, hpp)
                                 * phase(0.5, hl) * phase(1, hpp))
                        if coeff != 0.0:
                            acc = acc + coeff * d_res[(hl, hbp - hpp)] * d_psi[(hp, hpp)] * d_pb[(hb, hbp)]
                c_rows.append(acc)
            b_rows.append(xp.stack(c_rows, axis=-1))
        a_rows.append(xp.stack(b_rows, axis=-2))
    prod = xp.stack(a_rows, axis=-3)
    prod = prod * (math.sqrt(2.0 / (4.0 * math.pi)) * radial)[:, None, None, None]
    return finish(prod, g, alpha=alpha, phi=phi)


def pcs_wave(mup, mum, p, pim, pbar, *, l, s, ell, spin,
             radius=3.0, q0=None, alpha=0.758, phi=-math.radians(6.5)):
    """Single Pcs-type wave: B -> Pcs pbar, Pcs -> psi Lambda.

    Returns `(N, 2, 2, 2)` complex128 with axes `(event, pbar, p, delta_mu)`.
    """
    g = Geometry.from_particles(mup, mum, p, pim, pbar)
    theta, p_mom, q_mom = g.resonance("psi", "Lambda", "pbar")
    z_psi, z_lam = g.zeta("psi", "Lambda"), g.zeta("Lambda", "psi")
    refs = (None, None) if q0 is None else q0
    radial = barrier(l, p_mom, radius, refs[0]) * barrier(ell, q_mom, radius, refs[1])
    zero = xp.zeros_like(theta, dtype=xp.complex128)

    d_res = {(hb, hpp - hlp): small_d(0.5, hb, hpp - hlp, theta)
             for hb in HALF for hpp in VECTOR for hlp in HALF}
    d_psi = {(hp, hpp): small_d(1, hp, hpp, z_psi) for hp in VECTOR for hpp in VECTOR}
    d_lam = {(hl, hlp): small_d(0.5, hl, hlp, -z_lam) for hl in HALF for hlp in HALF}

    a_rows = []
    for hp in VECTOR:
        b_rows = []
        for hl in HALF:
            c_rows = []
            for hb in HALF:
                prod_c = ls_helicity(0, 0.5, 0.5, l, s, hb, hb)
                acc = zero
                for hpp in VECTOR:
                    for hlp in HALF:
                        coeff = (prod_c * ls_helicity(0.5, 1, 0.5, ell, spin, hpp, hlp)
                                 * phase(0.5, hb) * phase(0.5, hlp))
                        if coeff != 0.0:
                            acc = acc + coeff * d_res[(hb, hpp - hlp)] * d_psi[(hp, hpp)] * d_lam[(hl, hlp)]
                c_rows.append(acc)
            b_rows.append(xp.stack(c_rows, axis=-1))
        a_rows.append(xp.stack(b_rows, axis=-2))
    prod = xp.stack(a_rows, axis=-3)
    prod = prod * (math.sqrt(2.0 / (4.0 * math.pi)) * radial)[:, None, None, None]
    return finish(prod, g, alpha=alpha, phi=phi)
