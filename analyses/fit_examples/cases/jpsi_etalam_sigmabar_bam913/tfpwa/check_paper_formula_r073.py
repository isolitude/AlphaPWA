#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone paper-exact verification for BESIII BAM-00913
(J/psi -> eta Lambda Sigma0bar + c.c., Phys. Rev. D, DOI: 10.1103/njqp-5kg6)
against native GitHub `jiangyi15/tf-pwa@dev`.

Implements PRD Eqs. (1)-(4) and Memo Eqs. (2)-(3), (20) from scratch in pure
NumPy (float64/complex128) using SL(2,C) lifted Jacob-Wick frames, exact SU(2)
Wigner-D representations (J = 1/2, 1), Clebsch-Gordan coefficients, Blatt-Weisskopf
barrier factors B'_l(q, q0, d) at the paper's exact radius d = 0.73 fm
(d = 0.73 / 0.197321 = 3.6995555465459834 GeV^-1), and constant-width BW.

Run with persistent `.venv_tfpwa`:
    /home/nvidia/AlphaPWA/.venv_tfpwa/bin/python \
        analyses/fit_examples/cases/jpsi_etalam_sigmabar_bam913/tfpwa/check_paper_formula_r073.py
"""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np
import tensorflow as tf
import yaml

tf.keras.backend.set_floatx("float64")
from tf_pwa.config_loader import ConfigLoader  # noqa: E402

CASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HBAR_C = 0.197321
R_FM = 0.73
DECAY_D = R_FM / HBAR_C  # 3.6995555465459834 GeV^-1

M_JPSI = 3.096900
M_LAM = 1.115683
M_SIG = 1.192642
M_ETA = 0.547862

M_L1670, W_L1670 = 1.6688, 0.0527
M_L1810, W_L1810 = 1.8815, 0.0824

G_DIAG = np.array([-1.0, -1.0, -1.0, 1.0], dtype=np.float64)

# 4 nominal channels in config order: (name, m0, g0, l_top, s_top, l_dec, s_dec)
CHANNELS = [
    ("lam1670_l1s0", M_L1670, W_L1670, 1, 0.0, 0, 0.5),
    ("lam1670_l1s1", M_L1670, W_L1670, 1, 1.0, 0, 0.5),
    ("lam1810_l0s1", M_L1810, W_L1810, 0, 1.0, 1, 0.5),
    ("lam1810_l2s1", M_L1810, W_L1810, 2, 1.0, 1, 0.5),
]

# ------------------------------------------------------------------ pure NumPy Lorentz / SL(2,C) / SU(2)
SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SIGMA_Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
EYE2 = np.eye(2, dtype=np.complex128)
# Second daughter helicity orientation Rz(phi - pi) Ry(pi - theta) = Rz(phi) Ry(theta) Rx(pi)
RX_PI = np.array([[0.0, -1j], [-1j, 0.0]], dtype=np.complex128)


def mdot(a, b):
    return np.sum(a * b * G_DIAG, axis=-1)


def p_to_herm(p):
    """4-vector (x, y, z, E) -> 2x2 Hermitian matrix E*I + p.sigma."""
    x, y, z, e = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    out = np.empty(p.shape[:-1] + (2, 2), dtype=np.complex128)
    out[..., 0, 0] = e + z
    out[..., 0, 1] = x - 1j * y
    out[..., 1, 0] = x + 1j * y
    out[..., 1, 1] = e - z
    return out


def herm_to_p(h):
    """2x2 Hermitian matrix -> 4-vector (x, y, z, E)."""
    e = 0.5 * (h[..., 0, 0] + h[..., 1, 1]).real
    z = 0.5 * (h[..., 0, 0] - h[..., 1, 1]).real
    x = 0.5 * (h[..., 0, 1] + h[..., 1, 0]).real
    y = 0.5 * (1j * (h[..., 0, 1] - h[..., 1, 0])).real
    return np.stack([x, y, z, e], axis=-1)


def sl2c_inv(m):
    """Inverse of SL(2,C) matrix with det = 1."""
    out = np.empty_like(m)
    out[..., 0, 0] = m[..., 1, 1]
    out[..., 0, 1] = -m[..., 0, 1]
    out[..., 1, 0] = -m[..., 1, 0]
    out[..., 1, 1] = m[..., 0, 0]
    return out


def sl2c_transform(lam, p):
    """Apply SL(2,C) transformation lam to 4-vector p: H' = lam H lam^dagger."""
    h = p_to_herm(p)
    hp = np.einsum("...ij,...jk,...lk->...il", lam, h, lam.conj())
    return herm_to_p(hp)


def su2_rot(phi, theta):
    """U = exp(-i phi sigma_z / 2) exp(-i theta sigma_y / 2)."""
    ep = np.exp(-0.5j * phi)
    em = np.exp(+0.5j * phi)
    ct = np.cos(0.5 * theta)
    st = np.sin(0.5 * theta)
    out = np.empty(phi.shape + (2, 2), dtype=np.complex128)
    out[..., 0, 0] = ep * ct
    out[..., 0, 1] = -ep * st
    out[..., 1, 0] = em * st
    out[..., 1, 1] = em * ct
    return out


def canonical_boost(p):
    """Rotation-free SL(2,C) boost mapping (0, 0, 0, m) -> p = (px, py, pz, E)."""
    m = np.sqrt(np.maximum(mdot(p, p), 1e-30))
    e = p[..., 3]
    denom = np.sqrt(2.0 * m * (e + m))
    c0 = (e + m) / denom
    v = p[..., :3] / denom[..., None]
    out = np.empty(p.shape[:-1] + (2, 2), dtype=np.complex128)
    out[..., 0, 0] = c0 + v[..., 2]
    out[..., 0, 1] = v[..., 0] - 1j * v[..., 1]
    out[..., 1, 0] = v[..., 0] + 1j * v[..., 1]
    out[..., 1, 1] = c0 - v[..., 2]
    return out


def su2_rep(u, j):
    """Spin-j Wigner D-matrix D^j_{m, m'}(u) in ascending slot order [-j, ..., +j]."""
    if abs(j) < 1e-9:
        return np.ones(u.shape[:-2] + (1, 1), dtype=np.complex128)
    # Standard SU(2) convention in ascending m order [-j, ..., +j]:
    # |j, m> corresponds to u00^(j+m) u10^(j-m) / sqrt((j+m)!(j-m)!)
    two_j = int(round(2 * j))
    dim = two_j + 1
    a, b, c, d = u[..., 0, 0], u[..., 0, 1], u[..., 1, 0], u[..., 1, 1]
    out = np.zeros(u.shape[:-2] + (dim, dim), dtype=np.complex128)
    for im in range(dim):
        # m_val = -j + im => j+m = im, j-m = two_j - im
        jm_p = im
        jm_m = two_j - im
        for imp in range(dim):
            jmp_p = imp
            jmp_m = two_j - imp
            pref = math.sqrt(
                math.factorial(jm_p) * math.factorial(jm_m)
                * math.factorial(jmp_p) * math.factorial(jmp_m)
            )
            acc = np.zeros(u.shape[:-2], dtype=np.complex128)
            r_min = max(0, jm_p - jmp_m)
            r_max = min(jm_p, jmp_p)
            for r in range(r_min, r_max + 1):
                denom = (
                    math.factorial(r)
                    * math.factorial(jmp_p - r)
                    * math.factorial(jm_p - r)
                    * math.factorial(jmp_m - jm_p + r)
                )
                acc = acc + (pref / denom) * (a ** r) * (c ** (jmp_p - r)) * (b ** (jm_p - r)) * (d ** (jmp_m - jm_p + r))
            out[..., im, imp] = acc
    return out


def cg(j1, m1, j2, m2, j, m):
    """Exact Condon-Shortley Clebsch-Gordan coefficient <j1 m1; j2 m2 | j m>."""
    if abs((m1 + m2) - m) > 1e-9 or abs(m1) > j1 + 1e-9 or abs(m2) > j2 + 1e-9 or abs(m) > j + 1e-9:
        return 0.0
    if j < abs(j1 - j2) - 1e-9 or j > j1 + j2 + 1e-9:
        return 0.0
    i = lambda x: int(round(x))
    t1 = i(j1 + j2 - j)
    t2 = i(j1 - j2 + j)
    t3 = i(-j1 + j2 + j)
    t4 = i(j1 + j2 + j + 1)
    pref = math.sqrt(
        (2.0 * j + 1.0)
        * math.factorial(t1) * math.factorial(t2) * math.factorial(t3) / math.factorial(t4)
        * math.factorial(i(j1 + m1)) * math.factorial(i(j1 - m1))
        * math.factorial(i(j2 + m2)) * math.factorial(i(j2 - m2))
        * math.factorial(i(j + m)) * math.factorial(i(j - m))
    )
    k_min = max(0, i(j2 - j - m1), i(j1 + m2 - j))
    k_max = min(t1, i(j1 - m1), i(j2 + m2))
    s = 0.0
    for k in range(k_min, k_max + 1):
        denom = (
            math.factorial(k)
            * math.factorial(t1 - k)
            * math.factorial(i(j1 - m1) - k)
            * math.factorial(i(j2 + m2) - k)
            * math.factorial(i(j - j2 + m1) + k)
            * math.factorial(i(j - j1 - m2) + k)
        )
        s += ((-1.0) ** k) / denom
    return pref * s


def bprime_poly(l, z):
    if l == 0:
        return np.ones_like(z)
    if l == 1:
        return 1.0 + z
    if l == 2:
        return 9.0 + 3.0 * z + z * z
    raise ValueError(f"Unsupported l={l}")


def q2_two_body(sa, sb, sc):
    return np.maximum((sa - (np.sqrt(sb) + np.sqrt(sc)) ** 2) * (sa - (np.sqrt(sb) - np.sqrt(sc)) ** 2) / (4.0 * sa), 0.0)


def q02_nominal(m0, m1, m2):
    return (m0 - m1 - m2) * (m0 + m1 + m2) * (m0 - m1 + m2) * (m0 + m1 - m2) / (4.0 * m0 * m0)


def barrier_paper(l, q2, q02, d, no_q0=False):
    """PRD Eq. (2): q^l * B'_l(q, q0, d) when no_q0=False; q^l / sqrt(P_l(q^2 d^2)) when no_q0=True."""
    if l == 0:
        return np.ones_like(q2)
    den = bprime_poly(l, q2 * d * d)
    if no_q0:
        return (q2 ** (0.5 * l)) / np.sqrt(den)
    num = bprime_poly(l, q02 * d * d)
    return (q2 ** (0.5 * l)) * np.sqrt(num / den)


def bw_paper(s, m0, g0):
    """PRD Eq. (4) / Memo Eq. (20): 1 / (m0^2 - s - i m0 Gamma0)."""
    return 1.0 / ((m0 * m0 - s) - 1j * m0 * g0)


def ls_helicity_matrix(ja, jb, jc, l, s):
    """H_{lb, lc} = sqrt((2l+1)/(2ja+1)) <l 0; s d | ja d> <jb lb; jc -lc | s d>."""
    slots = lambda j: [-j + k for k in range(int(round(2 * j)) + 1)]
    lb_s, lc_s = slots(jb), slots(jc)
    h = np.zeros((len(lb_s), len(lc_s)), dtype=np.float64)
    fac = math.sqrt((2.0 * l + 1.0) / (2.0 * ja + 1.0))
    for ib, lb in enumerate(lb_s):
        for ic, lc in enumerate(lc_s):
            delta = lb - lc
            h[ib, ic] = fac * cg(l, 0, s, delta, ja, delta) * cg(jb, lb, jc, -lc, s, delta)
    return h


def paper_amplitudes(p_lam, p_sig, p_eta, no_q0=False, include_bw=True):
    """Compute PRD Eqs. (1)-(4) amplitudes in canonical_top_rest basis.

    Returns dict[name] -> complex128 array of shape (N, 3, 2, 2) with axes
    (event, m_Jpsi in [-1,0,+1], m_Lam in [-1/2,+1/2], m_Sig in [-1/2,+1/2]).
    """
    p_r = p_lam + p_eta
    p_tot = p_r + p_sig
    n = p_lam.shape[0]

    # Boost all momenta to J/psi rest frame via rotation-free inverse boost
    inv_top = sl2c_inv(canonical_boost(p_tot))
    q_r = sl2c_transform(inv_top, p_r)
    q_sig = sl2c_transform(inv_top, p_sig)
    q_lam = sl2c_transform(inv_top, p_lam)
    q_eta = sl2c_transform(inv_top, p_eta)

    # Top vertex: J/psi -> R(Lam*) + Sigmabar
    phi1 = np.arctan2(q_r[:, 1], q_r[:, 0])
    th1 = np.arctan2(np.sqrt(q_r[:, 0] ** 2 + q_r[:, 1] ** 2), q_r[:, 2])
    u1 = su2_rot(phi1, th1)
    d1 = su2_rep(u1, 1.0).conj()  # (N, 3, 3)

    # Lifted frames for R (daughter 0) and Sigmabar (daughter 1)
    r_local = sl2c_transform(u1.swapaxes(-1, -2).conj(), q_r)
    lift_r = u1 @ canonical_boost(r_local)

    u1_sig = u1 @ RX_PI
    sig_local = sl2c_transform(u1_sig.swapaxes(-1, -2).conj(), q_sig)
    lift_sig = u1_sig @ canonical_boost(sig_local)

    # Decay vertex: R -> Lam + Eta in R's lifted helicity rest frame
    inv_r = sl2c_inv(lift_r)
    lam_in_r = sl2c_transform(inv_r, q_lam)
    phi2 = np.arctan2(lam_in_r[:, 1], lam_in_r[:, 0])
    th2 = np.arctan2(np.sqrt(lam_in_r[:, 0] ** 2 + lam_in_r[:, 1] ** 2), lam_in_r[:, 2])
    u2 = su2_rot(phi2, th2)
    d2 = su2_rep(u2, 0.5).conj()  # (N, 2, 2)

    lam_local = sl2c_transform(u2.swapaxes(-1, -2).conj(), lam_in_r)
    lift_lam = lift_r @ u2 @ canonical_boost(lam_local)

    # External Wigner rotations to canonical_top_rest spin basis
    w_lam = sl2c_rep_align(q_lam, lift_lam, 0.5)
    w_sig = sl2c_rep_align(q_sig, lift_sig, 0.5)

    # Kinematics for barrier factors & propagators
    s_tot = mdot(q_r + q_sig, q_r + q_sig)
    s_r = mdot(q_r, q_r)
    s_sig = mdot(q_sig, q_sig)
    s_lam = mdot(q_lam, q_lam)
    s_eta = mdot(q_eta, q_eta)
    q2_top = q2_two_body(s_tot, s_r, s_sig)
    q2_dec = q2_two_body(s_r, s_lam, s_eta)

    # Map delta = lb - lc to column of D^1 (slots [-1, 0, +1])
    # lb in [-1/2, +1/2], lc in [-1/2, +1/2] -> delta in {-1, 0, +1} -> col = delta + 1
    d1_picked = np.zeros((n, 3, 2, 2), dtype=np.complex128)
    for ib, lb in enumerate((-0.5, 0.5)):
        for ic, lc in enumerate((-0.5, 0.5)):
            col = int(round((lb - lc) + 1.0))
            d1_picked[:, :, ib, ic] = d1[:, :, col]

    # For R(1/2) -> Lam(1/2) + Eta(0): delta = lam_Lam in {-1/2, +1/2} -> col = ib
    d2_picked = d2  # (N, 2, 2): axis 1 = lam_R, axis 2 = lam_Lam

    out = {}
    for name, m0, g0, l_top, s_top, l_dec, s_dec in CHANNELS:
        h_top = ls_helicity_matrix(1.0, 0.5, 0.5, l_top, s_top)  # (2, 2)
        h_dec = ls_helicity_matrix(0.5, 0.5, 0.0, l_dec, s_dec)[:, 0]  # (2,)
        q02_top = q02_nominal(M_JPSI, m0, M_SIG)
        q02_dec = q02_nominal(m0, M_LAM, M_ETA)
        b_top = barrier_paper(l_top, q2_top, q02_top, DECAY_D, no_q0=no_q0)
        b_dec = barrier_paper(l_dec, q2_dec, q02_dec, DECAY_D, no_q0=no_q0)

        a_top = d1_picked * (b_top[:, None, None, None] * h_top[None, None, :, :])
        a_dec = d2_picked * (b_dec[:, None, None] * h_dec[None, None, :])
        # Contract internal helicity lam_R: (e, m_top, lam_R, lam_sig) * (e, lam_R, lam_lam)
        amp_hel = np.einsum("earb,erc->eacb", a_top, a_dec)
        # Rotate external open spins to canonical_top_rest: W_lam[e, m_lam, lam_lam], W_sig[e, m_sig, lam_sig]
        amp_can = np.einsum("eacb,edc,efb->eadf", amp_hel, w_lam, w_sig)
        if include_bw:
            amp_can = amp_can * bw_paper(s_r, m0, g0)[:, None, None, None]
        out[name] = amp_can
    return out


def sl2c_rep_align(q, lifted, j):
    w = sl2c_inv(canonical_boost(q)) @ lifted
    return su2_rep(w, j)


# ------------------------------------------------------------------ exact float64 phase space generator
def make_exact_phsp(n, seed=91307):
    rng = np.random.default_rng(seed)

    def kallen(s, a, b):
        return (s - (a + b) ** 2) * (s - (a - b) ** 2)

    def boost(p, beta):
        b2 = np.sum(beta * beta, axis=-1, keepdims=True)
        g = 1.0 / np.sqrt(1.0 - b2)
        bp = np.sum(beta * p[..., :3], axis=-1, keepdims=True)
        e = g * (p[..., 3:4] + bp)
        v = p[..., :3] + ((g - 1.0) * bp / np.maximum(b2, 1e-30) + g * p[..., 3:4]) * beta
        return np.concatenate([v, e], axis=-1)

    def rand_dir(k):
        z = rng.uniform(-1.0, 1.0, k)
        ph = rng.uniform(0.0, 2.0 * np.pi, k)
        s = np.sqrt(1.0 - z * z)
        return np.stack([s * np.cos(ph), s * np.sin(ph), z], axis=-1)

    m_r = rng.uniform(M_LAM + M_ETA + 0.005, M_JPSI - M_SIG - 0.005, n)
    p1 = np.sqrt(kallen(M_JPSI * M_JPSI, m_r, M_SIG)) / (2.0 * M_JPSI)
    d1 = rand_dir(n)
    p_sig = np.concatenate([-p1[:, None] * d1, np.sqrt(p1 * p1 + M_SIG ** 2)[:, None]], axis=-1)
    p_r = np.concatenate([p1[:, None] * d1, np.sqrt(p1 * p1 + m_r ** 2)[:, None]], axis=-1)
    q = np.sqrt(kallen(m_r * m_r, M_LAM, M_ETA)) / (2.0 * m_r)
    d2 = rand_dir(n)
    beta = p_r[:, :3] / p_r[:, 3:4]
    p_lam = boost(np.concatenate([q[:, None] * d2, np.sqrt(q * q + M_LAM ** 2)[:, None]], axis=-1), beta)
    p_eta = boost(np.concatenate([-q[:, None] * d2, np.sqrt(q * q + M_ETA ** 2)[:, None]], axis=-1), beta)
    return p_lam, p_sig, p_eta


def write_dat(path, p_lam, p_sig, p_eta):
    arr = np.stack([p_lam[:, [3, 0, 1, 2]], p_sig[:, [3, 0, 1, 2]], p_eta[:, [3, 0, 1, 2]]], axis=1)
    with open(path, "w", encoding="utf-8") as fh:
        for ev in arr:
            for p in ev:
                fh.write(f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {p[3]:.17g}\n")


def rotate_3vec(p, rmat):
    out = p.copy()
    out[:, :3] = p[:, :3] @ rmat.T
    return out


def symmetry_checks(p_lam, p_sig, p_eta):
    print("\n=== [1] Physical Symmetry & Invariance Self-Checks ===")
    # 1a. Parity conservation on H_{lb, lc}: H_{-lb, -lc} = eta * H_{lb, lc}
    for name, _m0, _g0, l_top, s_top, l_dec, s_dec in CHANNELS:
        h_top = ls_helicity_matrix(1.0, 0.5, 0.5, l_top, s_top)
        p_r = -1 if "1670" in name else +1
        eta_top = (-1) * p_r * (-1) * ((-1) ** int(round(0.5 + 0.5 - 1.0)))
        par_res = float(np.max(np.abs(h_top[::-1, ::-1] - eta_top * h_top)))
        h_dec = ls_helicity_matrix(0.5, 0.5, 0.0, l_dec, s_dec)[:, 0]
        eta_dec = p_r * (+1) * (-1) * ((-1) ** int(round(0.5 + 0.0 - 0.5)))
        par_dec = float(np.max(np.abs(h_dec[::-1] - eta_dec * h_dec)))
        print(f"  Parity {name:14s}: top_res={par_res:.3e} (eta={eta_top:+d}), dec_res={par_dec:.3e} (eta={eta_dec:+d})")
        assert par_res < 1e-15 and par_dec < 1e-15

    # 1b. Full SO(3) rotation invariance of unpolarized intensity & R_z invariance of e+e- transverse intensity
    g_test = {
        "lam1670_l1s0": 0.42 - 0.31j,
        "lam1670_l1s1": -0.27 + 0.53j,
        "lam1810_l0s1": 0.61 + 0.19j,
        "lam1810_l2s1": -0.35 - 0.44j,
    }
    a0 = paper_amplitudes(p_lam[:100], p_sig[:100], p_eta[:100], no_q0=False, include_bw=True)
    tot0 = sum(g_test[k] * a0[k] for k in g_test)
    I_unpol_0 = np.sum(np.abs(tot0) ** 2, axis=(1, 2, 3))
    I_trans_0 = np.sum(np.abs(tot0[:, [0, 2]]) ** 2, axis=(1, 2, 3))

    # Arbitrary SO(3) rotation
    ang_x, ang_y, ang_z = 0.73, -1.12, 0.41
    rx = np.array([[1, 0, 0], [0, math.cos(ang_x), -math.sin(ang_x)], [0, math.sin(ang_x), math.cos(ang_x)]])
    ry = np.array([[math.cos(ang_y), 0, math.sin(ang_y)], [0, 1, 0], [-math.sin(ang_y), 0, math.cos(ang_y)]])
    rz = np.array([[math.cos(ang_z), -math.sin(ang_z), 0], [math.sin(ang_z), math.cos(ang_z), 0], [0, 0, 1]])
    r_so3 = rz @ ry @ rx
    a_so3 = paper_amplitudes(
        rotate_3vec(p_lam[:100], r_so3),
        rotate_3vec(p_sig[:100], r_so3),
        rotate_3vec(p_eta[:100], r_so3),
        no_q0=False, include_bw=True,
    )
    tot_so3 = sum(g_test[k] * a_so3[k] for k in g_test)
    I_unpol_rot = np.sum(np.abs(tot_so3) ** 2, axis=(1, 2, 3))
    rel_so3 = float(np.max(np.abs(I_unpol_rot - I_unpol_0) / I_unpol_0))

    # Azimuthal rotation R_z preserves e+e- transverse polarization (beam axis = z)
    a_rz = paper_amplitudes(
        rotate_3vec(p_lam[:100], rz),
        rotate_3vec(p_sig[:100], rz),
        rotate_3vec(p_eta[:100], rz),
        no_q0=False, include_bw=True,
    )
    tot_rz = sum(g_test[k] * a_rz[k] for k in g_test)
    I_trans_rz = np.sum(np.abs(tot_rz[:, [0, 2]]) ** 2, axis=(1, 2, 3))
    rel_rz = float(np.max(np.abs(I_trans_rz - I_trans_0) / I_trans_0))

    # Spatial inversion (parity transformation P: p -> (-p, E)) leaves unpolarized AND transverse intensities invariant
    p_inv = lambda p: np.concatenate([-p[:, :3], p[:, 3:4]], axis=-1)
    a_pinv = paper_amplitudes(p_inv(p_lam[:100]), p_inv(p_sig[:100]), p_inv(p_eta[:100]), no_q0=False, include_bw=True)
    tot_pinv = sum(g_test[k] * a_pinv[k] for k in g_test)
    I_trans_pinv = np.sum(np.abs(tot_pinv[:, [0, 2]]) ** 2, axis=(1, 2, 3))
    rel_pinv = float(np.max(np.abs(I_trans_pinv - I_trans_0) / I_trans_0))

    # Verify e+e- transverse polarization genuinely differs from unpolarized average
    pol_diff = float(np.max(np.abs(I_unpol_0 / 3.0 - I_trans_0 / 2.0) / (I_trans_0 / 2.0)))

    print(f"  SO(3) rotation invariance (unpolarized I)  : max|dI/I| = {rel_so3:.3e}")
    print(f"  R_z azimuthal invariance (e+e- trans I)    : max|dI/I| = {rel_rz:.3e}")
    print(f"  Parity inversion invariance (e+e- trans I) : max|dI/I| = {rel_pinv:.3e}")
    print(f"  Transverse vs unpolarized intensity diff   : max|dI/I| = {pol_diff:.3e}")
    assert rel_so3 < 1e-13 and rel_rz < 1e-13 and rel_pinv < 1e-13 and pol_diff > 1e-2

    # 1c. Exact constant ratio between paper Eq. (2) (no_q0=False) and AlphaPWA cache (no_q0=True) at fixed masses
    a_noq0 = paper_amplitudes(p_lam[:100], p_sig[:100], p_eta[:100], no_q0=True, include_bw=True)
    for name, m0, _g0, l_top, _s_top, l_dec, _s_dec in CHANNELS:
        q02_top = q02_nominal(M_JPSI, m0, M_SIG)
        q02_dec = q02_nominal(m0, M_LAM, M_ETA)
        expected_ratio = math.sqrt(
            float(bprime_poly(l_top, np.array(q02_top * DECAY_D * DECAY_D)))
            * float(bprime_poly(l_dec, np.array(q02_dec * DECAY_D * DECAY_D)))
        )
        rel_ratio = float(np.max(np.abs(a0[name] - expected_ratio * a_noq0[name])) / np.max(np.abs(a0[name])))
        print(f"  no_q0 scaling {name:14s}: expected={expected_ratio:.10f}, rel_res={rel_ratio:.3e}")
        assert rel_ratio < 1e-14


def run_tfpwa_check(label, cfg_filename, no_q0, p_lam_d, p_sig_d, p_eta_d, p_lam_m, p_sig_m, p_eta_m, amp_tol, nll_tol):
    n_data, n_mc = len(p_lam_d), len(p_lam_m)
    p_tot_d = p_lam_d + p_sig_d + p_eta_d
    m_dev = float(np.max(np.abs(np.sqrt(mdot(p_tot_d, p_tot_d)) - M_JPSI)))
    print(f"\n=== [{label}] cfg={cfg_filename} N_data={n_data}, N_mc={n_mc}, max|m_Jpsi - 3.0969|={m_dev:.3e} ===")

    with open(os.path.join(CASE_DIR, "tfpwa", cfg_filename), "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    keys = [c[0] for c in CHANNELS]
    with tempfile.TemporaryDirectory() as td:
        dat_p, mc_p = os.path.join(td, "data.dat"), os.path.join(td, "mc.dat")
        write_dat(dat_p, p_lam_d, p_sig_d, p_eta_d)
        write_dat(mc_p, p_lam_m, p_sig_m, p_eta_m)
        cfg["data"]["data"], cfg["data"]["phsp"] = [dat_p], [mc_p]
        cfg["data"]["nevt"] = n_data
        cfg_p = os.path.join(td, cfg_filename)
        with open(cfg_p, "w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

        cl = ConfigLoader(cfg_p)
        amp = cl.get_amplitude()
        dg = amp.decay_group
        for ch in dg.chains:
            for dec in ch:
                assert dec.add_covariant_term is False
                assert abs(float(dec.d) - DECAY_D) < 1e-12, f"dec.d={dec.d} != {DECAY_D}"
                assert bool(dec.no_q0) is bool(no_q0)
        assert len(amp.trainable_variables) == 10, f"expected 10 trainable vars, got {len(amp.trainable_variables)}"

        for k, v in amp.vm.variables.items():
            if k.endswith("_0r"):
                v.assign(1.0)
            elif k.endswith("_0i"):
                v.assign(0.0)
        tf_data, tf_mc = cl.get_data("data")[0], cl.get_data("phsp")[0]

        p_d = paper_amplitudes(p_lam_d, p_sig_d, p_eta_d, no_q0=no_q0, include_bw=True)
        p_m = paper_amplitudes(p_lam_m, p_sig_m, p_eta_m, no_q0=no_q0, include_bw=True)

        c_map, tf_d_ch, tf_m_ch = {}, {}, {}
        for i, k in enumerate(keys):
            dg.set_used_chains([i])
            # tf-pwa spins=[-1, 1] -> (N, 2, 2, 2) -> flatten to (N, 8)
            a_tf_d = np.asarray(dg.get_amp3(tf_data)).reshape(n_data, 8)
            a_tf_m = np.asarray(dg.get_amp3(tf_mc)).reshape(n_mc, 8)
            a_p_d = p_d[k][:, [0, 2]].reshape(n_data, 8)
            a_p_m = p_m[k][:, [0, 2]].reshape(n_mc, 8)
            tf_d_ch[k], tf_m_ch[k] = a_tf_d, a_tf_m
            c = np.vdot(a_tf_d, a_p_d) / np.vdot(a_tf_d, a_tf_d)
            c_map[k] = c
            rel_d = float(np.max(np.abs(a_p_d - c * a_tf_d)) / np.max(np.abs(a_p_d)))
            rel_m = float(np.max(np.abs(a_p_m - c * a_tf_m)) / np.max(np.abs(a_p_m)))
            print(f"  {k:14s}  c = {c.real:+.12f}{c.imag:+.12f}j  rel_d={rel_d:.3e}  rel_m={rel_m:.3e}")
            assert max(rel_d, rel_m) < amp_tol
        dg.set_used_chains(list(range(len(keys))))

        g_ch = {
            "lam1670_l1s0": 0.42 - 0.31j,
            "lam1670_l1s1": -0.27 + 0.53j,
            "lam1810_l0s1": 0.61 + 0.19j,
            "lam1810_l2s1": -0.35 - 0.44j,
        }
        I_p_d = np.sum(np.abs(sum(g_ch[k] * p_d[k][:, [0, 2]].reshape(n_data, 8) for k in keys)) ** 2, axis=-1)
        I_p_m = np.sum(np.abs(sum(g_ch[k] * p_m[k][:, [0, 2]].reshape(n_mc, 8) for k in keys)) ** 2, axis=-1)
        I_tf_d = np.sum(np.abs(sum(g_ch[k] * c_map[k] * tf_d_ch[k] for k in keys)) ** 2, axis=-1)
        I_tf_m = np.sum(np.abs(sum(g_ch[k] * c_map[k] * tf_m_ch[k] for k in keys)) ** 2, axis=-1)
        rel_id = float(np.max(np.abs(I_p_d - I_tf_d) / I_p_d))
        rel_im = float(np.max(np.abs(I_p_m - I_tf_m) / I_p_m))
        L_p = float(-np.sum(np.log(I_p_d)) + n_data * np.log(np.mean(I_p_m)))
        L_tf = float(-np.sum(np.log(I_tf_d)) + n_data * np.log(np.mean(I_tf_m)))
        print(f"  Coherent intensity: data max|dI/I|={rel_id:.3e}, mc max|dI/I|={rel_im:.3e}")
        print(f"  L_paper={L_p:.12f}, L_tfpwa={L_tf:.12f}, |dL|={abs(L_p - L_tf):.3e}")
        assert rel_id < 10.0 * amp_tol and rel_im < 10.0 * amp_tol and abs(L_p - L_tf) < nll_tol

        # End-to-end native amp(tf_data) with full constrains active
        I_native = np.asarray(amp(tf_data))
        I_manual = np.sum(np.abs(sum(tf_d_ch[k] for k in keys)) ** 2, axis=-1)
        rel_nat = float(np.max(np.abs(I_native - I_manual) / np.maximum(I_manual, 1e-300)))
        print(f"  ConfigLoader native amp(tf_data) vs manual sum: max|dI/I|={rel_nat:.3e}")
        assert rel_nat < 1e-13


def main():
    print(f"=== Standalone Paper Formula Verification vs NATIVE tf-pwa@dev ===")
    print(f"    BESIII BAM-00913: J/psi -> eta Lambda Sigma0bar + c.c.")
    print(f"    R_paper = {R_FM} fm, hbar*c = {HBAR_C}, decay_d = {DECAY_D:.15f} GeV^-1")

    p_lam_d, p_sig_d, p_eta_d = make_exact_phsp(500, seed=91301)
    p_lam_m, p_sig_m, p_eta_m = make_exact_phsp(500, seed=91302)
    symmetry_checks(p_lam_d, p_sig_d, p_eta_d)

    # Exact float64 phsp check (both paper-literal config_paper_r073.yml and no_q0 config.yml)
    run_tfpwa_check(
        "exact float64 phsp (paper literal q^l B'_l(q,q0,d))",
        "config_paper_r073.yml", False,
        p_lam_d, p_sig_d, p_eta_d, p_lam_m, p_sig_m, p_eta_m,
        amp_tol=1e-12, nll_tol=1e-10,
    )
    run_tfpwa_check(
        "exact float64 phsp (no_q0 cache-matched)",
        "config.yml", True,
        p_lam_d, p_sig_d, p_eta_d, p_lam_m, p_sig_m, p_eta_m,
        amp_tol=1e-12, nll_tol=1e-10,
    )

    mom_path = os.path.join(CASE_DIR, "data", "momenta.npz")
    if os.path.exists(mom_path):
        d = np.load(mom_path)
        n_data, n_mc = 2000, 2000
        n_tot = d["Lam"].shape[0]
        sl_d, sl_m = slice(0, n_data), slice(n_tot - n_mc, n_tot)
        run_tfpwa_check(
            "data/momenta.npz (tf-pwa phsp, paper literal)",
            "config_paper_r073.yml", False,
            d["Lam"][sl_d], d["Sigmabar"][sl_d], d["Eta"][sl_d],
            d["Lam"][sl_m], d["Sigmabar"][sl_m], d["Eta"][sl_m],
            amp_tol=1e-7, nll_tol=5e-6,
        )
        run_tfpwa_check(
            "data/momenta.npz (tf-pwa phsp, no_q0 cache-matched)",
            "config.yml", True,
            d["Lam"][sl_d], d["Sigmabar"][sl_d], d["Eta"][sl_d],
            d["Lam"][sl_m], d["Sigmabar"][sl_m], d["Eta"][sl_m],
            amp_tol=1e-7, nll_tol=5e-6,
        )
    else:
        print("\n[info] data/momenta.npz not yet built; run again after Stage 3 case build.")

    print("\nPASS: Standalone paper formula (R = 0.73 fm) verified against NATIVE tf-pwa@dev!")


if __name__ == "__main__":
    main()
