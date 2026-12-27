#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone paper-exact verification for BESIII BAM-00670 (PRL 134, 191901 (2025))
psi(3686) -> phi eta eta' (phi -> K+ K-) against native `tf-pwa@dev`.

Directly implements the Zou-Bugg covariant tensor formalism (Ref. [45] of PRL)
and Memo Sec. 6.1 Eqs. (4)-(5), (11)-(12) at the paper's exact Blatt-Weisskopf
barrier radius Q0 = sqrt(0.22/3) GeV/c (R_paper = 0.197321/Q0 ~= 0.7287 fm,
decay_d = sqrt(3/0.22) = 3.692744729379982 GeV^-1).

Run with tf-pwa venv:
    /home/nvidia/AlphaPWA/.venv_tfpwa/bin/python analyses/fit_examples/cases/psi_phietaetap_bam670/tfpwa/check_paper_formula_r073.py
"""
from __future__ import annotations

from itertools import permutations
import os
import tempfile

import numpy as np
import tensorflow as tf
import yaml

tf.keras.backend.set_floatx("float64")
from tf_pwa.config_loader import ConfigLoader  # noqa: E402

CASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HBAR_C = 0.197321
Q0 = np.sqrt(0.22 / 3.0)               # 0.270801280154532 GeV/c (Memo Sec. 6.1)
R_FM = HBAR_C / Q0                      # 0.7286560825343016 fm
DECAY_D = 1.0 / Q0                      # 3.692744729379982 GeV^-1

M_PSI = 3.68610
M_KP = 0.493677
M_KM = 0.493677
M_ETA = 0.547862
M_ETAP = 0.95778
M_PHI = 1.019461
G_PHI = 0.004249

G_DIAG = np.array([-1.0, -1.0, -1.0, 1.0])
EPS_A = np.array([
    [1.0 / np.sqrt(2.0), -1j / np.sqrt(2.0), 0.0],
    [0.0, 0.0, 1.0],
    [-1.0 / np.sqrt(2.0), -1j / np.sqrt(2.0), 0.0],
], dtype=np.complex128)

KEYS = [
    "phi2170_etap",
    "x2300_etap_SS", "x2300_etap_SD", "x2300_etap_DS", "x2300_etap_DD",
    "phi2170_eta",
    "h1_1900_eta_SS", "h1_1900_eta_SD", "h1_1900_eta_DS", "h1_1900_eta_DD",
    "x2300_eta_SS", "x2300_eta_SD", "x2300_eta_DS", "x2300_eta_DD",
    "f0_nr_S", "f0_nr_D",
]


def _levi_civita_cov_and_con():
    eps_cov = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for p in permutations(range(4)):
        inv = sum(p[i] > p[j] for i in range(4) for j in range(i + 1, 4))
        eps_cov[p] = -1.0 if inv % 2 else 1.0
    eps_con = (eps_cov * G_DIAG[:, None, None, None] * G_DIAG[None, :, None, None]
               * G_DIAG[None, None, :, None] * G_DIAG[None, None, None, :])
    eps_mu = eps_cov * G_DIAG[:, None, None, None]
    return eps_mu, eps_con


EPS_MU, EPS_CON = _levi_civita_cov_and_con()


def mdot(a, b):
    return np.sum(a * b * G_DIAG, axis=-1)


def g_tilde_con(a):
    s = mdot(a, a)
    g = np.diag(G_DIAG)[None, :, :]
    return g - np.einsum("ei,ej->eij", a, a) / s[:, None, None]


def g_tilde_cov(a):
    return g_tilde_con(a) * G_DIAG[None, :, None] * G_DIAG[None, None, :]


def qabc_sq(a, b, c):
    sa, sb, sc = mdot(a, a), mdot(b, b), mdot(c, c)
    return (sa + sb - sc) ** 2 / (4.0 * sa) - sb


def b1(a, b, c):
    return np.sqrt(2.0 / (qabc_sq(a, b, c) + Q0 ** 2))


def b2(a, b, c):
    q2 = qabc_sq(a, b, c)
    return np.sqrt(13.0 / (q2 ** 2 + 3.0 * q2 * Q0 ** 2 + 9.0 * Q0 ** 4))


def t1_cov(a, b, c):
    gt = g_tilde_cov(a)
    return np.einsum("eij,ej->ei", gt, b - c) * b1(a, b, c)[:, None]


def t2_cov(a, b, c):
    gt = g_tilde_cov(a)
    tr = np.einsum("eij,ej->ei", gt, b - c)
    tr2 = mdot(tr, tr)
    return (np.einsum("ei,ej->eij", tr, tr) - (1.0 / 3.0) * tr2[:, None, None] * gt) * b2(a, b, c)[:, None, None]


def bw_const(s, m0, g0):
    return 1.0 / ((m0 * m0 - s) - 1j * m0 * g0)


def bw_running_s2(s, s_phi, m0, g0, l, m1_ref, m2):
    m_phi_ev = np.sqrt(s_phi)
    q2 = np.maximum((s - (m_phi_ev + m2) ** 2) * (s - (m_phi_ev - m2) ** 2) / (4.0 * s), 0.0)
    q02 = (m0 * m0 - (m1_ref + m2) ** 2) * (m0 * m0 - (m1_ref - m2) ** 2) / (4.0 * m0 * m0)
    gam_s = g0 * (m0 * m0 / s) * np.sqrt(q2 / q02) ** (2 * l + 1)
    return 1.0 / ((m0 * m0 - s) - 1j * np.sqrt(s) * gam_s)


def paper_tensors_4vec(p_psi, p_kp, p_km, p_eta, p_etap):
    """Return 4-vector covariant amplitudes U^mu (N, 4) for all 16 channels."""
    p_phi = p_kp + p_km
    p_f0 = p_eta + p_etap
    p_phi_eta = p_phi + p_eta
    p_phi_etap = p_phi + p_etap

    t1_kk_cov = t1_cov(p_phi, p_kp, p_km)
    t1_kk_con = t1_kk_cov * G_DIAG[None, :]

    def vec_chain(p_res, p_in_p, p_spec):
        """1-- -> (1-- -> phi P_in) P_spec: corrected Zou-Bugg Eq. (46)."""
        res_cov = p_res * G_DIAG[None, :]
        t1_top_con = t1_cov(p_psi, p_res, p_spec) * G_DIAG[None, :]
        t1_in_cov = t1_cov(p_res, p_phi, p_in_p)
        return np.einsum(
            "ijkl,ej,ek,lmno,em,en,eo->ei",
            EPS_MU, p_psi, t1_top_con, EPS_CON, res_cov, t1_in_cov, t1_kk_cov,
        )

    def axial_chains(p_res, p_in_p, p_spec):
        """1-- -> (1+- -> phi P_in) P_spec: Zou-Bugg Eqs. (47)-(50) SS/SD/DS/DD."""
        gt_con = g_tilde_con(p_res)
        gt_cov = g_tilde_cov(p_res)
        t2_top_con = t2_cov(p_psi, p_res, p_spec) * G_DIAG[None, :, None] * G_DIAG[None, None, :]
        t2_in_cov = t2_cov(p_res, p_phi, p_in_p)
        t2_in_con = t2_in_cov * G_DIAG[None, :, None] * G_DIAG[None, None, :]

        u_ss = np.einsum("eij,ej->ei", gt_con, t1_kk_cov)
        u_sd = np.einsum("eij,ej->ei", t2_in_con, t1_kk_cov)
        u_ds = np.einsum("eij,ejk,ek->ei", t2_top_con, gt_cov, t1_kk_con)
        u_dd = np.einsum("eij,ejk,ek->ei", t2_top_con, t2_in_cov, t1_kk_con)
        return u_ss, u_sd, u_ds, u_dd

    u_v_etap = vec_chain(p_phi_eta, p_eta, p_etap)
    u_v_eta = vec_chain(p_phi_etap, p_etap, p_eta)
    u_a_etap = axial_chains(p_phi_eta, p_eta, p_etap)
    u_a_eta = axial_chains(p_phi_etap, p_etap, p_eta)

    # phi f0(NR): Eqs. (36)-(37)
    u_f0_s = t1_kk_con
    t2_phif0_con = t2_cov(p_psi, p_phi, p_f0) * G_DIAG[None, :, None] * G_DIAG[None, None, :]
    u_f0_d = np.einsum("eij,ej->ei", t2_phif0_con, t1_kk_cov)

    return {
        "phi2170_etap": u_v_etap,
        "x2300_etap_SS": u_a_etap[0],
        "x2300_etap_SD": u_a_etap[1],
        "x2300_etap_DS": u_a_etap[2],
        "x2300_etap_DD": u_a_etap[3],
        "phi2170_eta": u_v_eta,
        "h1_1900_eta_SS": u_a_eta[0],
        "h1_1900_eta_SD": u_a_eta[1],
        "h1_1900_eta_DS": u_a_eta[2],
        "h1_1900_eta_DD": u_a_eta[3],
        "x2300_eta_SS": u_a_eta[0],
        "x2300_eta_SD": u_a_eta[1],
        "x2300_eta_DS": u_a_eta[2],
        "x2300_eta_DD": u_a_eta[3],
        "f0_nr_S": u_f0_s,
        "f0_nr_D": u_f0_d,
    }


def write_dat(path, p_kp, p_km, p_eta, p_etap):
    arr = np.stack([
        p_kp[:, [3, 0, 1, 2]],
        p_km[:, [3, 0, 1, 2]],
        p_eta[:, [3, 0, 1, 2]],
        p_etap[:, [3, 0, 1, 2]],
    ], axis=1)
    with open(path, "w") as fh:
        for ev in arr:
            for p in ev:
                fh.write(f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {p[3]:.17g}\n")


def make_exact_4body_phsp(n, seed=67001):
    """Exact float64 4-body phase space (Kp, Km, Eta, Etap) with m_psi == M_PSI to ~1e-15."""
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

    # Sample m_12 (Kp+Km) and m_34 (Eta+Etap) strictly inside kinematic boundary
    m12_min = M_KP + M_KM + 0.005
    m34_min = M_ETA + M_ETAP + 0.005
    m12_list, m34_list = [], []
    while sum(len(x) for x in m12_list) < n:
        batch = 4 * n
        a = rng.uniform(m12_min, M_PSI - m34_min - 0.005, batch)
        b = rng.uniform(m34_min, M_PSI - m12_min - 0.005, batch)
        ok = (a + b) < (M_PSI - 0.005)
        m12_list.append(a[ok])
        m34_list.append(b[ok])
    m12 = np.concatenate(m12_list)[:n]
    m34 = np.concatenate(m34_list)[:n]

    p_top = np.sqrt(kallen(M_PSI * M_PSI, m12, m34)) / (2.0 * M_PSI)
    d_top = rand_dir(n)
    p12 = np.concatenate([p_top[:, None] * d_top, np.sqrt(p_top ** 2 + m12 ** 2)[:, None]], axis=-1)
    p34 = np.concatenate([-p_top[:, None] * d_top, np.sqrt(p_top ** 2 + m34 ** 2)[:, None]], axis=-1)

    q12 = np.sqrt(kallen(m12 * m12, M_KP, M_KM)) / (2.0 * m12)
    d12 = rand_dir(n)
    beta12 = p12[:, :3] / p12[:, 3:4]
    p_kp = boost(np.concatenate([q12[:, None] * d12, np.sqrt(q12 ** 2 + M_KP ** 2)[:, None]], axis=-1), beta12)
    p_km = boost(np.concatenate([-q12[:, None] * d12, np.sqrt(q12 ** 2 + M_KM ** 2)[:, None]], axis=-1), beta12)

    q34 = np.sqrt(kallen(m34 * m34, M_ETA, M_ETAP)) / (2.0 * m34)
    d34 = rand_dir(n)
    beta34 = p34[:, :3] / p34[:, 3:4]
    p_eta = boost(np.concatenate([q34[:, None] * d34, np.sqrt(q34 ** 2 + M_ETA ** 2)[:, None]], axis=-1), beta34)
    p_etap = boost(np.concatenate([-q34[:, None] * d34, np.sqrt(q34 ** 2 + M_ETAP ** 2)[:, None]], axis=-1), beta34)
    return p_kp, p_km, p_eta, p_etap


def run_check(label, ev_d, ev_m, amp_tol, nll_tol):
    p_kp_d, p_km_d, p_eta_d, p_etap_d = ev_d
    p_kp_m, p_km_m, p_eta_m, p_etap_m = ev_m
    n_data, n_mc = len(p_kp_d), len(p_kp_m)
    p_psi_d = p_kp_d + p_km_d + p_eta_d + p_etap_d
    p_psi_m = p_kp_m + p_km_m + p_eta_m + p_etap_m
    m_diff = np.max(np.abs(np.sqrt(mdot(p_psi_d, p_psi_d)) - M_PSI))
    print(f"\n=== [{label}] N_data={n_data}, N_mc={n_mc}, max|m_psi - {M_PSI}|={m_diff:.3e} ===")

    with open(os.path.join(CASE_DIR, "tfpwa", "config_paper_r073.yml"), "r") as fh:
        cfg = yaml.safe_load(fh)
    cfg.pop("constrains", None)

    with tempfile.TemporaryDirectory() as td:
        dat_p, mc_p = os.path.join(td, "data.dat"), os.path.join(td, "mc.dat")
        write_dat(dat_p, p_kp_d, p_km_d, p_eta_d, p_etap_d)
        write_dat(mc_p, p_kp_m, p_km_m, p_eta_m, p_etap_m)
        cfg["data"]["data"], cfg["data"]["phsp"] = [dat_p], [mc_p]
        cfg_p = os.path.join(td, "config_r073.yml")
        with open(cfg_p, "w") as fh:
            yaml.safe_dump(cfg, fh)

        cl = ConfigLoader(cfg_p)
        amp = cl.get_amplitude()
        dg = amp.decay_group
        for ch in dg.chains:
            for dec in ch:
                assert dec.add_covariant_term is True
                dec.d = DECAY_D
        for part in dg.resonances:
            part.d = 0.0
        for k, v in amp.vm.variables.items():
            if k.endswith("_0r"):
                v.assign(1.0)
            elif k.endswith("_0i"):
                v.assign(0.0)
        tf_data, tf_mc = cl.get_data("data")[0], cl.get_data("phsp")[0]

        def paper_hel_with_bw(p_psi, p_kp, p_km, p_eta, p_etap):
            ten4 = paper_tensors_4vec(p_psi, p_kp, p_km, p_eta, p_etap)
            p_phi = p_kp + p_km
            s_phi = mdot(p_phi, p_phi)
            s_pe = mdot(p_phi + p_eta, p_phi + p_eta)
            s_pep = mdot(p_phi + p_etap, p_phi + p_etap)

            f_phi = bw_const(s_phi, M_PHI, G_PHI)
            f_phi2170_pe = bw_running_s2(s_pe, s_phi, 2.162, 0.100, 1, M_PHI, M_ETA) * f_phi
            f_x2300_pe = bw_running_s2(s_pe, s_phi, 2.316, 0.089, 0, M_PHI, M_ETA) * f_phi
            f_phi2170_pep = bw_running_s2(s_pep, s_phi, 2.162, 0.100, 1, M_PHI, M_ETAP) * f_phi
            f_h1_1900_pep = bw_const(s_pep, 1.911, 0.149) * f_phi
            f_x2300_pep = bw_running_s2(s_pep, s_phi, 2.316, 0.089, 0, M_PHI, M_ETAP) * f_phi

            bws = {
                "phi2170_etap": f_phi2170_pe,
                "x2300_etap_SS": f_x2300_pe,
                "x2300_etap_SD": f_x2300_pe,
                "x2300_etap_DS": f_x2300_pe,
                "x2300_etap_DD": f_x2300_pe,
                "phi2170_eta": f_phi2170_pep,
                "h1_1900_eta_SS": f_h1_1900_pep,
                "h1_1900_eta_SD": f_h1_1900_pep,
                "h1_1900_eta_DS": f_h1_1900_pep,
                "h1_1900_eta_DD": f_h1_1900_pep,
                "x2300_eta_SS": f_x2300_pep,
                "x2300_eta_SD": f_x2300_pep,
                "x2300_eta_DS": f_x2300_pep,
                "x2300_eta_DD": f_x2300_pep,
                "f0_nr_S": f_phi,
                "f0_nr_D": f_phi,
            }
            return {
                k: np.einsum("lm,em->el", EPS_A, ten4[k][..., :3].astype(np.complex128))[:, [0, 2]] * bws[k][:, None]
                for k in KEYS
            }

        p_d = paper_hel_with_bw(p_psi_d, p_kp_d, p_km_d, p_eta_d, p_etap_d)
        p_m = paper_hel_with_bw(p_psi_m, p_kp_m, p_km_m, p_eta_m, p_etap_m)

        c_map, tf_d_ch, tf_m_ch = {}, {}, {}
        for i, k in enumerate(KEYS):
            dg.set_used_chains([i])
            a_tf_d = np.asarray(dg.get_amp3(tf_data)).reshape(n_data, 2)
            a_tf_m = np.asarray(dg.get_amp3(tf_mc)).reshape(n_mc, 2)
            tf_d_ch[k], tf_m_ch[k] = a_tf_d, a_tf_m
            c = np.vdot(a_tf_d, p_d[k]) / np.vdot(a_tf_d, a_tf_d)
            c_map[k] = c
            rel = np.max(np.abs(p_d[k] - c * a_tf_d)) / np.max(np.abs(p_d[k]))
            print(f"  {k:16s}  c = {c.real:+.10f}{c.imag:+.10f}j  max_rel = {rel:.3e}")
            assert rel < amp_tol, f"{k}: rel={rel:.3e} >= {amp_tol}"
        dg.set_used_chains(list(range(len(KEYS))))

        # Shared-topology constant check: SS has l_top=l_in=0 (B'_0 === 1, no q0(m0) factor),
        # so all three 1+- families (x2300_etap, h1_1900_eta, x2300_eta) share the exact same SS constant!
        for k1, k2 in [("x2300_etap_SS", "h1_1900_eta_SS"), ("h1_1900_eta_SS", "x2300_eta_SS")]:
            cdiff = abs(c_map[k1] - c_map[k2]) / abs(c_map[k1])
            print(f"  pair {k1} vs {k2}: |c1-c2|/|c1| = {cdiff:.3e}")
            assert cdiff < amp_tol
        # All 16 regression constants must be purely real (Im/Re < amp_tol)
        max_imag_rel = max(abs(c.imag) / abs(c) for c in c_map.values())
        print(f"  all 16 regression constants purely real: max|Im(c)/|c|| = {max_imag_rel:.3e}")
        assert max_imag_rel < amp_tol

        rng = np.random.default_rng(670)
        g_ch = {k: (rng.normal(0.0, 0.3) + 1j * rng.normal(0.0, 0.3)) / np.mean(np.abs(p_d[k])) for k in KEYS}
        I_p_d = np.sum(np.abs(sum(g_ch[k] * p_d[k] for k in KEYS)) ** 2, axis=-1)
        I_p_m = np.sum(np.abs(sum(g_ch[k] * p_m[k] for k in KEYS)) ** 2, axis=-1)
        I_tf_d = np.sum(np.abs(sum(g_ch[k] * c_map[k] * tf_d_ch[k] for k in KEYS)) ** 2, axis=-1)
        I_tf_m = np.sum(np.abs(sum(g_ch[k] * c_map[k] * tf_m_ch[k] for k in KEYS)) ** 2, axis=-1)
        rel_d = np.max(np.abs(I_p_d - I_tf_d) / I_p_d)
        rel_m = np.max(np.abs(I_p_m - I_tf_m) / I_p_m)
        L_p = -np.sum(np.log(I_p_d)) + n_data * np.log(np.mean(I_p_m))
        L_tf = -np.sum(np.log(I_tf_d)) + n_data * np.log(np.mean(I_tf_m))
        print(f"  Coherent 16-ch intensity: data max|dI/I|={rel_d:.3e}, mc max|dI/I|={rel_m:.3e}")
        print(f"  L_paper={L_p:.12f}, L_tfpwa={L_tf:.12f}, |dL|={abs(L_p - L_tf):.3e}")
        assert rel_d < 10.0 * amp_tol and rel_m < 10.0 * amp_tol and abs(L_p - L_tf) < nll_tol


def run_config_loader_check(ev_d):
    """End-to-end ConfigLoader check keeping full constrains from config_paper_r073.yml."""
    p_kp_d, p_km_d, p_eta_d, p_etap_d = ev_d
    with open(os.path.join(CASE_DIR, "tfpwa", "config_paper_r073.yml"), "r") as fh:
        cfg_full = yaml.safe_load(fh)
    with tempfile.TemporaryDirectory() as td:
        dat_p = os.path.join(td, "data.dat")
        write_dat(dat_p, p_kp_d, p_km_d, p_eta_d, p_etap_d)
        cfg_full["data"]["data"], cfg_full["data"]["phsp"] = [dat_p], [dat_p]
        cfg_p = os.path.join(td, "config_r073_full.yml")
        with open(cfg_p, "w") as fh:
            yaml.safe_dump(cfg_full, fh)

        cl = ConfigLoader(cfg_p)
        amp = cl.get_amplitude()
        dg = amp.decay_group
        for ch in dg.chains:
            for dec in ch:
                assert dec.add_covariant_term is True
                assert abs(dec.d - DECAY_D) < 1e-12, f"dec.d={dec.d} != {DECAY_D}"
        n_train = len(amp.trainable_variables)
        assert n_train == 40, f"expected 40 trainable vars, got {n_train}"
        for part in dg.resonances:
            part.d = 0.0
        for ch in dg.chains:
            for dec in ch:
                assert abs(dec.d - DECAY_D) < 1e-12

        tf_data = cl.get_data("data")[0]
        I_native = np.asarray(amp(tf_data))
        ch_amps = []
        for i in range(len(KEYS)):
            dg.set_used_chains([i])
            ch_amps.append(np.asarray(dg.get_amp3(tf_data)).reshape(len(p_kp_d), 2))
        dg.set_used_chains(list(range(len(KEYS))))
        I_manual = np.sum(np.abs(sum(ch_amps)) ** 2, axis=-1)
        rel_full = float(np.max(np.abs(I_native - I_manual) / np.maximum(I_manual, 1e-300)))
        print(f"\n=== [ConfigLoader full constrains] config_paper_r073.yml ===")
        print(f"  trainable_vars={n_train}, dec.d={DECAY_D:.12f}, amp rel={rel_full:.3e}")
        assert rel_full < 1e-13


def main():
    print(
        f"=== Standalone Paper Formula Verification vs NATIVE tf-pwa@dev "
        f"(Q0 = sqrt(0.22/3) = {Q0:.12f} GeV, R = {R_FM:.6f} fm, decay_d = {DECAY_D:.12f}) ==="
    )
    ev_sym = make_exact_4body_phsp(60, seed=67000)
    p_kp, p_km, p_eta, p_etap = ev_sym
    p_psi = p_kp + p_km + p_eta + p_etap

    # Symmetry 1: K+ <-> K- antisymmetry (phi -> K+ K-, l=1) on ALL 16 channels
    u_orig = paper_tensors_4vec(p_psi, p_kp, p_km, p_eta, p_etap)
    u_swap_k = paper_tensors_4vec(p_psi, p_km, p_kp, p_eta, p_etap)
    max_c_rel = 0.0
    for k in KEYS:
        rel = np.max(np.abs(u_orig[k] + u_swap_k[k])) / np.max(np.abs(u_orig[k]))
        max_c_rel = max(max_c_rel, rel)
        assert rel < 1e-13, f"K+<->K- antisymmetry failed for {k}: {rel}"
    print(f"  Symmetry check 1 (K+ <-> K- antisymmetry, all 16 ch): max_rel = {max_c_rel:.3e}")

    # Symmetry 2: Eta <-> Etap symmetry on f0_nr (0++ -> eta eta')
    u_swap_e = paper_tensors_4vec(p_psi, p_kp, p_km, p_etap, p_eta)
    for k in ("f0_nr_S", "f0_nr_D"):
        rel = np.max(np.abs(u_orig[k] - u_swap_e[k])) / np.max(np.abs(u_orig[k]))
        print(f"  Symmetry check 2 (Eta <-> Etap symmetry, {k}): max_rel = {rel:.3e}")
        assert rel < 1e-13

    # Symmetry 3: Transversality p_psi . U^mu = 0 on top-level transverse channels
    for k in ("phi2170_etap", "phi2170_eta", "x2300_etap_DS", "x2300_etap_DD", "x2300_eta_DS", "x2300_eta_DD", "f0_nr_D"):
        rel = np.max(np.abs(mdot(p_psi, u_orig[k]))) / (M_PSI * np.max(np.abs(u_orig[k])))
        assert rel < 1e-13, f"Transversality failed for {k}: {rel}"
    print("  Symmetry check 3 (p_psi . U = 0 on transverse channels): PASS (< 1e-13)")

    # Exact float64 4-body phase space
    ev_d = make_exact_4body_phsp(500, seed=6701)
    ev_m = make_exact_4body_phsp(500, seed=6702)
    run_check("exact float64 phsp (m_psi=3.68610)", ev_d, ev_m, amp_tol=1e-12, nll_tol=1e-10)

    # Also test data/momenta.npz if already built
    npz_path = os.path.join(CASE_DIR, "data", "momenta.npz")
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        n_data, n_mc = 2000, 2000
        n_tot = d["Kp"].shape[0]
        sl_d, sl_m = slice(0, n_data), slice(n_tot - n_mc, n_tot)
        run_check(
            "data/momenta.npz (tf-pwa phsp)",
            (d["Kp"][sl_d], d["Km"][sl_d], d["Eta"][sl_d], d["Etap"][sl_d]),
            (d["Kp"][sl_m], d["Km"][sl_m], d["Eta"][sl_m], d["Etap"][sl_m]),
            amp_tol=1e-7, nll_tol=5e-6,
        )
        run_config_loader_check((d["Kp"][sl_d], d["Km"][sl_d], d["Eta"][sl_d], d["Etap"][sl_d]))
    else:
        run_config_loader_check(ev_d)

    print("\nPASS: Standalone paper formula (Q0 = sqrt(0.22/3) GeV) verified against NATIVE tf-pwa@dev!")


if __name__ == "__main__":
    main()
