#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone paper-exact verification for BESIII BAM-00655 (JHEP 01 (2024) 180)
against GitHub `jiangyi15/tf-pwa@dev` with NATIVE `add_covariant_term: true`.

Directly implements JHEP Eqs. (4.3)-(4.8) and Memo Eqs. (5), (9)-(12), (16)
at the paper's exact Blatt-Weisskopf barrier radius R = 0.7 fm
(Q0 = 0.197321 / 0.7 GeV, decay_d = 0.7 / 0.197321 GeV^-1), with NO manual
boost factor patch needed in tf-pwa@dev!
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
R_FM = 0.7
Q0 = HBAR_C / R_FM
DECAY_D = R_FM / HBAR_C
M_Y = 2.396
M_KS = 0.497611
M_KL = 0.497611
M_PI0 = 0.1349768
G_DIAG = np.array([-1.0, -1.0, -1.0, 1.0])
EPS_A = np.array([
    [1.0 / np.sqrt(2.0), -1j / np.sqrt(2.0), 0.0],
    [0.0, 0.0, 1.0],
    [-1.0 / np.sqrt(2.0), -1j / np.sqrt(2.0), 0.0],
], dtype=np.complex128)


def _levi_civita_upper():
    eps = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for p in permutations(range(4)):
        inv = sum(p[i] > p[j] for i in range(4) for j in range(i + 1, 4))
        eps[p] = -1.0 if inv % 2 else 1.0
    return (eps * G_DIAG[:, None, None, None] * G_DIAG[None, :, None, None]
            * G_DIAG[None, None, :, None] * G_DIAG[None, None, None, :])


EPS_UP = _levi_civita_upper()


def mdot(a, b):
    return np.sum(a * b * G_DIAG, axis=-1)


def g_tilde_cov(a):
    s = mdot(a, a)
    g = np.diag(G_DIAG)[None, :, :]
    g_con = g - np.einsum("ei,ej->eij", a, a) / s[:, None, None]
    return g_con * G_DIAG[None, :, None] * G_DIAG[None, None, :]


def qabc_sq(a, b, c):
    sa, sb, sc = mdot(a, a), mdot(b, b), mdot(c, c)
    return (sa + sb - sc) ** 2 / (4.0 * sa) - sb


def b1(a, b, c):
    return np.sqrt(2.0 / (qabc_sq(a, b, c) + Q0 ** 2))


def b2(a, b, c):
    q2 = qabc_sq(a, b, c)
    return np.sqrt(13.0 / (q2 ** 2 + 3.0 * q2 * Q0 ** 2 + 9.0 * Q0 ** 4))


def t1_tilde(a, b, c):
    gt = g_tilde_cov(a)
    return np.einsum("eij,ej->ei", gt, b - c) * b1(a, b, c)[:, None]


def t2_tilde(a, b, c):
    gt = g_tilde_cov(a)
    tr = np.einsum("eij,ej->ei", gt, b - c)
    tr2 = mdot(tr, tr)
    return (np.einsum("ei,ej->eij", tr, tr) - (1.0 / 3.0) * tr2[:, None, None] * gt) * b2(a, b, c)[:, None, None]


def bw_paper(s, m0, g0, l, m1, m2):
    q2 = np.maximum((s - (m1 + m2) ** 2) * (s - (m1 - m2) ** 2) / (4.0 * s), 0.0)
    q02 = (m0 * m0 - (m1 + m2) ** 2) * (m0 * m0 - (m1 - m2) ** 2) / (4.0 * m0 * m0)
    gam_s = g0 * (m0 * m0 / s) * np.sqrt(q2 / q02) ** (2 * l + 1)
    return 1.0 / ((m0 * m0 - s) - 1j * np.sqrt(s) * gam_s)


def paper_tensors(pY, pKs, pKl, pPi0):
    pY_low = pY * G_DIAG

    def contract_l1(top_v, in_v):
        return np.einsum("mnls,es,en,el->em", EPS_UP, pY_low, top_v, in_v)[..., :3]

    def contract_l2(top_t, in_t):
        m_nl = np.einsum("ena,ela->enl", top_t, in_t * G_DIAG[None, None, :])
        return np.einsum("mnls,es,enl->em", EPS_UP, pY_low, m_nl)[..., :3]

    p12, p13, p23 = pKs + pKl, pKs + pPi0, pKl + pPi0
    u_phi = contract_l1(t1_tilde(pY, p12, pPi0), t1_tilde(p12, pKs, pKl))
    u_k1_13 = contract_l1(t1_tilde(pY, p13, pKl), t1_tilde(p13, pKs, pPi0))
    u_k1_23 = contract_l1(t1_tilde(pY, p23, pKs), t1_tilde(p23, pPi0, pKl))
    u_k2_13 = contract_l2(t2_tilde(pY, p13, pKl), t2_tilde(p13, pKs, pPi0))
    u_k2_23 = contract_l2(t2_tilde(pY, p23, pKs), t2_tilde(p23, pKl, pPi0))
    return {
        "phi_1020": u_phi, "phi_1680": u_phi,
        "kst_892_13": u_k1_13, "kst_892_23": u_k1_23,
        "k2_1430_13": u_k2_13, "k2_1430_23": u_k2_23,
        "kst_1680_13": u_k1_13, "kst_1680_23": u_k1_23,
    }


def write_dat(path, p_ks, p_kl, p_pi):
    arr = np.stack([p_ks[:, [3, 0, 1, 2]], p_kl[:, [3, 0, 1, 2]], p_pi[:, [3, 0, 1, 2]]], axis=1)
    with open(path, "w") as fh:
        for ev in arr:
            for p in ev:
                fh.write(f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {p[3]:.17g}\n")


def make_exact_phsp(n, seed=65507):
    rng = np.random.default_rng(seed)
    def kallen(s, a, b): return (s - (a + b) ** 2) * (s - (a - b) ** 2)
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
    m12 = rng.uniform(M_KS + M_KL + 0.01, M_Y - M_PI0 - 0.01, n)
    p1 = np.sqrt(kallen(M_Y * M_Y, m12, M_PI0)) / (2.0 * M_Y)
    d1 = rand_dir(n)
    p_pi = np.concatenate([-p1[:, None] * d1, np.sqrt(p1 * p1 + M_PI0 ** 2)[:, None]], axis=-1)
    p_12 = np.concatenate([p1[:, None] * d1, np.sqrt(p1 * p1 + m12 ** 2)[:, None]], axis=-1)
    q = np.sqrt(kallen(m12 * m12, M_KS, M_KL)) / (2.0 * m12)
    d2 = rand_dir(n)
    beta = p_12[:, :3] / p_12[:, 3:4]
    p_ks = boost(np.concatenate([q[:, None] * d2, np.sqrt(q * q + M_KS ** 2)[:, None]], axis=-1), beta)
    p_kl = boost(np.concatenate([-q[:, None] * d2, np.sqrt(q * q + M_KL ** 2)[:, None]], axis=-1), beta)
    return p_ks, p_kl, p_pi


def run_check(label, p_ks_d, p_kl_d, p_pi_d, p_ks_m, p_kl_m, p_pi_m, amp_tol, nll_tol):
    n_data, n_mc = len(p_ks_d), len(p_ks_m)
    pY_d, pY_m = p_ks_d + p_kl_d + p_pi_d, p_ks_m + p_kl_m + p_pi_m
    print(f"\n=== [{label}] N_data={n_data}, N_mc={n_mc}, max|m_Y - 2.396|={np.max(np.abs(np.sqrt(mdot(pY_d, pY_d)) - M_Y)):.3e} ===")

    with open(os.path.join(CASE_DIR, "tfpwa", "config_paper_r07.yml"), "r") as fh:
        cfg = yaml.safe_load(fh)
    cfg.pop("constrains", None)

    keys = [
        "phi_1020", "phi_1680",
        "kst_892_13", "kst_892_23",
        "k2_1430_13", "k2_1430_23",
        "kst_1680_13", "kst_1680_23",
    ]
    with tempfile.TemporaryDirectory() as td:
        dat_p, mc_p = os.path.join(td, "data.dat"), os.path.join(td, "mc.dat")
        write_dat(dat_p, p_ks_d, p_kl_d, p_pi_d)
        write_dat(mc_p, p_ks_m, p_kl_m, p_pi_m)
        cfg["data"]["data"], cfg["data"]["phsp"] = [dat_p], [mc_p]
        cfg_p = os.path.join(td, "config_r07.yml")
        with open(cfg_p, "w") as fh:
            yaml.safe_dump(cfg, fh)

        cl = ConfigLoader(cfg_p)
        amp = cl.get_amplitude()
        dg = amp.decay_group
        for ch in dg.chains:
            for dec in ch:
                assert dec.add_covariant_term is True
                dec.d = DECAY_D
                if hasattr(dec.core, "d"):
                    dec.core.d = 0.0
        for k, v in amp.vm.variables.items():
            if k.endswith("_0r"):
                v.assign(1.0)
            elif k.endswith("_0i"):
                v.assign(0.0)
        tf_data, tf_mc = cl.get_data("data")[0], cl.get_data("phsp")[0]

        def paper_hel_with_bw(pY, pKs, pKl, pPi0):
            ten = paper_tensors(pY, pKs, pKl, pPi0)
            s12, s13, s23 = mdot(pKs + pKl, pKs + pKl), mdot(pKs + pPi0, pKs + pPi0), mdot(pKl + pPi0, pKl + pPi0)
            bws = {
                "phi_1020": bw_paper(s12, 1.019, 0.0042, 1, M_KS, M_KL),
                "phi_1680": bw_paper(s12, 1.680, 0.150, 1, M_KS, M_KL),
                "kst_892_13": bw_paper(s13, 0.8955, 0.0473, 1, M_KS, M_PI0),
                "kst_892_23": bw_paper(s23, 0.8955, 0.0473, 1, M_KL, M_PI0),
                "k2_1430_13": bw_paper(s13, 1.4324, 0.109, 2, M_KS, M_PI0),
                "k2_1430_23": bw_paper(s23, 1.4324, 0.109, 2, M_KL, M_PI0),
                "kst_1680_13": bw_paper(s13, 1.718, 0.322, 1, M_KS, M_PI0),
                "kst_1680_23": bw_paper(s23, 1.718, 0.322, 1, M_KL, M_PI0),
            }
            return {
                k: np.einsum("lm,em->el", EPS_A, ten[k].astype(np.complex128))[:, [0, 2]] * bws[k][:, None]
                for k in keys
            }

        p_d = paper_hel_with_bw(pY_d, p_ks_d, p_kl_d, p_pi_d)
        p_m = paper_hel_with_bw(pY_m, p_ks_m, p_kl_m, p_pi_m)

        c_map, tf_d_ch, tf_m_ch = {}, {}, {}
        for i, k in enumerate(keys):
            dg.set_used_chains([i])
            a_tf_d = np.asarray(dg.get_amp3(tf_data)).reshape(n_data, 2)
            a_tf_m = np.asarray(dg.get_amp3(tf_mc)).reshape(n_mc, 2)
            tf_d_ch[k], tf_m_ch[k] = a_tf_d, a_tf_m
            c = np.vdot(a_tf_d, p_d[k]) / np.vdot(a_tf_d, a_tf_d)
            c_map[k] = c
            rel = np.max(np.abs(p_d[k] - c * a_tf_d)) / np.max(np.abs(p_d[k]))
            print(f"  {k:12s}  c = {c.real:+.10f}{c.imag:+.10f}j  max_rel = {rel:.3e}")
            assert rel < amp_tol
        dg.set_used_chains(list(range(len(keys))))

        for k1, k2 in [("kst_892_13", "kst_892_23"), ("k2_1430_13", "k2_1430_23"), ("kst_1680_13", "kst_1680_23")]:
            cdiff = abs(c_map[k1] - c_map[k2]) / abs(c_map[k1])
            print(f"  pair {k1} vs {k2}: |c1-c2|/|c1| = {cdiff:.3e}")
            assert cdiff < amp_tol

        g_ch = {
            "phi_1020": 0.12 - 0.19j,
            "phi_1680": 0.25 + 0.08j,
            "kst_892_13": -0.31 + 0.22j,
            "kst_892_23": -0.31 + 0.22j,
            "k2_1430_13": 0.05 - 0.07j,
            "k2_1430_23": -(0.05 - 0.07j),
            "kst_1680_13": 0.18 + 0.14j,
            "kst_1680_23": 0.18 + 0.14j,
        }
        I_p_d = np.sum(np.abs(sum(g_ch[k] * p_d[k] for k in keys)) ** 2, axis=-1)
        I_p_m = np.sum(np.abs(sum(g_ch[k] * p_m[k] for k in keys)) ** 2, axis=-1)
        I_tf_d = np.sum(np.abs(sum(g_ch[k] * c_map[k] * tf_d_ch[k] for k in keys)) ** 2, axis=-1)
        I_tf_m = np.sum(np.abs(sum(g_ch[k] * c_map[k] * tf_m_ch[k] for k in keys)) ** 2, axis=-1)
        rel_d = np.max(np.abs(I_p_d - I_tf_d) / I_p_d)
        rel_m = np.max(np.abs(I_p_m - I_tf_m) / I_p_m)
        L_p = -np.sum(np.log(I_p_d)) + n_data * np.log(np.mean(I_p_m))
        L_tf = -np.sum(np.log(I_tf_d)) + n_data * np.log(np.mean(I_tf_m))
        print(f"  Coherent C-odd intensity: data max|dI/I|={rel_d:.3e}, mc max|dI/I|={rel_m:.3e}")
        print(f"  L_paper={L_p:.12f}, L_tfpwa={L_tf:.12f}, |dL|={abs(L_p - L_tf):.3e}")
        assert rel_d < 10.0 * amp_tol and rel_m < 10.0 * amp_tol and abs(L_p - L_tf) < nll_tol


def run_config_loader_check(p_ks_d, p_kl_d, p_pi_d):
    """End-to-end ConfigLoader check keeping full constrains from config_paper_r07.yml."""
    keys = [
        "phi_1020", "phi_1680",
        "kst_892_13", "kst_892_23",
        "k2_1430_13", "k2_1430_23",
        "kst_1680_13", "kst_1680_23",
    ]
    with open(os.path.join(CASE_DIR, "tfpwa", "config_paper_r07.yml"), "r") as fh:
        cfg_full = yaml.safe_load(fh)
    with tempfile.TemporaryDirectory() as td:
        dat_p = os.path.join(td, "data.dat")
        write_dat(dat_p, p_ks_d, p_kl_d, p_pi_d)
        cfg_full["data"]["data"], cfg_full["data"]["phsp"] = [dat_p], [dat_p]
        cfg_p = os.path.join(td, "config_r07_full.yml")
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
        assert n_train == 16, f"expected 16 trainable vars, got {n_train}"
        cl.set_params({
            "Y->k2_1430_13.Klk2_1430_13->Ks.Pi0_total_0r": 0.31,
            "Y->k2_1430_13.Klk2_1430_13->Ks.Pi0_total_0i": -0.42,
        })
        tot_k2_13 = complex(np.asarray(dg.chains[4].total()).item())
        tot_k2_23 = complex(np.asarray(dg.chains[5].total()).item())
        assert abs(tot_k2_13 + tot_k2_23) < 1e-15, f"signed tie mismatch: {tot_k2_13} vs {tot_k2_23}"
        for part in dg.resonances:
            part.d = 0.0
        for ch in dg.chains:
            for dec in ch:
                assert abs(dec.d - DECAY_D) < 1e-12

        tf_data = cl.get_data("data")[0]
        I_native = np.asarray(amp(tf_data))
        ch_amps = []
        for i, _k in enumerate(keys):
            dg.set_used_chains([i])
            ch_amps.append(np.asarray(dg.get_amp3(tf_data)).reshape(len(p_ks_d), 2))
        dg.set_used_chains(list(range(len(keys))))
        I_manual = np.sum(np.abs(sum(ch_amps)) ** 2, axis=-1)
        rel_full = float(np.max(np.abs(I_native - I_manual) / np.maximum(I_manual, 1e-300)))
        print(f"\n=== [ConfigLoader full constrains] config_paper_r07.yml ===")
        print(f"  trainable_vars={n_train}, dec.d={DECAY_D:.12f}, k2 total={tot_k2_13:+.6f} vs {tot_k2_23:+.6f}, amp rel={rel_full:.3e}")
        assert rel_full < 1e-13


def main():
    print(f"=== Standalone Paper Formula Verification vs NATIVE tf-pwa@dev (R = {R_FM} fm, Q0 = {Q0:.12f} GeV, decay_d = {DECAY_D:.12f}) ===")
    d = np.load(os.path.join(CASE_DIR, "data", "momenta.npz"))
    n_data, n_mc = 2000, 2000
    n_tot = d["Ks"].shape[0]
    sl_d, sl_m = slice(0, n_data), slice(n_tot - n_mc, n_tot)
    u_a = paper_tensors(d["Ks"][:50] + d["Kl"][:50] + d["Pi0"][:50], d["Ks"][:50], d["Kl"][:50], d["Pi0"][:50])
    u_b = paper_tensors(d["Ks"][:50] + d["Kl"][:50] + d["Pi0"][:50], d["Kl"][:50], d["Ks"][:50], d["Pi0"][:50])
    for nm, a, b in [
        ("phi", u_a["phi_1020"], u_b["phi_1020"]),
        ("kstar", u_a["kst_892_13"], u_b["kst_892_23"]),
        ("k2star (U13-U23)", u_a["k2_1430_13"], -u_b["k2_1430_23"]),
    ]:
        rel = np.max(np.abs(a + b)) / np.max(np.abs(a))
        print(f"  C-parity {nm:18s}: max|U1(Ks,Kl)+U2(Kl,Ks)|/max|U1| = {rel:.3e}")
        assert rel < 1e-13

    run_check(
        "data/momenta.npz (tf-pwa phsp)",
        d["Ks"][sl_d], d["Kl"][sl_d], d["Pi0"][sl_d],
        d["Ks"][sl_m], d["Kl"][sl_m], d["Pi0"][sl_m],
        amp_tol=1e-7, nll_tol=5e-6,
    )
    p_ks_d, p_kl_d, p_pi_d = make_exact_phsp(500, seed=1001)
    p_ks_m, p_kl_m, p_pi_m = make_exact_phsp(500, seed=1002)
    run_check(
        "exact float64 phsp (m_Y=2.396)",
        p_ks_d, p_kl_d, p_pi_d,
        p_ks_m, p_kl_m, p_pi_m,
        amp_tol=1e-12, nll_tol=1e-10,
    )
    run_config_loader_check(d["Ks"][sl_d], d["Kl"][sl_d], d["Pi0"][sl_d])
    print("\nPASS: Standalone paper formula (R = 0.7 fm) verified against NATIVE tf-pwa@dev!")


if __name__ == "__main__":
    main()
