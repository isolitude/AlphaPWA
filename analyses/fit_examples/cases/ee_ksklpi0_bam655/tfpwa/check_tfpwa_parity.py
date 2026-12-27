#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full 3-way consistency check: AlphaPWA (cartesian & helicity_cascade) vs native tf-pwa@dev.

Uses GitHub `jiangyi15/tf-pwa@dev` with native `add_covariant_term: true`
(no manual f^2_1(gamma) boost patch) and AlphaPWA's native signed `tie`
(N_FREE = 18, exact C-odd state for all 5 resonances including K2*(1430)).

Run with AlphaPWA `.venv`:
    /home/nvidia/AlphaPWA/.venv/bin/python analyses/fit_examples/cases/ee_ksklpi0_bam655/tfpwa/check_tfpwa_parity.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

CASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.abspath(os.path.join(CASE_DIR, "..", "..", "..", ".."))
ALPHA_PY = os.path.join(REPO_ROOT, ".venv", "bin", "python")
TFPWA_PY = os.environ.get(
    "TFPWA_PYTHON", os.path.join(REPO_ROOT, ".venv_tfpwa", "bin", "python")
)
DECAY_D = 1.0 / 0.197321                  # 5.067884310336964 GeV^-1
M_Y = 2.396
M_KS, M_KL, M_PI0 = 0.497611, 0.497611, 0.1349768
PHI_1020_M, PHI_1020_W = 1.019, 0.0042

# 8 chains in tf-pwa config.yml order -> (family, spec_stem, ch_idx, s_row, tie_sign)
CHAIN_META = [
    ("phi_1020", "ee_ksklpi0_phi", 0, 0, +1.0),
    ("phi_1680", "ee_ksklpi0_phi", 0, 0, +1.0),
    ("kst_892", "ee_ksklpi0_kstar", 0, 1, +1.0),
    ("kst_892", "ee_ksklpi0_kstar", 1, 2, +1.0),
    ("k2_1430", "ee_ksklpi0_k2star", 0, 1, +1.0),
    ("k2_1430", "ee_ksklpi0_k2star", 1, 2, -1.0),   # native signed tie: g_23 = -g_13
    ("kst_1680", "ee_ksklpi0_kstar", 0, 1, +1.0),
    ("kst_1680", "ee_ksklpi0_kstar", 1, 2, +1.0),
]
CHAIN_NAMES = [
    "phi_1020", "phi_1680",
    "kst_892_13", "kst_892_23",
    "k2_1430_13", "k2_1430_23",
    "kst_1680_13", "kst_1680_23",
]

# 18 free AlphaPWA args:
#   0,1: phi_1020 g12
#   2,3: phi_1680 m,w   4,5: phi_1680 g12
#   6,7: kst_892  m,w   8,9: kst_892  g13 (shared +1 with g23)
#  10,11: k2_1430 m,w  12,13: k2_1430 g13 (shared -1 with g23)
#  14,15: kst_1680 m,w 16,17: kst_1680 g13 (shared +1 with g23)
CHAIN_COUP_SLICE = [
    (0, 1), (4, 5), (8, 9), (8, 9), (12, 13), (12, 13), (16, 17), (16, 17)
]


def _make_exact_phsp(n, seed):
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


def _alpha_worker(workdir):
    sys.path.insert(0, REPO_ROOT)
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    import importlib.util
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from agent.likelihood.formulas import propagators

    EPS_A = np.array([
        [1.0 / np.sqrt(2.0), -1j / np.sqrt(2.0), 0.0],
        [0.0, 0.0, 1.0],
        [-1.0 / np.sqrt(2.0), -1j / np.sqrt(2.0), 0.0],
    ], dtype=np.complex128)

    spec = importlib.util.spec_from_file_location("case_lik", os.path.join(CASE_DIR, "likelihood.py"))
    lik = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lik)

    req = np.load(os.path.join(workdir, "exact_mom.npz"))
    exact_d = {k: req["d_" + k] for k in ("Ks", "Kl", "Pi0")}
    exact_m = {k: req["m_" + k] for k in ("Ks", "Kl", "Pi0")}
    exact_all_path = os.path.join(workdir, "exact_all.npz")
    np.savez(exact_all_path, **{k: np.concatenate([exact_d[k], exact_m[k]], axis=0) for k in ("Ks", "Kl", "Pi0")})
    n_ex_d, n_ex_m = len(exact_d["Ks"]), len(exact_m["Ks"])

    exact_ten = {}
    for stem in ("ee_ksklpi0_phi", "ee_ksklpi0_kstar", "ee_ksklpi0_k2star"):
        gdir = os.path.join(CASE_DIR, "gen", stem)
        for basis, kind, fn_sfx in [
            ("cartesian", "covariant", "_kk.npy"),
            ("helicity_cascade", "helicity_cascade", "_hel.npy"),
        ]:
            odir = os.path.join(workdir, "exact_ten", stem, basis)
            os.makedirs(odir, exist_ok=True)
            script = os.path.join(gdir, f"gen_tensor_{stem}_{kind}.py")
            subprocess.run([sys.executable, script, "--momenta", exact_all_path, "--out", odir], check=True, stdout=subprocess.DEVNULL)
            exact_ten[(stem, basis)] = np.load(os.path.join(odir, stem + fn_sfx))

    with open(os.path.join(CASE_DIR, "baselines", "ee_ksklpi0_bam655.cartesian.json")) as fh:
        bl_cart = json.load(fh)
    with open(os.path.join(CASE_DIR, "baselines", "ee_ksklpi0_bam655.helicity_cascade.json")) as fh:
        bl_hc = json.load(fh)

    def eval_dataset(basis, data, x_points):
        is_hc = basis == "helicity_cascade"
        unit_d, unit_m = [], []
        for fam, stem, ch_idx, _srow, _sgn in CHAIN_META:
            sc = float(data["scale_" + fam][ch_idx])
            td, tm = data["data_" + stem], data["mc_" + stem]
            if is_hc:
                ud = (td[0, ch_idx] + 1j * td[1, ch_idx]) * sc
                um = (tm[0, ch_idx] + 1j * tm[1, ch_idx]) * sc
            else:
                ud3 = np.zeros((td.shape[1], 3), dtype=np.complex128)
                um3 = np.zeros((tm.shape[1], 3), dtype=np.complex128)
                ud3[:, :2], um3[:, :2] = td[ch_idx], tm[ch_idx]
                ud = np.einsum("lm,em->el", EPS_A, ud3)[:, [0, 2]] * sc
                um = np.einsum("lm,em->el", EPS_A, um3)[:, [0, 2]] * sc
            unit_d.append(ud)
            unit_m.append(um)

        f_I_d = jax.jit(lambda a: lik.intensity(a, data, "data_"))
        f_I_m = jax.jit(lambda a: lik.intensity(a, data, "mc_"))
        f_L = jax.jit(lambda a: lik.likelihood(a, data))
        f_G = jax.jit(jax.grad(lambda a: lik.likelihood(a, data)))
        pts_out = {}
        for tag, x in x_points.items():
            x = np.asarray(x, dtype=np.float64)
            pts_out[tag] = {
                "x": x,
                "I_d": np.asarray(f_I_d(x)),
                "I_m": np.asarray(f_I_m(x)),
                "L": np.asarray(f_L(x)),
                "grad": np.asarray(f_G(x)),
            }
        s_d = data["data_s"]
        x0 = x_points["x0"]
        props_d = np.stack([
            np.asarray(propagators.bwr_tf(jnp, s_d[0], PHI_1020_M, PHI_1020_W, l=1, d=0.0, m1=M_KS, m2=M_KL)),
            np.asarray(propagators.bwr_tf(jnp, s_d[0], x0[2], x0[3], l=1, d=0.0, m1=M_KS, m2=M_KL)),
            np.asarray(propagators.bwr_tf(jnp, s_d[1], x0[6], x0[7], l=1, d=0.0, m1=M_KS, m2=M_PI0)),
            np.asarray(propagators.bwr_tf(jnp, s_d[2], x0[6], x0[7], l=1, d=0.0, m1=M_KL, m2=M_PI0)),
            np.asarray(propagators.bwr_tf(jnp, s_d[1], x0[10], x0[11], l=2, d=0.0, m1=M_KS, m2=M_PI0)),
            np.asarray(propagators.bwr_tf(jnp, s_d[2], x0[10], x0[11], l=2, d=0.0, m1=M_KL, m2=M_PI0)),
            np.asarray(propagators.bwr_tf(jnp, s_d[1], x0[14], x0[15], l=1, d=0.0, m1=M_KS, m2=M_PI0)),
            np.asarray(propagators.bwr_tf(jnp, s_d[2], x0[14], x0[15], l=1, d=0.0, m1=M_KL, m2=M_PI0)),
        ], axis=0)
        return unit_d, unit_m, props_d, pts_out

    def _inv(p, q):
        t = p + q
        return t[:, 3] ** 2 - np.sum(t[:, :3] ** 2, axis=1)

    for basis, bl in [("cartesian", bl_cart), ("helicity_cascade", bl_hc)]:
        x0 = np.asarray(bl["points"]["x0"]["x"], dtype=np.float64)
        x1 = np.asarray(bl["points"]["x1"]["x"], dtype=np.float64)
        x_pts = {"x0": x0, "x1": x1}

        data_real = lik.load_data(CASE_DIR, basis, 2000, 2000)
        ud, um, pd, pts = eval_dataset(basis, data_real, x_pts)

        keep = [0, 2] if basis == "helicity_cascade" else [0, 1]
        data_ex = {"scale_" + fam: data_real["scale_" + fam]
                   for fam in ("phi_1020", "phi_1680", "kst_892", "k2_1430", "kst_1680")}
        for prefix, sl, md in [("data_", slice(0, n_ex_d), exact_d), ("mc_", slice(n_ex_d, n_ex_d + n_ex_m), exact_m)]:
            for stem in ("ee_ksklpi0_phi", "ee_ksklpi0_kstar", "ee_ksklpi0_k2star"):
                t = exact_ten[(stem, basis)][:, sl][..., keep]
                if np.iscomplexobj(t):
                    t = np.stack([t.real, t.imag], axis=0)
                data_ex[prefix + stem] = np.ascontiguousarray(t)
            data_ex[prefix + "s"] = np.ascontiguousarray(np.stack([
                _inv(md["Ks"], md["Kl"]), _inv(md["Ks"], md["Pi0"]), _inv(md["Kl"], md["Pi0"])
            ], axis=0))
        ud_e, um_e, pd_e, pts_e = eval_dataset(basis, data_ex, x_pts)

        sc_vec = np.array([float(data_real["scale_" + fam][ch_idx])
                           for fam, _st, ch_idx, _sr, _sg in CHAIN_META], dtype=np.float64)
        save_d = {"unit_d": np.stack(ud), "unit_m": np.stack(um), "props_d": pd, "scales": sc_vec,
                  "ex_unit_d": np.stack(ud_e), "ex_unit_m": np.stack(um_e), "ex_props_d": pd_e}
        for sfx, pp in [("", pts), ("ex_", pts_e)]:
            for tag, val in pp.items():
                for k, v in val.items():
                    save_d[f"{sfx}{tag}_{k}"] = v
        np.savez(os.path.join(workdir, f"alpha_{basis}.npz"), **save_d)


def _tfpwa_worker(workdir):
    import yaml
    import tensorflow as tf
    tf.keras.backend.set_floatx("float64")
    import tf_pwa
    from tf_pwa.breit_wigner import BWR
    from tf_pwa.config_loader import ConfigLoader

    print("Using tf-pwa from:", tf_pwa.__file__, "version:", getattr(tf_pwa.version, "__version__", "dev") if hasattr(tf_pwa, "version") else "dev")

    def write_dat(path, p_ks, p_kl, p_pi):
        arr = np.stack([p_ks[:, [3, 0, 1, 2]], p_kl[:, [3, 0, 1, 2]], p_pi[:, [3, 0, 1, 2]]], axis=1)
        with open(path, "w") as fh:
            for ev in arr:
                for p in ev:
                    fh.write(f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {p[3]:.17g}\n")

    def build_tfpwa_dataset(p_ks_d, p_kl_d, p_pi_d, p_ks_m, p_kl_m, p_pi_m, td):
        with open(os.path.join(CASE_DIR, "tfpwa", "config.yml"), "r") as fh:
            cfg = yaml.safe_load(fh)
        cfg.pop("constrains", None)  # keep unit total=1+0j while extracting per-chain tensors
        dat_p, mc_p = os.path.join(td, "data.dat"), os.path.join(td, "mc.dat")
        write_dat(dat_p, p_ks_d, p_kl_d, p_pi_d)
        write_dat(mc_p, p_ks_m, p_kl_m, p_pi_m)
        cfg["data"]["data"], cfg["data"]["phsp"] = [dat_p], [mc_p]
        cfg_p = os.path.join(td, "cfg.yml")
        with open(cfg_p, "w") as fh:
            yaml.safe_dump(cfg, fh)
        cl = ConfigLoader(cfg_p)
        amp = cl.get_amplitude()
        dg = amp.decay_group
        for ch in dg.chains:
            for dec in ch:
                assert dec.add_covariant_term is True, f"add_covariant_term not True on {dec}"
                dec.d = DECAY_D
                if hasattr(dec.core, "d"):
                    dec.core.d = 0.0
        for k, v in amp.vm.variables.items():
            if k.endswith("_0r"):
                v.assign(1.0)
            elif k.endswith("_0i"):
                v.assign(0.0)
        return cl, amp, dg, cl.get_data("data")[0], cl.get_data("phsp")[0]

    def eval_with_grad(dg, tf_data, tf_mc, x_alpha, c_map, n_data, n_mc):
        x_tf = tf.Variable(x_alpha, dtype=tf.float64)
        with tf.GradientTape() as tape:
            m_map = {
                "phi_1020": (tf.constant(PHI_1020_M, tf.float64), tf.constant(PHI_1020_W, tf.float64)),
                "phi_1680": (x_tf[2], x_tf[3]),
                "kst_892": (x_tf[6], x_tf[7]),
                "k2_1430": (x_tf[10], x_tf[11]),
                "kst_1680": (x_tf[14], x_tf[15]),
            }
            amp_d_tot = tf.zeros((n_data, 2), dtype=tf.complex128)
            amp_m_tot = tf.zeros((n_mc, 2), dtype=tf.complex128)
            for i, ch in enumerate(dg.chains):
                fam, _stem, _ch_idx, _srow, tie_sign = CHAIN_META[i]
                topo = ch.standard_topology()
                part = ch[0].outs[0]
                m_var, w_var = m_map[fam]
                dg.set_used_chains([i])

                def ch_eval(tdat):
                    p_res = tdat["particle"][topo[0].outs[0]]
                    q2_in = tdat["decay"][topo][topo[1]]["|q|2"]
                    m_res = p_res["m"]
                    m2v = M_KL if fam in ("phi_1020", "phi_1680") else M_PI0
                    lv = 2 if fam == "k2_1430" else 1
                    q02_in = (m_var * m_var - (M_KS + m2v) ** 2) * (m_var * m_var - (M_KS - m2v) ** 2) / (4.0 * m_var * m_var)
                    bw_var = BWR(m_res, m_var, w_var, tf.sqrt(q2_in), tf.sqrt(q02_in), lv, 0.0)
                    a_raw = tf.reshape(dg.get_amp3(tdat), (-1, 2))
                    q02_init = ch[1].get_relative_momentum2(tdat["particle"], False)
                    bw_init = part.get_amp(p_res, {"|q|": tf.sqrt(q2_in), "|q0|": tf.sqrt(q02_init)})
                    return tf.stop_gradient(a_raw / bw_init[:, None]) * bw_var[:, None]

                ir, ii = CHAIN_COUP_SLICE[i]
                g_a = tf.complex(x_tf[ir], x_tf[ii]) * tf.constant(tie_sign, dtype=tf.complex128)
                g_tf = g_a * tf.constant(c_map[i], dtype=tf.complex128)
                amp_d_tot = amp_d_tot + g_tf * ch_eval(tf_data)
                amp_m_tot = amp_m_tot + g_tf * ch_eval(tf_mc)
            dg.set_used_chains(list(range(len(CHAIN_META))))
            I_d = tf.reduce_sum(tf.math.real(amp_d_tot * tf.math.conj(amp_d_tot)), axis=-1)
            I_m = tf.reduce_sum(tf.math.real(amp_m_tot * tf.math.conj(amp_m_tot)), axis=-1)
            L = -tf.reduce_sum(tf.math.log(I_d)) + float(n_data) * tf.math.log(tf.reduce_mean(I_m))
        grad = tape.gradient(L, x_tf)
        return I_d.numpy(), I_m.numpy(), float(L.numpy()), grad.numpy()

    d = np.load(os.path.join(CASE_DIR, "data", "momenta.npz"))
    n_data, n_mc = 2000, 2000
    n_tot = len(d["Ks"])
    real_moms = (
        d["Ks"][:n_data], d["Kl"][:n_data], d["Pi0"][:n_data],
        d["Ks"][n_tot - n_mc:], d["Kl"][n_tot - n_mc:], d["Pi0"][n_tot - n_mc:],
    )
    ex = np.load(os.path.join(workdir, "exact_mom.npz"))
    exact_moms = (ex["d_Ks"], ex["d_Kl"], ex["d_Pi0"], ex["m_Ks"], ex["m_Kl"], ex["m_Pi0"])

    with tempfile.TemporaryDirectory() as td_r, tempfile.TemporaryDirectory() as td_e:
        print("=== Native tf-pwa@dev (add_covariant_term=True, NO manual boost patch, R = 1.0 fm, decay_d = %.12f, BWR d = 0.0) ===" % DECAY_D)
        _cl_r, _amp_r, dg_r, tdat_r, tmc_r = build_tfpwa_dataset(*real_moms, td_r)
        _cl_e, _amp_e, dg_e, tdat_e, tmc_e = build_tfpwa_dataset(*exact_moms, td_e)

        def extract_unit_and_props(dg, tdat, tmc, n_d, n_m):
            ud, um, pr = [], [], []
            for i, ch in enumerate(dg.chains):
                topo = ch.standard_topology()
                part = ch[0].outs[0]
                q2_d = tdat["decay"][topo][topo[1]]["|q|2"]
                q02_d = ch[1].get_relative_momentum2(tdat["particle"], False)
                bw_d = np.asarray(part.get_amp(tdat["particle"][topo[0].outs[0]], {"|q|": tf.sqrt(q2_d), "|q0|": tf.sqrt(q02_d)}))
                q2_m = tmc["decay"][topo][topo[1]]["|q|2"]
                q02_m = ch[1].get_relative_momentum2(tmc["particle"], False)
                bw_m = np.asarray(part.get_amp(tmc["particle"][topo[0].outs[0]], {"|q|": tf.sqrt(q2_m), "|q0|": tf.sqrt(q02_m)}))
                dg.set_used_chains([i])
                ud.append(np.asarray(dg.get_amp3(tdat)).reshape(n_d, 2) / bw_d[:, None])
                um.append(np.asarray(dg.get_amp3(tmc)).reshape(n_m, 2) / bw_m[:, None])
                pr.append(bw_d)
            dg.set_used_chains(list(range(len(CHAIN_META))))
            return np.stack(ud), np.stack(um), np.stack(pr)

        tf_rud, _tf_rum, tf_rpr = extract_unit_and_props(dg_r, tdat_r, tmc_r, n_data, n_mc)
        tf_eud, _tf_eum, tf_epr = extract_unit_and_props(dg_e, tdat_e, tmc_e, len(exact_moms[0]), len(exact_moms[3]))

        for basis in ("cartesian", "helicity_cascade"):
            al = np.load(os.path.join(workdir, f"alpha_{basis}.npz"))
            sc_vec = al["scales"]
            print(f"\n==================== BASIS = {basis} (N_FREE = 18, signed tie C-odd) ====================")
            for mode, sfx, dg, tdat, tmc, tf_ud, tf_pr, n_d, n_m, amp_tol, dl_tol, gr_tol in [
                ("data/momenta.npz (tf-pwa phsp, ~7e-8 m_Y jitter)", "", dg_r, tdat_r, tmc_r, tf_rud, tf_rpr, n_data, n_mc, 1e-7, 5e-6, 1e-5),
                ("exact float64 phsp (m_Y=2.396 to ~1e-15)", "ex_", dg_e, tdat_e, tmc_e, tf_eud, tf_epr, len(exact_moms[0]), len(exact_moms[3]), 1e-12, 1e-10, 1e-12),
            ]:
                print(f"\n--- [{basis}] {mode} ---")
                al_pr = al[sfx + "props_d"]
                prop_rels = [float(np.max(np.abs(al_pr[i] - tf_pr[i])) / np.max(np.abs(al_pr[i]))) for i in range(8)]
                print(f"  1) Propagator BWR(d=0) max_rel = {max(prop_rels):.3e}")
                assert max(prop_rels) < 1e-12

                al_ud = al[sfx + "unit_d"]
                c_map = np.zeros(8, dtype=np.complex128)
                for i, nm in enumerate(CHAIN_NAMES):
                    c = np.vdot(tf_ud[i], al_ud[i]) / np.vdot(tf_ud[i], tf_ud[i])
                    c_map[i] = c
                    rel = float(np.max(np.abs(al_ud[i] - c * tf_ud[i])) / np.max(np.abs(al_ud[i])))
                    print(f"  2) {nm:12s}  c={c.real:+.8f}{c.imag:+.8f}j  max_rel={rel:.3e}")
                    assert rel < amp_tol
                for i1, i2 in [(2, 3), (4, 5), (6, 7)]:
                    c1_raw, c2_raw = c_map[i1] / sc_vec[i1], c_map[i2] / sc_vec[i2]
                    cdiff = abs(c1_raw - c2_raw) / abs(c1_raw)
                    print(f"     pair {CHAIN_NAMES[i1]} vs {CHAIN_NAMES[i2]} (unscaled): |c1-c2|/|c1| = {cdiff:.3e}")
                    assert cdiff < amp_tol

                for tag in ("x0", "x1"):
                    x_al = al[f"{sfx}{tag}_x"]
                    I_al_d, I_al_m = al[f"{sfx}{tag}_I_d"], al[f"{sfx}{tag}_I_m"]
                    L_al, G_al = float(al[f"{sfx}{tag}_L"]), al[f"{sfx}{tag}_grad"]
                    I_tf_d, I_tf_m, L_tf, G_tf = eval_with_grad(dg, tdat, tmc, x_al, c_map, n_d, n_m)
                    rel_Id = float(np.max(np.abs(I_al_d - I_tf_d) / I_al_d))
                    rel_Im = float(np.max(np.abs(I_al_m - I_tf_m) / I_al_m))
                    dL = abs(L_al - L_tf)
                    g_vec = float(np.linalg.norm(G_al - G_tf) / np.linalg.norm(G_al))
                    g_max = float(np.max(np.abs(G_al - G_tf)) / np.max(np.abs(G_al)))
                    print(f"  3-4) {tag:3s}: max|dI_d/I|={rel_Id:.3e}  max|dI_m/I|={rel_Im:.3e}  |dL|={dL:.3e}  grad_vec={g_vec:.3e}  grad_max={g_max:.3e}  L={L_al:.10f}")
                    assert rel_Id < 10.0 * amp_tol and rel_Im < 10.0 * amp_tol
                    assert dL < dl_tol
                    assert g_vec < gr_tol and g_max < gr_tol

        # 5) End-to-end ConfigLoader check WITH full constrains from tfpwa/config.yml
        #    (no constrains pop, no manual dec.d override).
        with open(os.path.join(CASE_DIR, "tfpwa", "config.yml"), "r") as fh:
            cfg_full = yaml.safe_load(fh)
        dat_full = os.path.join(td_r, "data.dat")
        mc_full = os.path.join(td_r, "mc.dat")
        cfg_full["data"]["data"], cfg_full["data"]["phsp"] = [dat_full], [mc_full]
        cfg_full_p = os.path.join(td_r, "cfg_full.yml")
        with open(cfg_full_p, "w") as fh:
            yaml.safe_dump(cfg_full, fh)
        cl_full = ConfigLoader(cfg_full_p)
        amp_full = cl_full.get_amplitude()
        dg_full = amp_full.decay_group
        for ch in dg_full.chains:
            for dec in ch:
                assert dec.add_covariant_term is True, f"add_covariant_term not True on {dec}"
                assert abs(dec.d - DECAY_D) < 1e-12, f"dec.d={dec.d} != {DECAY_D} on {dec}"
        n_train = len(amp_full.trainable_variables)
        assert n_train == 16, f"expected 16 trainable vars, got {n_train}"
        cl_full.set_params({
            "Y->k2_1430_13.Klk2_1430_13->Ks.Pi0_total_0r": 0.31,
            "Y->k2_1430_13.Klk2_1430_13->Ks.Pi0_total_0i": -0.42,
        })
        tot_k2_13 = complex(np.asarray(dg_full.chains[4].total()).item())
        tot_k2_23 = complex(np.asarray(dg_full.chains[5].total()).item())
        assert abs(tot_k2_13 + tot_k2_23) < 1e-15, f"signed tie mismatch: {tot_k2_13} vs {tot_k2_23}"
        # Zero only Particle.d for paper Eqs. (4.7)-(4.8) running width (leaves HelicityDecay.d intact).
        for part in dg_full.resonances:
            part.d = 0.0
        for ch in dg_full.chains:
            for dec in ch:
                assert abs(dec.d - DECAY_D) < 1e-12
        tf_data_full = cl_full.get_data("data")[0]
        I_native = np.asarray(amp_full(tf_data_full))
        tot_vec = [complex(np.asarray(ch.total()).item()) for ch in dg_full.chains]
        amp_manual = sum(tot_vec[i] * tf_rud[i] * tf_rpr[i][:, None] for i in range(len(CHAIN_META)))
        I_manual = np.sum(np.abs(amp_manual) ** 2, axis=-1)
        rel_full = float(np.max(np.abs(I_native - I_manual) / np.maximum(I_manual, 1e-300)))
        print(f"\n--- [ConfigLoader full constrains] config.yml ---")
        print(f"  trainable_vars={n_train}, dec.d={DECAY_D:.12f}, k2 total={tot_k2_13:+.6f} vs {tot_k2_23:+.6f}, amp rel={rel_full:.3e}")
        assert rel_full < 1e-13
        print("\nALL NATIVE tf-pwa@dev 3-WAY PARITY CHECKS PASSED!")


def main():
    if "--worker" in sys.argv:
        idx = sys.argv.index("--worker")
        role, workdir = sys.argv[idx + 1], sys.argv[idx + 2]
        if role == "alpha":
            _alpha_worker(workdir)
        elif role == "tfpwa":
            _tfpwa_worker(workdir)
        return

    with tempfile.TemporaryDirectory() as workdir:
        p_ks_d, p_kl_d, p_pi_d = _make_exact_phsp(500, seed=202401)
        p_ks_m, p_kl_m, p_pi_m = _make_exact_phsp(500, seed=202402)
        np.savez(
            os.path.join(workdir, "exact_mom.npz"),
            d_Ks=p_ks_d, d_Kl=p_kl_d, d_Pi0=p_pi_d,
            m_Ks=p_ks_m, m_Kl=p_kl_m, m_Pi0=p_pi_m,
        )
        print(">>> Running AlphaPWA JAX worker...")
        subprocess.run([ALPHA_PY, __file__, "--worker", "alpha", workdir], check=True)
        print(">>> Running native tf-pwa@dev TensorFlow float64 worker...")
        subprocess.run([TFPWA_PY, __file__, "--worker", "tfpwa", workdir], check=True)


if __name__ == "__main__":
    main()
