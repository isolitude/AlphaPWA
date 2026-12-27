#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full 3-way consistency check: AlphaPWA (cartesian & helicity_cascade) vs native tf-pwa@dev
for BESIII BAM-00670 (PRL 134, 191901 (2025)): psi(3686) -> phi eta eta' (phi -> K+ K-).

Checks (at AlphaPWA kernel barrier radius R = 1.0 fm, decay_d = 1 / 0.197321 GeV^-1):
  1) Per-channel propagators (BWR_tf_s2 l=1, BWR_tf_s2 l=0, BW, none, all * narrow phi BW)
  2) Per-channel unit tensor complex regression (cartesian & helicity_cascade) on both
     data/momenta.npz (tf-pwa phsp) and exact float64 4-body phsp (max|m_psi - 3.68610| ~ 1e-15)
  3) x0 & x1 intensity (I_data, I_mc), NLL, and full 42-dim gradient vector (jax.grad vs tf.GradientTape)
  4) End-to-end ConfigLoader check keeping full constrains from tfpwa/config.yml
     (trainable_vars == 40, dec.d == 5.067884310336964, amp(tf_data) vs manual < 1e-13).

Run with AlphaPWA `.venv`:
    /home/nvidia/AlphaPWA/.venv/bin/python analyses/fit_examples/cases/psi_phietaetap_bam670/tfpwa/check_tfpwa_parity.py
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

M_PSI = 3.68610
M_KP = 0.493677
M_KM = 0.493677
M_ETA = 0.547862
M_ETAP = 0.95778
M_PHI = 1.019461
G_PHI = 0.004249

SPEC_STEMS = (
    "psi_phietaetap_v_etap",
    "psi_phietaetap_h1_etap",
    "psi_phietaetap_v_eta",
    "psi_phietaetap_h1_eta",
    "psi_phietaetap_phif0",
)
FAMILY_NAMES = (
    "phi_2170_etap",
    "x_2300_etap",
    "phi_2170_eta",
    "h1_1900_eta",
    "x_2300_eta",
    "phsp",
)

# 16 chains in tf-pwa config.yml order -> (name, family, spec_stem, ch_idx, coup_re_idx, coup_im_idx)
CHAIN_META = [
    ("phi2170_etap",   "phi_2170_etap", "psi_phietaetap_v_etap",  0,  2,  3),
    ("x2300_etap_SS",  "x_2300_etap",   "psi_phietaetap_h1_etap", 0,  6,  7),
    ("x2300_etap_SD",  "x_2300_etap",   "psi_phietaetap_h1_etap", 1,  8,  9),
    ("x2300_etap_DS",  "x_2300_etap",   "psi_phietaetap_h1_etap", 2, 10, 11),
    ("x2300_etap_DD",  "x_2300_etap",   "psi_phietaetap_h1_etap", 3, 12, 13),
    ("phi2170_eta",    "phi_2170_eta",  "psi_phietaetap_v_eta",   0, 16, 17),
    ("h1_1900_eta_SS", "h1_1900_eta",   "psi_phietaetap_h1_eta",  0, 20, 21),
    ("h1_1900_eta_SD", "h1_1900_eta",   "psi_phietaetap_h1_eta",  1, 22, 23),
    ("h1_1900_eta_DS", "h1_1900_eta",   "psi_phietaetap_h1_eta",  2, 24, 25),
    ("h1_1900_eta_DD", "h1_1900_eta",   "psi_phietaetap_h1_eta",  3, 26, 27),
    ("x2300_eta_SS",   "x_2300_eta",    "psi_phietaetap_h1_eta",  0, 30, 31),
    ("x2300_eta_SD",   "x_2300_eta",    "psi_phietaetap_h1_eta",  1, 32, 33),
    ("x2300_eta_DS",   "x_2300_eta",    "psi_phietaetap_h1_eta",  2, 34, 35),
    ("x2300_eta_DD",   "x_2300_eta",    "psi_phietaetap_h1_eta",  3, 36, 37),
    ("f0_nr_S",        "phsp",          "psi_phietaetap_phif0",   0, 38, 39),
    ("f0_nr_D",        "phsp",          "psi_phietaetap_phif0",   1, 40, 41),
]


def _make_exact_4body_phsp(n, seed):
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
    exact_d = {k: req["d_" + k] for k in ("Kp", "Km", "Eta", "Etap")}
    exact_m = {k: req["m_" + k] for k in ("Kp", "Km", "Eta", "Etap")}
    exact_all_path = os.path.join(workdir, "exact_all.npz")
    np.savez(
        exact_all_path,
        **{k: np.concatenate([exact_d[k], exact_m[k]], axis=0) for k in ("Kp", "Km", "Eta", "Etap")},
    )
    n_ex_d, n_ex_m = len(exact_d["Kp"]), len(exact_m["Kp"])

    exact_ten = {}
    for stem in SPEC_STEMS:
        gdir = os.path.join(CASE_DIR, "gen", stem)
        for basis, kind, fn_sfx in [
            ("cartesian", "covariant", "_kk.npy"),
            ("helicity_cascade", "helicity_cascade", "_hel.npy"),
        ]:
            odir = os.path.join(workdir, "exact_ten", stem, basis)
            os.makedirs(odir, exist_ok=True)
            script = os.path.join(gdir, f"gen_tensor_{stem}_{kind}.py")
            subprocess.run(
                [sys.executable, script, "--momenta", exact_all_path, "--out", odir],
                check=True, stdout=subprocess.DEVNULL,
            )
            exact_ten[(stem, basis)] = np.load(os.path.join(odir, stem + fn_sfx))

    with open(os.path.join(CASE_DIR, "baselines", "psi_phietaetap_bam670.cartesian.json")) as fh:
        bl_cart = json.load(fh)
    with open(os.path.join(CASE_DIR, "baselines", "psi_phietaetap_bam670.helicity_cascade.json")) as fh:
        bl_hc = json.load(fh)

    def eval_dataset(basis, data, x_points):
        is_hc = basis == "helicity_cascade"
        unit_d, unit_m = [], []
        for _nm, fam, stem, ch_idx, _ir, _ii in CHAIN_META:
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
        s_phi, s_pe, s_pep = s_d[0], s_d[1], s_d[2]
        x0 = x_points["x0"]
        f_phi = np.asarray(propagators.bw(jnp, s_phi, M_PHI, G_PHI))
        f_v_pe = np.asarray(propagators.bwr_tf_s2(jnp, s_pe, s_phi, x0[0], x0[1], l=1, d=0.0, m1_ref=M_PHI, m2=M_ETA)) * f_phi
        f_x_pe = np.asarray(propagators.bwr_tf_s2(jnp, s_pe, s_phi, x0[4], x0[5], l=0, d=0.0, m1_ref=M_PHI, m2=M_ETA)) * f_phi
        f_v_pep = np.asarray(propagators.bwr_tf_s2(jnp, s_pep, s_phi, x0[14], x0[15], l=1, d=0.0, m1_ref=M_PHI, m2=M_ETAP)) * f_phi
        f_h_pep = np.asarray(propagators.bw(jnp, s_pep, x0[18], x0[19])) * f_phi
        f_x_pep = np.asarray(propagators.bwr_tf_s2(jnp, s_pep, s_phi, x0[28], x0[29], l=0, d=0.0, m1_ref=M_PHI, m2=M_ETAP)) * f_phi
        props_d = np.stack([
            f_v_pe,
            f_x_pe, f_x_pe, f_x_pe, f_x_pe,
            f_v_pep,
            f_h_pep, f_h_pep, f_h_pep, f_h_pep,
            f_x_pep, f_x_pep, f_x_pep, f_x_pep,
            f_phi, f_phi,
        ], axis=0)
        return unit_d, unit_m, props_d, pts_out

    def _inv(*vecs):
        t = sum(vecs)
        return t[:, 3] ** 2 - np.sum(t[:, :3] ** 2, axis=1)

    for basis, bl in [("cartesian", bl_cart), ("helicity_cascade", bl_hc)]:
        x0 = np.asarray(bl["points"]["x0"]["x"], dtype=np.float64)
        x1 = np.asarray(bl["points"]["x1"]["x"], dtype=np.float64)
        x_pts = {"x0": x0, "x1": x1}

        data_real = lik.load_data(CASE_DIR, basis, 2000, 2000)
        ud, um, pd, pts = eval_dataset(basis, data_real, x_pts)

        keep = [0, 2] if basis == "helicity_cascade" else [0, 1]
        data_ex = {"scale_" + fam: data_real["scale_" + fam] for fam in FAMILY_NAMES}
        for prefix, sl, md in [("data_", slice(0, n_ex_d), exact_d), ("mc_", slice(n_ex_d, n_ex_d + n_ex_m), exact_m)]:
            for stem in SPEC_STEMS:
                t = exact_ten[(stem, basis)][:, sl][..., keep]
                if np.iscomplexobj(t):
                    t = np.stack([t.real, t.imag], axis=0)
                data_ex[prefix + stem] = np.ascontiguousarray(t)
            data_ex[prefix + "s"] = np.ascontiguousarray(np.stack([
                _inv(md["Kp"], md["Km"]),
                _inv(md["Kp"], md["Km"], md["Eta"]),
                _inv(md["Kp"], md["Km"], md["Etap"]),
            ], axis=0))
        ud_e, um_e, pd_e, pts_e = eval_dataset(basis, data_ex, x_pts)

        sc_vec = np.array([float(data_real["scale_" + fam][ch_idx])
                           for _nm, fam, _st, ch_idx, _ir, _ii in CHAIN_META], dtype=np.float64)
        save_d = {
            "unit_d": np.stack(ud), "unit_m": np.stack(um), "props_d": pd, "scales": sc_vec,
            "ex_unit_d": np.stack(ud_e), "ex_unit_m": np.stack(um_e), "ex_props_d": pd_e,
        }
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
    from tf_pwa.amp.core import rename_data_dict
    from tf_pwa.breit_wigner import BW, BWR
    from tf_pwa.config_loader import ConfigLoader

    print("Using tf-pwa from:", tf_pwa.__file__, "version:",
          getattr(tf_pwa.version, "__version__", "dev") if hasattr(tf_pwa, "version") else "dev")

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

    def build_tfpwa_dataset(p_kp_d, p_km_d, p_eta_d, p_etap_d,
                            p_kp_m, p_km_m, p_eta_m, p_etap_m, td):
        with open(os.path.join(CASE_DIR, "tfpwa", "config.yml"), "r") as fh:
            cfg = yaml.safe_load(fh)
        cfg.pop("constrains", None)
        dat_p, mc_p = os.path.join(td, "data.dat"), os.path.join(td, "mc.dat")
        write_dat(dat_p, p_kp_d, p_km_d, p_eta_d, p_etap_d)
        write_dat(mc_p, p_kp_m, p_km_m, p_eta_m, p_etap_m)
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
        for part in dg.resonances:
            part.d = 0.0
        for k, v in amp.vm.variables.items():
            if k.endswith("_0r"):
                v.assign(1.0)
            elif k.endswith("_0i"):
                v.assign(0.0)
        return cl, amp, dg, cl.get_data("data")[0], cl.get_data("phsp")[0]

    def _chain_data_dicts(dg, ch, tdat):
        """Map canonical topology dicts in `tdat` onto `ch`'s concrete particles/decays."""
        chain_maps = dg.get_chains_map((ch,))
        cmap = next(c[ch] for c in chain_maps if ch in c)
        topo = ch.standard_topology()
        data_decay_i = next(v for k, v in tdat["decay"].items() if k == topo)
        data_c = rename_data_dict(data_decay_i, cmap)
        data_p = rename_data_dict(tdat["particle"], cmap)
        return data_p, data_c

    def _chain_prop_init(dg, ch, tdat):
        """Evaluate initial combined propagator (R * phi) for a single tf-pwa chain."""
        data_p, data_c = _chain_data_dicts(dg, ch, tdat)
        return ch.get_amp_particle(data_p, data_c, all_data=tdat)

    def eval_with_grad(dg, tf_data, tf_mc, x_alpha, c_map, tf_ud, tf_um, n_data, n_mc):
        x_tf = tf.Variable(x_alpha, dtype=tf.float64)

        def get_m_dict(tdat):
            ch0, ch5 = dg.chains[0], dg.chains[5]
            dp0, dc0 = _chain_data_dicts(dg, ch0, tdat)
            dp5, dc5 = _chain_data_dicts(dg, ch5, tdat)
            p_phi = next(p for p in ch0.inner if str(p) == "phi")
            p_pe = next(p for p in ch0.inner if str(p) == "phi2170_etap")
            p_pep = next(p for p in ch5.inner if str(p) == "phi2170_eta")
            d_pe = next(d for d in ch0 if d.core == p_pe)
            d_pep = next(d for d in ch5 if d.core == p_pep)
            return (
                dp0[p_phi]["m"],
                dp0[p_pe]["m"],
                dp5[p_pep]["m"],
                dc0[d_pe]["|q|2"],
                dc5[d_pep]["|q|2"],
            )

        md_d = get_m_dict(tf_data)
        md_m = get_m_dict(tf_mc)
        ud_tf = [tf.constant(tf_ud[i], dtype=tf.complex128) for i in range(16)]
        um_tf = [tf.constant(tf_um[i], dtype=tf.complex128) for i in range(16)]
        c_tf = [tf.constant(c_map[i], dtype=tf.complex128) for i in range(16)]

        def eval_props(md):
            m_phi, m_pe, m_pep, q2_pe, q2_pep = md
            f_phi = BW(m_phi, tf.constant(M_PHI, tf.float64), tf.constant(G_PHI, tf.float64))

            def bwr_s2(m_res, q2_in, m_var, w_var, lv, m2_val):
                q02 = (m_var * m_var - (M_PHI + m2_val) ** 2) * (m_var * m_var - (M_PHI - m2_val) ** 2) / (4.0 * m_var * m_var)
                return BWR(m_res, m_var, w_var, tf.sqrt(q2_in), tf.sqrt(q02), lv, 0.0)

            f_v_pe = bwr_s2(m_pe, q2_pe, x_tf[0], x_tf[1], 1, M_ETA) * f_phi
            f_x_pe = bwr_s2(m_pe, q2_pe, x_tf[4], x_tf[5], 0, M_ETA) * f_phi
            f_v_pep = bwr_s2(m_pep, q2_pep, x_tf[14], x_tf[15], 1, M_ETAP) * f_phi
            f_h_pep = BW(m_pep, x_tf[18], x_tf[19]) * f_phi
            f_x_pep = bwr_s2(m_pep, q2_pep, x_tf[28], x_tf[29], 0, M_ETAP) * f_phi
            return [
                f_v_pe,
                f_x_pe, f_x_pe, f_x_pe, f_x_pe,
                f_v_pep,
                f_h_pep, f_h_pep, f_h_pep, f_h_pep,
                f_x_pep, f_x_pep, f_x_pep, f_x_pep,
                f_phi, f_phi,
            ]

        with tf.GradientTape() as tape:
            pr_d = eval_props(md_d)
            pr_m = eval_props(md_m)
            amp_d_tot = tf.zeros((n_data, 2), dtype=tf.complex128)
            amp_m_tot = tf.zeros((n_mc, 2), dtype=tf.complex128)
            for i, (_nm, _fam, _stem, _chi, ir, ii) in enumerate(CHAIN_META):
                g_tf = tf.complex(x_tf[ir], x_tf[ii]) * c_tf[i]
                amp_d_tot = amp_d_tot + g_tf * pr_d[i][:, None] * ud_tf[i]
                amp_m_tot = amp_m_tot + g_tf * pr_m[i][:, None] * um_tf[i]
            I_d = tf.reduce_sum(tf.math.real(amp_d_tot * tf.math.conj(amp_d_tot)), axis=-1)
            I_m = tf.reduce_sum(tf.math.real(amp_m_tot * tf.math.conj(amp_m_tot)), axis=-1)
            L = -tf.reduce_sum(tf.math.log(I_d)) + float(n_data) * tf.math.log(tf.reduce_mean(I_m))
        grad = tape.gradient(L, x_tf)
        return I_d.numpy(), I_m.numpy(), float(L.numpy()), grad.numpy()

    d = np.load(os.path.join(CASE_DIR, "data", "momenta.npz"))
    n_data, n_mc = 2000, 2000
    n_tot = len(d["Kp"])
    real_moms = (
        d["Kp"][:n_data], d["Km"][:n_data], d["Eta"][:n_data], d["Etap"][:n_data],
        d["Kp"][n_tot - n_mc:], d["Km"][n_tot - n_mc:], d["Eta"][n_tot - n_mc:], d["Etap"][n_tot - n_mc:],
    )
    ex = np.load(os.path.join(workdir, "exact_mom.npz"))
    exact_moms = (
        ex["d_Kp"], ex["d_Km"], ex["d_Eta"], ex["d_Etap"],
        ex["m_Kp"], ex["m_Km"], ex["m_Eta"], ex["m_Etap"],
    )

    with tempfile.TemporaryDirectory() as td_r, tempfile.TemporaryDirectory() as td_e:
        print("=== Native tf-pwa@dev (add_covariant_term=True, R = 1.0 fm, decay_d = %.12f, BWR d = 0.0) ===" % DECAY_D)
        _cl_r, _amp_r, dg_r, tdat_r, tmc_r = build_tfpwa_dataset(*real_moms, td_r)
        _cl_e, _amp_e, dg_e, tdat_e, tmc_e = build_tfpwa_dataset(*exact_moms, td_e)

        def extract_unit_and_props(dg, tdat, tmc, n_d, n_m):
            ud, um, pr = [], [], []
            for i, ch in enumerate(dg.chains):
                bw_d = np.asarray(_chain_prop_init(dg, ch, tdat))
                bw_m = np.asarray(_chain_prop_init(dg, ch, tmc))
                dg.set_used_chains([i])
                ud.append(np.asarray(dg.get_amp3(tdat)).reshape(n_d, 2) / bw_d[:, None])
                um.append(np.asarray(dg.get_amp3(tmc)).reshape(n_m, 2) / bw_m[:, None])
                pr.append(bw_d)
            dg.set_used_chains(list(range(len(CHAIN_META))))
            return np.stack(ud), np.stack(um), np.stack(pr)

        tf_rud, tf_rum, tf_rpr = extract_unit_and_props(dg_r, tdat_r, tmc_r, n_data, n_mc)
        tf_eud, tf_eum, tf_epr = extract_unit_and_props(dg_e, tdat_e, tmc_e, len(exact_moms[0]), len(exact_moms[4]))

        for basis in ("cartesian", "helicity_cascade"):
            al = np.load(os.path.join(workdir, f"alpha_{basis}.npz"))
            sc_vec = al["scales"]
            print(f"\n==================== BASIS = {basis} (N_FREE = 42, 6 families / 16 channels) ====================")
            for mode, sfx, dg, tdat, tmc, tf_ud, tf_um, tf_pr, n_d, n_m, amp_tol, dl_tol, gr_tol in [
                ("data/momenta.npz (tf-pwa phsp)", "", dg_r, tdat_r, tmc_r, tf_rud, tf_rum, tf_rpr, n_data, n_mc, 1e-7, 5e-6, 1e-5),
                ("exact float64 phsp (m_psi=3.68610 to ~1e-15)", "ex_", dg_e, tdat_e, tmc_e, tf_eud, tf_eum, tf_epr, len(exact_moms[0]), len(exact_moms[4]), 1e-12, 1e-10, 1e-12),
            ]:
                print(f"\n--- [{basis}] {mode} ---")
                al_pr = al[sfx + "props_d"]
                prop_rels = [float(np.max(np.abs(al_pr[i] - tf_pr[i])) / np.max(np.abs(al_pr[i]))) for i in range(16)]
                print(f"  1) Propagator (BWR_tf_s2 / BW / none * phi BW) max_rel = {max(prop_rels):.3e}")
                assert max(prop_rels) < 1e-12

                al_ud = al[sfx + "unit_d"]
                c_map = np.zeros(16, dtype=np.complex128)
                for i, (nm, _fam, _st, _chi, _ir, _ii) in enumerate(CHAIN_META):
                    c = np.vdot(tf_ud[i], al_ud[i]) / np.vdot(tf_ud[i], tf_ud[i])
                    c_map[i] = c
                    rel = float(np.max(np.abs(al_ud[i] - c * tf_ud[i])) / np.max(np.abs(al_ud[i])))
                    print(f"  2) {nm:16s}  c={c.real:+.8f}{c.imag:+.8f}j  max_rel={rel:.3e}")
                    assert rel < amp_tol

                # Unscaled SS constants across the three 1+- families (l_top=l_in=0, B'_0 === 1)
                for i1, i2 in [(1, 6), (6, 10)]:
                    c1_raw, c2_raw = c_map[i1] / sc_vec[i1], c_map[i2] / sc_vec[i2]
                    cdiff = abs(c1_raw - c2_raw) / abs(c1_raw)
                    print(f"     pair {CHAIN_META[i1][0]} vs {CHAIN_META[i2][0]} (unscaled): |c1-c2|/|c1| = {cdiff:.3e}")
                    assert cdiff < amp_tol

                for tag in ("x0", "x1"):
                    x_al = al[f"{sfx}{tag}_x"]
                    I_al_d, I_al_m = al[f"{sfx}{tag}_I_d"], al[f"{sfx}{tag}_I_m"]
                    L_al, G_al = float(al[f"{sfx}{tag}_L"]), al[f"{sfx}{tag}_grad"]
                    I_tf_d, I_tf_m, L_tf, G_tf = eval_with_grad(dg, tdat, tmc, x_al, c_map, tf_ud, tf_um, n_d, n_m)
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
        assert n_train == 40, f"expected 40 trainable vars (42 - 2), got {n_train}"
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
        print(f"  trainable_vars={n_train}, dec.d={DECAY_D:.12f}, amp rel={rel_full:.3e}")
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

    if not os.path.exists(TFPWA_PY):
        raise SystemExit(
            f"tf-pwa python not found at {TFPWA_PY}; set TFPWA_PYTHON or create .venv_tfpwa"
        )

    with tempfile.TemporaryDirectory() as workdir:
        p_kp_d, p_km_d, p_eta_d, p_etap_d = _make_exact_4body_phsp(500, seed=20250513)
        p_kp_m, p_km_m, p_eta_m, p_etap_m = _make_exact_4body_phsp(500, seed=20250514)
        np.savez(
            os.path.join(workdir, "exact_mom.npz"),
            d_Kp=p_kp_d, d_Km=p_km_d, d_Eta=p_eta_d, d_Etap=p_etap_d,
            m_Kp=p_kp_m, m_Km=p_km_m, m_Eta=p_eta_m, m_Etap=p_etap_m,
        )
        print(">>> Running AlphaPWA JAX worker...")
        subprocess.run([ALPHA_PY, __file__, "--worker", "alpha", workdir], check=True)
        print(">>> Running native tf-pwa@dev TensorFlow float64 worker...")
        subprocess.run([TFPWA_PY, __file__, "--worker", "tfpwa", workdir], check=True)


if __name__ == "__main__":
    main()
