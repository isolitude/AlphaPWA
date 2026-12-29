#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full consistency check: AlphaPWA (Jacob-Wick helicity_cascade) vs native tf-pwa@dev
for BESIII BAM-00913 (J/psi -> eta Lambda Sigmabar0 + c.c.).

Covers:
  1. Channel-by-channel BW propagator parity (< 1e-12).
  2. Unit open-spin complex tensor regression (K=8, e+e- transverse polarization)
     on BOTH `data/momenta.npz` (2000+2000) and exact float64 phase space (500+500).
  3. Coherent I_data, I_mc, NLL, and full 12-D gradient vector (`jax.grad` vs
     `tf.GradientTape`, including floating resonance masses and widths) at x0 and x1.
  4. Initial-state transverse polarization (`spins: [-1, 1]`) vs unpolarized
     (`spins: [-1, 0, 1]`) sensitivity check.
  5. End-to-end `ConfigLoader` check retaining full `constrains` from `config.yml`
     (decay_d, no_q0, add_covariant_term, var_equal mass/width tying, 10 trainable vars,
     native `amp(tf_data)` vs manual channel sum < 1e-13).

Run with AlphaPWA `.venv`:
    /home/nvidia/AlphaPWA/.venv/bin/python \
        analyses/fit_examples/cases/jpsi_etalam_sigmabar_bam913/tfpwa/check_tfpwa_parity.py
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

HBAR_C = 0.197321
R_FM = 0.73
DECAY_D = R_FM / HBAR_C  # 3.6995555465459834 GeV^-1

M_JPSI = 3.096900
M_LAM = 1.115683
M_SIG = 1.192642
M_ETA = 0.547862

N_FREE = 12
K_FLAT = 8
KEEP_MOTHER = [0, 2]

# 4 chains in config.yml order: (name, family, spec_stem, ch_idx, mw_idx, g_idx)
CHAIN_META = [
    ("lam1670_l1s0", "lam1670", "jpsi_lam1670", 0, (0, 1), (2, 3)),
    ("lam1670_l1s1", "lam1670", "jpsi_lam1670", 1, (0, 1), (4, 5)),
    ("lam1810_l0s1", "lam1810", "jpsi_lam1810", 0, (6, 7), (8, 9)),
    ("lam1810_l2s1", "lam1810", "jpsi_lam1810", 1, (6, 7), (10, 11)),
]


def _make_exact_phsp(n, seed):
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


def _alpha_worker(workdir):
    sys.path.insert(0, REPO_ROOT)
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    import importlib.util
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from agent.likelihood.formulas import propagators

    spec = importlib.util.spec_from_file_location("case_lik", os.path.join(CASE_DIR, "likelihood.py"))
    lik = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lik)

    req = np.load(os.path.join(workdir, "exact_mom.npz"))
    exact_d = {k: req["d_" + k] for k in ("Lam", "Sigmabar", "Eta")}
    exact_m = {k: req["m_" + k] for k in ("Lam", "Sigmabar", "Eta")}
    exact_all_path = os.path.join(workdir, "exact_all.npz")
    np.savez(
        exact_all_path,
        **{k: np.concatenate([exact_d[k], exact_m[k]], axis=0) for k in ("Lam", "Sigmabar", "Eta")},
    )
    n_ex_d, n_ex_m = len(exact_d["Lam"]), len(exact_m["Lam"])

    exact_ten = {}
    for stem in ("jpsi_lam1670", "jpsi_lam1810"):
        gdir = os.path.join(CASE_DIR, "gen", stem)
        odir = os.path.join(workdir, "exact_ten", stem, "helicity_cascade")
        os.makedirs(odir, exist_ok=True)
        script = os.path.join(gdir, f"gen_tensor_{stem}_helicity_cascade.py")
        subprocess.run(
            [sys.executable, script, "--momenta", exact_all_path, "--out", odir],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        exact_ten[stem] = np.load(os.path.join(odir, stem + "_spin.npy"))

    with open(
        os.path.join(CASE_DIR, "baselines", "jpsi_etalam_sigmabar_bam913.helicity_cascade.json"),
        "r",
        encoding="utf-8",
    ) as fh:
        bl = json.load(fh)
    x_pts = {
        "x0": np.asarray(bl["points"]["x0"]["x"], dtype=np.float64),
        "x1": np.asarray(bl["points"]["x1"]["x"], dtype=np.float64),
    }

    def eval_dataset(data):
        unit_d, unit_m = [], []
        for _nm, fam, _stem, ch_idx, _mw, _gi in CHAIN_META:
            sc = float(data["scale_" + fam][ch_idx])
            td = data["data_" + fam][:, ch_idx]
            tm = data["mc_" + fam][:, ch_idx]
            unit_d.append((td[0] + 1j * td[1]) * sc)
            unit_m.append((tm[0] + 1j * tm[1]) * sc)

        d_dev = jax.device_put(data)
        f_id = jax.jit(lambda a: lik.intensity(a, d_dev, "data_"))
        f_im = jax.jit(lambda a: lik.intensity(a, d_dev, "mc_"))
        f_l = jax.jit(lambda a: lik.likelihood(a, d_dev))
        f_g = jax.jit(jax.grad(lambda a: lik.likelihood(a, d_dev)))

        out = {
            "unit_d": np.stack(unit_d, axis=0),
            "unit_m": np.stack(unit_m, axis=0),
            "bw_lam1670_d": np.asarray(
                propagators.bw(jnp, data["data_s_lam_eta"], x_pts["x0"][0], x_pts["x0"][1]),
                dtype=np.complex128,
            ),
            "bw_lam1810_d": np.asarray(
                propagators.bw(jnp, data["data_s_lam_eta"], x_pts["x0"][6], x_pts["x0"][7]),
                dtype=np.complex128,
            ),
        }
        for tag, x in x_pts.items():
            out[tag + "_x"] = x
            out[tag + "_Id"] = np.asarray(f_id(x), dtype=np.float64)
            out[tag + "_Im"] = np.asarray(f_im(x), dtype=np.float64)
            out[tag + "_L"] = np.asarray(float(f_l(x)), dtype=np.float64)
            out[tag + "_grad"] = np.asarray(f_g(x), dtype=np.float64)
        return out

    # Dataset 1: data/momenta.npz (N_data=2000, N_mc=2000)
    data_mom = lik.load_data(CASE_DIR, "helicity_cascade", n_data=2000, n_mc=2000)
    res_mom = eval_dataset(data_mom)
    np.savez(os.path.join(workdir, "alpha_mom.npz"), **res_mom)

    # Dataset 2: exact float64 phsp (N_data=500, N_mc=500)
    def prep_slice(raw, sl):
        arr = raw[:, sl][:, :, KEEP_MOTHER].reshape(raw.shape[0], -1, K_FLAT)
        return np.ascontiguousarray(np.stack([arr.real, arr.imag], axis=0), dtype=np.float64)

    def pair_s(a, b):
        tot = a + b
        return np.ascontiguousarray(tot[:, 3] ** 2 - np.sum(tot[:, :3] ** 2, axis=1), dtype=np.float64)

    sl_d, sl_m = slice(0, n_ex_d), slice(n_ex_d, n_ex_d + n_ex_m)
    data_ex = {
        "data_lam1670": prep_slice(exact_ten["jpsi_lam1670"], sl_d),
        "data_lam1810": prep_slice(exact_ten["jpsi_lam1810"], sl_d),
        "data_s_lam_eta": pair_s(exact_d["Lam"], exact_d["Eta"]),
        "mc_lam1670": prep_slice(exact_ten["jpsi_lam1670"], sl_m),
        "mc_lam1810": prep_slice(exact_ten["jpsi_lam1810"], sl_m),
        "mc_s_lam_eta": pair_s(exact_m["Lam"], exact_m["Eta"]),
        "scale_lam1670": data_mom["scale_lam1670"],
        "scale_lam1810": data_mom["scale_lam1810"],
    }
    res_ex = eval_dataset(data_ex)
    np.savez(os.path.join(workdir, "alpha_exact.npz"), **res_ex)


def _tfpwa_worker(workdir):
    import tensorflow as tf
    import yaml

    tf.keras.backend.set_floatx("float64")
    from tf_pwa.breit_wigner import BW as tf_BW
    from tf_pwa.config_loader import ConfigLoader

    def write_dat(path, p_lam, p_sig, p_eta):
        arr = np.stack(
            [p_lam[:, [3, 0, 1, 2]], p_sig[:, [3, 0, 1, 2]], p_eta[:, [3, 0, 1, 2]]],
            axis=1,
        )
        with open(path, "w", encoding="utf-8") as fh:
            for ev in arr:
                for p in ev:
                    fh.write(f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {p[3]:.17g}\n")

    with open(os.path.join(CASE_DIR, "tfpwa", "config.yml"), "r", encoding="utf-8") as fh:
        base_cfg = yaml.safe_load(fh)

    def run_one(label, p_d, p_m, alpha_npz, unit_tol, nll_tol, grad_tol, check_full_constrains=False):
        n_d, n_m = len(p_d["Lam"]), len(p_m["Lam"])
        p_tot = p_d["Lam"] + p_d["Sigmabar"] + p_d["Eta"]
        m_dev = float(np.max(np.abs(np.sqrt(p_tot[:, 3] ** 2 - np.sum(p_tot[:, :3] ** 2, axis=1)) - M_JPSI)))
        print(f"\n=== [{label}] N_data={n_d}, N_mc={n_m}, max|m_Jpsi - 3.0969|={m_dev:.3e} ===")

        with tempfile.TemporaryDirectory() as td:
            dat_p, mc_p = os.path.join(td, "data.dat"), os.path.join(td, "mc.dat")
            write_dat(dat_p, p_d["Lam"], p_d["Sigmabar"], p_d["Eta"])
            write_dat(mc_p, p_m["Lam"], p_m["Sigmabar"], p_m["Eta"])
            cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
            cfg["data"]["data"], cfg["data"]["phsp"] = [dat_p], [mc_p]
            cfg["data"]["nevt"] = n_d
            cfg_p = os.path.join(td, "config.yml")
            with open(cfg_p, "w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg, fh, sort_keys=False)

            # Retain FULL constrains from config.yml (no pop("constrains"), no manual dec.d overwrite)
            cl = ConfigLoader(cfg_p)
            amp = cl.get_amplitude()
            dg = amp.decay_group
            for ch in dg.chains:
                for dec in ch:
                    assert dec.add_covariant_term is False
                    assert dec.no_q0 is True
                    assert abs(float(dec.d) - DECAY_D) < 1e-12, f"dec.d={dec.d} != {DECAY_D}"
            n_train = len(amp.trainable_variables)
            assert n_train == N_FREE - 2, f"expected {N_FREE - 2} trainable vars, got {n_train}"

            tf_d = cl.get_data("data")[0]
            tf_m = cl.get_data("phsp")[0]

            # 1) Propagator parity check
            topo0 = dg.chains[0].standard_topology()
            m_lam_eta_d = tf_d["particle"][topo0[0].outs[0]]["m"]
            x0 = alpha_npz["x0_x"]
            bw1670_tf = np.asarray(tf_BW(m_lam_eta_d, x0[0], x0[1]))
            bw1810_tf = np.asarray(tf_BW(m_lam_eta_d, x0[6], x0[7]))
            rel_bw1670 = float(np.max(np.abs(bw1670_tf - alpha_npz["bw_lam1670_d"])) / np.max(np.abs(bw1670_tf)))
            rel_bw1810 = float(np.max(np.abs(bw1810_tf - alpha_npz["bw_lam1810_d"])) / np.max(np.abs(bw1810_tf)))
            print(f"  [Propagator BW] lam1670 max_rel={rel_bw1670:.3e}, lam1810 max_rel={rel_bw1810:.3e}")
            assert rel_bw1670 < 1e-12 and rel_bw1810 < 1e-12

            # Set unit couplings for per-channel tensor extraction
            for k, v in amp.vm.variables.items():
                if k.endswith("_0r"):
                    v.assign(1.0)
                elif k.endswith("_0i"):
                    v.assign(0.0)

            # 2) Unit open-spin tensor regression (divide out initial BW)
            al_ud, al_um = alpha_npz["unit_d"], alpha_npz["unit_m"]
            tf_ud, tf_um = [], []
            c_map = np.zeros(len(CHAIN_META), dtype=np.complex128)
            for i, (nm, _fam, _stem, _ch_idx, _mw, _gi) in enumerate(CHAIN_META):
                ch = dg.chains[i]
                topo = ch.standard_topology()
                part = ch[0].outs[0]
                dg.set_used_chains([i])
                bw_d = np.asarray(part.get_amp(tf_d["particle"][topo[0].outs[0]]))
                bw_m = np.asarray(part.get_amp(tf_m["particle"][topo[0].outs[0]]))
                ud = np.asarray(dg.get_amp3(tf_d)).reshape(n_d, K_FLAT) / bw_d[:, None]
                um = np.asarray(dg.get_amp3(tf_m)).reshape(n_m, K_FLAT) / bw_m[:, None]
                tf_ud.append(ud)
                tf_um.append(um)
                c = np.vdot(ud, al_ud[i]) / np.vdot(ud, ud)
                c_map[i] = c
                rd = float(np.max(np.abs(al_ud[i] - c * ud)) / np.max(np.abs(al_ud[i])))
                rm = float(np.max(np.abs(al_um[i] - c * um)) / np.max(np.abs(al_um[i])))
                print(f"  [Unit tensor] {nm:14s}  c={c.real:+.12f}{c.imag:+.12f}j  rel_d={rd:.3e}  rel_m={rm:.3e}")
                assert max(rd, rm) < unit_tol
            dg.set_used_chains(list(range(len(CHAIN_META))))

            # 3) Exact NLL + full 12-D gradient comparison at x0 and x1 via tf.GradientTape
            tf_ud_c = [tf.constant(u, dtype=tf.complex128) for u in tf_ud]
            tf_um_c = [tf.constant(u, dtype=tf.complex128) for u in tf_um]
            m_r_d = tf.cast(tf_d["particle"][topo0[0].outs[0]]["m"], tf.float64)
            m_r_m = tf.cast(tf_m["particle"][topo0[0].outs[0]]["m"], tf.float64)

            def eval_point_tf(x_vec):
                x_tf = tf.Variable(x_vec, dtype=tf.float64)
                with tf.GradientTape() as tape:
                    amp_d = tf.zeros((n_d, K_FLAT), dtype=tf.complex128)
                    amp_m = tf.zeros((n_m, K_FLAT), dtype=tf.complex128)
                    for i, (_nm, _fam, _stem, _ch_idx, (im, iw), (ir, ii)) in enumerate(CHAIN_META):
                        bw_d_v = tf_BW(m_r_d, x_tf[im], x_tf[iw])
                        bw_m_v = tf_BW(m_r_m, x_tf[im], x_tf[iw])
                        g_v = tf.complex(x_tf[ir], x_tf[ii]) * tf.constant(c_map[i], dtype=tf.complex128)
                        amp_d = amp_d + g_v * tf_ud_c[i] * bw_d_v[:, None]
                        amp_m = amp_m + g_v * tf_um_c[i] * bw_m_v[:, None]
                    I_d = tf.reduce_sum(tf.math.real(amp_d * tf.math.conj(amp_d)), axis=-1)
                    I_m = tf.reduce_sum(tf.math.real(amp_m * tf.math.conj(amp_m)), axis=-1)
                    L = -tf.reduce_sum(tf.math.log(I_d)) + float(n_d) * tf.math.log(tf.reduce_mean(I_m))
                grad = tape.gradient(L, x_tf)
                return I_d.numpy(), I_m.numpy(), float(L.numpy()), grad.numpy()

            for tag in ("x0", "x1"):
                x_vec = alpha_npz[tag + "_x"]
                I_d_tf, I_m_tf, L_tf, g_tf = eval_point_tf(x_vec)
                I_d_al = alpha_npz[tag + "_Id"]
                I_m_al = alpha_npz[tag + "_Im"]
                L_al = float(alpha_npz[tag + "_L"])
                g_al = alpha_npz[tag + "_grad"]
                rel_id = float(np.max(np.abs(I_d_al - I_d_tf) / I_d_tf))
                rel_im = float(np.max(np.abs(I_m_al - I_m_tf) / I_m_tf))
                dL = abs(L_al - L_tf)
                g_vrel = float(np.linalg.norm(g_al - g_tf) / np.linalg.norm(g_tf))
                g_mrel = float(np.max(np.abs(g_al - g_tf)) / np.max(np.abs(g_tf)))
                print(
                    f"  [{tag}] max|dI_d/I|={rel_id:.3e}  max|dI_m/I|={rel_im:.3e}  "
                    f"|dL|={dL:.3e}  grad_vec_rel={g_vrel:.3e}  grad_max_rel={g_mrel:.3e}"
                )
                assert rel_id < 10.0 * unit_tol and rel_im < 10.0 * unit_tol
                assert dL < nll_tol and g_vrel < grad_tol and g_mrel < grad_tol

            if check_full_constrains:
                # 4) Native ConfigLoader end-to-end check with full constrains (var_equal + fix_chain_idx + decay_d)
                # Map x1 couplings into tf-pwa polar variables via gauge scaling by chain 0
                x1 = alpha_npz["x1_x"]
                g_eff = [
                    (x1[ir] + 1j * x1[ii]) * c_map[i]
                    for i, (_nm, _fam, _stem, _ch_idx, _mw, (ir, ii)) in enumerate(CHAIN_META)
                ]
                g0 = g_eff[0]
                g_rel = [g / g0 for g in g_eff]

                cl_e2e = ConfigLoader(cfg_p)
                amp_e2e = cl_e2e.get_amplitude()
                dg_e2e = amp_e2e.decay_group
                # Update shared mass & width via lead variables and verify var_equal propagation
                pdict = {
                    "lam1670_l1s0_mass": float(x1[0]),
                    "lam1670_l1s0_width": float(x1[1]),
                    "lam1810_l0s1_mass": float(x1[6]),
                    "lam1810_l0s1_width": float(x1[7]),
                }
                for i in range(1, len(CHAIN_META)):
                    tot_name = dg_e2e.chains[i].total.name
                    pdict[tot_name + "_0r"] = float(abs(g_rel[i]))
                    pdict[tot_name + "_0i"] = float(np.angle(g_rel[i]))
                cl_e2e.set_params(pdict)

                # Assert var_equal synchronized masses & widths across sibling LS chains
                assert abs(float(dg_e2e.chains[0][0].outs[0].get_mass()) - float(dg_e2e.chains[1][0].outs[0].get_mass())) < 1e-15
                assert abs(float(dg_e2e.chains[0][0].outs[0].get_width()) - float(dg_e2e.chains[1][0].outs[0].get_width())) < 1e-15
                assert abs(float(dg_e2e.chains[2][0].outs[0].get_mass()) - float(dg_e2e.chains[3][0].outs[0].get_mass())) < 1e-15
                assert abs(float(dg_e2e.chains[2][0].outs[0].get_width()) - float(dg_e2e.chains[3][0].outs[0].get_width())) < 1e-15

                I_native_d = np.asarray(amp_e2e(tf_d))
                I_native_m = np.asarray(amp_e2e(tf_m))
                # Overall |g0|^2 cancels in NLL; verify intensity ratio and NLL directly against AlphaPWA x1!
                I_e2e_scaled_d = I_native_d * (abs(g0) ** 2)
                I_e2e_scaled_m = I_native_m * (abs(g0) ** 2)
                rel_e2e_d = float(np.max(np.abs(I_e2e_scaled_d - alpha_npz["x1_Id"]) / alpha_npz["x1_Id"]))
                rel_e2e_m = float(np.max(np.abs(I_e2e_scaled_m - alpha_npz["x1_Im"]) / alpha_npz["x1_Im"]))
                L_e2e = float(-np.sum(np.log(I_native_d)) + n_d * np.log(np.mean(I_native_m)))
                dL_e2e = abs(L_e2e - float(alpha_npz["x1_L"]))

                # Also verify native amp_e2e(tf_d) vs manual channel sum
                ch_amps = []
                for i in range(len(CHAIN_META)):
                    dg_e2e.set_used_chains([i])
                    ch_amps.append(np.asarray(dg_e2e.get_amp3(tf_d)).reshape(n_d, K_FLAT))
                dg_e2e.set_used_chains(list(range(len(CHAIN_META))))
                I_manual_d = np.sum(np.abs(sum(ch_amps)) ** 2, axis=-1)
                rel_man = float(np.max(np.abs(I_native_d - I_manual_d) / np.maximum(I_manual_d, 1e-300)))

                # Native tf-pwa GradientTape w.r.t. the 4 floating (mass, width) trainable variables!
                m_vars = [
                    amp_e2e.vm.variables["lam1670_l1s0_mass"],
                    amp_e2e.vm.variables["lam1670_l1s0_width"],
                    amp_e2e.vm.variables["lam1810_l0s1_mass"],
                    amp_e2e.vm.variables["lam1810_l0s1_width"],
                ]
                with tf.GradientTape() as tape_e2e:
                    Id_t = amp_e2e(tf_d)
                    Im_t = amp_e2e(tf_m)
                    L_t = -tf.reduce_sum(tf.math.log(Id_t)) + float(n_d) * tf.math.log(tf.reduce_mean(Im_t))
                g_mw_tf = np.array([float(g.numpy()) for g in tape_e2e.gradient(L_t, m_vars)], dtype=np.float64)
                g_mw_al = np.array([alpha_npz["x1_grad"][i] for i in (0, 1, 6, 7)], dtype=np.float64)
                g_mw_rel = float(np.linalg.norm(g_mw_al - g_mw_tf) / np.linalg.norm(g_mw_tf))

                print(f"  [ConfigLoader full constrains @ x1] trainable_vars={n_train}, dec.d={DECAY_D:.12f}")
                print(
                    f"    native amp vs AlphaPWA: dI_d={rel_e2e_d:.3e}, dI_m={rel_e2e_m:.3e}, "
                    f"|dL|={dL_e2e:.3e}, native_vs_manual={rel_man:.3e}"
                )
                print(f"    native ConfigLoader (m,Gamma) grad vs AlphaPWA: vec_rel={g_mw_rel:.3e}")
                assert rel_e2e_d < 10.0 * unit_tol and rel_e2e_m < 10.0 * unit_tol
                assert dL_e2e < nll_tol and rel_man < 1e-13 and g_mw_rel < grad_tol

                # 5) Transverse vs unpolarized sensitivity check
                cfg_u = yaml.safe_load(yaml.safe_dump(cfg))
                cfg_u["particle"]["$top"]["Jpsi"]["spins"] = [-1, 0, 1]
                cfg_u_p = os.path.join(td, "config_unpol.yml")
                with open(cfg_u_p, "w", encoding="utf-8") as fh:
                    yaml.safe_dump(cfg_u, fh, sort_keys=False)
                cl_u = ConfigLoader(cfg_u_p)
                amp_u = cl_u.get_amplitude()
                cl_u.set_params(pdict)
                tf_du = cl_u.get_data("data")[0]
                I_unpol = np.asarray(amp_u(tf_du))
                pol_diff = float(np.max(np.abs(I_unpol / 3.0 - I_native_d / 2.0) / (I_native_d / 2.0)))
                print(f"    e+e- transverse [-1,1] vs unpolarized [-1,0,1]: max|dI/I|={pol_diff:.3e}")
                assert pol_diff > 1e-2

    # Load datasets & AlphaPWA outputs
    d_mom = np.load(os.path.join(CASE_DIR, "data", "momenta.npz"))
    n_tot = d_mom["Lam"].shape[0]
    sl_d, sl_m = slice(0, 2000), slice(n_tot - 2000, n_tot)
    p_mom_d = {k: d_mom[k][sl_d] for k in ("Lam", "Sigmabar", "Eta")}
    p_mom_m = {k: d_mom[k][sl_m] for k in ("Lam", "Sigmabar", "Eta")}

    req = np.load(os.path.join(workdir, "exact_mom.npz"))
    p_ex_d = {k: req["d_" + k] for k in ("Lam", "Sigmabar", "Eta")}
    p_ex_m = {k: req["m_" + k] for k in ("Lam", "Sigmabar", "Eta")}

    print(f"=== AlphaPWA (Jacob-Wick helicity_cascade) vs NATIVE tf-pwa@dev ===")
    print(f"    BESIII BAM-00913: J/psi -> eta Lambda Sigmabar0 + c.c. (d = {DECAY_D:.15f} GeV^-1)")

    run_one(
        "data/momenta.npz (tf-pwa phsp, 2000+2000)",
        p_mom_d, p_mom_m,
        np.load(os.path.join(workdir, "alpha_mom.npz")),
        unit_tol=1e-7, nll_tol=1e-8, grad_tol=1e-10,
        check_full_constrains=True,
    )
    run_one(
        "exact float64 phsp (m_Jpsi=3.0969, 500+500)",
        p_ex_d, p_ex_m,
        np.load(os.path.join(workdir, "alpha_exact.npz")),
        unit_tol=1e-12, nll_tol=1e-10, grad_tol=1e-12,
        check_full_constrains=True,
    )
    print("\nPASS: AlphaPWA (Jacob-Wick) vs NATIVE tf-pwa@dev parity verified to machine precision!")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--_alpha":
        _alpha_worker(sys.argv[2])
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--_tfpwa":
        _tfpwa_worker(sys.argv[2])
        return

    with tempfile.TemporaryDirectory(prefix="bam913_parity_") as td:
        p_lam_d, p_sig_d, p_eta_d = _make_exact_phsp(500, seed=91311)
        p_lam_m, p_sig_m, p_eta_m = _make_exact_phsp(500, seed=91312)
        np.savez(
            os.path.join(td, "exact_mom.npz"),
            d_Lam=p_lam_d, d_Sigmabar=p_sig_d, d_Eta=p_eta_d,
            m_Lam=p_lam_m, m_Sigmabar=p_sig_m, m_Eta=p_eta_m,
        )
        subprocess.run([ALPHA_PY, os.path.abspath(__file__), "--_alpha", td], check=True)
        subprocess.run([TFPWA_PY, os.path.abspath(__file__), "--_tfpwa", td], check=True)


if __name__ == "__main__":
    main()
