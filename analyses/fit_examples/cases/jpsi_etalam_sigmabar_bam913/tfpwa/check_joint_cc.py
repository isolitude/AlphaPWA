#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simultaneous (joint) charge-conjugate fit & parity verification for BESIII BAM-00913:
    Mode 1:      J/psi -> eta Lambda    Sigmabar0  (Lambda*    -> Lambda    eta)
    Mode 2 (cc): J/psi -> eta Lambar    Sigma0     (Lambar*    -> Lambar    eta)

Matches the paper's combined fit (PRD Sec. IV.A / Memo Sec. 3.5.2):
    -ln L_joint(theta) = -ln L_1(theta; D_1, MC_1) - ln L_2(theta; D_2, MC_2)
where both decay modes share the exact same 12 real parameters (4 resonance mass/width
parameters + 4 complex partial-wave couplings, i.e. 10 trainable vars in tf-pwa after
fixing chain-0 gauge) while each mode uses its own data sample and its own efficiency-
accepted MC normalization integral.

Covers:
  1. Explicit antifermion tensor & C/CP symmetry verification:
     - Emit AlphaPWA Jacob-Wick tensors from explicit antifermion specs
       (Lambar: 1/2-, Sigma: 1/2+, lambar1670: 1/2+, lambar1810: 1/2-, check_channels=true).
     - Verify exact C-conjugate tensor equality (Mode 2 == Mode 1 on identical 4-momenta)
       and CP-conjugate (p -> -p) intensity invariance (< 1e-14).
     - Verify per-channel Mode 2 unit-tensor parity vs native tf-pwa `config_cc.yml` (< 1e-12).
  2. Joint NLL & full 12-D / native 10-D gradient parity vs native tf-pwa `MultiConfig`:
     - Construct independent Mode 1 and Mode 2 samples with DIFFERENT sample sizes
       (N_D1 != N_D2, N_M1 != N_M2) and DIFFERENT detector acceptances eps_1(xi) != eps_2(xi).
     - Verify native `MultiConfig([config.yml, config_cc.yml], total_same=True)` has
       exact 10 shared trainable variables (all masses, widths, and couplings synchronized).
     - Verify joint NLL, full 12-D gradient (jax.grad vs tf.GradientTape), and native 10-D
       `CombineFCN.get_nll_grad()` (6 polar couplings + 4 floating m/Gamma) to machine precision.
     - Verify central finite-difference gradient, exact global scale & global phase gauge
       zero-directions, 2-device JAX sharding parity, and non-triviality of separate MC
       integrals vs naive pooling when eps_1 != eps_2.
  3. End-to-end joint MLE fit & parameter recovery (AlphaPWA JAX vs native tf-pwa MultiConfig):
     - Generate hit-and-miss signal toy data for both modes (eps_1 != eps_2) from paper-nominal
       Lambda(1670) / Lambda(1810) parameters and independent accepted MC integrals.
     - Run joint MLE optimization from perturbed starting values in BOTH AlphaPWA JAX and
       native tf-pwa `MultiConfig` (`CombineFCN`), plus single-mode fits (Mode 1, Mode 2).
     - Verify optimizer convergence parity (NLL, masses, widths, relative couplings, fit
       fractions), unbiased parameter recovery within statistical pulls, and strictly tighter
       Hessian uncertainties from the joint fit than from either single mode alone.

Run with AlphaPWA `.venv`:
    /home/nvidia/AlphaPWA/.venv/bin/python \
        analyses/fit_examples/cases/jpsi_etalam_sigmabar_bam913/tfpwa/check_joint_cc.py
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

# 4 chains in config order: (m1_name, m2_name, family, ch_idx, (im, iw), (ir, ii))
CHAIN_META = [
    ("lam1670_l1s0", "lambar1670_l1s0", "lam1670", 0, (0, 1), (2, 3)),
    ("lam1670_l1s1", "lambar1670_l1s1", "lam1670", 1, (0, 1), (4, 5)),
    ("lam1810_l0s1", "lambar1810_l0s1", "lam1810", 0, (6, 7), (8, 9)),
    ("lam1810_l2s1", "lambar1810_l2s1", "lam1810", 1, (6, 7), (10, 11)),
]

CC_SPEC_LAMBAR1670 = f"""# Charge-conjugate mode: J/psi(1--) -> Lambar(1670)(1/2+) + Sigma0(1/2+), Lambar(1670) -> Lambar(1/2-) + eta(0-)
[chain]
name = "jpsi_lambar1670"
top = "Jpsi"
l_max = 3
check_channels = true
psi_from = "event"

[input]
keys = ["Lambar", "Sigma", "Eta"]
layout = "x,y,z,E"

[particles.Jpsi]
J = 1
mass = {M_JPSI:.6f}
parity = -1
daughters = ["lambar1670", "Sigma"]
barrier_radius = {DECAY_D:.16f}
barrier_no_q0 = true
barrier_factor_norm = false

[particles.lambar1670]
J = 0.5
mass = 1.6688
parity = 1
daughters = ["Lambar", "Eta"]
barrier_radius = {DECAY_D:.16f}
barrier_no_q0 = true
barrier_factor_norm = false

[particles.Lambar]
J = 0.5
mass = {M_LAM:.6f}
parity = -1

[particles.Sigma]
J = 0.5
mass = {M_SIG:.6f}
parity = 1

[particles.Eta]
J = 0
mass = {M_ETA:.6f}
parity = -1

[[channel]]
name = "lambar1670_l1s0"
l = 1
s = 0
ls = {{ Jpsi = [[1, 0]], lambar1670 = [[0, 0.5]] }}

[[channel]]
name = "lambar1670_l1s1"
l = 1
s = 1
ls = {{ Jpsi = [[1, 1]], lambar1670 = [[0, 0.5]] }}

[[basis]]
name = "helicity_cascade"
kernel = "helicity_cascade"
formalism = "jacob_wick"
"""

CC_SPEC_LAMBAR1810 = f"""# Charge-conjugate mode: J/psi(1--) -> Lambar(1810)(1/2-) + Sigma0(1/2+), Lambar(1810) -> Lambar(1/2-) + eta(0-)
[chain]
name = "jpsi_lambar1810"
top = "Jpsi"
l_max = 3
check_channels = true
psi_from = "event"

[input]
keys = ["Lambar", "Sigma", "Eta"]
layout = "x,y,z,E"

[particles.Jpsi]
J = 1
mass = {M_JPSI:.6f}
parity = -1
daughters = ["lambar1810", "Sigma"]
barrier_radius = {DECAY_D:.16f}
barrier_no_q0 = true
barrier_factor_norm = false

[particles.lambar1810]
J = 0.5
mass = 1.8815
parity = -1
daughters = ["Lambar", "Eta"]
barrier_radius = {DECAY_D:.16f}
barrier_no_q0 = true
barrier_factor_norm = false

[particles.Lambar]
J = 0.5
mass = {M_LAM:.6f}
parity = -1

[particles.Sigma]
J = 0.5
mass = {M_SIG:.6f}
parity = 1

[particles.Eta]
J = 0
mass = {M_ETA:.6f}
parity = -1

[[channel]]
name = "lambar1810_l0s1"
l = 0
s = 1
ls = {{ Jpsi = [[0, 1]], lambar1810 = [[1, 0.5]] }}

[[channel]]
name = "lambar1810_l2s1"
l = 2
s = 1
ls = {{ Jpsi = [[2, 1]], lambar1810 = [[1, 0.5]] }}

[[basis]]
name = "helicity_cascade"
kernel = "helicity_cascade"
formalism = "jacob_wick"
"""


# ------------------------------------------------------------------ exact float64 3-body phase space
def _kallen(s, a, b):
    return (s - (a + b) ** 2) * (s - (a - b) ** 2)


def _make_uniform_phsp(n, seed):
    """Exact float64 uniform 3-body phase space (weighted by exact dPhi = p1 * q / M_Jpsi)."""
    rng = np.random.default_rng(seed)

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

    m_min = M_LAM + M_ETA + 1e-4
    m_max = M_JPSI - M_SIG - 1e-4
    # Exact 3-body phase-space density in m_R is proportional to p1(m_R) * q(m_R)
    grid = np.linspace(m_min, m_max, 2000)
    w_max = float(
        np.max(
            np.sqrt(_kallen(M_JPSI * M_JPSI, grid, M_SIG))
            * np.sqrt(_kallen(grid * grid, M_LAM, M_ETA))
            / (4.0 * M_JPSI * grid)
        )
    ) * 1.02

    kept_m = []
    got = 0
    while got < n:
        batch = max(int((n - got) * 2.2), 1024)
        m_try = rng.uniform(m_min, m_max, batch)
        p1 = np.sqrt(_kallen(M_JPSI * M_JPSI, m_try, M_SIG)) / (2.0 * M_JPSI)
        q = np.sqrt(_kallen(m_try * m_try, M_LAM, M_ETA)) / (2.0 * m_try)
        acc = rng.uniform(0.0, w_max, batch) < (p1 * q)
        kept_m.append(m_try[acc])
        got += int(np.sum(acc))
    m_r = np.concatenate(kept_m)[:n]

    p1 = np.sqrt(_kallen(M_JPSI * M_JPSI, m_r, M_SIG)) / (2.0 * M_JPSI)
    d1 = rand_dir(n)
    p_sig = np.concatenate([-p1[:, None] * d1, np.sqrt(p1 * p1 + M_SIG ** 2)[:, None]], axis=-1)
    p_r = np.concatenate([p1[:, None] * d1, np.sqrt(p1 * p1 + m_r ** 2)[:, None]], axis=-1)
    q = np.sqrt(_kallen(m_r * m_r, M_LAM, M_ETA)) / (2.0 * m_r)
    d2 = rand_dir(n)
    beta = p_r[:, :3] / p_r[:, 3:4]
    p_lam = boost(np.concatenate([q[:, None] * d2, np.sqrt(q * q + M_LAM ** 2)[:, None]], axis=-1), beta)
    p_eta = boost(np.concatenate([-q[:, None] * d2, np.sqrt(q * q + M_ETA ** 2)[:, None]], axis=-1), beta)
    return p_lam, p_sig, p_eta


def _acceptance_weight(p_lam, p_sig, p_eta, mode):
    """Mode-dependent detector efficiency eps_1(xi) != eps_2(xi).

    Mimics asymmetric p vs pbar / Sigma0 vs Sigmabar0 acceptance in BESIII:
      - Mode 1 favors forward Lam & higher-mass M(Lam, Eta) slightly
      - Mode 2 favors backward Lambar & lower-mass M(Lambar, Eta) slightly
    """
    cos_z_lam = p_lam[:, 2] / np.maximum(np.linalg.norm(p_lam[:, :3], axis=1), 1e-12)
    p_r = p_lam + p_eta
    m_r = np.sqrt(np.maximum(p_r[:, 3] ** 2 - np.sum(p_r[:, :3] ** 2, axis=1), 0.0))
    m_norm = (m_r - 1.78) / 0.12  # roughly in [-1, +1]
    if mode == 1:
        w = 0.55 + 0.25 * cos_z_lam + 0.15 * m_norm
    elif mode == 2:
        w = 0.55 - 0.25 * cos_z_lam - 0.18 * m_norm
    else:
        raise ValueError(mode)
    return np.clip(w, 0.05, 1.0)


def _sample_accepted_phsp(n, mode, seed):
    """Draw n phase-space events accepted by detector efficiency eps_mode(xi)."""
    rng = np.random.default_rng(seed)
    chunks = [[], [], []]
    got = 0
    sub_seed = seed + 1000
    while got < n:
        batch = max(int((n - got) * 2.5), 2048)
        p_lam, p_sig, p_eta = _make_uniform_phsp(batch, sub_seed)
        sub_seed += 1
        w = _acceptance_weight(p_lam, p_sig, p_eta, mode)
        keep = rng.uniform(0.0, 1.0, batch) < w
        chunks[0].append(p_lam[keep])
        chunks[1].append(p_sig[keep])
        chunks[2].append(p_eta[keep])
        got += int(np.sum(keep))
    return (
        np.concatenate(chunks[0])[:n],
        np.concatenate(chunks[1])[:n],
        np.concatenate(chunks[2])[:n],
    )


def _pair_s(p_a, p_b):
    tot = np.asarray(p_a, dtype=np.float64) + np.asarray(p_b, dtype=np.float64)
    return np.ascontiguousarray(tot[:, 3] ** 2 - np.sum(tot[:, :3] ** 2, axis=1), dtype=np.float64)


def _slice_dplex(raw):
    arr = raw[:, :, KEEP_MOTHER].reshape(raw.shape[0], raw.shape[1], K_FLAT)
    return np.ascontiguousarray(np.stack([arr.real, arr.imag], axis=0), dtype=np.float64)


# ------------------------------------------------------------------ AlphaPWA JAX worker
def _alpha_worker(workdir):
    sys.stdout.reconfigure(line_buffering=True)
    sys.path.insert(0, REPO_ROOT)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    import importlib.util
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    jax.config.update("jax_enable_x64", True)

    spec = importlib.util.spec_from_file_location("case_lik", os.path.join(CASE_DIR, "likelihood.py"))
    lik = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lik)

    spec_jcc = importlib.util.spec_from_file_location(
        "case_lik_jcc", os.path.join(CASE_DIR, "likelihood_joint_cc.py")
    )
    jcc = importlib.util.module_from_spec(spec_jcc)
    spec_jcc.loader.exec_module(jcc)
    assert np.array_equal(
        jcc.initial_args(CASE_DIR, "helicity_cascade"),
        lik.initial_args(CASE_DIR, "helicity_cascade"),
    )

    # 1) Emit explicit antifermion Mode 2 tensor generators via `python -m agent.tensor emit`
    cc_spec_dir = os.path.join(workdir, "cc_specs")
    cc_gen_dir = os.path.join(workdir, "cc_gen")
    os.makedirs(cc_spec_dir, exist_ok=True)
    os.makedirs(cc_gen_dir, exist_ok=True)

    cc_scripts = {}
    for stem, content in (
        ("jpsi_lambar1670", CC_SPEC_LAMBAR1670),
        ("jpsi_lambar1810", CC_SPEC_LAMBAR1810),
    ):
        sp = os.path.join(cc_spec_dir, stem + ".toml")
        with open(sp, "w", encoding="utf-8") as fh:
            fh.write(content)
        gdir = os.path.join(cc_gen_dir, stem)
        r = subprocess.run(
            [sys.executable, "-m", "agent.tensor", "emit", sp, "--out-dir", gdir],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise SystemExit(f"agent.tensor emit failed for {stem}:\n{r.stderr}")
        cc_scripts[stem] = os.path.join(gdir, f"gen_tensor_{stem}_helicity_cascade.py")

    m1_scripts = {
        "jpsi_lam1670": os.path.join(CASE_DIR, "gen", "jpsi_lam1670", "gen_tensor_jpsi_lam1670_helicity_cascade.py"),
        "jpsi_lam1810": os.path.join(CASE_DIR, "gen", "jpsi_lam1810", "gen_tensor_jpsi_lam1810_helicity_cascade.py"),
    }

    def eval_tensors(mode, p_a, p_b, p_eta, tag):
        npz_p = os.path.join(workdir, f"mom_{tag}.npz")
        if mode == 1:
            np.savez(npz_p, Lam=p_a, Sigmabar=p_b, Eta=p_eta)
            stems = (("lam1670", "jpsi_lam1670"), ("lam1810", "jpsi_lam1810"))
            scripts = m1_scripts
        else:
            np.savez(npz_p, Lambar=p_a, Sigma=p_b, Eta=p_eta)
            stems = (("lam1670", "jpsi_lambar1670"), ("lam1810", "jpsi_lambar1810"))
            scripts = cc_scripts
        out = {}
        for fam, stem in stems:
            odir = os.path.join(workdir, "ten", tag, stem)
            os.makedirs(odir, exist_ok=True)
            subprocess.run(
                [sys.executable, scripts[stem], "--momenta", npz_p, "--out", odir],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            out[fam] = np.load(os.path.join(odir, stem + "_spin.npy"))
        return out

    # Load baseline x0, x1 and scales
    base_data = lik.load_data(CASE_DIR, "helicity_cascade", n_data=10, n_mc=10)
    scale_1670 = np.asarray(base_data["scale_lam1670"], dtype=np.float64)
    scale_1810 = np.asarray(base_data["scale_lam1810"], dtype=np.float64)
    with open(
        os.path.join(CASE_DIR, "baselines", "jpsi_etalam_sigmabar_bam913.helicity_cascade.json"),
        "r",
        encoding="utf-8",
    ) as fh:
        bl = json.load(fh)
    x0 = np.asarray(bl["points"]["x0"]["x"], dtype=np.float64)
    x1 = np.asarray(bl["points"]["x1"]["x"], dtype=np.float64)

    # ------------------------------------------------------------------ Check 1: C & CP tensor symmetry
    print("=== [1] Explicit Antifermion Tensor & C / CP Symmetry Checks (AlphaPWA) ===")
    p_sym = _make_uniform_phsp(300, seed=91321)
    p_sym_pinv = tuple(np.concatenate([-p[:, :3], p[:, 3:4]], axis=-1) for p in p_sym)
    ten_m1_sym = eval_tensors(1, *p_sym, "sym_m1")
    ten_m2_sym = eval_tensors(2, *p_sym, "sym_m2")
    ten_m2_pinv = eval_tensors(2, *p_sym_pinv, "sym_m2_pinv")

    for fam in ("lam1670", "lam1810"):
        diff_c = float(
            np.max(np.abs(ten_m2_sym[fam] - ten_m1_sym[fam]))
            / np.max(np.abs(ten_m1_sym[fam]))
        )
        print(f"  [C-conjugation tensor] {fam:8s} (Lambar/Sigma vs Lam/Sigmabar): max_rel={diff_c:.3e}")
        assert diff_c < 1e-14, f"C-conjugation tensor mismatch: {diff_c}"

    def make_single_data(ten_d, p_d, ten_m, p_m):
        return {
            "data_lam1670": _slice_dplex(ten_d["lam1670"]),
            "data_lam1810": _slice_dplex(ten_d["lam1810"]),
            "data_s_lam_eta": _pair_s(p_d[0], p_d[2]),
            "mc_lam1670": _slice_dplex(ten_m["lam1670"]),
            "mc_lam1810": _slice_dplex(ten_m["lam1810"]),
            "mc_s_lam_eta": _pair_s(p_m[0], p_m[2]),
            "scale_lam1670": scale_1670,
            "scale_lam1810": scale_1810,
        }

    d_sym_m1 = make_single_data(ten_m1_sym, p_sym, ten_m1_sym, p_sym)
    d_sym_m2 = make_single_data(ten_m2_sym, p_sym, ten_m2_sym, p_sym)
    d_sym_m2_cp = make_single_data(ten_m2_pinv, p_sym_pinv, ten_m2_pinv, p_sym_pinv)
    I_m1_x1 = np.asarray(lik.intensity(x1, d_sym_m1, "data_"), dtype=np.float64)
    I_m2_x1 = np.asarray(lik.intensity(x1, d_sym_m2, "data_"), dtype=np.float64)
    I_m2_cp_x1 = np.asarray(lik.intensity(x1, d_sym_m2_cp, "data_"), dtype=np.float64)
    rel_c_I = float(np.max(np.abs(I_m2_x1 - I_m1_x1) / I_m1_x1))
    rel_cp_I = float(np.max(np.abs(I_m2_cp_x1 - I_m1_x1) / I_m1_x1))
    print(f"  [Intensity invariance @ x1] C (p -> +p): max|dI/I|={rel_c_I:.3e}, CP (p -> -p): max|dI/I|={rel_cp_I:.3e}")
    assert rel_c_I < 1e-14 and rel_cp_I < 1e-14

    # ------------------------------------------------------------------ Check 2: Asymmetric-efficiency joint NLL + grad
    print("\n=== [2] Joint Charge-Conjugate Likelihood & Gradient Self-Checks (AlphaPWA) ===")
    p_d1 = _sample_accepted_phsp(500, mode=1, seed=91331)
    p_m1 = _sample_accepted_phsp(700, mode=1, seed=91332)
    p_d2 = _sample_accepted_phsp(620, mode=2, seed=91333)
    p_m2 = _sample_accepted_phsp(850, mode=2, seed=91334)

    ten_d1 = eval_tensors(1, *p_d1, "par_d1")
    ten_m1 = eval_tensors(1, *p_m1, "par_m1")
    ten_d2 = eval_tensors(2, *p_d2, "par_d2")
    ten_m2 = eval_tensors(2, *p_m2, "par_m2")

    data_m1 = make_single_data(ten_d1, p_d1, ten_m1, p_m1)
    data_m2 = make_single_data(ten_d2, p_d2, ten_m2, p_m2)
    jcc_data = jcc.pack_joint_data(
        m1_data=(ten_d1["lam1670"], ten_d1["lam1810"], _pair_s(p_d1[0], p_d1[2])),
        m1_mc=(ten_m1["lam1670"], ten_m1["lam1810"], _pair_s(p_m1[0], p_m1[2])),
        m2_data=(ten_d2["lam1670"], ten_d2["lam1810"], _pair_s(p_d2[0], p_d2[2])),
        m2_mc=(ten_m2["lam1670"], ten_m2["lam1810"], _pair_s(p_m2[0], p_m2[2])),
        scale_lam1670=scale_1670,
        scale_lam1810=scale_1810,
    )

    # Verify `likelihood_joint_cc` load_data slicing (2-arg symmetric & 4-arg asymmetric)
    sym_ld = jcc.load_data(CASE_DIR, "helicity_cascade", 400, 600)
    assert sym_ld["m1_data_s_lam_eta"].shape == (400,) and sym_ld["m2_data_s_lam_eta"].shape == (400,)
    assert sym_ld["m1_mc_s_lam_eta"].shape == (600,) and sym_ld["m2_mc_s_lam_eta"].shape == (600,)
    asym_ld = jcc.load_data(CASE_DIR, "helicity_cascade", 500, 700, 620, 850)
    assert asym_ld["m1_data_s_lam_eta"].shape == (500,) and asym_ld["m2_data_s_lam_eta"].shape == (620,)
    assert asym_ld["m1_mc_s_lam_eta"].shape == (700,) and asym_ld["m2_mc_s_lam_eta"].shape == (850,)

    jd_dev = jax.device_put(jcc_data)
    f_L = jax.jit(lambda a: jcc.likelihood(a, jd_dev))
    f_G = jax.jit(jax.grad(lambda a: jcc.likelihood(a, jd_dev)))

    L_x0 = float(f_L(x0))
    G_x0 = np.asarray(f_G(x0), dtype=np.float64)
    L_x1 = float(f_L(x1))
    G_x1 = np.asarray(f_G(x1), dtype=np.float64)

    # Bit-level cross-check between `likelihood_joint_cc.likelihood` and sum of single-mode `likelihood.likelihood`
    L_sum_x1 = float(lik.likelihood(x1, data_m1) + lik.likelihood(x1, data_m2))
    G_sum_x1 = np.asarray(
        jax.grad(lik.likelihood)(x1, data_m1) + jax.grad(lik.likelihood)(x1, data_m2),
        dtype=np.float64,
    )
    assert abs(L_x1 - L_sum_x1) < 1e-12
    assert float(np.linalg.norm(G_x1 - G_sum_x1) / np.linalg.norm(G_sum_x1)) < 1e-14

    # Central finite-difference check at x1
    g_fd = np.zeros_like(x1)
    for k in range(N_FREE):
        h = max(1e-6 * abs(x1[k]), 1e-7)
        xp = x1.copy(); xp[k] += h
        xm = x1.copy(); xm[k] -= h
        g_fd[k] = (float(f_L(xp)) - float(f_L(xm))) / (2.0 * h)
    fd_rel = float(np.linalg.norm(G_x1 - g_fd) / np.linalg.norm(g_fd))
    print(f"  [Joint NLL] L(x0)={L_x0:.10f}, L(x1)={L_x1:.10f}")
    print(f"  [Grad vs FD @ x1] vec_rel={fd_rel:.3e}")
    assert fd_rel < 1e-9

    # Gauge zero-directions (global scale & global phase) on joint likelihood
    v_scale = np.zeros(N_FREE, dtype=np.float64)
    v_phase = np.zeros(N_FREE, dtype=np.float64)
    for _n1, _n2, _fam, _ci, _mw, (ir, ii) in CHAIN_META:
        v_scale[ir], v_scale[ii] = x1[ir], x1[ii]
        v_phase[ir], v_phase[ii] = -x1[ii], x1[ir]
    dot_scale = abs(float(np.dot(G_x1, v_scale))) / (np.linalg.norm(G_x1) * np.linalg.norm(v_scale))
    dot_phase = abs(float(np.dot(G_x1, v_phase))) / (np.linalg.norm(G_x1) * np.linalg.norm(v_phase))
    print(f"  [Gauge zero-dirs @ x1] |g.v_scale|/(|g||v|)={dot_scale:.3e}, |g.v_phase|/(|g||v|)={dot_phase:.3e}")
    assert dot_scale < 1e-13 and dot_phase < 1e-13

    # Separate MC integrals vs naive pooling check (proving asymmetric eps_1 != eps_2 matters!)
    pooled_data = {
        "data_lam1670": np.concatenate([data_m1["data_lam1670"], data_m2["data_lam1670"]], axis=2),
        "data_lam1810": np.concatenate([data_m1["data_lam1810"], data_m2["data_lam1810"]], axis=2),
        "data_s_lam_eta": np.concatenate([data_m1["data_s_lam_eta"], data_m2["data_s_lam_eta"]], axis=0),
        "mc_lam1670": np.concatenate([data_m1["mc_lam1670"], data_m2["mc_lam1670"]], axis=2),
        "mc_lam1810": np.concatenate([data_m1["mc_lam1810"], data_m2["mc_lam1810"]], axis=2),
        "mc_s_lam_eta": np.concatenate([data_m1["mc_s_lam_eta"], data_m2["mc_s_lam_eta"]], axis=0),
        "scale_lam1670": scale_1670,
        "scale_lam1810": scale_1810,
    }
    L_pool_x1 = float(lik.likelihood(x1, pooled_data))
    G_pool_x1 = np.asarray(jax.grad(lik.likelihood)(x1, pooled_data), dtype=np.float64)
    pool_gdiff = float(np.linalg.norm(G_x1 - G_pool_x1) / np.linalg.norm(G_x1))
    print(f"  [Separate MC vs naive pool @ x1] |L_joint - L_pool|={abs(L_x1 - L_pool_x1):.4f}, grad_diff={pool_gdiff:.3e}")
    assert abs(L_x1 - L_pool_x1) > 0.1 and pool_gdiff > 1e-3

    # Save parity tensors & results for tf-pwa MultiConfig verification
    unit_m1_d, unit_m1_m, unit_m2_d, unit_m2_m = [], [], [], []
    for _n1, _n2, fam, ci, _mw, _gi in CHAIN_META:
        sc = float(data_m1["scale_" + fam][ci])
        for dst, dset, pref in (
            (unit_m1_d, data_m1, "data_"),
            (unit_m1_m, data_m1, "mc_"),
            (unit_m2_d, data_m2, "data_"),
            (unit_m2_m, data_m2, "mc_"),
        ):
            t = dset[pref + fam][:, ci]
            dst.append((t[0] + 1j * t[1]) * sc)

    np.savez(
        os.path.join(workdir, "parity_payload.npz"),
        sym_Lam=p_sym[0], sym_Sig=p_sym[1], sym_Eta=p_sym[2],
        d1_Lam=p_d1[0], d1_Sig=p_d1[1], d1_Eta=p_d1[2],
        m1_Lam=p_m1[0], m1_Sig=p_m1[1], m1_Eta=p_m1[2],
        d2_Lam=p_d2[0], d2_Sig=p_d2[1], d2_Eta=p_d2[2],
        m2_Lam=p_m2[0], m2_Sig=p_m2[1], m2_Eta=p_m2[2],
        unit_m1_d=np.stack(unit_m1_d, axis=0),
        unit_m1_m=np.stack(unit_m1_m, axis=0),
        unit_m2_d=np.stack(unit_m2_d, axis=0),
        unit_m2_m=np.stack(unit_m2_m, axis=0),
        x0=x0, x1=x1,
        L_x0=L_x0, G_x0=G_x0,
        L_x1=L_x1, G_x1=G_x1,
        L_m1_x1=float(lik.likelihood(x1, data_m1)),
        L_m2_x1=float(lik.likelihood(x1, data_m2)),
        Id_m1_x1=np.asarray(lik.intensity(x1, data_m1, "data_"), dtype=np.float64),
        Im_m1_x1=np.asarray(lik.intensity(x1, data_m1, "mc_"), dtype=np.float64),
        Id_m2_x1=np.asarray(lik.intensity(x1, data_m2, "data_"), dtype=np.float64),
        Im_m2_x1=np.asarray(lik.intensity(x1, data_m2, "mc_"), dtype=np.float64),
    )

    # 2-device JAX sharding verification (via both `agent.likelihood.fit` CLI and asymmetric `likelihood_joint_cc`)
    fit_env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=2",
        PYTHONPATH=REPO_ROOT,
    )
    fit_cmd = [
        sys.executable, "-m", "agent.likelihood.fit", CASE_DIR,
        "--impl", os.path.join(CASE_DIR, "likelihood_joint_cc.py"),
        "--basis", "helicity_cascade",
        "--n-data", "2000", "--n-mc", "2000",
        "--check-only", "--json",
    ]
    r_fit = subprocess.run(fit_cmd, cwd=REPO_ROOT, env=fit_env, capture_output=True, text=True, check=True)
    fit_json = json.loads(r_fit.stdout[r_fit.stdout.index("{"):])
    sc_fit = fit_json["shard_check"]
    assert sc_fit["ok"] is True and sc_fit["n_sharded"] == 12 and sc_fit["all_reduce"] is True, sc_fit

    shard_code = f"""
import os, sys, importlib.util, numpy as np
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"
sys.path.insert(0, {REPO_ROOT!r})
import jax
from jax.sharding import Mesh
from agent.likelihood import fit as _fit
jax.config.update("jax_enable_x64", True)
assert len(jax.devices()) == 2
spec = importlib.util.spec_from_file_location("case_lik_jcc", {os.path.join(CASE_DIR, "likelihood_joint_cc.py")!r})
jcc = importlib.util.module_from_spec(spec); spec.loader.exec_module(jcc)
p = np.load({os.path.join(workdir, "parity_payload.npz")!r})
x1 = p["x1"]
def pair_s(a, b):
    t = a + b; return np.ascontiguousarray(t[:,3]**2 - np.sum(t[:,:3]**2, axis=1), dtype=np.float64)
def to_dplex_pair(u):
    return (
        np.ascontiguousarray(np.stack([u[:2].real, u[:2].imag], axis=0), dtype=np.float64),
        np.ascontiguousarray(np.stack([u[2:].real, u[2:].imag], axis=0), dtype=np.float64),
    )
d1_1670, d1_1810 = to_dplex_pair(p["unit_m1_d"])
m1_1670, m1_1810 = to_dplex_pair(p["unit_m1_m"])
d2_1670, d2_1810 = to_dplex_pair(p["unit_m2_d"])
m2_1670, m2_1810 = to_dplex_pair(p["unit_m2_m"])
jd = jcc.pack_joint_data(
    m1_data=(d1_1670, d1_1810, pair_s(p["d1_Lam"], p["d1_Eta"])),
    m1_mc=(m1_1670, m1_1810, pair_s(p["m1_Lam"], p["m1_Eta"])),
    m2_data=(d2_1670, d2_1810, pair_s(p["d2_Lam"], p["d2_Eta"])),
    m2_mc=(m2_1670, m2_1810, pair_s(p["m2_Lam"], p["m2_Eta"])),
    scale_lam1670=np.ones(2),
    scale_lam1810=np.ones(2),
)
mesh = Mesh(np.array(jax.devices()), ("event",))
jd_s, plan = _fit.place_data(jd, mesh, roles=_fit.impl_roles(jcc))
n_sharded = sum(v.startswith("sharded") for v in plan.values())
assert n_sharded == 12, plan
fn = jax.jit(jcc.likelihood)
gn = jax.jit(jax.grad(jcc.likelihood))
L_s = float(fn(x1, jd_s)); G_s = np.asarray(gn(x1, jd_s))
dL = abs(L_s - float(p["L_x1"]))
dG = float(np.linalg.norm(G_s - p["G_x1"]) / np.linalg.norm(p["G_x1"]))
print(f"  [2-device JAX sharding @ x1] |dL|={{dL:.3e}}, grad_vec_rel={{dG:.3e}} ({{n_sharded}}/{{len(plan)}} sharded, fit_cli=OK)")
assert dL < 1e-12 and dG < 1e-13
"""
    subprocess.run([sys.executable, "-c", shard_code], check=True)

    # ------------------------------------------------------------------ Check 3: End-to-end joint MLE toy fit
    print("\n=== [3] End-to-End Joint MLE Fit & Parameter Recovery (AlphaPWA JAX) ===")
    # Truth parameters: paper-nominal Lambda(1670) & Lambda(1810) masses/widths + realistic couplings
    # Gauge convention: chain 0 fixed to (re0=1.0, im0=0.0) in AlphaPWA normalized coordinates!
    x_true = np.array(
        [
            1.6688, 0.0527,       # lam1670 mass, width
            1.0000, 0.0000,       # lam1670_l1s0 (gauge reference)
            0.5500, -0.4500,      # lam1670_l1s1
            1.8815, 0.0824,       # lam1810 mass, width
            0.7000, 0.5000,       # lam1810_l0s1
            -0.3800, 0.4200,      # lam1810_l2s1
        ],
        dtype=np.float64,
    )

    def generate_toy_signal(n_sig, mode, seed):
        rng = np.random.default_rng(seed)
        pool_n = 28000
        p_pool = _sample_accepted_phsp(pool_n, mode=mode, seed=seed + 500)
        ten_pool = eval_tensors(mode, *p_pool, f"toy_pool_m{mode}")
        d_pool = make_single_data(ten_pool, p_pool, ten_pool, p_pool)
        I_pool = np.asarray(lik.intensity(x_true, d_pool, "data_"), dtype=np.float64)
        w_max = float(np.max(I_pool))
        acc = rng.uniform(0.0, w_max, pool_n) < I_pool
        idx = np.flatnonzero(acc)
        assert len(idx) >= n_sig, f"Need {n_sig} accepted toy events, got {len(idx)}"
        idx = idx[:n_sig]
        p_sig = tuple(p[idx] for p in p_pool)
        ten_sig = {fam: ten_pool[fam][:, idx] for fam in ("lam1670", "lam1810")}
        return p_sig, ten_sig

    n_sig_1, n_sig_2 = 2000, 2200
    n_mc_1, n_mc_2 = 12000, 12000
    p_toy_d1, ten_toy_d1 = generate_toy_signal(n_sig_1, mode=1, seed=91341)
    p_toy_d2, ten_toy_d2 = generate_toy_signal(n_sig_2, mode=2, seed=91342)
    p_toy_m1 = _sample_accepted_phsp(n_mc_1, mode=1, seed=91343)
    p_toy_m2 = _sample_accepted_phsp(n_mc_2, mode=2, seed=91344)
    ten_toy_m1 = eval_tensors(1, *p_toy_m1, "toy_mc1")
    ten_toy_m2 = eval_tensors(2, *p_toy_m2, "toy_mc2")

    # Uniform truth phase space sample for efficiency-corrected fit fractions (PRD Eq. 14 / Memo Eqs. 16-17)
    p_truth = _make_uniform_phsp(15000, seed=91349)
    ten_truth = eval_tensors(1, *p_truth, "toy_truth")
    data_truth = make_single_data(ten_truth, p_truth, ten_truth, p_truth)

    toy_m1 = make_single_data(ten_toy_d1, p_toy_d1, ten_toy_m1, p_toy_m1)
    toy_m2 = make_single_data(ten_toy_d2, p_toy_d2, ten_toy_m2, p_toy_m2)
    toy_jcc = jcc.pack_joint_data(
        m1_data=(ten_toy_d1["lam1670"], ten_toy_d1["lam1810"], _pair_s(p_toy_d1[0], p_toy_d1[2])),
        m1_mc=(ten_toy_m1["lam1670"], ten_toy_m1["lam1810"], _pair_s(p_toy_m1[0], p_toy_m1[2])),
        m2_data=(ten_toy_d2["lam1670"], ten_toy_d2["lam1810"], _pair_s(p_toy_d2[0], p_toy_d2[2])),
        m2_mc=(ten_toy_m2["lam1670"], ten_toy_m2["lam1810"], _pair_s(p_toy_m2[0], p_toy_m2[2])),
        scale_lam1670=scale_1670,
        scale_lam1810=scale_1810,
    )

    def calc_fractions(x_vec):
        s = data_truth["data_s_lam_eta"]
        bw1 = lik.BW(x_vec[0], x_vec[1], s)
        a1 = lik._family_amp(
            data_truth["data_lam1670"], bw1,
            jnp.stack([x_vec[2], x_vec[4]]), jnp.stack([x_vec[3], x_vec[5]]),
            data_truth["scale_lam1670"],
        )
        bw2 = lik.BW(x_vec[6], x_vec[7], s)
        a2 = lik._family_amp(
            data_truth["data_lam1810"], bw2,
            jnp.stack([x_vec[8], x_vec[10]]), jnp.stack([x_vec[9], x_vec[11]]),
            data_truth["scale_lam1810"],
        )
        d_tot = float(jnp.sum(lik.dabs(a1 + a2)))
        f1 = float(jnp.sum(lik.dabs(a1))) / d_tot
        f2 = float(jnp.sum(lik.dabs(a2))) / d_tot
        f12 = 1.0 - f1 - f2
        return f1, f2, f12

    ff_true = calc_fractions(x_true)
    print(f"  [Toy truth] N_D1={n_sig_1}, N_D2={n_sig_2}, N_M1={n_mc_1}, N_M2={n_mc_2}")
    print(
        f"    m1670={x_true[0]:.4f}, w1670={x_true[1]:.4f}, m1810={x_true[6]:.4f}, w1810={x_true[7]:.4f} | "
        f"FF1670={ff_true[0]:.4f}, FF1810={ff_true[1]:.4f}, FF_int={ff_true[2]:+.4f}"
    )

    # 10-parameter gauge-fixed embedding: fix x[2]=1.0, x[3]=0.0 (chain 0)
    FREE10_IDX = [0, 1, 4, 5, 6, 7, 8, 9, 10, 11]

    def embed10(u):
        return jnp.array([u[0], u[1], 1.0, 0.0, u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9]])

    u_true = x_true[FREE10_IDX]
    # Perturbed starting point (shifted masses, widths, and couplings)
    u_init = np.array(
        [
            1.6820, 0.0680,       # m1670, w1670 (+13 MeV, +15 MeV)
            0.3500, -0.2500,      # g1670_l1s1
            1.8600, 0.1050,       # m1810, w1810 (-22 MeV, +23 MeV)
            0.4500, 0.3000,       # g1810_l0s1
            -0.2000, 0.2500,      # g1810_l2s1
        ],
        dtype=np.float64,
    )
    bounds10 = [
        (1.60, 1.80), (0.008, 0.30),
        (-10.0, 10.0), (-10.0, 10.0),
        (1.75, 1.98), (0.010, 0.35),
        (-10.0, 10.0), (-10.0, 10.0),
        (-10.0, 10.0), (-10.0, 10.0),
    ]

    def fit_jax(label, obj_fn):
        vg = jax.jit(jax.value_and_grad(obj_fn))
        hess_fn = jax.jit(jax.hessian(obj_fn))

        def fg(u_np):
            val, grad_v = vg(jnp.asarray(u_np, dtype=jnp.float64))
            return float(val), np.asarray(grad_v, dtype=np.float64)

        res = minimize(
            fg, u_init, jac=True, method="L-BFGS-B", bounds=bounds10,
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 400},
        )
        # Polish with exact-Hessian Newton steps (with backtracking) near interior optimum
        u_opt = res.x.copy()
        L_opt, g_opt = fg(u_opt)
        for _ in range(12):
            if np.linalg.norm(g_opt) < 1e-11:
                break
            H = np.asarray(hess_fn(jnp.asarray(u_opt, dtype=jnp.float64)), dtype=np.float64)
            try:
                step = np.linalg.solve(H, g_opt)
            except np.linalg.LinAlgError:
                break
            alpha = 1.0
            improved = False
            while alpha >= 1e-4:
                u_try = u_opt - alpha * step
                L_try, g_try = fg(u_try)
                if np.isfinite(L_try) and (L_try <= L_opt + 1e-12 or np.linalg.norm(g_try) < np.linalg.norm(g_opt)):
                    u_opt, L_opt, g_opt = u_try, L_try, g_try
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                break
        H = np.asarray(hess_fn(jnp.asarray(u_opt, dtype=jnp.float64)), dtype=np.float64)
        cov = np.linalg.inv(H)
        err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        x_opt = np.asarray(embed10(u_opt), dtype=np.float64)
        ff_opt = calc_fractions(x_opt)
        print(
            f"  [{label:12s}] L={L_opt:.8f}, |g|={np.linalg.norm(g_opt):.2e} | "
            f"m1670={u_opt[0]:.4f}±{err[0]:.4f}, w1670={u_opt[1]:.4f}±{err[1]:.4f}, "
            f"m1810={u_opt[4]:.4f}±{err[4]:.4f}, w1810={u_opt[5]:.4f}±{err[5]:.4f} | "
            f"FF=({ff_opt[0]:.4f}, {ff_opt[1]:.4f}, {ff_opt[2]:+.4f})"
        )
        assert np.linalg.norm(g_opt) < 1e-7, f"{label} did not converge: |g|={np.linalg.norm(g_opt)}"
        return u_opt, err, L_opt, x_opt, np.array(ff_opt)

    toy_m1_dev = jax.device_put(toy_m1)
    toy_m2_dev = jax.device_put(toy_m2)
    toy_jcc_dev = jax.device_put(toy_jcc)

    u_m1, err_m1, L_m1, x_m1, ff_m1 = fit_jax("Mode1-only", lambda u: lik.likelihood(embed10(u), toy_m1_dev))
    u_m2, err_m2, L_m2, x_m2, ff_m2 = fit_jax("Mode2-only", lambda u: lik.likelihood(embed10(u), toy_m2_dev))
    u_jt, err_jt, L_jt, x_jt, ff_jt = fit_jax(
        "Joint (1+2)",
        lambda u: jcc.likelihood(embed10(u), toy_jcc_dev),
    )

    # Verify parameter recovery via reparametrization-invariant Wilks LR statistic (10 dof),
    # fit-fraction recovery, Fisher-information additivity, and MC-corrected sandwich pulls.
    L_jt_true = float(jcc.likelihood(embed10(u_true), toy_jcc_dev))
    wilks_2dl = 2.0 * (L_jt_true - L_jt)
    u_jt_jnp = jnp.asarray(u_jt, dtype=jnp.float64)
    H_jt = np.asarray(
        jax.hessian(lambda u: jcc.likelihood(embed10(u), toy_jcc_dev))(u_jt_jnp),
        dtype=np.float64,
    )
    H_m1_at_jt = np.asarray(
        jax.hessian(lambda u: jcc.mode_likelihood(embed10(u), toy_jcc_dev, "m1_"))(u_jt_jnp),
        dtype=np.float64,
    )
    H_m2_at_jt = np.asarray(
        jax.hessian(lambda u: jcc.mode_likelihood(embed10(u), toy_jcc_dev, "m2_"))(u_jt_jnp),
        dtype=np.float64,
    )
    hess_add_rel = float(np.linalg.norm(H_jt - (H_m1_at_jt + H_m2_at_jt)) / np.linalg.norm(H_jt))

    # Godambe / sandwich covariance H^-1 (J_data + J_mc) H^-1 at converged optimum u_jt
    # (includes finite-MC normalization integral variance at N_MC / N_D ~ 6), with log-width
    # delta-method transform for positive width parameters (indices 1 and 5: w1670, w1810).
    J_tot = np.zeros((len(u_jt), len(u_jt)), dtype=np.float64)
    for mp in ("m1_", "m2_"):
        S_d = np.asarray(
            jax.jacfwd(lambda u, p=mp: jnp.log(jcc.intensity(embed10(u), toy_jcc_dev, p + "data_")))(u_jt_jnp),
            dtype=np.float64,
        )
        S_d_c = S_d - np.mean(S_d, axis=0, keepdims=True)
        I_m = np.asarray(jcc.intensity(embed10(u_jt_jnp), toy_jcc_dev, mp + "mc_"), dtype=np.float64)
        w_m = I_m / np.mean(I_m)
        S_m = np.asarray(
            jax.jacfwd(lambda u, p=mp: jnp.log(jcc.intensity(embed10(u), toy_jcc_dev, p + "mc_")))(u_jt_jnp),
            dtype=np.float64,
        )
        s_bar_m = np.mean(w_m[:, None] * S_m, axis=0, keepdims=True)
        psi_m = (len(S_d) / len(S_m)) * w_m[:, None] * (S_m - s_bar_m)
        J_tot += S_d_c.T @ S_d_c + psi_m.T @ psi_m
    H_inv = np.linalg.inv(H_jt)
    cov_sand = H_inv @ J_tot @ H_inv
    err_sand = np.sqrt(np.maximum(np.diag(cov_sand), 0.0))
    delta_u = u_jt - u_true
    err_pull = err_sand.copy()
    for w_idx in (1, 5):
        delta_u[w_idx] = np.log(u_jt[w_idx] / u_true[w_idx])
        err_pull[w_idx] = err_sand[w_idx] / u_jt[w_idx]
    pulls_sand = delta_u / err_pull

    ff_err = float(np.max(np.abs(ff_jt - np.array(ff_true))))
    print(
        f"  [Joint recovery] Wilks 2*(L(true)-L(opt)) = {wilks_2dl:.3f} (ndf=10), "
        f"max|dFF| = {ff_err:.4f}, Fisher additivity rel = {hess_add_rel:.3e}"
    )
    print(
        f"  [Joint pulls vs MC-sandwich cov (log-width)] max|pull|={np.max(np.abs(pulls_sand)):.2f}, "
        f"rms={np.sqrt(np.mean(pulls_sand**2)):.2f}"
    )
    assert 0.0 <= wilks_2dl < 30.0, f"Wilks 2*dL out of 10-dof range: {wilks_2dl}"
    assert ff_err < 0.03, f"Fit fraction recovery error too large: {ff_err}"
    assert hess_add_rel < 1e-13
    # Joint Hessian uncertainties must be strictly smaller than BOTH single-mode uncertainties for all 4 (m, Gamma)
    for idx, pname in ((0, "m1670"), (1, "w1670"), (4, "m1810"), (5, "w1810")):
        ratio1 = err_jt[idx] / err_m1[idx]
        ratio2 = err_jt[idx] / err_m2[idx]
        print(f"    sigma_joint / sigma_single ({pname:5s}): vs Mode1={ratio1:.3f}, vs Mode2={ratio2:.3f}")
        assert err_jt[idx] < err_m1[idx] and err_jt[idx] < err_m2[idx]

    np.savez(
        os.path.join(workdir, "toy_payload.npz"),
        d1_Lam=p_toy_d1[0], d1_Sig=p_toy_d1[1], d1_Eta=p_toy_d1[2],
        m1_Lam=p_toy_m1[0], m1_Sig=p_toy_m1[1], m1_Eta=p_toy_m1[2],
        d2_Lam=p_toy_d2[0], d2_Sig=p_toy_d2[1], d2_Eta=p_toy_d2[2],
        m2_Lam=p_toy_m2[0], m2_Sig=p_toy_m2[1], m2_Eta=p_toy_m2[2],
        x_true=x_true, x_init=np.asarray(embed10(u_init), dtype=np.float64),
        x_jt_alpha=x_jt, u_jt_alpha=u_jt, err_jt_alpha=err_jt,
        L_jt_alpha=L_jt, ff_jt_alpha=ff_jt,
    )


# ------------------------------------------------------------------ Native tf-pwa MultiConfig worker
def _tfpwa_worker(workdir):
    sys.stdout.reconfigure(line_buffering=True)
    import tensorflow as tf
    import yaml
    from scipy.optimize import minimize

    tf.keras.backend.set_floatx("float64")
    from tf_pwa.breit_wigner import BW as tf_BW
    from tf_pwa.config_loader import ConfigLoader, MultiConfig

    def write_dat(path, p_a, p_b, p_eta):
        arr = np.stack(
            [p_a[:, [3, 0, 1, 2]], p_b[:, [3, 0, 1, 2]], p_eta[:, [3, 0, 1, 2]]],
            axis=1,
        )
        with open(path, "w", encoding="utf-8") as fh:
            for ev in arr:
                for p in ev:
                    fh.write(f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {p[3]:.17g}\n")

    with open(os.path.join(CASE_DIR, "tfpwa", "config.yml"), "r", encoding="utf-8") as fh:
        base_cfg1 = yaml.safe_load(fh)
    with open(os.path.join(CASE_DIR, "tfpwa", "config_cc.yml"), "r", encoding="utf-8") as fh:
        base_cfg2 = yaml.safe_load(fh)

    def make_multiconfig(td, p_d1, p_m1, p_d2, p_m2):
        f_d1, f_m1 = os.path.join(td, "d1.dat"), os.path.join(td, "m1.dat")
        f_d2, f_m2 = os.path.join(td, "d2.dat"), os.path.join(td, "m2.dat")
        write_dat(f_d1, *p_d1); write_dat(f_m1, *p_m1)
        write_dat(f_d2, *p_d2); write_dat(f_m2, *p_m2)
        c1 = yaml.safe_load(yaml.safe_dump(base_cfg1))
        c2 = yaml.safe_load(yaml.safe_dump(base_cfg2))
        c1["data"]["data"], c1["data"]["phsp"], c1["data"]["nevt"] = [f_d1], [f_m1], len(p_d1[0])
        c2["data"]["data"], c2["data"]["phsp"], c2["data"]["nevt"] = [f_d2], [f_m2], len(p_d2[0])
        p_c1, p_c2 = os.path.join(td, "config.yml"), os.path.join(td, "config_cc.yml")
        with open(p_c1, "w", encoding="utf-8") as fh:
            yaml.safe_dump(c1, fh, sort_keys=False)
        with open(p_c2, "w", encoding="utf-8") as fh:
            yaml.safe_dump(c2, fh, sort_keys=False)
        mc = MultiConfig([p_c1, p_c2], total_same=True)
        fcn = mc.get_fcn()
        return mc, fcn

    par = np.load(os.path.join(workdir, "parity_payload.npz"))
    p_sym = (par["sym_Lam"], par["sym_Sig"], par["sym_Eta"])
    p_d1 = (par["d1_Lam"], par["d1_Sig"], par["d1_Eta"])
    p_m1 = (par["m1_Lam"], par["m1_Sig"], par["m1_Eta"])
    p_d2 = (par["d2_Lam"], par["d2_Sig"], par["d2_Eta"])
    p_m2 = (par["m2_Lam"], par["m2_Sig"], par["m2_Eta"])

    print("\n=== [4] Native tf-pwa@dev MultiConfig (config.yml + config_cc.yml) Parity ===")
    with tempfile.TemporaryDirectory() as td:
        mc, fcn = make_multiconfig(td, p_d1, p_m1, p_d2, p_m2)
        n_train = len(mc.vm.trainable_vars)
        print(f"  [MultiConfig structure] configs={len(mc.configs)}, trainable_vars={n_train}")
        assert n_train == N_FREE - 2, f"Expected 10 shared trainable vars, got {n_train}"

        # Verify barrier radius & no_q0 on BOTH modes
        amp1 = fcn.fcns[0].model.Amp
        amp2 = fcn.fcns[1].model.Amp
        dg1, dg2 = amp1.decay_group, amp2.decay_group
        for dg in (dg1, dg2):
            for ch in dg.chains:
                for dec in ch:
                    assert dec.add_covariant_term is False
                    assert dec.no_q0 is True
                    assert abs(float(dec.d) - DECAY_D) < 1e-12

        tf_d1, tf_m1 = fcn.fcns[0].data, fcn.fcns[0].mcdata
        tf_d2, tf_m2 = fcn.fcns[1].data, fcn.fcns[1].mcdata
        n_d1, n_m1 = len(p_d1[0]), len(p_m1[0])
        n_d2, n_m2 = len(p_d2[0]), len(p_m2[0])

        # Set unit couplings for per-channel unit tensor extraction on BOTH modes
        for k, v in mc.vm.variables.items():
            if k.endswith("_0r"):
                v.assign(1.0)
            elif k.endswith("_0i"):
                v.assign(0.0)

        c_m1 = np.zeros(len(CHAIN_META), dtype=np.complex128)
        c_m2 = np.zeros(len(CHAIN_META), dtype=np.complex128)
        tf_u1_d, tf_u1_m, tf_u2_d, tf_u2_m = [], [], [], []
        for i, (nm1, nm2, _fam, _ci, _mw, _gi) in enumerate(CHAIN_META):
            for mode_idx, dg, td_ev, tm_ev, nd, nm, al_ud, al_um, c_arr, dst_d, dst_m in (
                (1, dg1, tf_d1, tf_m1, n_d1, n_m1, par["unit_m1_d"][i], par["unit_m1_m"][i], c_m1, tf_u1_d, tf_u1_m),
                (2, dg2, tf_d2, tf_m2, n_d2, n_m2, par["unit_m2_d"][i], par["unit_m2_m"][i], c_m2, tf_u2_d, tf_u2_m),
            ):
                ch = dg.chains[i]
                topo = ch.standard_topology()
                part = ch[0].outs[0]
                dg.set_used_chains([i])
                bw_d = np.asarray(part.get_amp(td_ev["particle"][topo[0].outs[0]]))
                bw_m = np.asarray(part.get_amp(tm_ev["particle"][topo[0].outs[0]]))
                ud = np.asarray(dg.get_amp3(td_ev)).reshape(nd, K_FLAT) / bw_d[:, None]
                um = np.asarray(dg.get_amp3(tm_ev)).reshape(nm, K_FLAT) / bw_m[:, None]
                dst_d.append(ud); dst_m.append(um)
                c = np.vdot(ud, al_ud) / np.vdot(ud, ud)
                c_arr[i] = c
                rd = float(np.max(np.abs(al_ud - c * ud)) / np.max(np.abs(al_ud)))
                rm = float(np.max(np.abs(al_um - c * um)) / np.max(np.abs(al_um)))
                assert max(rd, rm) < 1e-12, f"Unit tensor mismatch mode {mode_idx} ch {i}: {rd}, {rm}"
            c_diff = abs(c_m1[i] - c_m2[i]) / abs(c_m1[i])
            print(
                f"  [Unit tensor M1 & M2] {nm1:13s}/{nm2:16s}  "
                f"c1={c_m1[i].real:+.10f}  |c1-c2|/|c1|={c_diff:.3e}"
            )
            assert c_diff < 1e-13
        dg1.set_used_chains(list(range(len(CHAIN_META))))
        dg2.set_used_chains(list(range(len(CHAIN_META))))

        # Verify tf-pwa Mode 1 vs Mode 2 C-conjugate & CP-conjugate (p -> -p) invariance directly
        with tempfile.TemporaryDirectory() as td_sym:
            p_sym_pinv = tuple(np.concatenate([-p[:, :3], p[:, 3:4]], axis=-1) for p in p_sym)
            mc_s, fcn_s = make_multiconfig(td_sym, p_sym, p_sym, p_sym, p_sym)
            mc_cp, fcn_cp = make_multiconfig(td_sym, p_sym, p_sym, p_sym_pinv, p_sym_pinv)
            pdict_sym = {
                "lam1670_l1s0_mass": 1.6688, "lam1670_l1s0_width": 0.0527,
                "lam1810_l0s1_mass": 1.8815, "lam1810_l0s1_width": 0.0824,
                "Jpsi->lam1670_l1s1.Sigmabarlam1670_l1s1->Lam.Eta_total_0r": 0.72,
                "Jpsi->lam1670_l1s1.Sigmabarlam1670_l1s1->Lam.Eta_total_0i": -0.68,
                "Jpsi->lam1810_l0s1.Sigmabarlam1810_l0s1->Lam.Eta_total_0r": 0.86,
                "Jpsi->lam1810_l0s1.Sigmabarlam1810_l0s1->Lam.Eta_total_0i": 0.62,
                "Jpsi->lam1810_l2s1.Sigmabarlam1810_l2s1->Lam.Eta_total_0r": 0.57,
                "Jpsi->lam1810_l2s1.Sigmabarlam1810_l2s1->Lam.Eta_total_0i": 2.31,
            }
            mc_s.vm.set_all(pdict_sym); mc_cp.vm.set_all(pdict_sym)
            I1_s = np.asarray(fcn_s.fcns[0].model.Amp(fcn_s.fcns[0].data))
            I2_s = np.asarray(fcn_s.fcns[1].model.Amp(fcn_s.fcns[1].data))
            I2_cp = np.asarray(fcn_cp.fcns[1].model.Amp(fcn_cp.fcns[1].data))
            rel_tf_c = float(np.max(np.abs(I2_s - I1_s) / I1_s))
            rel_tf_cp = float(np.max(np.abs(I2_cp - I1_s) / I1_s))
            print(f"  [tf-pwa Mode 2 vs Mode 1] C (p->+p): max|dI/I|={rel_tf_c:.3e}, CP (p->-p): max|dI/I|={rel_tf_cp:.3e}")
            assert rel_tf_c < 1e-13 and rel_tf_cp < 1e-13

        # Full 12-D GradientTape comparison at x0 and x1
        topo1 = dg1.chains[0].standard_topology()
        topo2 = dg2.chains[0].standard_topology()
        mr1_d = tf.cast(tf_d1["particle"][topo1[0].outs[0]]["m"], tf.float64)
        mr1_m = tf.cast(tf_m1["particle"][topo1[0].outs[0]]["m"], tf.float64)
        mr2_d = tf.cast(tf_d2["particle"][topo2[0].outs[0]]["m"], tf.float64)
        mr2_m = tf.cast(tf_m2["particle"][topo2[0].outs[0]]["m"], tf.float64)
        u1d_c = [tf.constant(u, dtype=tf.complex128) for u in tf_u1_d]
        u1m_c = [tf.constant(u, dtype=tf.complex128) for u in tf_u1_m]
        u2d_c = [tf.constant(u, dtype=tf.complex128) for u in tf_u2_d]
        u2m_c = [tf.constant(u, dtype=tf.complex128) for u in tf_u2_m]

        def eval_joint_12d(x_vec):
            x_tf = tf.Variable(x_vec, dtype=tf.float64)
            with tf.GradientTape() as tape:
                def mode_nll(ud_c, um_c, mrd, mrm, nd, nm, c_arr):
                    ad = tf.zeros((nd, K_FLAT), dtype=tf.complex128)
                    am = tf.zeros((nm, K_FLAT), dtype=tf.complex128)
                    for i, (_n1, _n2, _fam, _ci, (im, iw), (ir, ii)) in enumerate(CHAIN_META):
                        bwd = tf_BW(mrd, x_tf[im], x_tf[iw])
                        bwm = tf_BW(mrm, x_tf[im], x_tf[iw])
                        gv = tf.complex(x_tf[ir], x_tf[ii]) * tf.constant(c_arr[i], dtype=tf.complex128)
                        ad = ad + gv * ud_c[i] * bwd[:, None]
                        am = am + gv * um_c[i] * bwm[:, None]
                    Id = tf.reduce_sum(tf.math.real(ad * tf.math.conj(ad)), axis=-1)
                    Im = tf.reduce_sum(tf.math.real(am * tf.math.conj(am)), axis=-1)
                    return -tf.reduce_sum(tf.math.log(Id)) + float(nd) * tf.math.log(tf.reduce_mean(Im))
                L = (
                    mode_nll(u1d_c, u1m_c, mr1_d, mr1_m, n_d1, n_m1, c_m1)
                    + mode_nll(u2d_c, u2m_c, mr2_d, mr2_m, n_d2, n_m2, c_m2)
                )
            g = tape.gradient(L, x_tf)
            return float(L.numpy()), g.numpy()

        for tag in ("x0", "x1"):
            xv = par[tag]
            L_tf, g_tf = eval_joint_12d(xv)
            L_al, g_al = float(par["L_" + tag]), par["G_" + tag]
            dL = abs(L_al - L_tf)
            g_vrel = float(np.linalg.norm(g_al - g_tf) / np.linalg.norm(g_tf))
            g_mrel = float(np.max(np.abs(g_al - g_tf)) / np.max(np.abs(g_tf)))
            print(f"  [Joint 12-D @ {tag}] |dL|={dL:.3e}, grad_vec_rel={g_vrel:.3e}, grad_max_rel={g_mrel:.3e}")
            assert dL < 1e-11 and g_vrel < 1e-13 and g_mrel < 1e-13

        # Native MultiConfig CombineFCN end-to-end check at x1 (NLL + ALL 10 trainable gradients!)
        x1 = par["x1"]
        g_eff = [
            (x1[ir] + 1j * x1[ii]) * c_m1[i]
            for i, (_n1, _n2, _fam, _ci, _mw, (ir, ii)) in enumerate(CHAIN_META)
        ]
        g0 = g_eff[0]
        g_rel = [g / g0 for g in g_eff]

        pdict_x1 = {
            "lam1670_l1s0_mass": float(x1[0]),
            "lam1670_l1s0_width": float(x1[1]),
            "lam1810_l0s1_mass": float(x1[6]),
            "lam1810_l0s1_width": float(x1[7]),
        }
        for i in range(1, len(CHAIN_META)):
            tot_name = dg1.chains[i].total.name
            pdict_x1[tot_name + "_0r"] = float(abs(g_rel[i]))
            pdict_x1[tot_name + "_0i"] = float(np.angle(g_rel[i]))
        mc.vm.set_all(pdict_x1)

        # Verify var_equal synced Mode 2's masses, widths, AND couplings
        for i in range(len(CHAIN_META)):
            assert abs(float(dg1.chains[i][0].outs[0].get_mass()) - float(dg2.chains[i][0].outs[0].get_mass())) < 1e-15
            assert abs(float(dg1.chains[i][0].outs[0].get_width()) - float(dg2.chains[i][0].outs[0].get_width())) < 1e-15
            assert abs(complex(dg1.chains[i].total().numpy()[0]) - complex(dg2.chains[i].total().numpy()[0])) < 1e-15

        L_comb_tf, g_comb_tf = fcn.get_nll_grad()
        L_comb_tf = float(L_comb_tf.numpy())
        g_comb_tf = np.asarray(g_comb_tf.numpy(), dtype=np.float64)

        # Transform AlphaPWA 12-D gradient into native tf-pwa's exact 10 trainable variable order via chain rule
        g_al_12 = par["G_x1"]
        g_al_10 = np.zeros(len(mc.vm.trainable_vars), dtype=np.float64)
        mw_map = {
            "lam1670_l1s0_mass": 0, "lam1670_l1s0_width": 1,
            "lam1810_l0s1_mass": 6, "lam1810_l0s1_width": 7,
        }
        for k, vname in enumerate(mc.vm.trainable_vars):
            if vname in mw_map:
                g_al_10[k] = g_al_12[mw_map[vname]]
            else:
                for i in range(1, len(CHAIN_META)):
                    tot_name = dg1.chains[i].total.name
                    _, _, _, _, _, (ir, ii) = CHAIN_META[i]
                    r_i, phi_i = abs(g_rel[i]), np.angle(g_rel[i])
                    if vname == tot_name + "_0r":
                        dz = (g0 * np.exp(1j * phi_i)) / c_m1[i]
                        g_al_10[k] = g_al_12[ir] * dz.real + g_al_12[ii] * dz.imag
                    elif vname == tot_name + "_0i":
                        dz = (1j * g0 * r_i * np.exp(1j * phi_i)) / c_m1[i]
                        g_al_10[k] = g_al_12[ir] * dz.real + g_al_12[ii] * dz.imag

        dL_comb = abs(L_comb_tf - float(par["L_x1"]))
        g10_vrel = float(np.linalg.norm(g_al_10 - g_comb_tf) / np.linalg.norm(g_comb_tf))
        g10_mrel = float(np.max(np.abs(g_al_10 - g_comb_tf)) / np.max(np.abs(g_comb_tf)))
        # Also verify per-mode intensities directly
        I1_d_nat = np.asarray(amp1(tf_d1)) * (abs(g0) ** 2)
        I2_d_nat = np.asarray(amp2(tf_d2)) * (abs(g0) ** 2)
        dI1 = float(np.max(np.abs(I1_d_nat - par["Id_m1_x1"]) / par["Id_m1_x1"]))
        dI2 = float(np.max(np.abs(I2_d_nat - par["Id_m2_x1"]) / par["Id_m2_x1"]))
        print(
            f"  [Native MultiConfig CombineFCN @ x1] |dL|={dL_comb:.3e}, "
            f"10-D grad vec_rel={g10_vrel:.3e}, max_rel={g10_mrel:.3e}, "
            f"dI1={dI1:.3e}, dI2={dI2:.3e}"
        )
        assert dL_comb < 1e-11 and g10_vrel < 1e-13 and g10_mrel < 1e-13
        assert dI1 < 1e-12 and dI2 < 1e-12

    # ------------------------------------------------------------------ Check 5: Native tf-pwa MultiConfig MLE fit vs AlphaPWA JAX
    print("\n=== [5] End-to-End Joint MLE Fit Parity: Native tf-pwa MultiConfig vs AlphaPWA JAX ===")
    toy = np.load(os.path.join(workdir, "toy_payload.npz"))
    p_td1 = (toy["d1_Lam"], toy["d1_Sig"], toy["d1_Eta"])
    p_tm1 = (toy["m1_Lam"], toy["m1_Sig"], toy["m1_Eta"])
    p_td2 = (toy["d2_Lam"], toy["d2_Sig"], toy["d2_Eta"])
    p_tm2 = (toy["m2_Lam"], toy["m2_Sig"], toy["m2_Eta"])

    with tempfile.TemporaryDirectory() as td_fit:
        mc_f, fcn_f = make_multiconfig(td_fit, p_td1, p_tm1, p_td2, p_tm2)
        dg1_f = fcn_f.fcns[0].model.Amp.decay_group

        # Initialize native MultiConfig at the EXACT same perturbed starting point x_init as AlphaPWA
        x_init = toy["x_init"]
        g_eff_init = [
            (x_init[ir] + 1j * x_init[ii]) * c_m1[i]
            for i, (_n1, _n2, _fam, _ci, _mw, (ir, ii)) in enumerate(CHAIN_META)
        ]
        g_rel_init = [g / g_eff_init[0] for g in g_eff_init]
        pdict_init = {
            "lam1670_l1s0_mass": float(x_init[0]),
            "lam1670_l1s0_width": float(x_init[1]),
            "lam1810_l0s1_mass": float(x_init[6]),
            "lam1810_l0s1_width": float(x_init[7]),
        }
        for i in range(1, len(CHAIN_META)):
            tot_name = dg1_f.chains[i].total.name
            pdict_init[tot_name + "_0r"] = float(abs(g_rel_init[i]))
            pdict_init[tot_name + "_0i"] = float(np.angle(g_rel_init[i]))
        mc_f.vm.set_all(pdict_init)

        var_names = list(mc_f.vm.trainable_vars)
        x0_tf = np.array([float(mc_f.vm.variables[k].numpy()) for k in var_names], dtype=np.float64)
        bnds_tf = []
        for k in var_names:
            if k == "lam1670_l1s0_mass":
                bnds_tf.append((1.60, 1.80))
            elif k == "lam1670_l1s0_width":
                bnds_tf.append((0.008, 0.30))
            elif k == "lam1810_l0s1_mass":
                bnds_tf.append((1.75, 1.98))
            elif k == "lam1810_l0s1_width":
                bnds_tf.append((0.010, 0.35))
            elif k.endswith("_0r"):
                bnds_tf.append((1e-4, 20.0))
            else:
                bnds_tf.append((None, None))

        tvars_f = [mc_f.vm.variables[k] for k in var_names]
        amp1_f = fcn_f.fcns[0].model.Amp
        amp2_f = fcn_f.fcns[1].model.Amp
        d1_f, m1_f = fcn_f.fcns[0].data, fcn_f.fcns[0].mcdata
        d2_f, m2_f = fcn_f.fcns[1].data, fcn_f.fcns[1].mcdata
        nd1_f, nd2_f = float(len(p_td1[0])), float(len(p_td2[0]))

        @tf.function
        def fast_nll_grad_tf():
            with tf.GradientTape() as tape:
                i1d, i1m = amp1_f(d1_f), amp1_f(m1_f)
                i2d, i2m = amp2_f(d2_f), amp2_f(m2_f)
                L = (
                    -tf.reduce_sum(tf.math.log(i1d))
                    + nd1_f * tf.math.log(tf.reduce_mean(i1m))
                    - tf.reduce_sum(tf.math.log(i2d))
                    + nd2_f * tf.math.log(tf.reduce_mean(i2m))
                )
            return L, tape.gradient(L, tvars_f)

        def fg_tf(vec):
            for v, val_i in zip(tvars_f, vec):
                v.assign(float(val_i))
            val, grads = fast_nll_grad_tf()
            return float(val.numpy()), np.array([float(g.numpy()) for g in grads], dtype=np.float64)

        res_tf = minimize(
            fg_tf, x0_tf, jac=True, method="L-BFGS-B", bounds=bnds_tf,
            options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 400},
        )
        res_tf2 = minimize(
            fg_tf, res_tf.x, jac=True, method="BFGS",
            options={"gtol": 1e-9, "maxiter": 200},
        )
        opt_tf = res_tf2.x.copy() if res_tf2.fun <= res_tf.fun else res_tf.x.copy()
        L_tf_opt, g_tf_opt = fg_tf(opt_tf)
        # Cross-check final optimum directly through native CombineFCN.get_nll_grad
        L_comb_opt, g_comb_opt = fcn_f.get_nll_grad(opt_tf)
        assert abs(float(L_comb_opt.numpy()) - L_tf_opt) < 1e-10
        assert float(np.max(np.abs(np.asarray(g_comb_opt.numpy()) - g_tf_opt))) < 1e-9
        mc_f.vm.set_all(dict(zip(var_names, opt_tf)))

        # Compare converged optimum against AlphaPWA JAX joint fit
        x_al = toy["x_jt_alpha"]
        L_al_opt = float(toy["L_jt_alpha"])
        dL_opt = abs(L_tf_opt - L_al_opt)

        m1_tf = float(mc_f.vm.variables["lam1670_l1s0_mass"].numpy())
        w1_tf = float(mc_f.vm.variables["lam1670_l1s0_width"].numpy())
        m2_tf = float(mc_f.vm.variables["lam1810_l0s1_mass"].numpy())
        w2_tf = float(mc_f.vm.variables["lam1810_l0s1_width"].numpy())
        mw_tf = np.array([m1_tf, w1_tf, m2_tf, w2_tf])
        mw_al = np.array([x_al[0], x_al[1], x_al[6], x_al[7]])
        max_dmw = float(np.max(np.abs(mw_tf - mw_al)))

        # Compare relative complex couplings g_eff[i] / g_eff[0]
        g_eff_al = [
            (x_al[ir] + 1j * x_al[ii]) * c_m1[i]
            for i, (_n1, _n2, _fam, _ci, _mw, (ir, ii)) in enumerate(CHAIN_META)
        ]
        g_rel_al = [g / g_eff_al[0] for g in g_eff_al]
        max_dg = 0.0
        for i in range(1, len(CHAIN_META)):
            tot_name = dg1_f.chains[i].total.name
            r_tf = float(mc_f.vm.variables[tot_name + "_0r"].numpy())
            phi_tf = float(mc_f.vm.variables[tot_name + "_0i"].numpy())
            g_rel_tf = r_tf * np.exp(1j * phi_tf)
            max_dg = max(max_dg, abs(g_rel_tf - g_rel_al[i]))

        print(f"  [tf-pwa MultiConfig opt] L={L_tf_opt:.8f}, |g|={np.linalg.norm(g_tf_opt):.2e}")
        print(f"    m1670={m1_tf:.6f}, w1670={w1_tf:.6f}, m1810={m2_tf:.6f}, w1810={w2_tf:.6f}")
        print(
            f"  [AlphaPWA JAX vs tf-pwa MultiConfig opt] "
            f"|dL|={dL_opt:.3e}, max|d(m,Gamma)|={max_dmw:.3e}, max|dg_rel|={max_dg:.3e}"
        )
        assert dL_opt < 1e-8 and max_dmw < 1e-6 and max_dg < 1e-5

    print("\nPASS: Simultaneous charge-conjugate (J/psi -> eta Lambda Sigmabar0 + c.c.) parity & joint MLE fit verified!")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--_alpha":
        _alpha_worker(sys.argv[2])
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--_tfpwa":
        _tfpwa_worker(sys.argv[2])
        return

    with tempfile.TemporaryDirectory(prefix="bam913_joint_cc_") as td:
        subprocess.run([ALPHA_PY, os.path.abspath(__file__), "--_alpha", td], check=True)
        subprocess.run([TFPWA_PY, os.path.abspath(__file__), "--_tfpwa", td], check=True)


if __name__ == "__main__":
    main()
