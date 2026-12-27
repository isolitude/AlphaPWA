"""ee_ksklpi0_bam655 的 likelihood：BESIII BAM-00655 (JHEP 01 (2024) 180)。

e+e- -> Ks Kl pi0 (sqrt(s) = 2.396 GeV)，五族相干求和：
  phi_1020  (固定 m=1.019, Γ=0.0042)   s_12 = m^2(Ks+Kl)
  phi_1680  (自由 m, Γ)                 s_12 = m^2(Ks+Kl)
  kst_892   (自由 m, Γ, 13/23 共用耦合 +1)  s_13, s_23
  k2_1430   (自由 m, Γ, 13/23 共用耦合 -1)  s_13, s_23
  kst_1680  (自由 m, Γ, 13/23 共用耦合 +1)  s_13, s_23

契约遵循 `agent/likelihood/gen/templates/likelihood_requirements.md`：
模块级纯函数，`data` 作为参数传入，支持 JAX 多设备沿事例轴分片。
"""
import os
import tomllib

import numpy as np

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax                                                       # noqa: E402
import jax.numpy as jnp                                          # noqa: E402

jax.config.update("jax_enable_x64", True)

from agent.likelihood.formulas.dplex import (                    # noqa: E402
    dabs, dconstruct, deinsum, deinsum_ord)
from agent.likelihood.formulas import propagators                # noqa: E402

N_FREE = 18
M_KS = 0.497611
M_KL = 0.497611
M_PI0 = 0.1349768
PHI_1020_MASS = 1.019
PHI_1020_WIDTH = 0.0042

# s 的行索引：0 = (Ks, Kl), 1 = (Ks, Pi0), 2 = (Kl, Pi0)
PAIRS = (("Ks", "Kl"), ("Ks", "Pi0"), ("Kl", "Pi0"))
SPEC_STEMS = ("ee_ksklpi0_phi", "ee_ksklpi0_kstar", "ee_ksklpi0_k2star")
FAMILY_NAMES = ("phi_1020", "phi_1680", "kst_892", "k2_1430", "kst_1680")


def _invariant(p, q):
    """两体不变质量平方 s = (p+q)^2，四动量布局 (x, y, z, E)。"""
    tot = np.asarray(p, dtype=np.float64) + np.asarray(q, dtype=np.float64)
    return tot[:, 3] ** 2 - np.sum(tot[:, :3] ** 2, axis=1)


def _load_start(case_dir, basis):
    path = os.path.join(case_dir, "params", "fit_start.%s.toml" % basis)
    with open(path, "rb") as fh:
        start = tomllib.load(fh)
    if len(start["free"]) != N_FREE:
        raise SystemExit("fit_start 有 %d 个自由参数，本文件按 %d 个写死"
                         % (len(start["free"]), N_FREE))
    return start


def load_data(case_dir, basis, n_data=0, n_mc=0):
    """加载三份去重张量缓存与三组 s，按单文件前/尾切片；只返回 numpy。"""
    cascade = basis == "helicity_cascade"
    keep = [0, 2] if cascade else [0, 1]
    suffix = "_hel.npy" if cascade else "_kk.npy"
    raw = {}
    for stem in SPEC_STEMS:
        fpath = os.path.join(case_dir, "tensors", stem, basis, stem + suffix)
        raw[stem] = np.load(fpath)

    n = int(raw["ee_ksklpi0_phi"].shape[1])
    n_data = int(min(n_data or n, n))
    n_mc = int(min(n_mc or n, n))
    slices = {"data_": slice(0, n_data), "mc_": slice(n - n_mc, n)}

    with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        s_all = np.stack([_invariant(mom[a], mom[b]) for a, b in PAIRS], axis=0)

    data = {}
    for prefix, sl in slices.items():
        for stem in SPEC_STEMS:
            t = raw[stem][:, sl][..., keep]
            if np.iscomplexobj(t):
                t = np.stack([t.real, t.imag], axis=0)
            data[prefix + stem] = np.ascontiguousarray(t)
        data[prefix + "s"] = np.ascontiguousarray(s_all[:, sl])

    start = _load_start(case_dir, basis)
    for fam in FAMILY_NAMES:
        data["scale_" + fam] = np.asarray(start["scale"][fam], dtype=np.float64)
    return data


def initial_args(case_dir, basis):
    return np.array([row["value"] for row in _load_start(case_dir, basis)["free"]],
                    dtype=np.float64)


def _to_dplex(z):
    return dconstruct(z.real, z.imag)


def _contract_family(tensor, line, g_re, g_im, scale):
    """先逐道乘线形，再按归一化耦合对道相干求和。"""
    g = dconstruct(g_re, g_im) * scale[None, :]
    weighted = deinsum("c,ce->ce", g, line)
    if tensor.ndim == 4:
        return deinsum("cek,ce->ek", tensor, weighted)
    return deinsum_ord("cek,ce->ek", tensor, weighted)


def _family_amplitudes(args, data, prefix):
    s = data[prefix + "s"]
    s12 = s[0:1]
    s1323 = s[1:3]

    t_phi = data[prefix + "ee_ksklpi0_phi"]
    t_k1 = data[prefix + "ee_ksklpi0_kstar"]
    t_k2 = data[prefix + "ee_ksklpi0_k2star"]

    # 1) phi(1020): 固定 m, width；单道 (12)
    f_phi1020 = _to_dplex(propagators.bwr_tf(
        jnp, s12, PHI_1020_MASS, PHI_1020_WIDTH,
        l=1, d=0.0, m1=M_KS, m2=M_KL))
    a_phi1020 = _contract_family(
        t_phi, f_phi1020, args[0:1], args[1:2], data["scale_phi_1020"])

    # 2) phi(1680): 自由 m, width；单道 (12)
    f_phi1680 = _to_dplex(propagators.bwr_tf(
        jnp, s12, args[2], args[3], l=1, d=0.0, m1=M_KS, m2=M_KL))
    a_phi1680 = _contract_family(
        t_phi, f_phi1680, args[4:5], args[5:6], data["scale_phi_1680"])

    # 3) K*(892): 自由 m, width；(13)/(23) 共用复耦合（C 宇称反对称已由子粒子序保证）
    f_kst892 = _to_dplex(propagators.bwr_tf(
        jnp, s1323, args[6], args[7], l=1, d=0.0, m1=M_KS, m2=M_PI0))
    a_kst892 = _contract_family(
        t_k1, f_kst892,
        jnp.stack([args[8], args[8]]), jnp.stack([args[9], args[9]]),
        data["scale_kst_892"])

    # 4) K2*(1430): 自由 m, width；(13)/(23) 共用复耦合且带 C-odd 符号 -1（g_23 = -g_13）
    f_k2 = _to_dplex(propagators.bwr_tf(
        jnp, s1323, args[10], args[11], l=2, d=0.0, m1=M_KS, m2=M_PI0))
    a_k2 = _contract_family(
        t_k2, f_k2,
        jnp.stack([args[12], -args[12]]), jnp.stack([args[13], -args[13]]),
        data["scale_k2_1430"])

    # 5) K*(1680): 自由 m, width；(13)/(23) 共用复耦合
    f_kst1680 = _to_dplex(propagators.bwr_tf(
        jnp, s1323, args[14], args[15], l=1, d=0.0, m1=M_KS, m2=M_PI0))
    a_kst1680 = _contract_family(
        t_k1, f_kst1680,
        jnp.stack([args[16], args[16]]), jnp.stack([args[17], args[17]]),
        data["scale_kst_1680"])

    return (a_phi1020, a_phi1680, a_kst892, a_k2, a_kst1680)


def intensity(args, data, prefix):
    amp = sum(_family_amplitudes(args, data, prefix))
    return jnp.sum(dabs(amp), axis=-1)


def likelihood(args, data):
    """无罚项无分箱最大似然 NLL = -sum log I_data + N_data * log <I>_mc。"""
    tiny = jnp.finfo(jnp.float64).tiny
    i_data = intensity(args, data, "data_")
    i_mc = intensity(args, data, "mc_")
    n_data = i_data.shape[0]
    return (-jnp.sum(jnp.log(jnp.maximum(i_data, tiny)))
            + n_data * jnp.log(jnp.maximum(jnp.mean(i_mc), tiny)))
