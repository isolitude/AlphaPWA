"""psi_phietaetap_bam670 的 likelihood：BESIII BAM-00670 (PRL 134, 191901 (2025))。

psi(3686) -> phi eta eta' (phi -> K+ K-)，六族十六道相干求和：
  phi_2170_etap : 1-- -> phi eta   (BWR_tf_s2 l=1, d=0, 1 道)
  x_2300_etap   : 1+- -> phi eta   (BWR_tf_s2 l=0, d=0, 4 道 SS/SD/DS/DD)
  phi_2170_eta  : 1-- -> phi eta'  (BWR_tf_s2 l=1, d=0, 1 道)
  h1_1900_eta   : 1+- -> phi eta'  (BW 常数宽, 阈下, 4 道 SS/SD/DS/DD)
  x_2300_eta    : 1+- -> phi eta'  (BWR_tf_s2 l=0, d=0, 4 道 SS/SD/DS/DD)
  phsp          : 0++ -> eta eta'  (非共振 none, 2 道 S/D)
六族均乘固定窄共振 phi(1020) -> K+ K- 的 BW (m=1.019461, Gamma=0.004249)。

契约遵循 `agent/likelihood/gen/templates/likelihood_requirements.md`：
模块级纯函数，`data` 显式传入，支持 JAX 多设备沿事例轴分片。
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

N_FREE = 42
M_PHI = 1.019461
G_PHI = 0.004249
M_ETA = 0.547862
M_ETAP = 0.95778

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


def _inv_sq(*vecs):
    """多体不变质量平方 s = (sum p_i)^2，四动量布局 (x, y, z, E)。"""
    tot = np.zeros_like(vecs[0], dtype=np.float64)
    for v in vecs:
        tot = tot + np.asarray(v, dtype=np.float64)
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
    """加载五份张量缓存与三组不变质量平方 s，按单文件前/尾切片；只返回 numpy。"""
    cascade = basis == "helicity_cascade"
    keep = [0, 2] if cascade else [0, 1]
    suffix = "_hel.npy" if cascade else "_kk.npy"

    raw = {}
    for stem in SPEC_STEMS:
        fpath = os.path.join(case_dir, "tensors", stem, basis, stem + suffix)
        raw[stem] = np.load(fpath)

    n = int(raw["psi_phietaetap_v_etap"].shape[1])
    n_data = int(min(n_data or n, n))
    n_mc = int(min(n_mc or n, n))
    slices = {"data_": slice(0, n_data), "mc_": slice(n - n_mc, n)}

    # s 行索引：0 = s(Kp+Km), 1 = s(Kp+Km+Eta), 2 = s(Kp+Km+Etap)
    with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        kp, km, eta, etap = mom["Kp"], mom["Km"], mom["Eta"], mom["Etap"]
        s_all = np.stack([
            _inv_sq(kp, km),
            _inv_sq(kp, km, eta),
            _inv_sq(kp, km, etap),
        ], axis=0)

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


def _contract_single_prop(tensor, line_1d, g_re, g_im, scale):
    """同一族全部道共用一条 1D 线形：先道相干加权，再与线形和张量缩并。"""
    g = dconstruct(g_re, g_im) * scale[None, :]
    line = _to_dplex(line_1d)
    if tensor.ndim == 4:
        a = deinsum("c,cek->ek", g, tensor)
    else:
        a = deinsum_ord("cek,c->ek", tensor, g)
    return deinsum("ek,e->ek", a, line)


def _family_amplitudes(args, data, prefix):
    s = data[prefix + "s"]
    s_phi = s[0]
    s_pe = s[1]
    s_pep = s[2]

    f_phi = propagators.bw(jnp, s_phi, M_PHI, G_PHI)

    # 1) phi(2170) eta': BWR_tf_s2(l=1, d=0) * BW(phi)
    f_phi2170_etap = propagators.bwr_tf_s2(
        jnp, s_pe, s_phi, args[0], args[1],
        l=1, d=0.0, m1_ref=M_PHI, m2=M_ETA) * f_phi
    a_phi2170_etap = _contract_single_prop(
        data[prefix + "psi_phietaetap_v_etap"], f_phi2170_etap,
        args[2:3], args[3:4], data["scale_phi_2170_etap"])

    # 2) X(2300) eta': BWR_tf_s2(l=0, d=0) * BW(phi), 4 道 SS/SD/DS/DD
    f_x2300_etap = propagators.bwr_tf_s2(
        jnp, s_pe, s_phi, args[4], args[5],
        l=0, d=0.0, m1_ref=M_PHI, m2=M_ETA) * f_phi
    a_x2300_etap = _contract_single_prop(
        data[prefix + "psi_phietaetap_h1_etap"], f_x2300_etap,
        args[6:14:2], args[7:14:2], data["scale_x_2300_etap"])

    # 3) phi(2170) eta: BWR_tf_s2(l=1, d=0) * BW(phi)
    f_phi2170_eta = propagators.bwr_tf_s2(
        jnp, s_pep, s_phi, args[14], args[15],
        l=1, d=0.0, m1_ref=M_PHI, m2=M_ETAP) * f_phi
    a_phi2170_eta = _contract_single_prop(
        data[prefix + "psi_phietaetap_v_eta"], f_phi2170_eta,
        args[16:17], args[17:18], data["scale_phi_2170_eta"])

    # 4) h1(1900) eta: BW(常数宽, 阈下) * BW(phi), 4 道 SS/SD/DS/DD
    t_h1_eta = data[prefix + "psi_phietaetap_h1_eta"]
    f_h1_1900_eta = propagators.bw(jnp, s_pep, args[18], args[19]) * f_phi
    a_h1_1900_eta = _contract_single_prop(
        t_h1_eta, f_h1_1900_eta,
        args[20:28:2], args[21:28:2], data["scale_h1_1900_eta"])

    # 5) X(2300) eta: BWR_tf_s2(l=0, d=0) * BW(phi), 4 道 SS/SD/DS/DD
    f_x2300_eta = propagators.bwr_tf_s2(
        jnp, s_pep, s_phi, args[28], args[29],
        l=0, d=0.0, m1_ref=M_PHI, m2=M_ETAP) * f_phi
    a_x2300_eta = _contract_single_prop(
        t_h1_eta, f_x2300_eta,
        args[30:38:2], args[31:38:2], data["scale_x_2300_eta"])

    # 6) PHSP (f0 NR): none * BW(phi), 2 道 S/D
    a_phsp = _contract_single_prop(
        data[prefix + "psi_phietaetap_phif0"], f_phi,
        args[38:42:2], args[39:42:2], data["scale_phsp"])

    return (
        a_phi2170_etap,
        a_x2300_etap,
        a_phi2170_eta,
        a_h1_1900_eta,
        a_x2300_eta,
        a_phsp,
    )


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
