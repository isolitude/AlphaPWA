"""psi_kkpipi 的 likelihood：ψ → K⁺K⁻π⁺π⁻，ρ′π / b₁π / K*₀ / K*₂ 四族相干。

契约（`agent/likelihood/gen/templates/likelihood_requirements.md` §1）：
模块级纯函数，`data` 作为参数传入，驱动可以把它沿事例轴分片。

本 case 的坑是 **s 配对**（`notes/physics.md`）。三体子系统有两种：

    minus = m²(K⁺K⁻π⁻)      plus = m²(K⁺K⁻π⁺)

ρ′π、K*₀、K*₂ 的偶数道配 minus、奇数道配 plus；**b₁π 反过来**（偶数道 plus、
奇数道 minus），而且 b₁ 的每条道还要再乘 φ → K⁺K⁻ 的 BW（φ 的质量/宽度固定）。
让同族两道共用一个 s 时数值"看起来合理"但完全错（I 差 34 倍）。
"""
import os
import tomllib

import numpy as np

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax                                                       # noqa: E402
import jax.numpy as jnp                                          # noqa: E402

jax.config.update("jax_enable_x64", True)

from agent.likelihood.formulas.dplex import (                    # noqa: E402
    BW, dabs, dconstruct, deinsum, deinsum_ord)

# φ 钉在 PDG 值（free_params.toml 里 fixed = true）
PHI_MASS = 1.019461
PHI_WIDTH = 0.0042

# s 的行：0 = minus = K⁺K⁻π⁻，1 = plus = K⁺K⁻π⁺
MINUS, PLUS = 0, 1
# 族 -> (张量目录, cartesian 文件, 级联文件, 质量下标, 每条道用哪一行 s, 乘不乘 φ)
# 第一个耦合的下标 = 质量下标 + 2（每族先是 R 的 mass/width，再是逐道 const/theta）
FAMILIES = (
    ("ex3_rhopi", "rhopi_kk.npy", "rhopi_casc.npy", 0, (MINUS, PLUS), False),
    ("ex3_b1pi", "b1pi_kk.npy", "b1pi_casc.npy", 6, (PLUS, MINUS) * 4, True),
    ("ex5_kst0", "kstpi_kk.npy", "kstpi_hel.npy", 24, (MINUS, PLUS), False),
    ("ex5_kst2", "kstpi_kk.npy", "kstpi_hel.npy", 30, (MINUS, PLUS) * 4, False),
)
N_FREE = 48


def _mass2(p):
    """s = m²(p)，四动量布局 (x, y, z, E)。"""
    p = np.asarray(p, dtype=np.float64)
    return p[:, 3] ** 2 - np.sum(p[:, :3] ** 2, axis=1)


TFC_WEIGHT = 0.0        # 本 case 的份额罚项权重（T03 用）


def _start(case_dir, basis):
    with open(os.path.join(case_dir, "params", "fit_start.%s.toml" % basis), "rb") as fh:
        start = tomllib.load(fh)
    if len(start["free"]) != N_FREE:
        raise SystemExit("fit_start 有 %d 个自由参数，本文件按 %d 个写死"
                         % (len(start["free"]), N_FREE))
    return start


def load_data(case_dir, basis, n_data=0, n_mc=0):
    """张量 + 三组 s（minus / plus / K⁺K⁻），切成 data / mc 两段；只返回 numpy。"""
    cascade = basis == "helicity_cascade"
    keep = [0, 2] if cascade else [0, 1]                 # 横向槽位
    raw = [np.load(os.path.join(case_dir, "tensors", name, basis, hel if cascade else kk))
           for name, kk, hel, *_ in FAMILIES]
    n = raw[0].shape[1]
    n_data = int(min(n_data or n, n))
    n_mc = int(min(n_mc or n, n))
    # 单份四动量：data 取前 n_data 个，mc 取**末尾** n_mc 个
    cut = {"data_": slice(0, n_data), "mc_": slice(n - n_mc, n)}

    with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        kp, km, pip, pim = (np.asarray(mom[k], dtype=np.float64)
                            for k in ("Kp", "Km", "Pip", "Pim"))
    s3 = np.stack([_mass2(kp + km + pim), _mass2(kp + km + pip)])     # (2, n)
    s_phi = _mass2(kp + km)

    data = {}
    for prefix, sl in cut.items():
        for (name, *_), t in zip(FAMILIES, raw):
            t = t[:, sl][..., keep]
            if np.iscomplexobj(t):
                t = np.stack([t.real, t.imag])           # dplex：(2, n_ch, N, 2)
            data[prefix + name] = np.ascontiguousarray(t)
        data[prefix + "s3"] = np.ascontiguousarray(s3[:, sl])
        data[prefix + "s_phi"] = s_phi[sl]

    start = _start(case_dir, basis)
    for name, *_ in FAMILIES:
        data["scale_" + name] = np.asarray(start["scale"][name], dtype=np.float64)
    return data


def initial_args(case_dir, basis):
    return np.array([row["value"] for row in _start(case_dir, basis)["free"]],
                    dtype=np.float64)


def _components(args, data, prefix):
    s3 = data[prefix + "s3"]
    phi = BW(PHI_MASS, PHI_WIDTH, data[prefix + "s_phi"])         # b₁ 那一族用
    outs = []
    for name, _, _, m, rows, with_phi in FAMILIES:
        n_ch = len(rows)
        c0 = m + 2
        # R 在两个三体子系统上各算一次，再按道表摆成 (2, n_ch, N)
        r = {MINUS: BW(args[m], args[m + 1], s3[MINUS]),
             PLUS: BW(args[m], args[m + 1], s3[PLUS])}
        if with_phi:
            r = {k: deinsum("e,e->e", v, phi) for k, v in r.items()}
        line = jnp.stack([r[k] for k in rows], axis=1)
        g = dconstruct(args[c0:c0 + 2 * n_ch:2], args[c0 + 1:c0 + 2 * n_ch:2])
        g = g * data["scale_" + name][None, :]           # 逐道归一化乘在耦合上
        weighted = deinsum("c,ce->ce", g, line)
        t = data[prefix + name]
        if t.ndim == 4:                                  # 级联：复张量
            outs.append(deinsum("cek,ce->ek", t, weighted))
        else:                                            # 协变：实张量
            outs.append(deinsum_ord("cek,ce->ek", t, weighted))
    return outs

def intensity(args, data, prefix):
    return jnp.sum(dabs(sum(_components(args, data, prefix))), axis=-1)
def likelihood(args, data):
    # 本 case 两条罚项的权重都是 0：只有 data 项与归一化项
    tiny = jnp.finfo(jnp.float64).tiny
    i_data = intensity(args, data, "data_")
    i_mc = intensity(args, data, "mc_")
    n_data = i_data.shape[0]
    return (-jnp.sum(jnp.log(jnp.maximum(i_data, tiny)))
            + n_data * jnp.log(jnp.maximum(jnp.mean(i_mc), tiny)))
