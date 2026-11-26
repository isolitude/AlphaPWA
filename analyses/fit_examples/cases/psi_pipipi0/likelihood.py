"""psi_pipipi0 的 likelihood：ψ → π⁺π⁻π⁰，ρ / ρ₃ / ρ₅ 三族相干。

契约（`agent/likelihood/gen/templates/likelihood_requirements.md` §1）：
模块级纯函数，`data` 作为参数传入，驱动可以把它沿事例轴分片。

每族 3 条道，分别对应三种 ππ 配对（12 / 13 / 23）。同一族的三条道共用一个
ρ 的质量与宽度，但**每条道的 s 不同** —— 所以没有"一族一个线形"，线形是
逐道的 `(n_ch, N)`。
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

# 族 -> (spec 目录, cartesian 文件, 级联文件, 质量/宽度在 x 里的下标, 第一个耦合的下标)
FAMILIES = (
    ("ex1_rho", "ex1_pipipi0_rho", "ex1_pipipi0_rho_kk.npy", "ex1_pipipi0_rho_hel.npy", 0, 2),
    ("ex1_rho3", "ex1_pipipi0_rho3", "ex1_pipipi0_rho3_kk.npy", "ex1_pipipi0_rho3_hel.npy", 8, 10),
    ("ex1_rho5", "ex1_pipipi0_rho5", "rhopi5_kk.npy", "rhopi5_hel.npy", 16, 18),
)
N_CH = 3
N_FREE = 24
# 道 i 的 s 用哪一对末态（道的顺序 = spec 的 [[channel]] 顺序：12, 13, 23）
PAIRS = (("Pip1", "Pim2"), ("Pi0", "Pip1"), ("Pi0", "Pim2"))


def _invariant(p, q):
    """s = m²(p+q)，四动量布局 (x, y, z, E)。"""
    t = np.asarray(p, dtype=np.float64) + np.asarray(q, dtype=np.float64)
    return t[:, 3] ** 2 - np.sum(t[:, :3] ** 2, axis=1)


TFC_WEIGHT = 0.0        # 本 case 的份额罚项权重（T03 用）


def _start(case_dir, basis):
    with open(os.path.join(case_dir, "params", "fit_start.%s.toml" % basis), "rb") as fh:
        start = tomllib.load(fh)
    if len(start["free"]) != N_FREE:
        raise SystemExit("fit_start 有 %d 个自由参数，本文件按 %d 个写死"
                         % (len(start["free"]), N_FREE))
    return start


def load_data(case_dir, basis, n_data=0, n_mc=0):
    """张量 + 逐道 s，切成 data / mc 两段；只返回 numpy。"""
    cascade = basis == "helicity_cascade"
    keep = [0, 2] if cascade else [0, 1]                 # 横向槽位
    raw = []
    for name, spec, kk, hel, _, _ in FAMILIES:
        raw.append(np.load(os.path.join(case_dir, "tensors", spec, basis,
                                        hel if cascade else kk)))
    n = raw[0].shape[1]
    n_data = int(min(n_data or n, n))
    n_mc = int(min(n_mc or n, n))
    # 单份四动量：data 取前 n_data 个，mc 取**末尾** n_mc 个
    cut = {"data_": slice(0, n_data), "mc_": slice(n - n_mc, n)}

    with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        s = np.stack([_invariant(mom[a], mom[b]) for a, b in PAIRS])   # (3, n)

    data = {}
    for prefix, sl in cut.items():
        for (name, *_), t in zip(FAMILIES, raw):
            t = t[:, sl][..., keep]
            if np.iscomplexobj(t):
                t = np.stack([t.real, t.imag])           # dplex：(2, n_ch, N, 2)
            data[prefix + name] = np.ascontiguousarray(t)
        data[prefix + "s"] = np.ascontiguousarray(s[:, sl])            # (3, N)

    start = _start(case_dir, basis)
    for name, *_ in FAMILIES:
        data["scale_" + name] = np.asarray(start["scale"][name], dtype=np.float64)
    return data


def initial_args(case_dir, basis):
    return np.array([row["value"] for row in _start(case_dir, basis)["free"]],
                    dtype=np.float64)


def _components(args, data, prefix):
    s = data[prefix + "s"]
    outs = []
    for name, _, _, _, m, c0 in FAMILIES:
        # 同一个 ρ 的线形，在三条道各自的 s 上取值 -> (2, n_ch, N)
        line = BW(args[m], args[m + 1], s)
        g = dconstruct(args[c0:c0 + 2 * N_CH:2], args[c0 + 1:c0 + 2 * N_CH:2])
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
