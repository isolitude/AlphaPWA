"""psi_omega_kk 的 likelihood：ψ(2S) → ω K⁺K⁻，ω 一族 7 条道。

契约（`agent/likelihood/gen/templates/likelihood_requirements.md` §1）：
模块级纯函数，`data` 作为参数传入，驱动可以把它沿事例轴分片。

7 条道共用同一个 ω 线形（都在 m²(π⁺π⁻π⁰) 上取值），各有自己的复耦合。
本 case **只有 cartesian 基**：ω 是三体节点，没有级联的树，`helicity_cascade`
无定义。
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

FAMILY = "ex4_omega"
N_CH = 7
N_FREE = 16          # ω 的 (m, Γ) + 7 条道的 (const, theta)


TFC_WEIGHT = 0.0        # 本 case 的份额罚项权重（T03 用）


def _start(case_dir, basis):
    with open(os.path.join(case_dir, "params", "fit_start.%s.toml" % basis), "rb") as fh:
        start = tomllib.load(fh)
    if len(start["free"]) != N_FREE:
        raise SystemExit("fit_start 有 %d 个自由参数，本文件按 %d 个写死"
                         % (len(start["free"]), N_FREE))
    return start


def load_data(case_dir, basis, n_data=0, n_mc=0):
    """张量 + ω 的 s，切成 data / mc 两段；只返回 numpy。"""
    if basis != "cartesian":
        raise SystemExit("psi_omega_kk 只有 cartesian cache（三体节点无级联形式）")
    t = np.load(os.path.join(case_dir, "tensors", "ex4_omega_kk", basis,
                             "ex4_omega_kk_kk.npy"))
    n = t.shape[1]
    n_data = int(min(n_data or n, n))
    n_mc = int(min(n_mc or n, n))
    # 单份四动量：data 取前 n_data 个，mc 取**末尾** n_mc 个
    cut = {"data_": slice(0, n_data), "mc_": slice(n - n_mc, n)}

    with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        # 布局是 (x, y, z, E)，不是常见的 (E, x, y, z)
        p = (np.asarray(mom["Pip"], dtype=np.float64) + np.asarray(mom["Pim"], dtype=np.float64)
             + np.asarray(mom["Pi0"], dtype=np.float64))
    s = p[:, 3] ** 2 - np.sum(p[:, :3] ** 2, axis=1)

    data = {}
    for prefix, sl in cut.items():
        data[prefix + "omega"] = np.ascontiguousarray(t[:, sl][..., [0, 1]])   # 横向 (x, y)
        data[prefix + "s"] = s[sl]
    data["scale_" + FAMILY] = np.asarray(_start(case_dir, basis)["scale"][FAMILY],
                                         dtype=np.float64)
    return data


def initial_args(case_dir, basis):
    return np.array([row["value"] for row in _start(case_dir, basis)["free"]],
                    dtype=np.float64)


def _components(args, data, prefix):
    line = BW(args[0], args[1], data[prefix + "s"])               # 7 条道共用
    g = dconstruct(args[2:2 + 2 * N_CH:2], args[3:2 + 2 * N_CH:2])
    g = g * data["scale_" + FAMILY][None, :]                      # 逐道归一化乘在耦合上
    weighted = deinsum("c,e->ce", g, line)
    return [deinsum_ord("cek,ce->ek", data[prefix + "omega"], weighted)]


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
