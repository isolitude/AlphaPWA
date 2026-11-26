"""psi_phi4pi 的 likelihood：ψ → φ π⁺π⁻π⁺π⁻，σ 交换 / ρρ / f₂σ 三族相干。

契约（`agent/likelihood/gen/templates/likelihood_requirements.md` §1）：
模块级纯函数，`data` 作为参数传入，驱动可以把它沿事例轴分片。

三族都只乘一个 φ → K⁺K⁻ 的线形（每族自己的 m, Γ），所有道都在同一个
s = m²(K⁺K⁻) 上取值；道与道之间只差耦合与张量。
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

# 族 -> (张量目录, 级联文件名, 质量下标, 道数)；cartesian 文件名三族相同。
# 第一个耦合的下标 = 质量下标 + 2，道的顺序 = 张量第 0 维的顺序。
# 最后一列 = 张量道数；f2s 有 20 条道，但同一配对的两种指派共用一个耦合
# （`[[family]].tie`，跟随道乘领头道的 g），所以只有 10 个独立复耦合（族内参数个数与旧 10 道版相同，N_FREE 不变）。
FAMILIES = (
    ("ex6_ss", "ex6_phi4pi_ss", "ex6_phi4pi_ss_cascade.npy", 0, 14),
    ("ex6_rr", "ex6_phi4pi_rr", "ex6_phi4pi_rr_cascade.npy", 30, 14),
    ("ex6_f2s", "ex6_phi4pi_f2s", "ex6_phi4pi_f2s_cascade.npy", 60, 20),
)
# 张量道序 -> 独立耦合下标。f2s 的 20 道按 (l,s) 五组、每组 4 道，道序
# (f34, f56, f36, f45)；tie 为 f56 -> f34、f45 -> f36，所以每组 2 个独立耦合：
# 道 (4k, 4k+1) 用耦合 2k，道 (4k+2, 4k+3) 用耦合 2k+1，共 10 个独立复耦合。
UNIQUE = {"ex6_f2s": tuple(2 * k + h for k in range(5) for h in (0, 0, 1, 1))}
CART_FILE = "ex6_phi4pi_kk.npy"
N_FREE = 82


TFC_WEIGHT = 0.0        # 本 case 的份额罚项权重（T03 用）


def _start(case_dir, basis):
    with open(os.path.join(case_dir, "params", "fit_start.%s.toml" % basis), "rb") as fh:
        start = tomllib.load(fh)
    if len(start["free"]) != N_FREE:
        raise SystemExit("fit_start 有 %d 个自由参数，本文件按 %d 个写死"
                         % (len(start["free"]), N_FREE))
    return start


def load_data(case_dir, basis, n_data=0, n_mc=0):
    """张量 + s(K⁺K⁻)，切成 data / mc 两段；只返回 numpy。"""
    cascade = basis == "helicity_cascade"
    keep = [0, 2] if cascade else [0, 1]                 # 横向槽位
    raw = [np.load(os.path.join(case_dir, "tensors", folder, basis,
                                hel if cascade else CART_FILE))
           for _, folder, hel, _, _ in FAMILIES]
    n = raw[0].shape[1]
    n_data = int(min(n_data or n, n))
    n_mc = int(min(n_mc or n, n))
    # 单份四动量：data 取前 n_data 个，mc 取**末尾** n_mc 个
    cut = {"data_": slice(0, n_data), "mc_": slice(n - n_mc, n)}

    with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        p = np.asarray(mom["Kp"], dtype=np.float64) + np.asarray(mom["Km"], dtype=np.float64)
    s = p[:, 3] ** 2 - np.sum(p[:, :3] ** 2, axis=1)     # 布局 (x, y, z, E)

    data = {}
    for prefix, sl in cut.items():
        for (name, *_), t in zip(FAMILIES, raw):
            t = t[:, sl][..., keep]
            if np.iscomplexobj(t):
                t = np.stack([t.real, t.imag])           # dplex：(2, n_ch, N, 2)
            data[prefix + name] = np.ascontiguousarray(t)
        data[prefix + "s"] = s[sl]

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
    for name, _, _, m, n_ch in FAMILIES:
        c0 = m + 2
        line = BW(args[m], args[m + 1], s)               # 一族一个线形，所有道共用
        uniq = UNIQUE.get(name)
        n_par = n_ch if uniq is None else max(uniq) + 1  # 独立耦合个数
        g = dconstruct(args[c0:c0 + 2 * n_par:2], args[c0 + 1:c0 + 2 * n_par:2])
        if uniq is not None:
            g = g[:, jnp.asarray(uniq)]                  # 跟随道复用领头道的 g
        g = g * data["scale_" + name][None, :]           # 逐道归一化乘在耦合上
        weighted = deinsum("c,e->ce", g, line)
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
