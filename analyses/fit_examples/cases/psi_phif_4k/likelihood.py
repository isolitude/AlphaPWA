"""psi_phif_4k 的 likelihood：ψ(2S) → φ f_J → (K⁺K⁻)(K⁺K⁻) 的 7 族模型。

模块级纯函数风格，数据作为**参数**传入
（`likelihood(args, data)`），驱动可以把 `data` 沿事例轴分片到多张卡，
这里一行都不用改。两条设计约定：

* 7 个族**逐族**写，不把同线形的族 `np.stack` 成一组（份额对分组敏感）；
* φ 的质量/宽度是固定值，直接写成常数，φ 的 BW 每个 role 只算一次。

契约（`agent/likelihood/gen/templates/likelihood_requirements.md` §1）：

    load_data(case_dir, basis, n_data=0, n_mc=0) -> dict[str, numpy.ndarray]
    initial_args(case_dir, basis)                -> numpy.ndarray   # 只含自由参数
    intensity(args, data, prefix)                -> (N_prefix,)     # prefix = "data_"/"mc_"
    likelihood(args, data)                       -> 标量
"""
# template-of: psi_phif_4k
# 本文件同时是 agent/likelihood/gen/templates/reference/likelihood_reference.py
# （生成用的样板），两份必须逐字节相同 —— verify_impl 的 "template in sync" 会查。
import os
import tomllib

import numpy as np

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax                                                       # noqa: E402
import jax.numpy as jnp                                          # noqa: E402

jax.config.update("jax_enable_x64", True)

from agent.likelihood.formulas import propagators                # noqa: E402
from agent.likelihood.formulas.dplex import (                    # noqa: E402
    BW, dabs, dconstruct, deinsum, deinsum_ord)

# φ 在所有族里都钉在同一个值上（free_params.toml 里 fixed = true）
PHI_MASS = 1.02
PHI_WIDTH = 0.004

# 族 -> (张量, 线形, 线形参数在 x 里的下标, 第一个耦合在 x 里的下标, 道数)
# 下标是**自由参数向量**里的位置（fit_start.<basis>.toml 的 [[free]].i）。
FAMILIES = (
    ("ex8_phif0_980", "phif0", "flatte980", (0, 1, 2), 3, 2),
    ("ex8_phif0_1710", "phif0", "BW", (7, 8), 9, 2),
    ("ex8_phif0_2470", "phif0", "BW", (13, 14), 15, 2),
    ("ex8_phif2_1270", "phif2", "flatte1270", (19, 20), 21, 5),
    ("ex8_phif2_1525", "phif2", "BW", (31, 32), 33, 5),
    ("ex8_phif2_2150", "phif2", "BW", (43, 44), 45, 5),
    ("ex8_phif2_2340", "phif2", "BW", (55, 56), 57, 5),
)
N_FREE = 67


def _invariant(p, q):
    """s = m²(p+q)，四动量布局 (x, y, z, E)。"""
    t = np.asarray(p, dtype=np.float64) + np.asarray(q, dtype=np.float64)
    return t[:, 3] ** 2 - np.sum(t[:, :3] ** 2, axis=1)


def _start(case_dir, basis):
    with open(os.path.join(case_dir, "params", "fit_start.%s.toml" % basis), "rb") as fh:
        start = tomllib.load(fh)
    if len(start["free"]) != N_FREE:
        raise SystemExit("fit_start 有 %d 个自由参数，本文件按 %d 个写死"
                         % (len(start["free"]), N_FREE))
    return start


def load_data(case_dir, basis, n_data=0, n_mc=0):
    """读张量与四动量，切出 data / mc 两段，返回**纯 numpy** 的 dict。

    键前缀 `data_` / `mc_` 是逐事例数组（驱动沿事例轴分片）；其余键是常数
    （逐道归一化因子、先验），驱动复制到每张卡。
    """
    suffix = "cascade" if basis == "helicity_cascade" else "kk"
    keep = [0, 2] if basis == "helicity_cascade" else [0, 1]      # 横向槽位
    raw = {}
    for name in ("phif0", "phif2"):
        spec = "ex8_%s_4k" % name
        raw[name] = np.load(os.path.join(case_dir, "tensors", spec, basis,
                                         "%s_%s.npy" % (spec, suffix)))
    n = raw["phif0"].shape[1]
    # 0 表示"全部"，超过 n 时截断到 n（与参考实现一致）
    n_data = int(min(n_data or n, n))
    n_mc = int(min(n_mc or n, n))
    # 单份四动量：data 取前 n_data 个，mc 取**末尾** n_mc 个
    cut = {"data_": slice(0, n_data), "mc_": slice(n - n_mc, n)}

    with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        s_f = _invariant(mom["Pip"], mom["Pim"])       # f 那一对（外层 K K̄）
        s_phi = _invariant(mom["Kp"], mom["Km"])       # φ 那一对

    data = {}
    for prefix, sl in cut.items():
        for name, t in raw.items():
            t = t[:, sl][..., keep]                    # 装载时就切掉不用的那一列
            if np.iscomplexobj(t):
                t = np.stack([t.real, t.imag])         # dplex：(2, n_ch, N, 2)
            data[prefix + name] = np.ascontiguousarray(t)
        data[prefix + "s_f"] = s_f[sl]
        data[prefix + "s_phi"] = s_phi[sl]

    start = _start(case_dir, basis)
    for fam in FAMILIES:
        data["scale_" + fam[0]] = np.asarray(start["scale"][fam[0]], dtype=np.float64)
    # 先验：中心与 1/σ² 逐自由参数一位；没有先验的位权重为 0
    center = np.zeros(N_FREE)
    weight = np.zeros(N_FREE)
    for row in start["free"]:
        if "prior_center" in row and row["error"] > 0:
            center[row["i"]] = row["prior_center"]
            weight[row["i"]] = 1.0 / row["error"] ** 2
    data["prior_center"] = center
    data["prior_weight"] = weight
    return data


def initial_args(case_dir, basis):
    return np.array([row["value"] for row in _start(case_dir, basis)["free"]],
                    dtype=np.float64)


def _lineshape(kind, p, s):
    if kind == "BW":
        return BW(p[0], p[1], s)
    if kind == "flatte980":
        f = propagators.flatte980(jnp, s, p[0], p[1], p[2])
    else:
        f = propagators.flatte1270(jnp, s, p[0], p[1])
    return dconstruct(f.real, f.imag)


def _components(args, data, prefix):
    """逐族振幅 A_R(e, k)，dplex `(2, N, 2)`。不对族求和（份额要用）。"""
    phi = BW(PHI_MASS, PHI_WIDTH, data[prefix + "s_phi"])         # 7 个族共用
    s_f = data[prefix + "s_f"]
    out = []
    for name, tensor, kind, lp, c0, n_ch in FAMILIES:
        line = deinsum("e,e->e", phi, _lineshape(kind, [args[i] for i in lp], s_f))
        # 复耦合 g = const + i·theta，再乘逐道归一化因子（张量没有被预先缩放）
        g = dconstruct(args[c0:c0 + 2 * n_ch:2], args[c0 + 1:c0 + 2 * n_ch:2])
        g = g * data["scale_" + name][None, :]
        weighted = deinsum("c,e->ce", g, line)                     # (2, n_ch, N)
        t = data[prefix + tensor]
        if t.ndim == 4:                                            # 级联：复张量
            out.append(deinsum("cek,ce->ek", t, weighted))
        else:                                                      # 协变：实张量
            out.append(deinsum_ord("cek,ce->ek", t, weighted))
    return out


def intensity(args, data, prefix):
    return jnp.sum(dabs(sum(_components(args, data, prefix))), axis=-1)


def likelihood(args, data):
    tiny = jnp.finfo(jnp.float64).tiny
    i_data = intensity(args, data, "data_")
    mc = _components(args, data, "mc_")
    total = sum(mc)
    i_mc = jnp.sum(dabs(total), axis=-1)
    n_data = i_data.shape[0]
    nll = (-jnp.sum(jnp.log(jnp.maximum(i_data, tiny)))
           + n_data * jnp.log(jnp.maximum(jnp.mean(i_mc), tiny)))
    # 份额罚项（lambda_tfc=1000, total_frac=1.1）：分母相干、分子逐族
    fractions = sum(jnp.sum(dabs(a)) for a in mc) / jnp.sum(dabs(total))
    c_frac = 1000.0 * (fractions - 1.1) ** 2
    # 高斯先验：中心是 PDG 值，不是初值
    c_prior = 0.5 * jnp.sum(data["prior_weight"] * (args - data["prior_center"]) ** 2)
    return nll + c_frac + c_prior
