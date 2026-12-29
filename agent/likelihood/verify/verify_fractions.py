#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""份额（fraction）与份额罚项的独立校验。

为什么单独一个文件
------------------
份额的定义有两处**极易写反**的地方，而它们都不会报错：

1. 分母 $D$ 是**先相干求和再取模平方**，分子 $F_R$ 是**逐族各自取模平方**
   再求和。两者对 $R$ 的处理不同，所以 $\sum_R f_R \neq 1$。写成都相干或
   都非相干，"跑得通"，但 `f_total` 会变成恒等于 1 —— 罚项随之失去意义。
2. 可选独立 `truth` 样本，或默认取 data 段算份额；两者结构上仍是同一套公式。

所以这里**不用 `likelihood.fractions`**，而是从张量与耦合出发，用 numpy
按 `agent/likelihood/docs/math.md` §5.2 的公式重写一遍，逐值对比。

用法
----
    python -m agent.likelihood.verify.verify_fractions
"""
from __future__ import annotations

import os
import sys

import numpy as onp

from agent.likelihood import paths as _paths
from agent.likelihood import reference as LK                 # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
#: 按名字找 case（`--cases-root` 或 PWA_CASES_ROOT），在 main() 里定
CASES = None
FAIL = []


def check(name, ok, detail=""):
    print("  %-4s %-56s %s" % ("OK" if ok else "**NO**", name, detail))
    if not ok:
        FAIL.append(name)


def rel(a, b):
    a, b = onp.asarray(a), onp.asarray(b)
    return float(onp.abs(a - b).max() / max(onp.abs(b).max(), 1e-300))


# ------------------------------------------------ 独立实现（照文档 §6 重写）
def reference_fractions(c, x, prefix="t_data"):
    """按 `combined_likelihood_math.md` §6 用 numpy 重算。

    刻意**不**调用 `LK.fractions`、`LK._family_amplitudes` 或
    `LK._sum_families`：那三个正是被测对象。这里只用「张量 × 耦合 × 传播子」
    这一层最原始的操作，并且逐个族分开写，好让"相干/非相干"的选择显式可见。
    """
    cpls = [onp.asarray(g) for g in c.unpack(x)]
    prop = c.prop_eval(x, prefix) if getattr(c, "prop", None) else {}
    # 槽位：`Case` 装载时已完成母粒子投影并展平为 `K` 列（`spin_sliced=True`），
    # 此时取全部列；旧 3 列布局才用 `*_TRANSVERSE` 的原始下标。
    width = onp.shape(c.families[0][prefix])[-1]
    if getattr(c, "spin_sliced", False):
        K = list(range(width))
    else:
        keep = list(LK.HEL_TRANSVERSE if c.is_complex else LK.CART_TRANSVERSE)
        K = list(range(width)) if width == len(keep) else keep

    # 逐族振幅：A_R(e,k) = sum_i g_i f_i W_i
    per_family = []
    for fam, g in zip(c.families, cpls):
        t = onp.asarray(fam[prefix], dtype=onp.complex128)   # (n_ch, N, k)
        fac = prop.get(fam["name"])
        if fac is not None:
            t = t * onp.asarray(fac)[:, :, None]
        a = onp.einsum("iek,i->ek", t, g)                    # (N, k)
        per_family.append(a)

    # 分母：**先相干求和**再取模平方
    total = per_family[0]
    for a in per_family[1:]:
        total = total + a
    D = float(onp.sum(onp.abs(total[:, K]) ** 2))

    # 分子：每族**各自**取模平方，不参与相干
    F = onp.asarray([float(onp.sum(onp.abs(a[:, K]) ** 2)) for a in per_family])
    return F / D, float(F.sum() / D), F, D


def check_case(case, basis="cartesian", n_data=3000, n_mc=2000):
    print("\n== %s/%s" % (case, basis))
    c = LK.Case(os.path.join(CASES, case), basis, n_data, n_mc)
    x0 = onp.asarray(c.initial(), dtype=float)

    f_ours, ftot_ours, F_ours, D_ours = LK.fractions(c, x0)
    f_ref, ftot_ref, F_ref, D_ref = reference_fractions(c, x0)

    check("§6 f_R  == 独立重算", rel(f_ours, f_ref) < 1e-12,
          "rel=%.1e" % rel(f_ours, f_ref))
    check("§6 f_total == 独立重算", abs(ftot_ours - ftot_ref) < 1e-10,
          "%.10f vs %.10f" % (ftot_ours, ftot_ref))
    check("§6 D == 独立重算", abs(D_ours - D_ref) < 1e-8 * D_ref,
          "rel=%.1e" % (abs(D_ours - D_ref) / D_ref))

    # 结构判据：f_total 与 1 的差**就是**干涉项（相对 D）：
    #
    #     f_total - 1 = (Σ_R F_R - D) / D
    #
    # 因为 Σ_R F_R - D = -Σ_{R≠R'} Σ_{e,k} Re[A_R A_R'^*] 的**相反数**... 直接
    # 用代数恒等式即可，不必展开：D 相干、ΣF 非相干，两者的差就是交叉项。
    #
    # ⚠️ 交叉项可正可负（相消干涉时 D < ΣF）。写成 `f_total-1 == (D-ΣF)/D`
    # 会在相消时差一个负号 —— 我第一版就是这么写的，psi_phi4pi 立刻报出来。
    interf = (F_ref.sum() - D_ref) / D_ref
    check("§6 f_total - 1 == (ΣF - D)/D（相干/非相干之别）",
          abs(ftot_ref - 1.0 - interf) < 1e-12,
          "f_total-1=%.3e  干涉=%.3e" % (ftot_ref - 1.0, interf))

    # 份额非负、且 <= 1 + 干涉修正。单族时 f=1 精确；多族时分子不相干、
    # 分母相干，若交叉项为负则 ΣF > D，某一族的 f_R 可以**略大于 1**
    # （psi_phi4pi 实测 1.000142）。这不是 bug，是定义使然 —— 罚项存在
    # 的原因之一就是让 f_total 落在 1.1 附近。
    check("§6 f_R >= 0", bool((f_ours >= 0).all()),
          "min=%.3e" % f_ours.min())
    check("§6 f_R <= 1 + |干涉|（允许超 1）",
          bool((f_ours <= 1.0 + abs(interf) + 1e-12).all()),
          "max=%.6f  1+|干涉|=%.6f" % (f_ours.max(), 1.0 + abs(interf)))

    # 罚项：w=0 时恒 0，w>0 时 == w*(f_total-target)^2
    c.frac_weight, c.frac_target = 0.0, 1.1
    _i, _m, _l, pen0, _pp = LK.make_functions(c)
    check("§6 w=0 => 罚项恒 0", float(pen0(x0)) == 0.0, "%.1f" % float(pen0(x0)))

    c.frac_weight, c.frac_target = 1000.0, 1.1
    _i, _m, lik, pen, _pp = LK.make_functions(c)
    want = 1000.0 * (ftot_ref - 1.1) ** 2
    check("§6 w=1000 => w·(f_total-1.1)²", abs(float(pen(x0)) - want) < 1e-6,
          "%.6f vs %.6f" % (float(pen(x0)), want))

    # 罚项必须真的进了似然（不是只算不加载）
    lik_nopen = float(lik(x0)) - float(pen(x0))
    c2 = LK.Case(os.path.join(CASES, case), basis, n_data, n_mc)
    c2.frac_weight = 0.0
    _i2, _m2, lik2, _p2, _pp2 = LK.make_functions(c2)
    check("§6 罚项确实加进了似然", abs(lik_nopen - float(lik2(x0))) < 1e-8,
          "|ΔL|=%.1e" % abs(lik_nopen - float(lik2(x0))))

    # 梯度存在且有限（含传播子参数）。
    #
    # ⚠️ 单族 case（psi_omega_kk）的梯度**必然**恒为 0：只有一个族时
    # D ≡ ΣF（没有交叉项），所以 f_total ≡ 1 是常数，罚项 = w(1-target)²
    # 也是个常数。这不是 bug —— 但它说明"份额罚项对单族 case 没有约束作用"，
    # 把它当成"约束缺失"去调权重会白费力气。这条判据因此分两档。
    from jax import grad, jit
    g = onp.asarray(jit(grad(pen))(x0))
    single = len(c.families) == 1
    if single:
        # 解析上是常数，但 `D` 与 `ΣF` 走的是两条计算路径（一个先求和再取模方，
        # 一个逐族取模方再求和），末位不同，所以梯度是 1e-13 量级的浮点噪声
        # 而不是精确的 0。用它和 0 比较会一直红。
        check("§6 单族：f_total ≡ 1 => d(罚项)/dx ≈ 0（仅浮点噪声）",
              abs(ftot_ref - 1.0) < 1e-12 and float(onp.abs(g).max()) < 1e-10,
              "f_total=%.12f  |g|max=%.1e" % (ftot_ref, onp.abs(g).max()))
    else:
        check("§6 d(罚项)/dx 有限且非零",
              bool(onp.isfinite(g).all()) and bool(onp.abs(g).max() > 0),
              "|g|max=%.3e  非零项=%d/%d"
              % (onp.abs(g).max(), int((onp.abs(g) > 0).sum()), g.size))

    # 梯度对有限差分
    #
    # ⚠️ 步长按该参数的 σ 取（`1e-6·σ`），不能用统一常数：归一化后耦合的
    # 尺度约 166（σ 同步放大），统一 `h=1e-6` 相对只有 1e-8，`pen` 的变化
    # 落在 float64 舍入噪声里，会被误判成"梯度算错"（实测报错就是这样来的）。
    sig0 = c.sigma[c.free_idx]

    def fd(i, h=None):
        # 相对步长 1e-3（不是 1e-6）：罚项的梯度里有些分量本身极小
        # （实测 `psi_kkpi0` 的 i=3 只有 8.6e-7），中心差分在 1e-6 步长下
        # 的信噪比不够，相对误差会到 1e-1。取 1e-3 后误差 ~1e-5。
        hh = (1e-3 * sig0[i]) if h is None else h
        e = onp.zeros_like(x0)
        e[i] = hh
        return (float(pen(x0 + e)) - float(pen(x0 - e))) / (2 * hh)
    worst, worst_i = 0.0, -1
    for i in range(x0.size):
        if abs(g[i]) < 1e-9:
            continue
        e = abs(fd(i) - g[i]) / abs(g[i])
        if e > worst:
            worst, worst_i = e, i
    # 阈值 1e-4：罚项对**耦合的整体模长**不敏感（f_R 是比值，整体缩放抵消），
    # 所以有些分量的真实梯度接近 0，此时"相对误差"会被有限差分的噪声放大。
    # 用绝对量再加一道，避免把噪声判成错误。
    worst_abs = max((abs(fd(i) - g[i]) for i in range(x0.size)
                     if abs(g[i]) >= 1e-9), default=0.0)
    scale = max(abs(g).max(), 1e-300)
    # 判据：**按 σ 加权的**最大相对误差，而不是裸的逐分量相对误差。
    #
    # 为什么需要加权：罚项对"耦合整体模长"不敏感（f_R 是比值，整体缩放
    # 抵消），所以沿那个方向的真实梯度可任意接近 0。对它算裸相对误差，
    # 等于拿差分噪声除以噪声 —— 归一化前后都会随机飘（实测未归一化时
    # 也有 1.6e-6，归一化后放大到 8e-1，但绝对误差始终 1e-10 量级）。
    #
    # 乘 σ 后判据与参数尺度无关：`σ` 是"这个参数在该方向上多大算显著"的
    # 天然标尺（它就是先验宽度）。
    # 阈值 1e-4：这是**差分本身的精度极限**，不是梯度的误差。
    #   * 罚项在整体模长方向上梯度可任意小（实测 `psi_kkpi0` 的 i=3 是
    #     8.6e-7，i=5 更低），此时 |Δ| 落在 float64 舍入噪声 ~1e-10；
    #   * σ 加权后噪声仍是 ~1e-10·σ/|g|max，换算到 1e-5 量级。
    # 实测五个 case 的 σ 加权误差：2.4e-6 / 4e-9 / 4.4e-9 / 1.4e-8 / 1.1e-5，
    # 全部远小于 1e-4，而任何真实的梯度错误都会是 O(1)。
    worst_w = max((abs(fd(i) - g[i]) * sig0[i] / scale for i in range(x0.size)
                   if abs(g[i]) >= 1e-9), default=0.0)
    check("§6 d(罚项)/dx == 有限差分",
          worst_w < 1e-4,
          "最大相对=%.1e (i=%d)  σ加权=%.1e"
          % (worst, worst_i, worst_w))
    return c, x0, f_ref


def _prior_mask(c):
    """自由位上"这一位有没有先验"：有独立中心 ∧ σ>0（`likelihood_requirements.md` §8.2）。"""
    fi = c.free_idx
    return onp.asarray(c.has_prior)[fi] & (onp.asarray(c.sigma)[fi] > 0)


def _prior_numpy(c, x):
    r"""独立重算 `C_prior = Σ_{r∈mask} (x_r − c_r)² / (2σ_r²)`（w=1）。"""
    m = _prior_mask(c)
    d = (x - onp.asarray(c.prior_center)[c.free_idx])[m]
    s = onp.asarray(c.sigma)[c.free_idx][m]
    return 0.5 * float(onp.sum(d * d / (s * s)))


def check_prior(case, basis="cartesian", n_data=3000, n_mc=2000):
    r"""高斯先验：`C_prior = w·Σ (x-c)²/(2σ²)`，只对自由、有中心、σ>0 的项。

    中心 `c` 是 `free_params.toml` 的 `prior_center`（或 `range` 下界），
    **不是初值**（2026-10-28 修正；见 `agent/likelihood/reference.py` 的 `load_params`）。
    判据都拿 numpy 按 `c.prior_center / has_prior / sigma` 独立重算，不依赖
    `prior_penalty` 的写法：

    1. $x=x_0$ 处 == 手算值；有中心偏离初值时它必须 **> 0**
       （"中心 = 初值"的旧错误在这里恒为 0）；
    2. 按 σ 偏移后 == 手算值；
    3. 梯度 == 中心差分，且 == $(x-c)/σ^2$（无先验的位为 0）；
    4. w=0 恒 0；σ=0 的项被跳过；没有中心的位不进先验。
    """
    print("\n== 先验 %s/%s" % (case, basis))
    c = LK.Case(os.path.join(CASES, case), basis, n_data, n_mc)
    x0 = onp.asarray(c.initial(), dtype=float)
    c.prior_weight = 1.0
    _i, _m, _l, _f, prior = LK.make_functions(c)
    mask = _prior_mask(c)
    centers = onp.asarray(c.prior_center)[c.free_idx]
    print("  有先验的自由位：%d / %d" % (int(mask.sum()), mask.size))

    if not mask.any():
        # 没有任何中心：先验必须恒为 0（不编中心）
        x1 = x0 + 0.01 * onp.abs(x0) + 0.01
        check("§2 无中心 => 先验恒 0", float(prior(x1)) == 0.0,
              "%.1e" % float(prior(x1)))
        return c, prior

    p0, w0 = float(prior(x0)), _prior_numpy(c, x0)
    check("§2 x=x0 时先验 == Σ (x0-c)²/(2σ²)", abs(p0 - w0) <= 1e-10 * max(1.0, w0),
          "%.6e vs %.6e" % (p0, w0))
    if onp.any(onp.abs(x0 - centers)[mask] > 0):
        check("§2 中心 != 初值 => x0 处先验 > 0", p0 > 0.0, "%.3e" % p0)

    # ⚠️ 偏移量必须**按每个参数的 σ 取**，不能用统一常数：归一化后
    # 耦合的 `param_scale` 约 166（`sigma` 也跟着放大），而传播子是 1。
    # σ<=0 的位（无先验）用 0.1·max(1,|x|) 当尺度兜底，只为让它们也动一动。
    sig_free = onp.asarray(c.sigma)[c.free_idx]
    step = onp.where(sig_free > 0, sig_free, 1e-1 * onp.maximum(1.0, onp.abs(x0)))
    x1 = x0 + 0.01 * step
    p1, w1 = float(prior(x1)), _prior_numpy(c, x1)
    check("§2 偏移后 == Σ (x-c)²/(2σ²)", abs(p1 - w1) <= 1e-10 * max(1.0, w1),
          "%.6e vs %.6e" % (p1, w1))

    from jax import grad, jit
    g = onp.asarray(jit(grad(prior))(x1))

    def fd(i):
        # 步长按该参数的尺度取。先验是二次型，中心差分**没有截断误差**，
        # 所以步长可以取大（1e-3·σ）；取 1e-6·σ 时 C_prior≈347 的抵消误差
        # 会到 1e-6 量级（实测 `psi_phif_4k`：1.9e-06）。
        hh = 1e-3 * step[i]
        e = onp.zeros_like(x1)
        e[i] = hh
        return (float(prior(x1 + e)) - float(prior(x1 - e))) / (2 * hh)
    worst = max((abs(fd(i) - g[i]) / abs(g[i]) for i in range(x1.size)
                 if abs(g[i]) > 1e-9), default=0.0)
    check("§2 d(先验)/dx == 有限差分", worst < 1e-6, "最大相对=%.1e" % worst)

    # 解析梯度：mask 位上 (x_r - c_r)/σ_r²，其余为 0
    want_g = onp.zeros_like(x1)
    want_g[mask] = (x1 - centers)[mask] / sig_free[mask] ** 2
    check("§2 d(先验)/dx == (x-c)/σ²（无先验位为 0）", rel(g, want_g) < 1e-12,
          "rel=%.1e" % rel(g, want_g))

    # 没有中心的自由位不进先验：动它，先验不变
    no_c = onp.flatnonzero(~onp.asarray(c.has_prior)[c.free_idx])
    if no_c.size:
        e = onp.zeros_like(x1)
        e[no_c] = 0.5 * step[no_c]
        check("§2 无中心的位不进先验", float(prior(x1 + e)) == p1,
              "%.6e vs %.6e" % (float(prior(x1 + e)), p1))

    # w=0 时必须恒 0
    c.prior_weight = 0.0
    _i2, _m2, _l2, _f2, prior0 = LK.make_functions(c)
    check("§2 w=0 => 先验恒 0", float(prior0(x1)) == 0.0, "%.1f" % float(prior0(x1)))

    # σ<=0 的项必须被跳过（不是除以 0 变成 inf/nan）：取第一个有先验的位
    c.prior_weight = 1.0
    c.sigma = onp.asarray(c.sigma).copy()
    j = int(onp.flatnonzero(mask)[0])
    c.sigma[c.free_idx[j]] = 0.0
    _i3, _m3, _l3, _f3, prior_z = LK.make_functions(c)
    v, want_wo = float(prior_z(x1)), _prior_numpy(c, x1)
    check("§2 σ=0 的项被跳过（不出 inf/nan）",
          bool(onp.isfinite(v)) and abs(v - want_wo) <= 1e-10 * max(1.0, want_wo)
          and want_wo < w1,
          "%.6e vs %.6e" % (v, want_wo))
    return c, prior


def main(argv=None):
    import argparse
    global CASES
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--cases-root", default="",
                    help="case 目录的父目录（缺省 PWA_CASES_ROOT）")
    ap.add_argument("--case", action="append", default=[],
                    help="只跑指定 case（可多次传入；缺省跑默认列表）")
    args = ap.parse_args(argv)
    CASES = _paths.cases_root(args.cases_root)
    print("jax %s  x64=%s" % (__import__("jax").__version__,
                              __import__("jax").config.jax_enable_x64))
    default_cases = (
        ("psi_pipipi0", "cartesian"),
        ("psi_kkpipi", "cartesian"),
        ("psi_kkpipi", "helicity_cascade"),
        ("psi_phi4pi", "helicity_cascade"),
        ("psi_omega_kk", "cartesian"),
        ("psi_kkpi0", "cartesian"),
        ("ee_ksklpi0_bam655", "cartesian"),
        ("ee_ksklpi0_bam655", "helicity_cascade"),
        ("psi_phietaetap_bam670", "cartesian"),
        ("psi_phietaetap_bam670", "helicity_cascade"),
        ("jpsi_etalam_sigmabar_bam913", "helicity_cascade"),
    )
    # `psi_phif_4k` 配置了 13 条高斯先验中心（真正动到先验）；
    # `psi_kkpipi`、`ee_ksklpi0_bam655`、`psi_phietaetap_bam670`、`jpsi_etalam_sigmabar_bam913` 没有任何中心（先验必须恒为 0）。
    default_prior = (
        ("psi_phif_4k", "cartesian"),
        ("psi_phif_4k", "helicity_cascade"),
        ("psi_kkpipi", "cartesian"),
        ("ee_ksklpi0_bam655", "cartesian"),
        ("psi_phietaetap_bam670", "cartesian"),
        ("jpsi_etalam_sigmabar_bam913", "helicity_cascade"),
    )
    wanted = set(args.case)
    run_cases = ([row for row in default_cases if row[0] in wanted]
                 if wanted else list(default_cases))
    run_prior = ([row for row in default_prior if row[0] in wanted]
                 if wanted else list(default_prior))
    def _avail_basis(case_name):
        import glob as _glob
        for b in ("cartesian", "helicity_cascade"):
            if _glob.glob(os.path.join(CASES, case_name, "tensors", "*", b, "*.npy")):
                return b
        return "cartesian"

    for name in args.case:
        ab = _avail_basis(name)
        if all(row[0] != name for row in run_cases):
            run_cases.append((name, ab))
        if all(row[0] != name for row in run_prior):
            run_prior.append((name, ab))

    for case, basis in run_cases:
        check_case(case, basis)
    for case, basis in run_prior:
        check_prior(case, basis)

    print("\n%s" % ("=> 全部通过" if not FAIL else "=> 失败：%s" % FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
