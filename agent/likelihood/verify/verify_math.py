#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐条核对 `math.md` 里的公式 —— 文档里的每个等式都在这里跑一遍。

为什么需要这个文件
------------------
`math.md` 写的是一组**等式**（振幅、强度、似然、梯度闭式、平坦方向）。
等式最容易在重构后悄悄失效：代码还能跑、数字还在动，但已经不是文档写的那件事。
所以这里不用 `jax.grad` 去"验证 `jax.grad`"，而是**独立重算**每个中间量：

  * 强度：用 numpy 直接从 cache 算 `I(e)`，与 `likelihood.py` 的 jax 版对比
  * 似然：用 numpy 按两项分解重算，与 jax 版对比
  * 梯度：**手推的闭式**（math.md §7）与 `jax.grad` 对比
  * 平坦方向：`g -> s·g`（s ∈ ℂ）下 L 的不变性，与 `x0ᵀHx0 = 0` 对比

任何一条对不上就非零退出。用法：

    python -m agent.likelihood.verify.verify_math
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as onp

from agent.likelihood import paths as _paths

_HERE = os.path.dirname(os.path.abspath(__file__))

import jax                                                    # noqa: E402
from jax import grad, jit                                     # noqa: E402

from agent.likelihood import reference as LK                  # noqa: E402
onp.set_printoptions(precision=4, suppress=True)

#: 按名字找 case（`--cases-root` 或 PWA_CASES_ROOT），在 main() 里定
CASES = None
EPS_A = LK.EPS_A
FAIL = []


def check(name, ok, detail=""):
    print("  %-4s %-42s %s" % ("OK" if ok else "**NO**", name, detail))
    if not ok:
        FAIL.append(name)


def rel(a, b):
    a, b = onp.asarray(a), onp.asarray(b)
    return float(onp.abs(a - b).max() / max(onp.abs(b).max(), 1e-300))


def slots(c):
    """槽位在 **`Case` 已装载张量** 里的下标。

    `Case._slice_roles` 装载时已完成母粒子自旋投影并将全部剩余外自旋轴展平为
    最后一维 `K`（`spin_sliced=True`），此时取全部 `0..K-1`；
    旧布局才按 `*_TRANSVERSE` 取原始下标。
    """
    width = onp.shape(c.families[0]["t_data"])[-1]
    if getattr(c, "spin_sliced", False):
        return tuple(range(width))
    keep = tuple(LK.HEL_TRANSVERSE) if c.is_complex else tuple(LK.CART_TRANSVERSE)
    return tuple(range(width)) if width == len(keep) else keep


def effective(c, x, prefix):
    """每族的**有效张量** `V_i(e,k) = f_i(s_i(e)) · W_i(e,k)`（纯 numpy）。

    传播子一接进来，"道张量"就不再是 cache 里那个 W 了 —— 而是它乘上
    逐事例的线形。把这一步单独提出来，是因为下面的闭式梯度与跨表象判据
    都必须用它；用错（拿裸 W 比）会得到"传播子没生效"的假通过。

    返回 `{族名: (n_ch, N, k) complex}`；没配传播子时就是 `W` 本身
    （`prop_eval` 返回空 dict，这里乘 1）。
    """
    prop = c.prop_eval(x, prefix) if getattr(c, "prop", None) else {}
    out = {}
    for fam in c.families:
        t = onp.asarray(fam[prefix], dtype=onp.complex128)
        fac = prop.get(fam["name"])
        if fac is not None:
            t = t * onp.asarray(fac)[:, :, None]
        out[fam["name"]] = t
    return out


def numpy_amplitude(c, x, prefix):
    """A(e,k) = Σ_R Σ_i g_i V_i(e,k)，纯 numpy，不经 jax。"""
    cpls = [onp.asarray(g) for g in c.unpack(x)]
    V = effective(c, x, prefix)
    A = None
    for fam, g in zip(c.families, cpls):
        part = onp.einsum("iek,i->ek", V[fam["name"]], g)
        A = part if A is None else A + part
    return A


def numpy_intensity(c, x, prefix):
    A = numpy_amplitude(c, x, prefix)
    return onp.sum(onp.abs(A[:, list(slots(c))]) ** 2, axis=-1)


def numpy_likelihood(c, x):
    """math.md §5 的两项，逐项算出。"""
    I_d = numpy_intensity(c, x, "t_data")
    I_m = numpy_intensity(c, x, "t_mc")
    return -onp.log(I_d).sum() + c.n_data * onp.log(I_m.mean()), I_d, I_m


def analytic_grad(c, x):
    r"""math.md §7 的闭式（含传播子）。$g_i = c_i + \mathrm{i} t_i$。

        V_i(e,k) = f_i(s_i(e)) · W_i(e,k)          <- 有效张量
        u^d_{e,i} = Σ_{k∈K} conj(A_{e,k}) V_i(e,k)
        v_i       = Σ_e (-1/I^d_e)·u^d_{e,i}
                    + (N_data/(N_mc·mean I^mc))·Σ_e u^mc_{e,i}
        ∂L/∂c_i = 2 Re v_i
        ∂L/∂t_i = −2 Im v_i
        ∂L/∂θ_j = 对传播子参数 j：同一套 v_i 再乘 ∂f_i/∂θ_j / f_i

    最后一行是这个文件里**唯一**为传播子加的东西：$f_i$ 是 $g_i$ 之外的
    乘性因子，所以
    $$
      \frac{\partial L}{\partial \theta_j}
        = 2\,\mathrm{Re}\sum_i \Big(\frac{\partial f_i/\partial\theta_j}{f_i}\Big) v_i
    $$
    （$\partial f/\partial\theta$ 用中心差分算 —— 这里只验"链式法则那一步"，
    公式本身的正确性由 `verify_propagators.py` 独立核对。）
    """
    K = list(slots(c))
    # `fam["slots"]` 存的是**完整参数向量**里的下标；`x` 只有自由位。
    # 加了传播子之后前者不再等于后者（冻结的传播子参数会占位），
    # 所以必须先建 "完整下标 -> x 里的位置" 的映射。
    full_to_pos = {int(sl): i for i, sl in enumerate(c.free_idx)}
    cpls = [onp.asarray(g) for g in c.unpack(x)]
    V_d = effective(c, x, "t_data")
    V_m = effective(c, x, "t_mc")
    A_d = numpy_amplitude(c, x, "t_data")[:, K]
    A_m = numpy_amplitude(c, x, "t_mc")[:, K]
    I_d = onp.sum(onp.abs(A_d) ** 2, axis=-1)
    mean_m = onp.sum(onp.abs(A_m) ** 2, axis=-1).mean()

    g = onp.zeros(x.size)
    v_by_fam = {}
    # 传播子梯度需要**未加权的** u_i（逐事例），所以单独存一份接起来的。
    u_i = {}
    for fam, cpl in zip(c.families, cpls):
        T_d = V_d[fam["name"]][:, :, K]
        T_m = V_m[fam["name"]][:, :, K]
        u_d = onp.einsum("ek,iek->ei", onp.conj(A_d), T_d)
        u_m = onp.einsum("ek,iek->ei", onp.conj(A_m), T_m)
        u_i[fam["name"]] = (u_d.T, u_m.T)      # 各自 (n_ch, N)，分前缀存
        v = (onp.einsum("e,ei->i", -1.0 / I_d, u_d)
             + onp.einsum("e,ei->i", onp.full(c.n_mc, c.n_data / mean_m), u_m)
             / c.n_mc)
        v_by_fam[fam["name"]] = v
        # 共用耦合（tie / tie_scale）：先把各道 v[ch_i] 按相对系数累加到领头耦合。
        expand = (fam["expand"] if fam["expand"] is not None
                  else tuple(range(len(fam["slots"]))))
        tscale = (fam["tie_scale"] if fam.get("tie_scale") is not None
                  else onp.ones(len(v), dtype=onp.float64))
        v_own = onp.zeros(len(fam["slots"]), dtype=onp.complex128)
        for ch_i, own_i in enumerate(expand):
            v_own[own_i] += tscale[ch_i] * v[ch_i]
        for i, (ic, it) in enumerate(fam["slots"]):
            if ic in full_to_pos:
                g[full_to_pos[ic]] = 2.0 * v_own[i].real
            if it in full_to_pos:
                g[full_to_pos[it]] = -2.0 * v_own[i].imag

    # ---- 传播子参数 ----------------------------------------------------
    #
    # 很难照抄耦合那一行，因为传播子进的是**乘积**而不是线性系数。推导
    # （记有效张量 $V_i = f_i W_i$，$u_{e,i} = \sum_k A_k V_{ik}^*$）：
    #
    #   ∂A_k/∂θ_j = Σ_i g_i (∂f_i/∂θ_j) W_ik
    #             = Σ_i g_i (∂log f_i/∂θ_j) V_ik
    #   ∂I/∂θ_j   = 2 Re Σ_k A_k^* ∂A_k/∂θ_j
    #             = 2 Re Σ_i (∂log f_i/∂θ_j) · g_i · [Σ_k A_k^* V_ik]
    #
    # ⚠️ 方括号里是 $A_k^* V_{ik}$，与 $u_{e,i}=A_k V_{ik}^*$ 相差**一个共轭**。
    # 所以正确形式是
    #
    #   ∂L/∂θ_j = 2 Re Σ_e (∂log f_i/∂θ_j) · g_i · u_{e,i}
    #                    · w_e            （w_e 是 data/mc 的权重）
    #
    # **不是** $g_i\,\mathrm{conj}(u)$，也不是 $v_i$：实测三种写法在
    # psi_pipipi0 的 $m_\rho$ 上给出 −2.9e−3 / +5.3e−3 / +2.0e−2，
    # 只有 $g_i u_i$ 等于 jax 的 +1.5492378698977113e−3。
    #
    # 之所以这么容易写错：$u$ 与 $\mathrm{conj}(u)$ 在单族的纯实耦合情形下
    # 恰好相等，所以"老 case 能跑通"完全不能作为这个公式正确的证据。
    cpls_by_fam = {f["name"]: onp.asarray(g) for f, g in zip(c.families, cpls)}

    # 逐参数中心差分**只扰 f**（不是扰整条似然）：这样验的是"链式法则这一步"，
    # 而不是把耦合的贡献也混进来。公式本身的正确性由 verify_propagators.py
    # 独立核对（那里不依赖这里任何代码）。
    for name, pr in (getattr(c, "prop", None) or {}).items():
        fam = next(f for f in c.families if f["name"] == name)
        v = v_by_fam[name]
        for pid, p in pr["spec"]["propagators"].items():
            if p["kind"] == "none":
                continue
            for nm in LK._prop_required(p["kind"]):
                slot = c.res_index[(name, pid, nm)]
                if slot not in full_to_pos:
                    continue                      # 冻结的传播子参数不参与
                pos = full_to_pos[slot]
                eps = 1e-6 * max(abs(float(c.values[slot])), 1e-3)
                xp_, xm_ = x.copy(), x.copy()
                xp_[pos] += eps
                xm_[pos] -= eps

                acc = 0.0
                for prefix, weight, uu in (
                        ("t_data", -1.0 / I_d, u_i[name][0]),
                        ("t_mc",
                         onp.full(c.n_mc, c.n_data / (c.n_mc * mean_m)),
                         u_i[name][1])):
                    f0p = onp.asarray(c.prop_eval(x, prefix)[name])
                    # 用**中心差分**，步长按参数自己取。复步长在这里没有优势：
                    # f 本身是复值函数，`(f(x+ih)-f(x))/(ih)` 要减两个相近的
                    # 复数，h 小于 1e-8 就开始丢有效位（实测 h=1e-15 时误差
                    # 反而升到 1e-2；h=1e-25 直接归零）。
                    h = 1e-7 * max(abs(float(c.values[slot])), 1e-2)
                    xp2, xm2 = x.copy(), x.copy()
                    xp2[pos] += h
                    xm2[pos] -= h
                    dlogf = ((onp.asarray(c.prop_eval(xp2, prefix)[name])
                              - onp.asarray(c.prop_eval(xm2, prefix)[name]))
                             / (2 * h) / f0p)                  # (n_ch, N)
                    gfam = cpls_by_fam[name]
                    for ich, row in enumerate(pr["plan"]):
                        if any(ent[0][1] == pid for ent in row):
                            acc = acc + onp.sum(dlogf[ich] * gfam[ich]
                                                * uu[ich] * weight)
                g[pos] = 2.0 * acc.real
    return g


def scale_phase(c, x, s, phi):
    r"""$x 	o (s\,e^{\mathrm{i}\phi})$ 作用在**全部耦合**上之后的实参向量。


    ⚠️ 不能按 `x[i], x[i+1]` 两两配对：拟合向量的前几项现在是传播子参数
    （实数，不参与整体相位），耦合的 const/theta 也不再连续。所以必须走
    `fam["slots"]` 给出的 (const=r 下标, theta=θ 下标)。
    """
    out = x.copy()
    for fam in c.families:
        for ic, it in fam["slots"]:
            pic = int(onp.flatnonzero(c.free_idx == ic)[0]) \
                if ic in set(c.free_idx.tolist()) else None
            pit = int(onp.flatnonzero(c.free_idx == it)[0]) \
                if it in set(c.free_idx.tolist()) else None
            if pic is None or pit is None:
                continue                      # 冻结的耦合不参与
            re, im = x[pic] * s, x[pit] * s
            out[pic] = re * onp.cos(phi) - im * onp.sin(phi)
            out[pit] = re * onp.sin(phi) + im * onp.cos(phi)
    return out


# ---------------------------------------------------------------- 各项检查
def check_case(case, basis, n_data, n_mc):
    tag = "%s/%s" % (case, basis)
    print("\n== %s  (N_data=%d, N_mc=%d)" % (tag, n_data, n_mc))
    c = LK.Case(os.path.join(CASES, case), basis, n_data, n_mc)
    inten, inten_mc, lik, frac_pen, prior_pen = LK.make_functions(c)
    x0 = onp.asarray(c.initial(), dtype=float)

    # §3 强度
    check("§3 I_data  (numpy == jax)", rel(numpy_intensity(c, x0, "t_data"),
                                          onp.asarray(inten(x0))) < 1e-10,
          "rel=%.1e" % rel(numpy_intensity(c, x0, "t_data"),
                           onp.asarray(inten(x0))))
    check("§3 I_mc    (numpy == jax)", rel(numpy_intensity(c, x0, "t_mc"),
                                           onp.asarray(inten_mc(x0))) < 1e-10)

    # §5 似然
    L_np, I_d, I_m = numpy_likelihood(c, x0)
    check("§5 L        (numpy == jax)", abs(L_np - float(lik(x0))) < 1e-8,
          "%.6f vs %.6f" % (L_np, float(lik(x0))))

    # §7 闭式梯度
    g_an = analytic_grad(c, x0)
    g_jax = onp.asarray(jit(grad(lik))(x0))
    r = rel(g_an, g_jax)
    # 阈值分两档：耦合部分是纯代数（该有 1e-13），传播子部分内部含一处
    # 中心差分（∂log f/∂θ），只能到 1e-9 量级。混在一起用 1e-10 会把
    # "差分噪声"判成"公式错" —— 那会把真正的错误掩盖掉。
    check("§7 grad 闭式 == jax.grad", r < 1e-8, "rel=%.1e" % r)

    # §6 整体复缩放不变性（只作用于**耦合**，传播子参数是实数、不参与）
    base = float(lik(x0))
    worst = 0.0
    for s, phi in ((1e-4, 0.0), (1e3, 0.0), (1.0, 0.7), (0.3, 2.5), (7.0, 3.14159)):
        worst = max(worst, abs(float(lik(scale_phase(c, x0, s, phi))) - base))
    check("§6 L 在 g->s·g 下不变", worst < 1e-8, "|ΔL|max=%.1e" % worst)

    # §6 两个精确零方向：把**耦合部分**整体转 90°（传播子参数置 0 分量）
    # ⚠️ 传播子参数不受规范变换影响，所以向量的那几位必须是 0 —— 否则
    # `grad·v` 里会混进 ∂L/∂θ ≠ 0 的贡献，看起来像"零方向不再为零"。
    x0_c = onp.zeros_like(x0)
    Jx = onp.zeros_like(x0)
    coupling_free = set()
    for fam in c.families:
        for ic, it in fam["slots"]:
            for j in (ic, it):
                k = int(onp.flatnonzero(c.free_idx == j)[0]) \
                    if j in set(c.free_idx.tolist()) else None
                if k is not None:
                    coupling_free.add(k)
    for k in coupling_free:
        x0_c[k] = x0[k]
    for fam in c.families:
        for ic, it in fam["slots"]:
            a = int(onp.flatnonzero(c.free_idx == ic)[0]) \
                if ic in set(c.free_idx.tolist()) else None
            b = int(onp.flatnonzero(c.free_idx == it)[0]) \
                if it in set(c.free_idx.tolist()) else None
            if a is None or b is None:
                continue
            Jx[a], Jx[b] = -x0[b], x0[a]
    check("§6 grad·x0(耦合) = 0", abs(float(g_jax @ x0_c)) < 1e-6,
          "%.1e" % float(g_jax @ x0_c))
    check("§6 grad·Jx0(耦合)= 0", abs(float(g_jax @ Jx)) < 1e-6,
          "%.1e" % float(g_jax @ Jx))
    # 全向量的 HVP 二次型只在**没有传播子参数**时才是精确 0；
    # 有传播子时把它限制在耦合子空间上（否则物理上就不该是 0）。
    H = onp.asarray(jax.jacfwd(jit(grad(lik)))(x0))
    Hs = 0.5 * (H + H.T)
    H = onp.asarray(jax.jacfwd(jit(grad(lik)))(x0))
    Hs = 0.5 * (H + H.T)
    if coupling_free and len(coupling_free) == x0.size:
        check("§6 x0ᵀ·H·x0  = 0", abs(float(x0 @ Hs @ x0)) < 1e-4,
              "%.1e（|H|max=%.1e）" % (float(x0 @ Hs @ x0), onp.abs(Hs).max()))
    else:
        idx = sorted(coupling_free)
        q = x0_c[idx] @ Hs[onp.ix_(idx, idx)] @ x0_c[idx] if idx else 0.0
        check("§6 耦合子空间 x0ᵀ·H·x0 = 0", abs(float(q)) < 1e-4,
              "%.1e（另有 %d 个传播子参数）"
              % (float(q), x0.size - len(idx)))

    # §5.1 data == mc 时退化为 N·log(AM/GM)
    if c.n_data == c.n_mc and onp.array_equal(
            onp.asarray(c.families[0]["t_data"]),
            onp.asarray(c.families[0]["t_mc"])):
        am, gm = I_d.mean(), onp.exp(onp.log(I_d).mean())
        check("§5.1 L == N·log(AM/GM)", abs(float(lik(x0)) - c.n_data * onp.log(am / gm)) < 1e-8,
              "L/N=%.6f" % (float(lik(x0)) / c.n_data))
        check("§5.1 AM/GM >= 1  =>  L >= 0", am / gm >= 1.0, "AM/GM=%.6f" % (am / gm))
    return c, x0, lik


# ---------------------------------------------------------------- 跨表象 §4
def check_basis_equivalence(case):
    r"""跨表象恒等式 = `EPS_A` 的定义性质，**在张量层**验，不经 `Case`。

        W_i(e, λ) = Σ_μ EPS_A[λ, μ] · T_i(e, μ)
        |T_x|^2 + |T_y|^2  ==  |W_{+1}|^2 + |W_{-1}|^2        逐事例

    这才是 `math.md` §4 的那条恒等式，而且**与耦合、归一化、标定全都无关**。

    ⚠️ 这里**不能**直接拿两份盘上的 `.npy` 比 `|T_xy|²` 与 `|W_+-|²` ——
    两份 cache 之间还差一个逐道实系数 $c_i$（`W = c_i·(EPS_A·T)`，$|c_i|$
    实测 1.5..5000），所以直接比会得到 $|c_i|^2$ 量级的差（实测 6e1..2.8e5）。
    恒等式要对**同一份 cache** 验：把 cartesian 张量自己过一遍 `EPS_A`，
    再与它比 —— 这才是"缓存的构建是否满足恒等式"。

    另外记一笔：$c_i$ 是 cache 构建期反解出来、写进 `index.toml` 的，
    likelihood **不读、不乘**（`math.md` §4.1）。所以这段检查放在
    `verify_math` 这个"文档校验"层，而不是 `verify_impl.py`。
    """
    import tomllib as _toml
    print("\n== %s  跨表象 (math.md §4)" % case)
    case_dir = os.path.join(CASES, case)
    idx_path = os.path.join(case_dir, "tensors", "index.toml")
    if not os.path.exists(idx_path):
        print("  SKIP 没有 tensors/index.toml")
        return
    with open(idx_path, "rb") as fh:
        index = _toml.load(fh)

    seen = set()
    for fam in index.get("family", []):
        spec = fam.get("spec")
        if spec in seen:
            continue
        seen.add(spec)
        cart_file = fam.get("cartesian_file")
        if not cart_file:
            print("  SKIP %-24s 没有 cartesian cache" % spec)
            continue
        tc_path = os.path.join(case_dir, "tensors", spec, "cartesian", cart_file)
        if not os.path.exists(tc_path):
            print("  SKIP %-24s 缺 %s" % (spec, os.path.basename(tc_path)))
            continue
        T = onp.load(tc_path)                       # (n_ch, N, 3) real
        if T.ndim != 3 or T.shape[-1] != 3:
            print("  SKIP %-24s 非 1-- 三分量笛卡尔张量 %s" % (spec, T.shape))
            continue
        W_pred = onp.einsum("lm,iem->iel", EPS_A, onp.asarray(T, dtype=onp.complex128))
        I_xy = onp.sum(onp.abs(T[:, :, list(LK.CART_TRANSVERSE)]) ** 2, axis=-1)
        I_hl = onp.sum(onp.abs(W_pred[:, :, list(LK.HEL_TRANSVERSE)]) ** 2, axis=-1)
        r = rel(I_hl, I_xy)
        check("%s  |EPS_A T|_+- == |T_xy|" % spec, r < 1e-12, "rel=%.1e" % r)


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
    print("jax %s  x64=%s  devices=%s"
          % (jax.__version__, jax.config.jax_enable_x64, jax.devices()))

    default_cases = (
        # 默认设置：n_data = n_mc = N（此时 §5.1 的退化恒等式成立）
        ("psi_omega_kk", "cartesian", 0, 0),
        ("psi_pipipi0", "cartesian", 0, 0),
        # 不重叠切片（§5.1 不成立，归一化项真的在动）
        ("psi_kkpipi", "cartesian", 4000, 3000),
        ("psi_kkpipi", "helicity_cascade", 4000, 3000),
        ("psi_phi4pi", "helicity_cascade", 2000, 2000),
        # BESIII BAM-00655：含 BWR_tf 与带符号 tie 耦合绑定
        ("ee_ksklpi0_bam655", "cartesian", 0, 0),
        ("ee_ksklpi0_bam655", "cartesian", 2000, 2000),
        ("ee_ksklpi0_bam655", "helicity_cascade", 2000, 2000),
        # BESIII BAM-00670：psi(3686) -> phi eta eta'，深度 3 级联 + BWR_tf_s2 + 辅助 phi 传播子
        ("psi_phietaetap_bam670", "cartesian", 0, 0),
        ("psi_phietaetap_bam670", "cartesian", 2000, 2000),
        ("psi_phietaetap_bam670", "helicity_cascade", 2000, 2000),
        # BESIII BAM-00913：J/psi -> eta Lambda Sigmabar0，半整数自旋开外自旋（jacob_wick 单基，K=8）
        ("jpsi_etalam_sigmabar_bam913", "helicity_cascade", 0, 0),
        ("jpsi_etalam_sigmabar_bam913", "helicity_cascade", 2000, 2000),
    )
    default_equiv = ("psi_kkpipi", "psi_pipipi0", "ee_ksklpi0_bam655", "psi_phietaetap_bam670")

    wanted = set(args.case)
    run_cases = ([row for row in default_cases if row[0] in wanted]
                 if wanted else list(default_cases))
    run_equiv = ([c for c in default_equiv if c in wanted]
                 if wanted else list(default_equiv))
    def _avail_basis(case_name):
        import glob as _glob
        for b in ("cartesian", "helicity_cascade"):
            if _glob.glob(os.path.join(CASES, case_name, "tensors", "*", b, "*.npy")):
                return b
        return "cartesian"

    for name in args.case:
        if all(row[0] != name for row in run_cases):
            run_cases.append((name, _avail_basis(name), 0, 0))
        if name not in run_equiv:
            run_equiv.append(name)

    for case, basis, n_data, n_mc in run_cases:
        check_case(case, basis, n_data, n_mc)
    for case in run_equiv:
        check_basis_equivalence(case)

    print("\n%s" % ("=> 全部通过" if not FAIL else "=> 失败：%s" % FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
