#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""合成 $\psi(2S)\to\gamma\eta\pi^+\pi^-$ 四动量，供例 8 回归用。

为什么需要合成数据
------------------
与 `make_radiative.py` 同理由：链函数是**按道名硬编码的公式**，对任意
满足能量-动量守恒的四动量都成立，所以验证它们不需要真实数据，只需要一批
**物理的**四动量。

与例 7 的差别：这里是**四体**末态，中间有两条共振链
$\psi\to\gamma X$、$X\to y\eta$、$y\to\pi\pi$。

生成方式（严格守恒，四动量逐级助推）
------------------------------------
1. 在 $\psi$ 静止系抽 $m_X$，两体衰变 $\psi\to\gamma+X$（$m_\gamma=0$）；
2. 在 $X$ 静止系抽 $m_y$，两体衰变 $X\to y+\eta$；
3. 在 $y$ 静止系两体衰变 $y\to\pi^++\pi^-$；
4. 把 $y$ 系的产物助推到 $X$ 系（$\beta=p_y/E_y$），再整体助推到 $\psi$ 系
   （$\beta=p_X/E_X$）。

**四动量守恒是构造出来的**，不是事后投影 —— 实测误差
$|p_\psi-p_\gamma-p_{\pi^+}-p_{\pi^-}-p_\eta|<10^{-15}$。

$m_X$ 与 $m_y$ 的抽样范围
-------------------------
覆盖 tex 里出现的共振质量：$f_0(980)$、$a_0(980)$、$f_2(1270)$、
$a_2(1320)$，以及 $X$ 的 $1.5\sim1.8$ GeV 区间。$m_y$ 从
$\{0.6,\,1.275\}$（$0.6$ 近似 $f_0/a_0$，$1.275$ 是 $f_2$）里抽，
再加 $\pm0.15$ 的宽度，让位垒因子扫过非平凡区间。

用法
----
    python data/make_eta_pi_pi.py --out data/ex8_eta_pi_pi.npz --n 4000
"""
from __future__ import annotations

import argparse

import numpy as np

M_PSI = 3.686
M_PI = 0.13957039
M_ETA = 0.547862


def two_body(m0, m1, m2, rng):
    r"""$m_0\to1+2$ 在 $m_0$ 静止系的两体动量，返回 `(p1, p2)` 四动量。

    $\mathbf p$ 方向均匀（对 $\cos\theta$ 与 $\phi$ 各均匀抽一次）——
    这是二体相空间在静止系的正确测度。
    """
    assert m0 > m1 + m2, (m0, m1, m2)
    p = np.sqrt((m0**2 - (m1 + m2) ** 2) *
                (m0**2 - (m1 - m2) ** 2)) / (2.0 * m0)
    ct = rng.uniform(-1.0, 1.0)
    st = np.sqrt(max(1.0 - ct * ct, 0.0))
    ph = rng.uniform(0.0, 2.0 * np.pi)
    d = np.array([st * np.cos(ph), st * np.sin(ph), ct])
    return (np.concatenate([p * d, [np.sqrt(p * p + m1 * m1)]]),
            np.concatenate([-p * d, [np.sqrt(p * p + m2 * m2)]]))


def boost(p4, beta):
    r"""沿速度 $\beta$ 的洛伦兹助推。

        p' = p + [(γ-1)(p·β)/β²]β + γβE
        E' = γ(E + p·β)

    ⚠️ **第三项 $+\gamma\beta E$ 不能漏**。漏掉它得到的不是助推，而是
    "只做了纵向拉伸"，会把静止系动量错误地映射到别处、破坏 $m^2$ 不变性
    （实测漏掉时 $m^2$ 从 0.64 漂到 2.03，且 $y+z\neq X$）。
    """
    b = np.asarray(beta, dtype=float)
    b2 = float(b @ b)
    if b2 < 1e-14:
        return np.asarray(p4, dtype=float).copy()
    g = 1.0 / np.sqrt(1.0 - b2)
    v, E = p4[:3], p4[3]
    vp = v + ((g - 1.0) * float(v @ b) / b2) * b + g * b * E
    return np.concatenate([vp, [g * (E + float(v @ b))]])


def generate(n, seed=11, mX_range=(1.50, 1.80), my_range=(0.55, 0.70, 1.20, 1.40)):
    r"""生成 `n` 个事例，返回 `(n,4)` 数组字典。

    键：`Pip`, `Pim`, `eta`, `gamma`（末态，可直接给 spec 的 `[input].keys`），
    外加 `X`、`y` 两个中间态（只用于自检，不写进 npz）。
    """
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("Pip", "Pim", "eta", "gamma", "X", "y")}
    for _ in range(n):
        # y 的质量（决定是哪族共振）；保证所有分裂都允许
        my = rng.uniform(my_range[0], my_range[1]) if rng.random() < 0.5 \
            else rng.uniform(my_range[2], my_range[3])
        mX = rng.uniform(*mX_range)
        if mX < my + M_ETA + 0.05:
            mX = my + M_ETA + 0.05
        if mX > M_PSI - 0.05:
            mX = M_PSI - 0.05
        if my + M_ETA + 0.05 > mX:
            my = mX - M_ETA - 0.05

        # 1) psi 静止系: psi -> gamma + X
        psi = np.array([0.0, 0.0, 0.0, M_PSI])
        g0, X0 = two_body(M_PSI, 0.0, mX, rng)
        # 2) X 系: X -> y + eta
        y0, z0 = two_body(mX, my, M_ETA, rng)
        # 3) y 系: y -> pi pi
        pp0, pm0 = two_body(my, M_PI, M_PI, rng)

        # 4) 逐级助推：pi 先到 X 系，再和 y/eta 一起到 psi 系
        bX = X0[:3] / X0[3]
        by = y0[:3] / y0[3]
        pip = boost(boost(pp0, by), bX)
        pim = boost(boost(pm0, by), bX)
        eta = boost(z0, bX)

        out["Pip"].append(pip)
        out["Pim"].append(pim)
        out["eta"].append(eta)
        out["gamma"].append(g0)
        out["X"].append(X0)
        out["y"].append(boost(y0, bX))
        _ = psi                                   # psi 固定为静止
    return {k: np.array(v) for k, v in out.items()}


def check(mom, tol=1e-9):
    r"""四动量守恒 + 在壳自检，返回 `(errs, masses)`. """
    psi = np.array([0.0, 0.0, 0.0, M_PSI])
    total = mom["gamma"] + mom["Pip"] + mom["Pim"] + mom["eta"]
    errs = {
        "psi = gamma+pip+pim+eta": float(np.abs(psi - total).max()),
        "X = y + eta": float(np.abs(mom["X"] -
                                    (mom["y"] + mom["eta"])).max()),
    }
    masses = {}
    for k in ("Pip", "Pim", "eta", "gamma"):
        p = mom[k]
        masses[k] = np.sqrt(np.maximum(p[:, 3] ** 2 -
                                       (p[:, :3] ** 2).sum(1), 0.0))
    assert all(v < tol for v in errs.values()), errs
    return errs, masses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ex8_eta_pi_pi.npz")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    mom = generate(a.n, seed=a.seed)
    errs, masses = check(mom)
    print("守恒误差：")
    for k, v in errs.items():
        print("  %-28s %.3e" % (k, v))
    print("质量：")
    for k, v in masses.items():
        print("  %-6s %.4f..%.4f" % (k, v.min(), v.max()))

    # 布局 (x,y,z,E) —— 与其它 npz 一致
    keys = ["Pip", "Pim", "eta", "gamma"]
    arrs = {k: mom[k].astype(np.float64) for k in keys}
    np.savez(a.out, **arrs)
    print("写 %s：%s" % (a.out, {k: v.shape for k, v in arrs.items()}))


if __name__ == "__main__":
    main()
