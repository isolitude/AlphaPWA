#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""合成 $\psi(2S)\to\gamma f\to\gamma\pi^+\pi^-$ 四动量，供例 7 回归用。

为什么需要合成数据
------------------
与 `make_momenta.py` 同理由：`chains/radiative/` 的道函数是**按道名硬编
码的公式**，对任意满足能量-动量守恒的四动量都成立，所以验证它们不需要真实
数据，只需要一批**物理的**四动量。

与其它生成器的**关键差别**：这里多一个**无质量光子**。

* `gamma` 必须在 `[input].keys` 里 —— 校验器（`spec.py:355`）要求末态粒子
  与输入键严格一致。真实分析里光子**不被直接测量**，它的四动量由
  $q=p_\psi-p_{\pi^+}-p_{\pi^-}$ 重建；但重建之后它**就是**一个末态四动量，
  所以把它写进 `keys` 是诚实的建模（数据准备阶段完成重建，而不是让
  张量内核去猜）。
* 光子质量严格为 0：$q^2=0$ 到机器精度。这一点被
  `test_radiative.py` 的投影算符判据依赖（$q\cdot K$ 的分母不能退化）。

生成方式（严格守恒）
--------------------
1. $\psi$ 静止系里均匀抽 $m(\pi^+\pi^-)$，取遍 $[2m_\pi,\,m_\psi]$；
2. $\psi\to\gamma+f(m_{\pi\pi})$ 两体衰变（$m_\gamma=0$）；
3. $f\to\pi^+\pi^-$ 在 $f$ 静止系两体衰变，boost 回 $\psi$ 静止系。

第 1 步的均匀分布让 $m(\gamma\pi^\pm)$ 与 $Q_{\psi\gamma f}$ 扫过宽区间，
覆盖位垒因子可能踩到的所有形状。

用法
----
    python data/make_radiative.py --out data/ex7_radiative.npz --n 4000
"""
from __future__ import annotations

import argparse

import numpy as np

M_PSI = 3.686
M_PI = 0.13957039
M_F0 = 0.990
M_F2 = 1.275


def _pair(m_parent, m1, m2, rng, n):
    r"""母粒子静止系两体衰变，返回 `(p1, p2)`，各 `(n,4)`、序 `(x,y,z,E)`。"""
    m1 = np.broadcast_to(np.asarray(m1, dtype=float), (n,))
    m2 = np.broadcast_to(np.asarray(m2, dtype=float), (n,))
    mp = np.broadcast_to(np.asarray(m_parent, dtype=float), (n,))
    lam = ((mp ** 2 - (m1 + m2) ** 2) * (mp ** 2 - (m1 - m2) ** 2))
    p = np.sqrt(np.maximum(lam, 0.0)) / (2.0 * mp)
    ct = rng.uniform(-1.0, 1.0, n)
    st = np.sqrt(np.maximum(1.0 - ct ** 2, 0.0))
    ph = rng.uniform(0.0, 2.0 * np.pi, n)
    d = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=1)
    e1 = np.sqrt(m1 ** 2 + p ** 2)
    e2 = np.sqrt(m2 ** 2 + p ** 2)
    return (np.concatenate([p[:, None] * d, e1[:, None]], axis=1),
            np.concatenate([-p[:, None] * d, e2[:, None]], axis=1))


def _boost(p, beta):
    r"""沿 `beta`（`(n,3)`）的洛伦兹助推。"""
    b2 = (beta ** 2).sum(-1)
    g = 1.0 / np.sqrt(np.maximum(1.0 - b2, 1e-300))
    bp = (beta * p[:, :3]).sum(-1)
    g2 = np.where(b2 > 1e-12, (g - 1.0) / np.where(b2 > 1e-12, b2, 1.0), 0.0)
    return np.concatenate(
        [p[:, :3] + (g2 * bp + g * p[:, 3])[:, None] * beta,
         (g * (p[:, 3] + bp))[:, None]], axis=1)


def make(n=4000, seed=11, m_f=M_F2):
    r"""返回 dict：`Pip`/`Pim`/`gamma` 各 `(n,4)`，以及 `psi` `(n,4)`。"""
    rng = np.random.default_rng(seed)
    # 1) 均匀抽 m(pi pi)，覆盖 [2 m_pi, m_psi]
    m_pp = rng.uniform(2.0 * M_PI, M_PSI, n)
    # 2) psi -> gamma + f(m_pp)，光子无质量（m1 = 0）
    gamma, f = _pair(M_PSI, 0.0, m_pp, rng, n)
    # 3) f -> pi pi（f 静止系，母质量 = 逐事例 m_pp），boost 回 psi 系
    near0, far0 = _pair(m_pp, M_PI, M_PI, rng, n)
    bf = f[:, :3] / f[:, 3:4]
    pip = _boost(near0, bf)
    pim = _boost(far0, bf)
    psi = np.tile(np.array([0.0, 0.0, 0.0, M_PSI]), (n, 1))
    return {"Pip": pip, "Pim": pim, "gamma": gamma, "psi": psi}


def check(d, tol=1e-9):
    r"""物理性检查：守恒、在壳、光子无质量。返回 max 残差 dict。"""
    psi = d["psi"]
    tot = d["Pip"] + d["Pim"] + d["gamma"]

    def mass2(p):
        return p[:, 3] ** 2 - (p[:, :3] ** 2).sum(-1)

    return {
        "conservation": float(np.abs(tot - psi).max()),
        "m2_pip": float(np.abs(mass2(d["Pip"]) - M_PI ** 2).max()),
        "m2_pim": float(np.abs(mass2(d["Pim"]) - M_PI ** 2).max()),
        "m2_gamma": float(np.abs(mass2(d["gamma"])).max()),
        "min_m_pp": float(np.sqrt(np.maximum(
            mass2(d["Pip"] + d["Pim"]), 0)).min()),
    }


def main():
    ap = argparse.ArgumentParser(description="合成长波辐射衰变四动量")
    ap.add_argument("--out", default="ex7_radiative.npz")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--m-f", type=float, default=M_F2,
                    help="f 的参考质量（只影响抽样的上界，不影响在壳条件）")
    args = ap.parse_args()

    d = make(args.n, args.seed, args.m_f)
    res = check(d)
    print("n = %d   seed = %d" % (args.n, args.seed))
    for k, v in res.items():
        print("  %-14s %.3e" % (k, v))
    bad = [k for k, v in res.items() if k.startswith("m2") or k == "conservation"]
    if any(res[k] > 1e-9 for k in bad):
        raise SystemExit("物理性检查失败：%s" % {k: res[k] for k in bad})
    np.savez(args.out, **{k: v for k, v in d.items() if k != "psi"})
    print("saved %s  (Pip, Pim, gamma)" % args.out)
    print("  注意：psi 不存盘 —— 生成器按 [chain].psi_mass 静态重建，"
          "与其它 spec 一致。")


if __name__ == "__main__":
    main()
