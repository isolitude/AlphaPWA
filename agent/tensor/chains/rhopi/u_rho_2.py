#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Eq.(46)：$U^\mu_{\rho'}$ 的第二项 —— $\psi\to\rho'\pi^-$，$\rho'\to\phi\pi^+$ —— **修正版**

文档《ψ衰变到介子的分波分析协变张量形式》374–387 行。
历史形式（参考实现 `Tensor/FUNC.py::_u_rho_2` 的逐式移植）保留在
[`u_rho_2_paper.py`](u_rho_2_paper.py)，对照说明见 [`CORRECTION.md`](CORRECTION.md)。

**修正**：$\rho'\to\phi\pi^+$ 节点的 $\epsilon$ 张量缩并 $p_{\rho'}$（历史形式为 $p_\psi$）。
与级联（`wn=True`）：逐事例 $c$ 散布 $6.0\times10^{-14}$，全局残差 $3.9\times10^{-15}$。
理由见 `u_rho_1.py` 与 `CORRECTION.md`。

粒子编号（与文档一致）：K+=1，K-=2，pi+=3，pi-=4

本项：$\rho'$ 由 $(1,2,3)=\phi\pi^+$ 重建（`rho = Kp + Km + Pip`），
$\pi^-$（粒子 4）是旁观者，故 $\tilde T^{(1)}_{(\rho'4)}$ 的第三态用 `Pim`。

顶层 (l,s) = (1,1)
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import (
    T1_cov, _einsum, _leci_con, _metric_axis, leci_four,

)


def u_rho_2(psi, phi, f2, Kp, Km, Pip, Pim):
    leci_cov = leci_four()
    leci_con = _leci_con()
    leci_mu = _metric_axis(leci_cov, 0)

    rho = Kp + Km + Pip
    rho_cov = _metric_axis(rho, 1)          # p_{\rho' \delta} 协变（修正：原为 p_\psi）
    t1_rho_cov = T1_cov(psi, rho, Pim)      # \tilde T^{(1)}_{(\rho'4)}
    t1_rho_con = _metric_axis(t1_rho_cov, 1)
    t1_phi3_cov = T1_cov(rho, phi, Pip)     # \tilde t^{(1)}_{(\phi 3)}
    t1_12_cov = T1_cov(phi, Kp, Km)

    return _einsum("ijkl,ej,ek,lmno,em,en,eo->ei",
                   leci_mu, psi, t1_rho_con, leci_con, rho_cov,
                   t1_phi3_cov, t1_12_cov)
