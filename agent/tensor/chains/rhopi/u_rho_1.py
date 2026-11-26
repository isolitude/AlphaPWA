#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Eq.(46)：$U^\mu_{\rho'}$ 的第一项 —— $\psi\to\rho'\pi^+$，$\rho'\to\phi\pi^-$ —— **修正版**

文档《ψ衰变到介子的分波分析协变张量形式》374–387 行。
历史形式（参考实现 `Tensor/FUNC.py::_u_rho_1` 的逐式移植）保留在
[`u_rho_1_paper.py`](u_rho_1_paper.py)，对照说明见 [`CORRECTION.md`](CORRECTION.md)。

**修正**：$\rho'\to\phi\pi^-$ 节点的 $\epsilon$ 张量缩并**本节点母粒子** $p_{\rho'}$，
历史形式缩并的是 $p_\psi$。

$$
U^\mu = \epsilon^{\mu}{}_{\alpha\beta\gamma}\,p_\psi^\alpha\,\tilde T^{(1)\beta}_{(\rho'3)}\;
        \epsilon^{\gamma\delta\sigma\lambda}\,p_{\rho'\delta}\,
        \tilde t^{(1)}_{(\phi4)\sigma}\,\tilde t^{(1)}_{(12)\lambda}
$$

$\epsilon^{\gamma\delta\sigma\lambda}p_{\rho'\delta}$ 在 $\rho'$ 静止系里等于
$m_{\rho'}\,\epsilon^{\gamma0\sigma\lambda}$：这一步同时给出 $\rho'$ 系里的 $1\otimes1\to1$ 叉积和
Chung PRD 57, 431 Eq.(64) 的 $W^n$（本节点 $s+\sigma+\ell-J = 1+0+1-1$ 为奇数，$n=1$）。
所以本式与逐节点级联（`helicity_cascade`，`wn=True`）只差一个整体常数
（真实数据 2000 事例：逐事例 $c$ 散布 $5.7\times10^{-14}$，全局残差 $3.9\times10^{-15}$）；
与 `wn=False` 的级联差 $1/m_{\rho'}$。历史形式两种情况都对不上（A1 ≈ 0.19–0.27）。

粒子编号（与文档一致）：K+=1，K-=2，pi+=3，pi-=4

本项：$\rho'$ 由 $(1,2,4)=\phi\pi^-$ 重建（`rho = Kp + Km + Pim`），
$\pi^+$（粒子 3）是旁观者，故 $\tilde T^{(1)}_{(\rho'3)}$ 的第三态用 `Pip`。
姊妹项 `u_rho_2` 把 3 <-> 4 对调。

顶层 (l,s) = (1,1)
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import (
    Gt_con, T1_cov, _einsum, _leci_con, _metric_axis, leci_four, metric,

)


def u_rho_1(psi, phi, f2, Kp, Km, Pip, Pim):
    leci_cov = leci_four()
    leci_con = _leci_con()
    leci_mu = _metric_axis(leci_cov, 0)

    rho = Kp + Km + Pim
    rho_cov = _metric_axis(rho, 1)          # p_{\rho' \delta} 协变（修正：原为 p_\psi）
    t1_rho_cov = T1_cov(psi, rho, Pip)      # \tilde T^{(1)}_{(\rho'3)}
    t1_rho_con = _metric_axis(t1_rho_cov, 1)
    t1_phi4_cov = T1_cov(rho, phi, Pim)     # \tilde t^{(1)}_{(\phi 4)}
    t1_12_cov = T1_cov(phi, Kp, Km)         # \tilde t^{(1)}_{(12)}

    # \epsilon^{\mu}_{\alpha\beta\gamma} p_\psi^\alpha
    #   \tilde T^{(1)\beta}_{(\rho'3)}
    #   \epsilon^{\gamma\delta\sigma\lambda} p_{\rho'\delta}
    #   \tilde t^{(1)}_{(\phi 4)\sigma} \tilde t^{(1)}_{(12)\lambda}
    return _einsum("ijkl,ej,ek,lmno,em,en,eo->ei",
                   leci_mu, psi, t1_rho_con, leci_con, rho_cov,
                   t1_phi4_cov, t1_12_cov)
