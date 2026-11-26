#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Eq.(46)：$U^\mu_{\rho'}$ 的第二项 —— $\psi\to\rho'\pi^-$，$\rho'\to\phi\pi^+$ —— **历史形式（未修正）**

⚠️ **这是历史形式，不用于生产。** $\rho'\to\phi\pi$ 节点的 $\epsilon$ 张量缩并的是 $p_\psi$，
不是本节点母粒子 $p_{\rho'}$，所以它不是逐节点级联：对级联的 A1 残差 0.19（`wn=False`）/ 0.27（`wn=True`）。

* **生产用**：同目录的 [`u_rho_2.py`](u_rho_2.py)（修正版）。
* **对照说明**：[`CORRECTION.md`](CORRECTION.md)。
* **为什么保留**：这是与 jax 参考实现 `Tensor/FUNC.py::_u_rho_2` 对拍的落点（A5 要求逐位一致）。

文档《ψ衰变到介子的分波分析协变张量形式》374–387 行。
参考实现 `Tensor/FUNC.py::_u_rho_2`（jax），本文件是**逐式移植**
（走 `_backend.xp`，jax / numpy 两后端通用）：把 `jax.numpy` 换成后端命名空间、
把 `self.psi2s` 提成显式参数 `psi`，公式一个数字都没动。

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


def u_rho_2_paper(psi, phi, f2, Kp, Km, Pip, Pim):
    leci_cov = leci_four()
    leci_con = _leci_con()
    leci_mu = _metric_axis(leci_cov, 0)
    psi_cov = _metric_axis(psi, 1)

    rho = Kp + Km + Pip
    t1_rho_cov = T1_cov(psi, rho, Pim)      # \tilde T^{(1)}_{(\rho'4)}
    t1_rho_con = _metric_axis(t1_rho_cov, 1)
    t1_phi3_cov = T1_cov(rho, phi, Pip)     # \tilde t^{(1)}_{(\phi 3)}
    t1_12_cov = T1_cov(phi, Kp, Km)

    return _einsum("ijkl,ej,ek,lmno,em,en,eo->ei",
                   leci_mu, psi, t1_rho_con, leci_con, psi_cov,
                   t1_phi3_cov, t1_12_cov)
