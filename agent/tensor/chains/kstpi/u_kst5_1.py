#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""$U^\mu_{K^*_5}$ 第一项：$\psi\to K^*_5(5^-)\pi^+$，$K^*_5\to\phi\pi^-$，$\phi\to K^+K^-$

论文没有给 $J=5$ 的深度 3 公式，本式是自行推导的，推导与验证见
[`KST5_DERIVATION.md`](KST5_DERIVATION.md)。

粒子编号：$K^+=1$，$K^-=2$，$\pi^+=3$，$\pi^-=4$。本道 $K^*_5=(1,2,4)$，
旁观者是 $\pi^+$（粒子 3），树与 spec `u_kst5_1` 的 `tree` 一致：
`psi2s -> (Kstar, Pip)`，`Kstar -> (phi, Pim)`。

逐节点 $(l,s)$：顶层 $(5,5)$，$K^*_5$ 节点 $(5,1)$，$\phi$ 节点 $(1,0)$。

$$
U^\mu=\epsilon^{\mu\nu\lambda\sigma}p_{\psi\sigma}\,
      \tilde T^{(5)}_{(K^*_5 3)\,\nu}{}^{ABCD}\;Y_{\lambda ABCD}
$$
$$
Y_{\lambda ABCD}=\mathrm{Sym}_{\lambda ABCD}\Big[
  \epsilon_{\lambda\beta\gamma\delta}\,p_{K^*}^{\beta}\,
  \tilde t^{(1)\delta}_{(12)}\,
  \tilde t^{(5)\gamma}_{(\phi 4)}{}_{ABCD}\Big]
$$

`Sym` 是 5 个指标的全对称化。被对称的张量对后 4 个指标已经对称，所以
全对称化等于"把 $\lambda$ 轮流放到 5 个位置上取平均"；代入后

$$
M_{\nu\lambda}=\tfrac15\Big[\tilde T_\nu{}^{ABCD}w_{\lambda\gamma}\tilde t^{\gamma}{}_{ABCD}
 +4\,\tilde T_\nu{}^{ABCD}w_{A\gamma}\tilde t^{\gamma}{}_{\lambda BCD}\Big],\qquad
w_{\lambda\gamma}=\epsilon_{\lambda\beta\gamma\delta}p_{K^*}^\beta\tilde t^{(1)\delta}_{(12)}
$$

不需要显式构造秩 10 的 $P^{(5)}$，也不物化秩 5 的 $Y$。

⚠️ $\epsilon\cdot p_{K^*}$ 在 $K^*$ 静止系里是 $m_{K^*}\epsilon_{ijk}$，所以本式自带
Chung Eq.(64) 的 $W^n$（$n=1$）。与级联对拍要用 `wn=True`。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import (
    _einsum, _leci_con, _metric_axis, _raise_last, leci_four, t_l, T1_cov
)


def u_kst5_1(psi, phi, f2, Kp, Km, Pip, Pim):
    kst5 = Kp + Km + Pim                               # 旁观者 Pip 之外的三个粒子
    phi_ = Kp + Km
    t_top_up = _raise_last(t_l(5, psi, kst5, Pip), 4)  # \tilde T^{(5)}_{nu}^{ABCD}
    t_in_mix = _metric_axis(t_l(5, kst5, phi_, Pim), 1)  # \tilde t^{(5)\gamma}_{ABCD}
    v_con = _metric_axis(T1_cov(phi_, Kp, Km), 1)      # \tilde t^{(1)\delta}_{(12)}
    # w_{lambda gamma} = eps_{lambda beta gamma delta} p_{K*}^beta v^delta
    w = _einsum("abgd,eb,ed->eag", leci_four(), kst5, v_con)
    # 5 指标全对称化后与顶层张量缩并（见文件头 M 的两项）
    m0 = _einsum("enABCD,elg,egABCD->enl", t_top_up, w, t_in_mix)
    m1 = _einsum("enABCD,eAg,eglBCD->enl", t_top_up, w, t_in_mix)
    m_nl = (m0 + 4.0 * m1) / 5.0
    # U^mu = eps^{mu nu lambda sigma} p_{psi sigma} M_{nu lambda}
    return _einsum("mnls,es,enl->em", _leci_con(), _metric_axis(psi, 1), m_nl)
