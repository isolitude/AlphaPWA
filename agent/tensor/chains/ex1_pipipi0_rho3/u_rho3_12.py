#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""例 1（\rho_3 家族）第 (1,2) 项：$\psi\to \rho_3\pi^0$，$\rho_3\to\pi^+\pi^-$。

文档《ψ衰变到介子的分波分析协变张量形式》200–273 行。

本文件是**求和里的一项**（手写协变道；`agent/tensor/emitter.py` 在生成时按
`def <name>` 取函数体内联）。把 (1,2) = $(\pi^+,\pi^-)$ 配成共振，粒子 3 = $\pi^0$ 是旁观者。 ⚠️ 文档的 $U_{\rho_3}^\mu$ 三项相对符号是 **(+,−,−)** —— 不是笔误：$J=3$ 时 $\epsilon$ 要缩并 3 个指标，置换奇偶性不同。

配对与子节点顺序**逐道**照抄 spec 的 `[[channel]].tree` —— `t_l` 里
$r = b - c$，交换两个子节点会让振幅整体翻号；级联侧的口径由同一个 `tree`
定，两边必须一致。详见
`analyses/tensor_examples/chains/notes/ex1_rho3.notes.md`。

两个张量都由 `kernels/covariant.py::t_l` 给出（论文 Eq.(258) 的通用构造）。
四动量约定 `(x,y,z,E)`（与 `Tensor/BASE.py` 一致）。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import _einsum, _leci_con, _metric_axis, _raise_last, t_l


def u_rho3_12(psi, Pip1, Pim2, Pi0):
    r"""$A^\mu=\epsilon^{\mu\nu\lambda\sigma}p_{\psi\sigma}
    \tilde T^{(3)}_{\nu ab}\tilde t^{(3)}_{\lambda}{}^{ab}$，返回上标分量 `(N, 4)`。
    """
    res = Pip1 + Pim2
    t_top = t_l(3, psi, res, Pi0)
    t_in = _raise_last(t_l(3, res, Pip1, Pim2), 2)
    m_nl = _einsum("enAB,elAB->enl", t_top, t_in)
    return _einsum("mnls,es,enl->em", _leci_con(), _metric_axis(psi, 1), m_nl)
