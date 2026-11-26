#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""论文 Eq.(41) 原式：<phi f_2|01>，不施加母系投影。

返回上标四流 S^{mu nu} v_nu，四分量顺序为 (x,y,z,E)。
所有输入四动量必须属于同一参考系，无需预先 boost 到子粒子静止系。
与现有道函数一样，包含轨道位垒因子，不包含共振传播子和拟合耦合。
本文件用于论文原式对照，不替换 phif201 的生产实现。
"""
from __future__ import annotations

try:
    from ...kernels import _backend as _B
except ImportError:
    import _backend as _B

from ...kernels.covariant import T1_cov, T2_cov, _raise_last

xp = _B.xp


def phif201_paper(psi, phi, f2, Kp, Km, Pip, Pim):
    r"""Eq.(41)：$U^\mu=S^{\mu\nu}v_\nu$，不删除时间分量。"""
    tensor_upper = _raise_last(T2_cov(f2, Pip, Pim), 2)
    vector_lower = T1_cov(phi, Kp, Km)
    return xp.einsum("eij,ej->ei", tensor_upper, vector_lower)
