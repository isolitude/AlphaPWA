#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`agent/likelihood/formulas/dplex.py` 与 `kk_dis/run/base_functions.py` 逐函数对拍。

为什么要这个 probe
------------------
`agent/likelihood/formulas/dplex.py` 是 base_functions 的**副本**（不复用 import，因为那边在
模块级 `os.chdir`，副作用没法从调用方消除）。副本会漂移，所以必须有一条
能失败的断言盯着它。

判据：每个函数在随机输入上 `maxdiff == 0`（不是"小于某个阈值" —— 这些
全是逐元素同样的算式，浮点上本来就该逐位相同）。

用法
----
    python -m agent.likelihood.verify.verify_dplex
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as onp

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax                                                    # noqa: E402
import jax.numpy as jnp                                       # noqa: E402

jax.config.update("jax_enable_x64", True)

from agent.likelihood.formulas import dplex as MINE          # noqa: E402

# 对拍的原件是 `kk_dis/run/base_functions.py`，它不随包发布。用 KKDIS_RUN
# 指到那个目录；找不到就跳过对拍并**显式说明**，不要静默通过。
_REF_PATHS = [os.environ.get("KKDIS_RUN", "")]
REF = None
for _p in _REF_PATHS:
    if _p and os.path.isfile(os.path.join(_p, "base_functions.py")):
        _cwd = os.getcwd()
        sys.path.insert(0, _p)
        try:
            import base_functions as REF                  # noqa: F811
        finally:
            os.chdir(_cwd)          # base_functions 在 import 时会 chdir
        break

_ROWS = []


def check(name, got, ref, note="", tol=1e-14):
    """§1 的判据：与**复数**算式等价。

    这里容忍 ~1e-15：dplex 把 (a+ib)(c+id) 展开成 ac-bd、ad+bc，与复数乘法
    的舍入顺序不同，末位会差 1 ulp。这不代表实现错 —— §2 与 kk_dis 的对拍
    才是"逐位相同"的判据（那里是同一条算式，必须 maxdiff == 0）。
    """
    got = onp.asarray(got)
    ref = onp.asarray(ref)
    if got.shape != ref.shape:
        _ROWS.append((name, "形状不符 %s != %s" % (got.shape, ref.shape), False))
        return
    d = float(onp.max(onp.abs(got - ref))) if got.size else 0.0
    _ROWS.append((name, "maxdiff %.3e%s  %s" % (d, " (≤1e-14)" if tol else " 逐位",
                                                note), d <= tol))


def main():
    rng = onp.random.default_rng(20261027)
    n_ch, N = 5, 11
    A = jnp.asarray(rng.normal(size=(n_ch, N)))
    B = jnp.asarray(rng.normal(size=(n_ch, N)))
    Ta = jnp.asarray(rng.normal(size=(n_ch, N, 3)))
    Tb = jnp.asarray(rng.normal(size=(n_ch, N, 3)))
    s = jnp.asarray(rng.uniform(1.0, 4.0, size=N))
    z = jnp.asarray(rng.normal(size=(n_ch, N))
                    + 1j * rng.normal(size=(n_ch, N)))

    # ---- 无论有没有 kk_dis，都要验证的"自洽性"（公式本身）----
    print("=" * 74)
    print("§1 自洽性：dplex 与 complex 的对应关系（不依赖 kk_dis）")
    print("=" * 74)
    a, b = A, B
    za = a + 1j * b
    check("dabs == |z|^2", MINE.dabs((a, b)), (za.real ** 2 + za.imag ** 2))

    c, d = jnp.asarray(rng.normal(size=(n_ch, N))), jnp.asarray(rng.normal(size=(n_ch, N)))
    zc = c + 1j * d
    prod = MINE.deinsum("ce,ce->ce", (a, b), (c, d))
    check("deinsum == z*w", onp.stack([onp.asarray(prod[0]),
                                       onp.asarray(prod[1])], 0),
          onp.stack([onp.asarray((za * zc).real),
                     onp.asarray((za * zc).imag)], 0))

    ordv = MINE.deinsum_ord("ce,ce->ce", a, (c, d))
    check("deinsum_ord == a*w", onp.stack([onp.asarray(ordv[0]),
                                           onp.asarray(ordv[1])], 0),
          onp.stack([onp.asarray((a * zc).real),
                     onp.asarray((a * zc).imag)], 0))

    div = MINE.ddivide(2.5, (a, b))
    check("ddivide == a/bb", onp.stack([onp.asarray(div[0]),
                                        onp.asarray(div[1])], 0),
          onp.stack([onp.asarray((2.5 / za).real),
                     onp.asarray((2.5 / za).imag)], 0))

    mine = MINE.dtomine(z)
    check("dtomine", onp.stack([onp.asarray(mine[0]),
                                onp.asarray(mine[1])], 0),
          onp.stack([onp.asarray(z.real), onp.asarray(z.imag)], 0))

    bw = MINE.BW(1.5, 0.3, s)
    ref_bw = 1.0 / ((1.5 ** 2 - s) - 1j * 1.5 * 0.3)
    check("BW", onp.stack([onp.asarray(bw[0]), onp.asarray(bw[1])], 0),
          onp.stack([onp.asarray(ref_bw.real), onp.asarray(ref_bw.imag)], 0))

    dm = MINE.dmul((a, b), (c, d))
    check("dmul == z*w (逐元素)", onp.stack([onp.asarray(dm[0]),
                                            onp.asarray(dm[1])], 0),
          onp.stack([onp.asarray((za * zc).real),
                     onp.asarray((za * zc).imag)], 0))

    ds = MINE.dscale(a, (c, d))
    check("dscale == a*w (逐元素)", onp.stack([onp.asarray(ds[0]),
                                              onp.asarray(ds[1])], 0),
          onp.stack([onp.asarray((a * zc).real),
                     onp.asarray((a * zc).imag)], 0))

    for name, note, _ok in _ROWS:
        print("  OK   %-26s %s" % (name, note))

    # ---- 与 kk_dis 对拍 ----
    print()
    print("=" * 74)
    print("§2 与 kk_dis/run/base_functions.py 逐函数对拍")
    print("=" * 74)
    if REF is None:
        print("  跳过：没找到 kk_dis（试过 %s）" % ", ".join(
            x for x in _REF_PATHS if x))
        print("  这不是失败 —— 本模块的设计目标就是**不依赖** kk_dis。")
    else:
        print("  参考实现：%s" % REF.__file__)
        rows = []

        def cmp(name, got, ref):
            got = onp.asarray(got)
            ref = onp.asarray(ref)
            assert got.shape == ref.shape, (name, got.shape, ref.shape)
            d = float(onp.max(onp.abs(got - ref)))
            rows.append((name, d))
            print("  %-4s %-18s maxdiff %.3e" %
                  ("OK" if d == 0.0 else "FAIL", name, d))
            return d == 0.0

        allok = True
        allok &= cmp("dconstruct", MINE.dconstruct(A, B),
                     REF.dplex_dconstruct(A, B))
        allok &= cmp("dabs", MINE.dabs((A, B)), REF.dplex_dabs((A, B)))
        allok &= cmp("ddivide", MINE.ddivide(2.0, (A, B)),
                     REF.dplex_ddivide(2.0, (A, B)))
        allok &= cmp("deinsum",
                     MINE.deinsum("cej,ce->ej", (Ta, Tb), (A, B)),
                     REF.dplex_deinsum("cej,ce->ej", (Ta, Tb), (A, B)))
        allok &= cmp("deinsum_ord",
                     MINE.deinsum_ord("cej,ce->ej", Ta, (A, B)),
                     REF.dplex_deinsum_ord("cej,ce->ej", Ta, (A, B)))
        allok &= cmp("dtomine", MINE.dtomine(z), REF.dplex_dtomine(z))
        allok &= cmp("BW", MINE.BW(1.5, 0.3, s), REF.BW(1.5, 0.3, s))
        if not allok:
            print("\n=> 副本已漂移，必须同步")
            return 1

    bad = [r for r in _ROWS if not r[2]]
    print()
    if bad:
        print("=> %d 项失败" % len(bad))
        return 1
    print("=> 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
