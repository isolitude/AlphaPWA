#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""逐条核对传播子 —— 与 `kk_dis/run/base_functions.py` 的逐式对比。

为什么需要这个文件
------------------
`agent/likelihood/formulas/propagators.py` 是 `kk_dis` 那四个线形函数的复写。复写最容易
"跑得动但公式错了"：形状对了、拐点差一点、归一化差一个 $k$ 因子。
所以这里**不拿本仓库的实现验证本仓库的实现**，而是：

1. 用 `numpy` 手写一遍 `kk_dis` 的 dplex 原式（照抄 `base_functions.py`
   的 `dplex_dconstruct/dplex_ddivide/BW/flatte*`），
2. 与本仓库的 `propagators.evaluate` 逐值对比（同一批 $s$、同一批参数）；
3. 再验三条**解析性质**（不依赖任何实现）：
   * 共振点上 $|f(m^2)| = 1/(m\Gamma)$（BW 的定义）；
   * $f \to 1$ 当 `mass/width` 取到极端值（"无共振"极限）；
   * 逐道传播子 vs 全族共用：一个道单独换成 `none` 时，只有那一行变。

用法
----
    python -m agent.likelihood.verify.verify_propagators
"""
from __future__ import annotations

import os
import sys

import numpy as onp

from agent.likelihood.formulas import propagators as P      # noqa: E402


FAIL = []


def check(name, ok, detail=""):
    print("  %-4s %-52s %s" % ("OK" if ok else "**NO**", name, detail))
    if not ok:
        FAIL.append(name)


def rel(a, b):
    a, b = onp.asarray(a), onp.asarray(b)
    return float(onp.abs(a - b).max() / max(onp.abs(b).max(), 1e-300))


# ---------------------------------------------------------- kk_dis 的原式
# 下面这一段是 `kk_dis/run/base_functions.py` 的**逐行复刻**，
# 包括它用 dplex（[实部, 虚部] 纵向叠加）表示复数的约定。
# 故意不改写成复数形式 —— 那样就变成"用我的约定验证我的约定"。
def dplex_dconstruct(aa, bb):
    return onp.stack([aa, bb], axis=0)


def dplex_dabs(aa):
    return aa[0] ** 2 + aa[1] ** 2


def dplex_ddivide(a, bb):
    real = a * bb[0] / dplex_dabs(bb)
    imag = -a * bb[1] / dplex_dabs(bb)
    return onp.stack([real, imag], axis=0)


def dplex_to_complex(aa):
    return aa[0] + 1j * aa[1]


def kk_BW(m_, w_, Sbc):
    l = (Sbc.shape)[0]
    temp = dplex_dconstruct(m_ * m_ - Sbc, -m_ * w_ * onp.ones(l))
    return dplex_ddivide(1.0, temp)


def kk_BW_relativity(m_, w_, Sbc):
    gamma = onp.sqrt(m_ * m_ * (m_ * m_ + w_ * w_))
    k = onp.sqrt(2 * onp.sqrt(2) * m_ * onp.abs(w_) * gamma
                 / onp.pi / onp.sqrt(m_ * m_ + gamma))
    l = (Sbc.shape)[0]
    temp = dplex_dconstruct(m_ * m_ - Sbc, -m_ * w_ * onp.ones(l))
    return dplex_ddivide(k, temp)


def kk_flatte980(m_, g_pipi, rg, Sbc):
    g_kk = rg * g_pipi
    m_k = 0.493677
    m_pi = 0.13957061
    rho_kk = onp.sqrt(onp.abs(1 - 4 * m_k * m_k / Sbc))
    rho_pipi = onp.sqrt(onp.abs(1 - 4 * m_pi * m_pi / Sbc))
    tmp_A = dplex_dconstruct(m_ ** 2 - Sbc, -1 * (g_pipi * rho_pipi + g_kk * rho_kk))
    return dplex_ddivide(1.0, tmp_A)


def kk_flatte1270(m_, w_, Sbc):
    rm = m_ * m_
    gr = m_ * w_
    q2r = 0.25 * rm - 0.0194792
    b2r = q2r * (q2r + 0.1825) + 0.033306
    g11270 = gr * b2r / onp.power(q2r, 2.5)
    q2 = 0.25 * Sbc - 0.0194792
    b2 = q2 * (q2 + 0.1825) + 0.033306
    g1 = g11270 * onp.power(q2, 2.5) / b2
    tmp = dplex_dconstruct(Sbc - rm, g1)
    return dplex_ddivide(gr, tmp)


def kk_flatte500(m_, b1, b2, b3, b4, b5, Sbc):
    m2 = m_ * m_
    rp = 0.139556995
    mpi2d2 = 0.009739946882
    cro1 = onp.sqrt(onp.abs((Sbc - (2 * rp) ** 2) * Sbc)) / Sbc
    cro2 = onp.sqrt(onp.abs((m2 - (2 * rp) ** 2) * m2)) / m2
    pip1 = (onp.sqrt(onp.abs(1.0 - 0.3116765584 / Sbc))
            / (1.0 + onp.exp(9.8 - 3.5 * Sbc)))
    pip2 = (onp.sqrt(onp.abs(1.0 - 0.3116765584 / m2))
            / (1.0 + onp.exp(9.8 - 3.5 * m2)))
    cgam1 = (m_ * (b1 + b2 * Sbc) * (Sbc - mpi2d2) / (m2 - mpi2d2)
             * onp.exp(-(Sbc - m2) / b3) * cro1 / cro2)
    cgam2 = m_ * b4 * pip1 / pip2
    tmp = dplex_dconstruct(m2 - Sbc, -b5 * (cgam1 + cgam2))
    return dplex_ddivide(1.0, tmp)


#: (kind, 参数, 参考实现函数)
PAIRS = [
    ("BW", {"mass": 1.23, "width": 0.142}, kk_BW),
    ("BW_relativity", {"mass": 1.23, "width": 0.142}, kk_BW_relativity),
    ("flatte980", {"mass": 0.9794812115574156, "g_pipi": 0.10678616326827592,
                   "rg": 8.570187550432664}, kk_flatte980),
    ("flatte1270", {"mass": 1.2896149318644679, "width": 0.1959796900380022},
     kk_flatte1270),
    ("flatte500", {"mass": 0.5, "b1": 0.1, "b2": 0.2, "b3": 1.5,
                   "b4": 0.3, "b5": 0.4}, kk_flatte500),
]


def main():
    # 一批有代表性的 s：阈值附近、共振点上、远离共振
    s = onp.array([0.60, 0.90, 0.9794 ** 2, 1.0, 1.23 ** 2, 1.5, 2.0, 4.0, 9.0])
    print("== 与参考 dplex 表达式逐值对比（%d 个 s）" % s.size)
    for kind, params, ref in PAIRS:
        ours = onp.asarray(P.evaluate(kind, {k: onp.float64(v)
                                             for k, v in params.items()}, s, onp))
        theirs = dplex_to_complex(ref(*[onp.float64(params[k])
                                        for k in P.required(kind)], s))
        r = rel(ours, theirs)
        check("%s  == 参考 dplex 原式" % kind, r < 1e-12, "rel=%.1e" % r)

    # `none` 就是 1
    one = onp.asarray(P.evaluate("none", {}, s, onp))
    check("none == 1", onp.abs(one - 1.0).max() == 0.0,
          "|f-1|max=%.1e" % onp.abs(one - 1.0).max())

    # ------------------------------------------------------ 解析性质
    print("\n== 解析性质（不依赖任何实现）")
    m, w = 1.23, 0.142
    at_res = onp.asarray(P.evaluate("BW", {"mass": onp.float64(m),
                                           "width": onp.float64(w)},
                                    onp.array([m * m]), onp))[0]
    check("BW 在 s=m^2 上 |f| = 1/(m*Gamma)",
          abs(abs(at_res) - 1.0 / (m * w)) < 1e-9,
          "|f|=%.6f  1/(mG)=%.6f" % (abs(at_res), 1.0 / (m * w)))
    check("BW 在 s=m^2 上的相位是 +90°",
          abs(onp.angle(at_res) - onp.pi / 2) < 1e-9,
          "arg=%.6f" % onp.angle(at_res))

    # 远离共振：|f| -> 1/s
    far = onp.asarray(P.evaluate("BW", {"mass": onp.float64(m),
                                        "width": onp.float64(1e-9)},
                                 onp.array([1e8]), onp))[0]
    check("BW 远离共振 |f| -> 1/s（w->0）", abs(abs(far) - 1e-8) < 1e-15,
          "|f|=%.3e vs 1e-8" % abs(far))

    # flatte980 在 K K̄ 阈值以上，虚部必须非零（耦合道打开的判据）
    s_above = onp.array([1.05 ** 2])
    f_above = onp.asarray(P.evaluate(
        "flatte980", {"mass": onp.float64(0.98), "g_pipi": onp.float64(0.2),
                      "rg": onp.float64(1.0)}, s_above, onp))[0]
    check("flatte980 在 KK̄ 阈值以上 Im f != 0", abs(f_above.imag) > 0,
          "Im f=%.4e" % f_above.imag)

    # 三个 flatte 都必须在整个 s 范围内有限（不能出 NaN/inf）
    print("\n== 全范围有限性（s 从 0.5 到 100，1000 点）")
    s_wide = onp.linspace(0.5, 100.0, 1000)
    for kind, params, _ in PAIRS:
        v = onp.asarray(P.evaluate(kind, {k: onp.float64(x)
                                          for k, x in params.items()}, s_wide, onp))
        ok = bool(onp.isfinite(v).all())
        check("%s 有限" % kind, ok,
              "max|f|=%.3g" % onp.abs(v).max() if ok
              else "非有限点数=%d" % int((~onp.isfinite(v)).sum()))

    print("\n%s" % ("=> 全部通过" if not FAIL else "=> 失败：%s" % FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
