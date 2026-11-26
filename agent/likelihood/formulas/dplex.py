#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""dplex：复数按 (实部, 虚部) **纵向堆叠**表示，不用 jax 原生复数。

这是 `kk_dis/run/base_functions.py` 里 `dplex_*` 一族的**自足副本**。
复制而不是 import，原因有两个：

1. `base_functions.py` 在**模块级** `os.chdir` 到 kk_dis 根目录（它自己要读
   `config/logconfig_fit.json` 和 `run/free_params.toml`）。import 它就等于
   把整个进程的 cwd 搬走，之后所有相对路径都解错 —— 这个副作用没法从
   调用方消除（`import` 早于你的 `chdir` 还原）。
2. LLM 生成的代码只应依赖**本目录**里的东西。跨仓库 import 会让"这个文件
   能不能单独跑"取决于别的 checkout 在不在。

公式与 `kk_dis` 逐条对齐（见那边 141-188 行的注释），签名完全相同：

    dconstruct(aa, bb)          = stack([aa, bb], axis=0)
    dabs(aa)                    = aa[0]**2 + aa[1]**2            （|z|^2）
    ddivide(a, bb)              = a * conj(bb) / |bb|^2
    deinsum(sub, aa, bb)        复 × 复  ->  4 个实数 einsum
    deinsum_ord(sub, aa, bb)    实 × 复  ->  2 个实数 einsum
    dtomine(aa)                 复数组   ->  dplex

布局：`axis=0` 是 `(Re, Im)`，其余轴原样保留。所以

    z.shape == (N, 3)     ->   dz.shape == (2, N, 3)
    z.shape == ()         ->   dz.shape == (2,)

**为什么值得**（实测见 `agent/likelihood/docs/design.md` §8.7）：
jax 的 `complex128` 只是把两个 `float64` 包起来，但 lowering 走复数路径，
`einsum` / `mul` / `sum` 都不会替你拆成实数算子。手写拆开后，实张量一侧
从 4 个 einsum 降到 2 个、复张量一侧保持 4 个但省掉复数 lowering 的开销。
GPU 上、事例数足够大时，cartesian 快 1.4~2.2×。

⚠️ 收益**依赖规模与设备**：GPU 上事例少（≲5 千）时 kernel launch 占主导，
这个版本反而更慢；CPU 上复数路径本来就快（纯标量循环），也是复数更快。
不要用小样本或 CPU 基准否证它，详见报告。
"""
from __future__ import annotations


def dconstruct(aa, bb):
    """由实部、虚部组装 dplex：`[aa, bb]` 沿 axis 0 堆叠。"""
    import jax.numpy as np
    return np.stack([aa, bb], axis=0)


def dabs(aa):
    """`|z|^2 = Re^2 + Im^2`（注意是模**平方**，不是模）。"""
    return aa[0] ** 2 + aa[1] ** 2


def ddivide(a, bb):
    """`a / bb`，`a` 是实数标量/数组，`bb` 是 dplex。"""
    import jax.numpy as np
    denom = bb[0] ** 2 + bb[1] ** 2
    return np.stack([a * bb[0] / denom, -a * bb[1] / denom], axis=0)


def deinsum(subscript, aa, bb):
    """复 × 复 的 einsum，返回 dplex。

        (a + ib)(c + id) = (ac - bd) + i(ad + bc)

    展开成 4 个实数 einsum。两个操作数都必须是 dplex。
    """
    import jax.numpy as np
    real = np.einsum(subscript, aa[0], bb[0]) - np.einsum(subscript, aa[1], bb[1])
    imag = np.einsum(subscript, aa[0], bb[1]) + np.einsum(subscript, aa[1], bb[0])
    return np.stack([real, imag], axis=0)


def deinsum_ord(subscript, aa, bb):
    """实 × 复 的 einsum，返回 dplex。

        a(c + id) = ac + i(ad)

    只需 2 个实数 einsum —— 这是实张量那一侧的全部收益来源。
    `aa` 是实数（无 axis-0 实虚结构），`bb` 是 dplex。
    """
    import jax.numpy as np
    return np.stack([np.einsum(subscript, aa, bb[0]),
                     np.einsum(subscript, aa, bb[1])], axis=0)


def dtomine(aa, np=None):
    """复数组 -> dplex。`np` 显式给（jax 或 numpy），便于独立校验。"""
    if np is None:
        import jax.numpy as np
    return np.stack([np.real(aa), np.imag(aa)], axis=0)


def dmul(aa, bb):
    """逐元素复乘（没有收缩指标时用），返回 dplex。"""
    import jax.numpy as np
    return np.stack([aa[0] * bb[0] - aa[1] * bb[1],
                     aa[0] * bb[1] + aa[1] * bb[0]], axis=0)


def dscale(a, bb):
    """逐元素 实 × 复（没有收缩指标时用），返回 dplex。"""
    import jax.numpy as np
    return np.stack([a * bb[0], a * bb[1]], axis=0)


def BW(m_, w_, s, np=None):
    """Breit-Wigner `1/(m^2 - s - i m Γ)`，返回 dplex。

    与 `kk_dis/run/base_functions.py` 的 `BW` 逐式相同，只多一个可选 `np`：
    拟合侧用 jax（要能求导），独立校验侧用 numpy（"真的重算一遍"）。

    注意 `s` 是**不变质量的平方**，不是不变质量 —— 与 kk_dis 的 `Sbc` 一致。
    """
    if np is None:
        import jax.numpy as np
    temp = dconstruct(m_ * m_ - s, -m_ * w_ * np.ones_like(s))
    return ddivide(1.0, temp)
