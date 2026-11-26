#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""辐射衰变内核：$\psi\to\gamma f_J$ 的秩-2 协变振幅与横向投影。

来源
----
B. S. Zou & D. V. Bugg, Eur. Phys. J. A 16 (2003) 537（协变张量辐射衰变形式）。
上游参考实现 tf-pwa 的对读见
`analyses/tensor_examples/chains/notes/ex7_radiative.notes.md` §7。

为什么单独一个文件
------------------
非辐射的七条道返回 `(N,4)`（一个洛伦兹轴，$\mu$ 被 $\psi$ 的极化吃掉）。
辐射衰变的振幅是**秩 2**：

    A = psi_mu(m1) e*_nu(m2) A^{mu nu}

多出来的 $\nu$ 轴属于**光子**，而光子无质量、只有 $\lambda=\pm1$ 两个极化态。
这个"少一个态"不是实现细节，它**改变独立振幅的数目**（文档 843 行）：
$\psi\to\gamma f_0$ 有 1 个、$f_1$ 有 2 个、$f_{J\ge2}$ 有 3 个。而按 (l,s)
机械枚举会给出 2/3/5 条 —— 多出来的都线性相关。

三个必须区分的东西
------------------
1. **`g_perp`（横向投影算符）**：对**未观测**的光子极化求和，
   $\sum_m e^*_\mu e_\nu=-g^{(\perp\perp)}_{\mu\nu}$。用于**强度**。
2. **`EPS_GAMMA`**：光子**螺旋度**极化矢量，用于构造**螺旋度振幅**。
   它只有两行（$\lambda=\pm1$），**没有** $\lambda=0$ 那一行。
3. **`S_munu`**：$\epsilon_{\mu\nu\alpha\beta}p_\psi^\alpha q^\beta$，
   $0^{-+}$ 顶点的唯一独立耦合。

三者都不等于"$\tilde g$ 去掉一个分量"：$g^{(\perp\perp)}$ 同时对 $q$ 和
$K=p_\psi-q$ 正交，是两个约束，不是把某个四矢量投影掉。

口径
----
* 四矢量序 `(x,y,z,E)`，度规 `diag(-1,-1,-1,1)` —— 与 `covariant.py` 一致。
* 全部函数批量优先：接受 `(4,)` 或 `(N,4)`，`(N,4,4)` 等。
* 只有 `photon_pol` 返回**复数**（螺旋度本征态含 $i$）；其余为实张量。

与下游 cache 的关系
-------------------
本模块的函数返回秩-2 张量 `(N,4,4)`。**道函数**（`chains/radiative/*.py`）
负责把它先与光子极化缩并成 `(N,4)`，再交给 `EPS_A` —— 这样
`emitter` / `basis` / 拟合侧的 `(n_ch, N, 3)` 契约**完全不用改**。
理由与做法见 `contract_rank2_to_vector()`。
"""
from __future__ import annotations

import numpy as onp

try:                        # 包内（正常路径）
    from . import _backend as _B
    from . import covariant as _C
except ImportError:         # 被 emitter 拷贝成产物目录里的顶层模块后
    import _backend as _B
    import covariant as _C

xp = _B.xp

__all__ = [
    "photon_frame", "photon_pol", "transverse_projector", "S_munu",
    "U_f0", "U_fJ_set",
    "contract_rank2_to_vector", "transverse_sum",
    "helicity_amplitudes", "helicity_intensity",
    "psi_transverse_projector", "intensity_congruence",
    "radiative_rank", "independent_count",
]


# --------------------------------------------------------------- 小工具
def _atleast2(v):
    """把 (4,) 或 (N,4) 统一成 (N,4)。"""
    v = xp.asarray(v, dtype=float)
    return v[None, :] if v.ndim == 1 else v


def _unit3(v):
    r"""逐事例归一化 3 分量；退化（$\lvert v\rvert\approx0$）时给 $(0,0,1)$。

    退化分支与 tf-pwa `cov_ten_ir.MasslessTransAngle` 的处理一致
    （那里 `bias` 加的就是 $+\hat z$）—— 光子沿 $\hat z$ 时此分支不触发。
    """
    v = xp.asarray(v)
    n = xp.sqrt(xp.sum(v * v, axis=-1))
    ok = n > 1e-12
    n_safe = xp.where(ok, n, xp.ones_like(n))
    out = v / n_safe[..., None]
    z = xp.zeros_like(out)
    z = z.at[..., 2].set(1.0) if _B.is_jax() else z
    if not _B.is_jax():
        z[..., 2] = 1.0
    return xp.where(ok[..., None], out, z)


# ------------------------------------------------------- 光子极化（螺旋度）
def photon_frame(q):
    r"""光子的螺旋度系 $(\hat x_q,\hat y_q,\hat z_q)$，每个 `(N,3)`；$q$ 在 $\psi$ 静止系里给出。

    取与螺旋度级联（`helicity_cascade.node_angles` → `omega.angle_zx_z_getx`）**同一个**系：
    $\psi$ 系的轴是实验室的 $(\hat x,\hat y,\hat z)$，光子系是 $R(\alpha,\beta,0)$ 作用在它上面，

        \hat z_q=\hat q,\quad
        \hat y_q=\frac{\hat z\times\hat q}{|\hat z\times\hat q|}=(-\sin\alpha,\cos\alpha,0),\quad
        \hat x_q=\hat y_q\times\hat q=(\cos\alpha\cos\beta,\ \sin\alpha\cos\beta,\ -\sin\beta).

    ⚠️ 2026-10-31 以前这里用 $\hat x_q\propto\hat y\times\hat q$。两个系的 $\hat z_q$ 相同，但绕
    $\hat q$ 差一个逐事例的角 $\chi$（分布在 $[-\pi,\pi]$），螺旋度振幅于是差
    $e^{\pm i\lambda_\gamma\chi}$。强度不受影响，但协变侧与级联侧的振幅**逐槽**比较时，
    这个相位让协变空间看起来落在宇称允许的 LS 子空间之外 —— 文档曾据此怀疑
    $U_{1,2,3}$ 违反宇称，那是假象。见 `chains/notes/ex7_radiative.notes.md` §3、§5。

    退化：$\hat q\parallel\hat z$ 时 $\hat z\times\hat q=0$，取 $\hat y_q=\hat y$（级联在
    $\beta=0,\pi$ 时 $\alpha$ 也由 `arctan2(0,0)=0` 给出同一个选择）。
    """
    q = _atleast2(q)
    zq = _unit3(q[:, :3])
    ez = xp.zeros_like(zq)
    ey = xp.zeros_like(zq)
    if _B.is_jax():
        ez = ez.at[:, 2].set(1.0)
        ey = ey.at[:, 1].set(1.0)
    else:
        ez[:, 2] = 1.0
        ey[:, 1] = 1.0
    c = xp.cross(ez, zq)
    nc = xp.sqrt(xp.sum(c * c, axis=-1))
    ok = nc > 1e-12
    yq = xp.where(ok[:, None], c / xp.where(ok, nc, 1.0)[:, None], ey)
    xq = xp.cross(yq, zq)
    return xq, yq, zq


def photon_pol(q):
    r"""光子螺旋度极化矢量，`(N,2,4)` 复数，行 0、1 依次是 $\varepsilon(+1)$、$\varepsilon(-1)$：

        \varepsilon(\pm1)=\mp\frac{1}{\sqrt2}(\hat x_q \pm i\,\hat y_q),\qquad \varepsilon^0=0

    $(\hat x_q,\hat y_q)$ 由 `photon_frame` 给出（与级联同一个系）。满足 $\varepsilon\cdot q=0$，
    **没有** $\lambda=0$ —— 这就是辐射衰变与有质量矢量介子的分界。

    ⚠️ **标签**：作为矢量，行 0 是 $\varepsilon(+1)$。但 `helicity_amplitudes` 把它**不取共轭**
    地与 $U$ 缩并，而末态光子的振幅要 $\varepsilon^*(\lambda_\gamma)$；由
    $\varepsilon(+1)=-\varepsilon^*(-1)$，行 0 给出的是 $\lambda_\gamma=-1$ 的振幅（差一个整体负号）。
    所以振幅的 $\lambda_\gamma$ 轴是 $[-1,+1]$，与级联逐槽对齐。`EPS_A` 同理
    （见 `helicity_amplitudes`）。
    """
    xq, yq, _ = photon_frame(q)
    n = xq.shape[0]
    out = xp.zeros((n, 2, 4), dtype=xp.complex128)
    s = 1.0 / xp.sqrt(2.0)
    if _B.is_jax():
        out = out.at[:, 0, :3].set(-s * (xq + 1j * yq))
        out = out.at[:, 1, :3].set(+s * (xq - 1j * yq))
    else:
        out[:, 0, :3] = -s * (xq + 1j * yq)      # 矢量 ε(+1)
        out[:, 1, :3] = +s * (xq - 1j * yq)      # 矢量 ε(-1)
    return out


# --------------------------------------------------------- 横向投影（强度）
def transverse_projector(psi, q):
    r"""$-g^{(\perp\perp)}_{\mu\nu}$（文档 806–813 行），`(N,4,4)` 实数。

        \sum_m e^*_\mu(m)e_\nu(m)
          = -g_{\mu\nu}
            + \frac{q_\mu K_\nu+K_\mu q_\nu}{q\cdot K}
            - \frac{K\cdot K}{(q\cdot K)^2}q_\mu q_\nu

    其中 $K=p_\psi-q$。**这是强度里取代 $-\tilde g$ 的那一步**：有质量矢量
    介子对三个极化求和（$-\tilde g$），光子只有两个。

    实测性质（见 `test_radiative.py`）：对称、幂等（在 $\{q,K\}$ 的补空间上
    是恒等）、$P q=0$、$P K=0$、秩 2 —— 不是"$\tilde g$ 少一维"。

    ⚠️ **它不需要"提前算"** —— 三个已实测的化简，决定了它在拟合层怎么用：

    1. **在 $\psi$ 静止系里它就等于初等的横向投影**
       $P_{ij}=\delta_{ij}-\hat q_i\hat q_j$（$i,j=x,y,z$），
       时间分量与 $\mu=0$ 行全为 0。实测与上式逐位相同（残差 3.9e-16）。
       $m_f$、$|q|$、乃至 $K=p_\psi-q$ 都**不出现在结果里** —— $K$ 只是协变
       推导的中间量，在静止系自动折叠掉了。
    2. **与 $|q|$ （即 $m_f$）无关**：固定方向、把 $m_f$ 从 0.5 扫到 3.0
       （$|q|$ 从 1.81 到 0.62），投影算符逐位不变（残差 1.8e-16）。
       所以它**不是**"逐事例的动力学量"，只是**方向**的函数。
    3. **与参考系有关**：把整事例沿 $+x$ 助推 $\beta=0.6$，$P$ 变成
       $\mathrm{diag}(1.5625,1,0,0.5625)$（仍秩 2）。所以要么在 $\psi$
       静止系里用它，要么随事例一起助推 —— 不能混。

    $\Rightarrow$ 于是在 $\psi$ 静止系（生产者口径）下，它退化成**两个实
    横向量** $\hat x_q,\hat y_q$ 的张量积之和：
    $P=\sum_{a=x,y}\hat e_a\hat e_a^{T}$。实测用这两支收缩 $U$ 再对
    $P^{\rm trans}$ 求和，与显式 $4\times4$ 缩并逐位相同（rel 3.7e-16）。
    这就是 `contract_rank2_to_vector` 存在的原因：**存 2 个四矢量比存
    一个 $4\times4$ 更省，且不需要任何预计算**。
    """
    psi, q = _atleast2(psi), _atleast2(q)
    K = psi - q
    G = xp.asarray(_C.metric(), dtype=float)
    qK = _C.dot(q, K)
    KK = _C.dot(K, K)
    qk = xp.einsum("ei,ej->eij", q, K) + xp.einsum("ei,ej->eij", K, q)
    qq = xp.einsum("ei,ej->eij", q, q)
    den = xp.where(xp.abs(qK) > 1e-300, qK, xp.ones_like(qK))
    return (-G[None, :, :] + qk / den[:, None, None]
            - (KK / den ** 2)[:, None, None] * qq)


def transverse_sum(U, psi, q):
    r"""$-\frac12\sum_\mu U^{\mu\nu}g^{(\perp\perp)}_{\nu\nu'}U^{*\mu\nu'}$
    的**实标量**等价物（文档 838 行的 $F_{ij}$ 里的那一步）。

    $U$ 是 `(N,4,4)`（或 `(N,k,4,4)` 批量多道），返回 `(N,)` 或 `(N,k)`。
    这里不加 $-\frac12$（那是归一约定，拟合吸收），只做缩并：

        F[..] = sum_{mu,nu,nu'} U[..,mu,nu] g_perp[nu,nu'] conj(U[..,mu,nu'])

    对**实** $U$ 与 Hermite 的 $g^{(\perp\perp)}$ 这是实数且非负。
    """
    P = transverse_projector(psi, q)
    # F[e,k] = U[e,k,m,n] P[e,n,n'] U[e,k,m,n']
    return xp.einsum("ekab,ebc,ekac->ek", U, P, U).real


# ----------------------------------------------------- 0^{-+} 顶点：S_munu
def S_munu(psi, q):
    r"""$S_{\mu\nu}=\epsilon_{\mu\nu\alpha\beta}p_\psi^\alpha q^\beta$，`(N,4,4)`。

    文档 906 行 $\psi\to\gamma 0^{-+}$ 的唯一独立耦合
    $\epsilon_{\mu\nu\lambda\sigma}\psi^\mu e^\nu q^\lambda p_\psi^\sigma$
    $=\psi^\mu S_{\mu\nu}e^\nu$。

    全反对称；$\psi^\mu S_{\mu\nu}=0$、$q^\nu S_{\mu\nu}=0$。
    """
    psi, q = _atleast2(psi), _atleast2(q)
    return xp.einsum("mnls,el,es->emn", _C.leci_four(), psi, q)


# -------------------------------------------------------- 秩-2 振幅的构造
def U_f0(psi, q, f, Bl=None):
    r"""$\psi\to\gamma f_0$ 的**唯一**独立振幅，`(N,4,4)`。

    文档 851–853 行：

        U^{\mu\nu}_{\gamma f_0}=g^{\mu\nu}f^{(f_0)}

    $e_\mu p_\psi^\mu=e_\mu q^\mu=0$，所以 $e$ 只能与 $\psi^\mu$ 收缩 ——
    $g^{\mu\nu}$ 就是那个"只能"。位垒 $B_0=1$。
    """
    psi = _atleast2(psi)
    one = xp.ones(psi.shape[0])
    b = one if Bl is None else Bl
    return xp.asarray(_C.metric(), dtype=float)[None, :, :] * b[:, None, None]


def U_fJ_set(psi, q, f, J, near, far, Bl_pair=None):
    r"""$\psi\to\gamma f_J$ 的三个协变张量，`(N,3,4,4)`。

    文档 855–877 行，**位垒因子逐项不同**（照抄文档，$f_2$ 与 $f_4$ 都写全了）：

        U_1 = \tilde t^{(J)\mu\nu...}\cdots                        （$f_2$ 无 B）
        U_2 = g^{\mu\nu}p_\psi p_\psi\tilde t^{(J)} B_J
        U_3 = q^\mu \tilde t^{(J)\nu}{}_{\alpha}p_\psi^\alpha B_J

    对 $f_4$（文档同段下一组）：

        U_1 = \tilde t^{(f_4)\mu\nu}{}_{\alpha\beta}p_\psi^\alpha p_\psi^\beta B_2
        U_2 = g^{\mu\nu}\tilde t^{(f_4)}_{\alpha\beta\gamma\delta}
              p_\psi^\alpha\cdots p_\psi^\delta B_4
        U_3 = q^\mu \tilde t^{(f_4)\nu}{}_{\alpha\beta\gamma}
              p_\psi^\alpha p_\psi^\beta p_\psi^\gamma B_4

    规律：**$U_1$ 吃 $B_{J-2}$，$U_2/U_3$ 吃 $B_J$**（$J=2$ 时 $B_0=1$）。
    不要把它简化成"统一乘一个 $B$" —— 文档对 $f_2$/$f_4$ 是**分别写死**的，
    两处的下标恰好满足这个规律，但规律本身是从文档读出来的，不是猜的。

    $\tilde t^{(J)}$ 由 `covariant.t_l` 给（自带 $f_J\to\pi\pi$ 的 $B_J$）。

    第 0 轴 = 哪一项（顺序同文档 1,2,3）。
    """
    psi, q, f = _atleast2(psi), _atleast2(q), _atleast2(f)
    J = int(J)
    # f_J -> near + far 的协变分析器（含 B_J(f, near, far)）
    tJ = _C.t_l(J, f, near, far)                     # (N,)+4*J
    n = psi.shape[0]

    if Bl_pair is None:
        l1 = max(J - 2, 0)        # U_1 的位垒阶
        l23 = J                   # U_2/U_3 的位垒阶
    else:
        l1, l23 = int(Bl_pair[0]), int(Bl_pair[1])
    b1 = _C._BL[l1](psi, q, f).reshape((n, 1, 1))
    b23 = _C._BL[l23](psi, q, f).reshape((n, 1, 1))

    # U1 = t~^{mu nu ...}（前两个指标留空，其余与 p_psi 全缩）
    # 对 J>2，把第 3..J 个指标与 p_psi 缩并（文档 f4 的写法）
    if J == 2:
        U1 = tJ
        tp = xp.einsum("eij,ei,ej->e", tJ, psi, psi)
        tpv = xp.einsum("eij,ej->ei", tJ, psi)       # t~_{alpha}^{nu}p^alpha
    else:
        # 把中间 J-2 个指标缩到 p_psi 上，留下前两个
        idx = "e" + "ij" + "".join("abcde"[:J - 2])
        ops = "ei,ej" + ",".join(["ei"] * (J - 2))
        U1 = xp.einsum("%s,eij%s->eij" % (idx, "abcde"[:J - 2]), tJ, *([psi] * (J - 2)))
        tp = xp.einsum("%s,eij%s,ei,ej->e" % (idx, "abcde"[:J - 2]),
                       tJ, *([psi] * (J - 2)), psi, psi)
        tpv = xp.einsum("%s,eij%s,ej->ei" % (idx, "abcde"[:J - 2]),
                        tJ, *([psi] * (J - 2)), psi)

    G = xp.asarray(_C.metric(), dtype=float)
    U2 = G[None, :, :] * tp[:, None, None]
    U3 = xp.einsum("ei,ej->eij", q, tpv)

    # U_1 吃 B_{J-2}，U_2/U_3 吃 B_J（见 docstring；文档对 f2/f4 逐项写死）
    return xp.stack([U1 * b1, U2 * b23, U3 * b23], axis=1)


# ------------------------------------------- 秩-2 -> (N,4)，喂给现有管线
def contract_rank2_to_vector(U, q, psi=None):
    r"""把秩-2 振幅 $U^{\mu\nu}$ 与**光子腿**缩并，返回 `(N,2,4)`（或 `(N,k,2,4)`）。

        V^{\mu\,(a)} = U^{\mu\nu}\,\hat e^{(a)}_{\nu},\qquad a=x,y

    这是把辐射衰变接进现有 `(N,4)` 契约的关键一步。**为什么不直接存
    `(N,4,4)`**：整个下游（`EPS_A`、`basis.py`、`emitter` 的 `(n_ch,N,3)`
    cache、拟合侧 `_load_cached_tensor`）都假定每道一个洛伦兹轴。把光子轴
    在**道函数内部**缩并掉，这些契约就都不用动。

    $e^{(a)}$ 取**实**横向基 $\hat x_q,\hat y_q$（不取螺旋度基）：下游还要过
    `EPS_A`（那是 $\psi$ 的螺旋度基），若这里也用螺旋度基，就会把 $\psi$ 与
    $\gamma$ 的相位混在一起。用实横向基 + 后面统一过 `EPS_A`，$\psi$ 侧的
    相位约定仍只有一个来源。

    返回的第 1 轴是"光子横向支"（$\hat x_q,\hat y_q$，取自 `photon_frame`）。下游对这两支
    **求和**（等价于对未观测极化求和），对应 `transverse_sum`；求和结果与横向基的取法无关。
    """
    q = _atleast2(q)
    xq, yq, _ = photon_frame(q)       # 与 photon_pol / 级联同一个系（2026-10-31 统一）

    U = xp.asarray(U, dtype=float)
    if U.ndim == 3:                       # (N,4,4) -> (N,1,4,4)
        U = U[:, None, :, :]
        squeeze = True
    else:
        squeeze = False
    # 两支实横向基，**补齐到四维**（时间分量 = 0，库仑规范）
    n = q.shape[0]
    E = xp.zeros((n, 2, 4), dtype=float)
    if _B.is_jax():
        E = E.at[:, 0, :3].set(xq)
        E = E.at[:, 1, :3].set(yq)
    else:
        E[:, 0, :3] = xq
        E[:, 1, :3] = yq

    # V[e,k,a,mu] = U[e,k,mu,nu] * ehat[e,a,nu]
    V = xp.einsum("ekmn,ean->ekam", U, E)
    return V[:, 0] if squeeze else V


# -------------------------------------------------- 螺旋度振幅（辐射专用）
def helicity_amplitudes(U, psi, q):
    r"""把秩-2 协变张量变成**螺旋度振幅**，返回 `(N, K, 2, 2)`。

        H^{\lambda_\psi\lambda_\gamma}_k
        =\varepsilon_\mu(\lambda_\psi)\,U_k^{\mu\nu}\,
          \varepsilon^{*}_\nu(\lambda_\gamma)

    第 2 轴 = $\lambda_\psi\in[-1,+1]$，第 3 轴 = $\lambda_\gamma\in[-1,+1]$
    （**按物理螺旋度**，与级联的 `LAM_SLOTS` 逐槽对齐；见下面的"标签"）。
    **只有两个 $\lambda$ 值，没有 0**
    —— 这正是文档 843 行"独立振幅 1/2/3"的来源：$2\times2=4$ 个槽位里，
    只有 `radiative_rank(J)` 个是线性独立的。

    这就是"辐射衰变能不能用螺度表象振幅"的正面回答：**能**。
    强度

        I=\sum_{\lambda_\psi,\lambda_\gamma}|H^{\lambda_\psi\lambda_\gamma}|^2

    与协变侧 $\sum_{\lambda_\psi}e_\mu U^{\mu\nu}g^{(\perp\perp)}_{\nu\nu'}
    e^{*\mu}U'^{*\nu'}$ **逐位相同**（实测 rel 5.5e-16，见
    `test_radiative.py::test_helicity_equals_covariant_intensity`）。

    ⚠️ 与**非辐射**链的差别不是"螺度能不能用"，而是槽位数：
    非辐射 $3\times$ 螺旋度（$\lambda_\psi=+1,0,-1$，`EPS_A` 三行），
    辐射 $2\times2=4$。所以 `EPS_A` 那张 3 行表**不能**直接吃辐射振幅。

    标签（2026-10-31 澄清）
    ----------------------
    代码是 $H=\sum A_\mu U^{\mu\nu}e_\nu$，两侧都**不取共轭**：

    * $\psi$ 侧 $A$ 是 `EPS_A` 的第 0、2 行。作为矢量它们是 $\varepsilon^*(+1)$、$\varepsilon^*(-1)$
      （`EPS_A` 的行标签 $+1,0,-1$ 指的是这个）；初态振幅要 $\varepsilon(\lambda_\psi)$，
      而 $\varepsilon^*(\pm1)=-\varepsilon(\mp1)$，所以第 0 行给出 $\lambda_\psi=-1$；
    * 光子侧 $e$ 是 `photon_pol` 的两行（矢量 $\varepsilon(\pm1)$）；末态振幅要
      $\varepsilon^*(\lambda_\gamma)$，同理第 0 行给出 $\lambda_\gamma=-1$。

    两轴因此都是 $[-1,+1]$，每个槽差一个与事例无关的符号。这正是级联
    `LAM_SLOTS[1][::2]=[-1,+1]` 的槽序，所以两侧**按数组原序**逐槽对应。以前测试里写的
    "协变 $(\lambda_\psi,\lambda_\gamma)$ ↔ 级联 $(-\lambda_\psi,-\lambda_\gamma)$ 反射对应"
    是把矢量标签当成了振幅标签。

    参数
    ----
    U   : `(N,4,4)` 或 `(N,K,4,4)` 的协变张量（$\psi$ 静止系）
    psi : `(N,4)`；这里只用于保证 `q` 的配对，$\psi$ 侧极化固定为横极化
    q   : `(N,4)` 光子四动量

    ⚠️ 为什么要显式只取 $\lambda_\psi=\pm1$：$\psi$ 由 $e^+e^-$ 产生，
    是**横极化**的，$\lambda_\psi=0$ 在物理上不可达。但它在数值上
    **并不为零**（实测该分量最大 117，与 $\pm1$ 同量级）—— 所以这是
    "按产生机制排除"，不是"权重为零自动消失"。

    留着它有多大影响？实测 $\lambda_\psi=0$ 占总强度 **33.8%**
    （200 事例，逐事例范围 0.5%～91.4%）—— **必须按索引剔除**。
    非辐射链的 `HELICITY_TRANSVERSE` 做的正是同一件事（只取 $\pm1$）。
    """
    U = xp.asarray(U, dtype=float)
    if U.ndim == 3:                       # (N,4,4) -> (N,1,4,4)
        U = U[:, None, :, :]
        squeeze = True
    else:
        squeeze = False
    n = U.shape[0]
    eg = photon_pol(q)                    # (N,2,4)  lambda_gamma = +1,-1
    # psi 侧：只取 EPS_A 的 +1/-1 两行（lam=0 行权重为零，见 docstring）
    A = xp.asarray(_EPS_A_ROWS, dtype=xp.complex128 if not _B.is_jax()
                   else complex)          # (2,3)
    out = []
    for el in range(A.shape[0]):
        ep = xp.zeros((n, 4), dtype=xp.complex128)
        if _B.is_jax():
            ep = ep.at[:, :3].set(A[el])
        else:
            ep[:, :3] = _to_np(A[el])
        Ak = xp.einsum("em,ekmn->ekn", ep, U)          # (N,K,4)
        out.append(xp.einsum("ekn,egn->ekg", Ak, eg))  # (N,K,lam_g)
    H = xp.stack(out, axis=-2)                          # (N,K,lam_psi,lam_g)
    return H[:, 0] if squeeze else H


# `EPS_A` 的第 0、2 行（矢量 ε*(+1)、ε*(-1)；作为初态振幅给出 λψ = -1、+1，
# 见 `helicity_amplitudes` 的“标签”）。行序 load-bearing，见 4_三条路线/eps_a_provenance.md。
# 用 host numpy 建常量：jax 侧当常数折叠，numpy 侧直接用。
_EPS_A_ROWS = onp.array([[1.0, -1.0j, 0.0],
                         [-1.0, -1.0j, 0.0]], dtype=complex) / onp.sqrt(2.0)


def _to_np(a):
    """把可能的 jax 常量降到 numpy（numpy 后端下是恒等）。"""
    return onp.asarray(a)


def helicity_intensity(H, g=None):
    r"""螺旋度振幅 $\to$ 强度，`(N,K,...)` -> `(N,K)`。

        I_k=\sum_{\lambda_\psi,\lambda_\gamma}
            \Bigl|\sum_j g_j H_{jk}^{\lambda_\psi\lambda_\gamma}\Bigr|^2

    与非辐射侧的 `intensity_from_amplitude` 同构，只是**求和轴是 4 个
    $(\lambda_\psi,\lambda_\gamma)$ 槽位**而不是 3 个 $\lambda_\psi$。
    """
    H = xp.asarray(H)
    if g is not None:
        H = xp.einsum("j,ej...->e...", xp.asarray(g), H)
    else:
        H = xp.sum(H, axis=1) if H.ndim > 2 else H
    return xp.sum(xp.abs(H) ** 2, axis=(-2, -1))


# ------------------------------------------------- 强度的"两个投影"结构
def psi_transverse_projector():
    r"""$\psi$ 侧的横向投影 $P^{\rm trans}_{\mu\nu}$，`(3,3)`，即
    $\mathrm{diag}(1,1,0)$（$x,y,z$ 序，$z$ 被排除）。

    来源：$\sum_{\lambda_\psi=\pm1}\varepsilon^*_\mu
    \varepsilon_\nu=P^{\rm trans}_{\mu\nu}$ —— 把 `EPS_A` 的 $+1/-1$
    两行按这个式子求和，逐位得到 $\mathrm{diag}(1,1,0)$
    （实测虚部恒为 0，见 `test_radiative.py`）。

    ⚠️ 只在 $\psi$ **静止系**成立（$\psi$ 静止时没有时间分量，
    $e^3=0$）。这与 `EPS_A` 只覆盖 $x,y,z$ 三列是同一件事。
    """
    P = onp.zeros((3, 3), dtype=complex)
    P[0, 0] = P[1, 1] = 1.0
    return P


def intensity_congruence(T, psi, q):
    r"""强度的**张量积结构**：`Tr[T (P_trans ⊗ g_perp) T^†]`，`(N,)`。

        I=\sum_{\mu\mu'}\sum_{\nu\nu'}
          T^{*\mu\nu}\,P^{\rm trans}_{\mu\mu'}\,
          g^{(\perp\perp)}_{\nu\nu'}\,T^{\mu'\nu'}

    这是 `W_i = EPS_A T_i` 在辐射情形下的**真正对应物**。非辐射是一条腿：

        非辐射  W_\lambda=\sum_\mu\rm{EPS\_A}[\lambda,\mu]\,T_\mu,
                I=\sum_{\lambda=\pm1}|W_\lambda|^2
                  =\sum_{\mu\nu}T^*_\mu P^{\rm trans}_{\mu\nu}T_\nu

        辐射    I=\sum_{\lambda_\psi,\lambda_\gamma}|W_{\lambda_\psi\lambda_\gamma}|^2
                  =\sum T^{*\mu\nu} P^{\rm trans}_{\mu\mu'} g^{(\perp\perp)}_{\nu\nu'} T^{\mu'\nu'}

    也就是说：**$\psi$ 腿上是同一个 $P^{\rm trans}$，光子腿上多一个
    $g^{(\perp\perp)}$**。两个投影张成一张 $3\times4$ 的"可用极化面"，
    而不是一个 $3$ 维面 —— 这就是槽位从 3 变 4 的几何含义。

    实测与 `helicity_amplitudes` + `helicity_intensity` 的螺旋度路线
    逐位相同（rel 4e-16）。$T$ 可以是 `(N,4,4)` 或 `(N,K,4,4)`；
    后者返回 `(N,K)`。

    位垒/耦合 $g_k$ 由调用方先线性组合进 $T$ 里（本函数不碰耦合）。
    """
    T = xp.asarray(T, dtype=xp.complex128)
    squeeze = (T.ndim == 3)
    if squeeze:
        T = T[:, None, :, :]
    Ppsi = xp.asarray(psi_transverse_projector())          # (3,3)
    Pg = transverse_projector(psi, q)                      # (N,4,4)
    # 只取 mu 的 x,y,z（psi 静止，时间分量为 0）
    Ts = T[..., :3, :]                                     # (N,K,3,4)
    I = xp.real(xp.einsum("ekmn,mi,enj,ekij->ek",
                          xp.conj(Ts), Ppsi, Pg, Ts))
    return I[:, 0] if squeeze else I


# ------------------------------------------------------------ 独立振幅数
def radiative_rank(J):
    r"""$\psi\to\gamma f_J$ 的**独立**振幅数（文档 843 行的 1/2/3）。

        自旋 0 -> 1 ；自旋 1 -> 2 ；自旋 >1 -> 3

    这是文档用螺旋度形式证明的结论，本函数只是把它写成可断言的表 ——
    **不要**用 (l,s) 机械枚举（那会给 2/3/5/... 条线性相关的）。
    """
    J = int(J)
    if J == 0:
        return 1
    if J == 1:
        return 2
    return 3


def independent_count(J):
    """别名，便于测试里读得顺。"""
    return radiative_rank(J)
