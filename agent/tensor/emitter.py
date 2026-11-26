#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把一份链描述（TOML）编译成一个**自足**的预计算脚本。

产物目录（默认 spec 里的 `[chain].output`）：

    <out>/gen_tensor_<name>.py   生成的预计算脚本（jax 优先，无 tf-pwa）
    <out>/runtime.py             运行时副本（kernels/omega.py 原样拷贝）
    <out>/_backend.py            后端选择层（jax / numpy，原样拷贝）
    <out>/covariant.py           协变内核副本（kernel=covariant/helicity 时）
    <out>/chain_spec.toml        冻结的输入描述
    <out>/README.md              这次生成了什么、怎么跑

生成的脚本按 batch 做 `jit`（jax 后端；numpy 后端下 jit 是恒等装饰器），
用哪个后端由环境变量 `TENSOR_BACKEND` 决定（auto / jax / numpy，默认 auto）。

生成脚本做的事（与 method4_omega/gen_tensor.py 相同的产物约定）：

    Omega<suf>.npy   (N, nA, nb, nc) complex128
    K<suf>.npy       (n_ch, N)      float64
    M<suf>.npy       (n_ch, nA, nb) float64
    g<suf>.npy       (n_ch,)        float64   （默认全 1）
    norm<suf>.npy    (n_ch,)        float64

其中 suf 由 `[chain].suffix` 给出（f2 族为空串，f0 族为 "0"），
这样两族可以并存在同一个数据目录里，与 base_functions._assemble_omega_cache 一致。
"""
from __future__ import annotations

import os
import shutil
import textwrap

from . import basis as basismod
from . import spec as specmod

_HEADER = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""{title}

**本文件由 agent.tensor 从 TOML 自动生成，不要手改**；改参数请改
`{spec_name}` 后重跑 `python -m agent.tensor emit {spec_name}`。

链：{chain_one_line}
道：
{channel_lines}

产物（写进 --out，后缀 `{suffix}`）：

    Omega{suffix}.npy  (N, {nA}, {nb}, {nc})  complex128   与 (l,s) 无关的角向对象
    K{suffix}.npy      ({n_ch}, N)        float64      逐道节点标量 K_i(e)
    M{suffix}.npy      ({n_ch}, {nb}, {nc})    float64      常量 CG 矩阵
    g{suffix}.npy      ({n_ch},)          float64      逐道归一化常数（默认 1）
    norm{suffix}.npy   ({n_ch},)          float64      1/mean|W_i|

装配（与 tf-pwa 的 H.D 同构）：

    W_i[e, lam_A] = g_i * K_i(e) * sum_{{a,b}} M_i[lam_A, a, b] * Omega[e, lam_A, a, b]

`g_i` **默认为 1**：本生成器不假设每个道都有对应的协变张量表达式，
所以不做标定。若确实有参照 cache，可用 `--calib <phif2_kk.npy>` 做一次最小二乘标定。

用法：
    python {script_name} --momenta <Momentum_kk.npz> --n 20000 --out <dir>
    python {script_name} --momenta <Momentum_kk.npz> --out <dir> --calib <ref.npy>
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _backend as _B   # noqa: E402   （同目录的后端选择：jax 优先，回退 numpy）
import runtime as RT    # noqa: E402   （同目录的运行时副本，无 tf-pwa 依赖）

# 注意这里**不需要** xp：Omega/K 的计算全在 runtime 里（它自己取 xp），
# 本脚本只负责分批搬运与写盘，用的都是 host numpy。
jit = _B.jit
to_numpy = _B.to_numpy

# ------------------------------------------------------------------ 冻结的链描述
CHAIN = {chain!r}

# 道表：(名字, l, s)  —— (l,s) 来自 TOML 的显式 [[channel]] 或自动枚举
CHANNELS = {channels!r}
LS_LIST = [(l, s) for (_n, l, s) in CHANNELS]
NAMES = [_n for (_n, _l, _s) in CHANNELS]

# 输入
INPUT_KEYS = {keys!r}
INPUT_LAYOUT = {layout!r}

# 顶层节点的量子数（Omega 的轴由它决定）
TOP = CHAIN["top"]
_TOPNODE = CHAIN["nodes"][TOP]
_LAM_A = RT.LAM_SLOTS[_TOPNODE["J"]]
_LAM_B = RT.LAM_SLOTS[CHAIN["nodes"][_TOPNODE["daughters"][0]]["J"]]
_LAM_C = RT.LAM_SLOTS[CHAIN["nodes"][_TOPNODE["daughters"][1]]["J"]]
_JTOP = _TOPNODE["J"]
_JB = CHAIN["nodes"][_TOPNODE["daughters"][0]]["J"]
_JC = CHAIN["nodes"][_TOPNODE["daughters"][1]]["J"]


def cg_matrices():
    """逐道常量 CG 矩阵 M_i[lam_A, lam_b, lam_c]。"""
    return RT.cg_matrix(LS_LIST, _JTOP, _JB, _JC, _LAM_B, _LAM_C)


def omega(mom, covariant=True):
    return RT.omega_from_momenta(mom, CHAIN, covariant=covariant)


def node_factors(mom):
    return RT.node_factors(mom, CHAIN, LS_LIST)


# 分批 + jit：Omega 是 (N, nA, nb, nc) complex128，1.2M 事例一次算会占掉
# ~0.9 GB 显存；分批后显存只与 --batch 有关。numpy 后端下 jit 是恒等装饰器。
#
# `covariant` 必须声明为 static：jit 默认把 bool 当**追踪值**，函数体里的
# `if covariant:` 会直接抛 TracerBoolConversionError。
_OMEGA = jit(omega, static_argnames=("covariant",))
_NODE_FACTORS = jit(node_factors)


def assemble(M, Om, g, K):
    return RT.assemble(M, Om, g, K)


def _calibrate(M, Om, K, calib_path, n_ev):
    """可选：用参照的笛卡尔张量 cache 做一次最小二乘标定 g_i。

    参照 = EPS_A . T（路线 3 的 cache），EPS_A 是 psi(2S) 横向极化投影。
    只有当**每个道**都有对应的协变张量时才可用；默认不做这一步。
    """
    T = onp.asarray(onp.load(calib_path), dtype=onp.float64)
    if T.shape[0] != len(NAMES):
        raise SystemExit("--calib 的通道数 %d 与道表 %d 不一致"
                         % (T.shape[0], len(NAMES)))
    if T.shape[1] < n_ev:
        raise SystemExit("--calib 只有 %d 个事例，少于请求的 %d"
                         % (T.shape[1], n_ev))
    T = T[:, :n_ev]
    if T.shape[-1] < 3:
        # ⚠️ 交付的旧 cache 只有 (x,y)（CacheTensor.py:220 丢掉了 z）。
        # 补零后 EPS_A 的 lambda=0 行必然对不上，标定会失败——这里**直接报错**，
        # 而不是静默补零给出一个看着像样的错数。
        raise SystemExit(
            "--calib 只有 %d 个洛伦兹分量，缺 z；EPS_A 的 lambda=0 行无法复现。\\n"
            "请用 run/gen_tensor3.py --keep 3 重新生成 3 分量 cache。"
            % T.shape[-1])
    EPS_A = onp.array([[1 / onp.sqrt(2), -1j / onp.sqrt(2), 0],
                       [0, 0, 1],
                       [-1 / onp.sqrt(2), -1j / onp.sqrt(2), 0]], dtype=onp.complex128)
    W_ref = onp.einsum("lm,iem->iel", EPS_A, T[..., :3])       # (n_ch, N, nA)
    P = onp.einsum("iab,enab->ien", M, Om)
    g = onp.zeros(len(NAMES))
    for i in range(len(NAMES)):
        p, w, k = P[i], W_ref[i], K[i]
        g[i] = (onp.sum(onp.sum(onp.conj(p) * w, axis=-1) * k)
                / onp.sum(onp.sum(onp.abs(p) ** 2, axis=-1) * k ** 2)).real
    res = onp.abs(assemble(M, Om, g, K) - W_ref).max() / onp.abs(W_ref).max()
    return g, W_ref, res


def main():
    ap = argparse.ArgumentParser(description="自动生成的 Omega 预计算（{name}）")
    ap.add_argument("--momenta", "--npz", dest="momenta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="0 = 全部")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128,
                    help="逐批计算的批大小（控制显存占用）")
    ap.add_argument("--calib", default="",
                    help="可选：参照协变张量 cache（EPS_A.T），用来标定 g_i；"
                         "不给则 g_i = 1")
    ap.add_argument("--g-file", default="", help="读已有的 g.npy，跳过标定")
    ap.add_argument("--no-covariant", action="store_true",
                    help="关掉 Chung Eq.52 的协变项（只用于对照，不要用于生产）")
    ap.add_argument("--suffix", default={suffix!r}, help="产物文件名后缀")
    args = ap.parse_args()

    t0 = time.time()
    mom = RT.momenta_from_npz(args.momenta, INPUT_KEYS, args.start, args.n or None,
                              order=INPUT_LAYOUT)
    n = mom.shape[0]
    print("[%s] %d events from %s  backend=%s"
          % ({name!r}, n, args.momenta, _B.backend_name()))

    # 逐 batch 算 Omega / K 再拼回 host，避免把整份数据留在显存里。
    batch = args.batch
    Om = K = None
    for beg in range(0, n, batch):
        end = min(beg + batch, n)
        om_blk = to_numpy(_OMEGA(mom[beg:end], covariant=not args.no_covariant))
        k_blk = to_numpy(_NODE_FACTORS(mom[beg:end]))
        if Om is None:
            Om = onp.zeros((n,) + om_blk.shape[1:], dtype=om_blk.dtype)
            K = onp.zeros((k_blk.shape[0], n), dtype=k_blk.dtype)
        Om[beg:end] = om_blk
        K[:, beg:end] = k_blk
    M = cg_matrices()
    print("  Omega %s   K %s   M %s" % (Om.shape, K.shape, M.shape))

    if args.g_file and os.path.exists(args.g_file):
        g = onp.load(args.g_file)
        print("  g 读自 %s" % args.g_file)
    elif args.calib:
        g, W_ref, res = _calibrate(M, Om, K, args.calib, mom.shape[0])
        print("  g 标定自 %s  自检 max|dW|/max|W| = %.3e  %s"
              % (args.calib, res, "OK" if res < 1e-10 else "**MISMATCH**"))
    else:
        g = onp.ones(len(NAMES))
        print("  g 默认全 1（未提供 --calib）")

    W = assemble(M, Om, g, K)
    norm = 1.0 / onp.sqrt((onp.abs(W) ** 2).sum(-1)).mean(axis=1)

    os.makedirs(args.out, exist_ok=True)
    suf = args.suffix
    for fn, arr in (("Omega%s.npy" % suf, Om), ("K%s.npy" % suf, K),
                    ("M%s.npy" % suf, M), ("g%s.npy" % suf, g),
                    ("norm%s.npy" % suf, norm)):
        onp.save(os.path.join(args.out, fn), arr)
    print("  saved -> %s  Omega/K/M/g/norm 后缀 %r  (%.1fs)"
          % (args.out, suf, time.time() - t0))


if __name__ == "__main__":
    main()
'''


def _is_radiative_spec(ch):
    """这份 spec 里是否有辐射道（链包上 `RADIATIVE = True`）。"""
    from . import chains as _chains
    rad = {c for c in _chains.list_chains() if _chains.is_radiative(c)}
    return any(_chains.find_channel(nm) in rad for (nm, _l, _s, _f) in ch)


def _refuse_radiative_one_axis(basis_name, ch):
    r"""辐射道**不能**出 `cartesian` cache —— 明确报错。

    辐射振幅是秩 2（$A=\psi_\mu e^*_\nu U^{\mu\nu}$），光子腿缩并后剩的是
    $(N,2_{\rm branch},4_\mu)$，**不是** 3 个空间分量。`_emit_covariant` 写死
    `[..., :3]`，会把它静默截成形状合法、数值错的缓存。

    辐射走**两条专用路径**（`_emit_radiative_covariant` /
    `_emit_radiative_helicity`），各有符合自己物理结构的形状：

    | 侧 | 形状 | dtype |
    |---|---|---|
    | 协变 | `(n_ch, N, 3, 3)` | float |
    | 级联 | `(n_ch, N, 2, 2)` | complex |

    判据是链包上的 `RADIATIVE = True`（`chains/radiative/__init__.py`），
    不是目录名 —— 以后再有辐射链不必改这里。
    """
    b = basismod.BASES.get(basis_name)
    if b is not None and b.tensor_rank == 2:
        return
    from . import chains as _chains
    rad = {c for c in _chains.list_chains() if _chains.is_radiative(c)}
    hits = [nm for (nm, _l, _s, _f) in ch
            if _chains.find_channel(nm) in rad]
    raise ValueError(
        "这份 spec 有 %d 条**辐射**道（%s），但 [[basis]] name=%r 是"
        "**一阶**表象（tensor_rank=%s）。\n"
        "  辐射振幅是秩 2（$A=\\psi_\\mu e^*_\\nu U^{\\mu\\nu}$），"
        "单个末轴装不下；\n"
        "  `_emit_covariant` 的 `[..., :3]` 会静默截断成形状合法、数值错的缓存。\n"
        "  请改用 rank-2 表象：\n"
        "    name=\"radiative_covariant\" kernel=\"covariant\""
        "        -> (n_ch, N, 3, 3) float\n"
        "    name=\"radiative_cascade\"   kernel=\"helicity_cascade\""
        " -> (n_ch, N, 2, 2) complex"
        % (len(hits), "、".join(hits[:6]) + ("…" if len(hits) > 6 else ""),
           basis_name, getattr(b, "tensor_rank", "?")))


def emit(spec, out_dir=None, runtime_src=None):
    """编译 spec -> 产物目录，按 `[[basis]]` 各出一份自足脚本。

    返回 dict：

        {"out_dir", "scripts": [ {"basis", "kernel", "script", "suffix"} ],
         "runtime", "channels", "script"}     # script = 第一份，兼容旧调用

    省略 `[[basis]]` 时只出 Omega 一份。
    """
    ch = specmod.resolve_channels(spec)
    _radiative = _is_radiative_spec(ch)
    chain = specmod.to_chain(spec)
    name = spec["name"]
    out_dir = out_dir or spec["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    suffix = spec["raw"].get("chain", {}).get("suffix", "")
    bases = spec["bases"] or [{"name": "omega", "kernel": "omega",
                               "files": [], "env": {}, "suffix_map": {}}]

    # 运行时副本：产出目录自足，不依赖 agent.tensor
    kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
    rt_dst = os.path.join(out_dir, "runtime.py")
    rt_src = runtime_src or os.path.join(kdir, "omega.py")
    shutil.copyfile(rt_src, rt_dst)

    # 后端选择层：产物脚本 import 它来决定用 jax 还是 numpy。
    shutil.copyfile(os.path.join(kdir, "_backend.py"),
                    os.path.join(out_dir, "_backend.py"))

    # 冻结描述
    if spec.get("_spec_path"):
        shutil.copyfile(spec["_spec_path"],
                        os.path.join(out_dir, "chain_spec.toml"))

    scripts = []
    for b in bases:
        kern = b.get("kernel", b["name"])
        # `check` 会校验 basis.name，`emit` 也必须校验，否则名字写错时
        # 产物里的 README 会记下一个不存在的表象名，而拟合侧按
        # TENSOR_BASIS 去取时才发现 —— 那时已经在远程跑了一半。
        # 辐射 spec 只许 rank-2 表象 —— 一阶表象的单个末轴装不下 U^{mu nu}，
        # `_emit_covariant` 的 `[..., :3]` 会静默截断成数值错的缓存。
        # 放在 basis 名校验之后、写脚本之前。
        if _radiative:
            _refuse_radiative_one_axis(b["name"], ch)
        try:
            basismod.get(b["name"])
        except KeyError as e:
            raise ValueError(
                "[[basis]] name=%r 不是已知表象：%s\n"
                "（注意 name 与 kernel 是两件事：name 是拟合侧的表象名，"
                "kernel 是生成用哪个内核；如 cartesian 配 kernel=\"covariant\"）"
                % (b["name"], e))
        if _radiative and kern in ("covariant", "helicity"):
            scripts.append(_emit_radiative_covariant(spec, ch, chain, name,
                                                     out_dir, suffix, b))
        elif _radiative and kern == "helicity_cascade":
            scripts.append(_emit_radiative_cascade(spec, ch, chain, name,
                                                  out_dir, suffix, b))
        elif kern == "omega":
            scripts.append(_emit_omega(spec, ch, chain, name, out_dir,
                                       suffix, b))
        elif kern == "helicity_cascade":
            scripts.append(_emit_helicity_cascade(spec, ch, chain, name,
                                                  out_dir, suffix, b))
        elif kern in ("covariant", "helicity"):
            scripts.append(_emit_covariant(spec, ch, chain, name, out_dir,
                                           suffix, b))
        else:
            raise ValueError(
                "未知 kernel %r（可用：omega / covariant / helicity / "
                "helicity_cascade）" % kern)

    readme = _readme(spec, ch, scripts, suffix)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme)

    # `fallback` = 在 `chains/` 里找不到、退回 `kernels/covariant.py` 的道名。
    # 非空说明这份 spec 点到了内核里那 7 条 legacy 道（正常），但若点到的名字
    # 两边都没有，`_extract_channel_body` 早就 FileNotFoundError 了。
    fallback = sorted({nm for e in scripts for nm in e.get("fallback") or []})
    from_chain = {}
    for e in scripts:
        from_chain.update(e.get("from_chain") or {})
    return {"out_dir": out_dir, "scripts": scripts, "runtime": rt_dst,
            "channels": ch, "script": scripts[0]["script"],
            "fallback": fallback, "from_chain": from_chain}


#: 辐射**协变**产物模板：$(n_ch,N,3,3)$ float。
_RAD_COV_HEADER = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""{title}

**本文件由 agent.tensor 从 TOML 自动生成，不要手改**；改参数请改
`{spec_name}` 后重跑 `python -m agent.tensor emit {spec_name}`。

链：{chain_one_line}
道（{n_ch} 条）：
{channel_lines}

产物（写进 --out）：

    {out_name}   (n_ch, N, 3, 3) float64

    U_k^{{mu nu}}，mu,nu in {{x,y,z}}（**空间分量**，不含时间）

⚠️ 为什么 3x3 够：eps_A（psi 侧）与 photon_pol（光子侧）的时间分量恒为 0，
所以 mu=3 / nu=3 的槽**永远不进强度**。实测 3x3 与 4x4 强度逐位相同（rel 0.0）。

⚠️ 强度算法（两个指标都是**自由**的，不能求和）：

    I(e, l_psi) = sum_{{l_gamma}} | sum_k g_k eps_A[l_psi,mu]
                                  U_k[mu,nu] photon_pol[e,l_gamma,nu] |^2

即：两侧各缩并一个指标、再对 lambda_gamma **非相干**求和。
对 mu 或 nu 直接求和是错的（会把 psi 的分量当成观测量）。
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
import time

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _backend as _B      # noqa: E402
import covariant as CV     # noqa: E402
import radiative as RAD    # noqa: E402
from covariant import (    # noqa: E402,F401
    B1, B2, B3, B4, B5, B6, Gt_con, Gt_cov, P2, P3, P4, Qabc, T1_cov, T2_cov,
    S_rr, T2_f2s, T2_f2s_one, T2_from_pair, T2_rr, T2_ss, T3_cov, T4_cov, dot, invm,
    leci_four, metric,
    omega_mu, t_l,
    _einsum, _leci_con, _metric_axis, _raise_last, _s1_vector, contract_T2_s1,
    s1_from_T2,
)

xp = _B.xp
jit = _B.jit
to_numpy = _B.to_numpy

CHAIN = {chain!r}
CHANNELS = {channels!r}
NAMES = [_n for (_n, _l, _s) in CHANNELS]
CHANNEL_TREES = {channel_trees!r}

INPUT_KEYS = {keys!r}
INPUT_LAYOUT = {layout!r}
PSI_MASS = {psi_mass!r}
OUT_NAME = {out_name!r}

#: 道名 -> 该道用 `U_fJ_set` 的**第几个**张量（None = 独立的 `U_f0`）。
TENSOR_INDEX = {tensor_index!r}
_TENSOR_INDEX = {{k: v for k, v in TENSOR_INDEX.items() if v is not None}}

{channel_imports}


def _assemble_funcs():
    return {{nm: globals()[nm] for nm in NAMES}}


_FUNCS = _assemble_funcs()


def _psi(mom, n):
    return onp.broadcast_to(onp.array([0.0, 0.0, 0.0, PSI_MASS]), (n, 4))


_SIG = inspect.signature
_LEGACY_SIG = ("phi", "f2", "Kp", "Km", "Pip", "Pim")


def _node_mom(mom, name, pos, chan):
    if name in pos:
        return mom[:, pos[name]]
    tree = CHANNEL_TREES.get(chan) or {{}}
    daughters = tree.get(name)
    if daughters is None:
        node = CHAIN["nodes"].get(name) or {{}}
        daughters = node.get("daughters")
    if not daughters:
        raise KeyError("道 %s 的参数 %r 既不是末态 %s，也不在 tree / 粒子表里"
                       % (chan, name, list(pos)))
    total = None
    for d in daughters:
        part = _node_mom(mom, d, pos, chan)
        total = part if total is None else total + part
    return total


def _legacy_mom(mom, name, pos):
    if name in pos:
        return mom[:, pos[name]]
    if name == "phi":
        return mom[:, pos["Kp"]] + mom[:, pos["Km"]]
    if name == "f2":
        return mom[:, pos["Pip"]] + mom[:, pos["Pim"]]
    raise KeyError("历史签名里没有 %r" % name)


def _radiative_UV(nm, args, psi, q):
    """把一个辐射道算成**协变张量** $U^{{\\\\mu\\\\nu}}$ $3\\\\times3$。

    辐射道函数（`chains/radiative/*.py`）返回的是 `(N,2,4)` ——
    光子腿已经缩并掉了。那是 cache 层的形式，**不是**协变张量。
    所以这里绕过道函数，直接调 `RAD.U_f0` / `RAD.U_fJ_set`：

        u_gf0   -> RAD.U_f0(psi, q, f)               (N,4,4)
        u_gf2_i -> RAD.U_fJ_set(psi, q, f, 2, ...)   (N,3,4,4)
    """
    raise NotImplementedError


def raw_tensors(mom):
    """逐道算**协变张量** $U_k^{{\\\\mu\\\\nu}}$，返回 `{{道名: (N,3,3)}}`。

    ⚠️ 不走道函数：它返回 `(N,2,4)`（光子腿已缩并），那是 cache 层形式。
    cache 要的是张量本身，所以这里直接调 `RAD.U_f0` / `RAD.U_fJ_set`，
    再取空间分量。
    """
    n = mom.shape[0]
    psi = _psi(mom, n)
    pos = {{k: i for i, k in enumerate(INPUT_KEYS)}}
    out = {{}}
    for nm in NAMES:
        # 从该道的 tree 定出"另一个子粒子"（非光子那个）—— 不硬编码 f0/f2，
        # 以后加 f_1/f_3 也不用改这里。
        tree = CHANNEL_TREES.get(nm) or {{}}
        daughters = tree.get(CHAIN["top"]) or \
            CHAIN["nodes"][CHAIN["top"]]["daughters"]
        other = [d for d in daughters if d != "gamma"][0]
        f_mom = _node_mom(mom, other, pos, nm)       # 该共振的末态之和
        q_mom = psi - f_mom                          # 无质量光子
        P = _TENSOR_INDEX.get(nm)
        if P is None:
            U = RAD.U_f0(psi, q_mom, f_mom)          # (N,4,4) 唯一振幅
        else:
            kids = (tree.get(other) or
                    CHAIN["nodes"][other].get("daughters") or [])
            if len(kids) != 2:
                raise KeyError("道 %s 的节点 %s 需要两个子粒子，实际 %r"
                               % (nm, other, kids))
            a = _node_mom(mom, kids[0], pos, nm)
            b = _node_mom(mom, kids[1], pos, nm)
            U = RAD.U_fJ_set(psi, q_mom, f_mom,
                             int(CHAIN["nodes"][other]["J"]), a, b)[:, P]
        out[nm] = U[..., :3, :3]                     # 只留空间分量
    return out


_STORED = jit(raw_tensors)


def main():
    ap = argparse.ArgumentParser(description="自动生成的**辐射协变**预计算（{name}）")
    ap.add_argument("--momenta", "--npz", dest="momenta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="0 = 全部")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    t0 = time.time()
    mom = _momenta_from_npz(args.momenta, INPUT_KEYS, args.start,
                            args.n or None, order=INPUT_LAYOUT)
    n = mom.shape[0]
    print("[{name}] %d events from %s  backend=%s"
          % (n, args.momenta, _B.backend_name()))

    out = None
    for beg in range(0, n, args.batch):
        end = min(beg + args.batch, n)
        blk = _B.tree_to_numpy(_STORED(mom[beg:end]))
        arr = onp.stack([blk[nm] for nm in NAMES], axis=0)   # (n_ch,N,3,3)
        if out is None:
            out = onp.zeros(arr.shape[:1] + (n,) + arr.shape[2:], dtype=arr.dtype)
        out[:, beg:end] = arr
        if beg % (args.batch * 20) == 0 or end == n:
            print("  %7d/%d  %.1f ev/s  elapsed %.1fs"
                  % (end, n, end / max(time.time() - t0, 1e-9),
                     time.time() - t0), flush=True)

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, OUT_NAME)
    onp.save(dest, out)
    print("  saved %-22s %s %s" % (OUT_NAME, out.shape, out.dtype))
    print("done in %.1fs" % (time.time() - t0))


def _momenta_from_npz(path, keys, start=0, n=None, order="x,y,z,E"):
    """读 npz，保持 `(x,y,z,E)` 顺序（协变内核的原生约定）。"""
    d = onp.load(path)
    sl = slice(start, None if n is None else start + n)
    arrs = [onp.asarray(d[k][sl], dtype=onp.float64) for k in keys]
    mom = onp.stack(arrs, axis=1)
    declared = order.replace(" ", "").split(",")
    if declared != ["x", "y", "z", "E"]:
        raise SystemExit(
            "[input].layout = %r，但协变张量内核的原生约定是 'x,y,z,E'" % order)
    return mom


if __name__ == "__main__":
    main()
'''


#: 辐射**级联**产物模板：$(n_ch,N,2,2)$ complex。
_RAD_CASCADE_HEADER = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""{title}

**本文件由 agent.tensor 从 TOML 自动生成，不要手改**；改参数请改
`{spec_name}` 后重跑 `python -m agent.tensor emit {spec_name}`。

链：{chain_one_line}
道（{n_ch} 条，逐节点 (l,s) 已冻结）：
{channel_lines}

产物（写进 --out）：

    {out_name}   (n_ch, N, 2, 2) complex128

    W_k(e, lam_psi, lam_gamma)

强度 = 对**末两轴**非相干求和：

    I(e, l_psi) = sum_{{l_gamma}} | sum_k g_k W_k(e,l_psi,l_gamma) |^2

⚠️ 与非辐射 cache 的差别只有"多一个末轴"：那里是 (n_ch,N,3) 只留
lam_psi、把 lam_gamma 之类的内层螺旋度**缩并掉**；这里是 (n_ch,N,2,2)
把光子那个螺旋度**显式保留**下来 —— 因为光子未被观测，两支必须非相干求和。

⚠️ lam_gamma 轴只有 2 个槽（+1,-1），**没有 0**（光子无质量）。
lam_psi 轴的行序是 `LAM_SLOTS[1][::2]` = [-1,+1]。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _backend as _B          # noqa: E402
import runtime as RT           # noqa: E402
import helicity_cascade as HC  # noqa: E402

xp = _B.xp
jit = _B.jit
to_numpy = _B.to_numpy

CHAIN = {chain!r}
CASCADE_CHANNELS = {cascade_channels!r}
NAMES = [_c["name"] for _c in CASCADE_CHANNELS]
OUT_NAME = {out_name!r}

INPUT_KEYS = {keys!r}
INPUT_LAYOUT = {layout!r}


def _momenta_from_npz(path, keys, start=0, n=None, order="x,y,z,E"):
    """读 npz 并转成级联内核的 (E,x,y,z) 布局。"""
    d = onp.load(path)
    sl = slice(start, None if n is None else start + n)
    arrs = [onp.asarray(d[k][sl], dtype=onp.float64) for k in keys]
    mom = onp.stack(arrs, axis=1)
    declared = order.replace(" ", "").split(",")
    perm = [declared.index(c) for c in ("E", "x", "y", "z")]
    return _B.to_device(mom[..., perm])


def _squeeze_other(chain, ls_list):
    """返回 `(other, gamma, gamma_first)`：不进 λ_gamma 的那个子粒子、光子、光子是否是第一个子粒子。

    辐射链的顶层是 `psi -> gamma + f_J`（或 `f_J + gamma`）：光子保留 λ，f_J 只留一个
    合振幅（对它的 λ 求和）。`node_amplitude` 的轴序是 (λ_top, λ_d0, λ_d1)，
    所以缩并哪一轴取决于光子排第几 —— 由 `gamma_first` 决定。
    """
    ds = chain["nodes"][chain["top"]]["daughters"]
    massless = [d for d in ds if _is_massless(chain["nodes"][d])]
    if len(massless) != 1:
        raise SystemExit("辐射链的顶层必须恰好一个无质量子粒子（光子），"
                         "实际 %r" % (ds,))
    gamma = massless[0]
    other = ds[1] if ds[0] == gamma else ds[0]
    return other, gamma, ds[0] == gamma


def _is_massless(node):
    return abs(float(node.get("mass", 1.0))) <= 1e-6


def cascades(mom):
    """逐道算 `W_i(e, lam_psi, lam_gamma)`，返回 `{{道名: (N,2,2)}}`。

    与非辐射的 `chain_amplitude` 的差别：这里**不做**顶层缩并，
    只把光子之外那一支（f_J）缩掉，于是 λ_gamma 留在末轴。
    """
    out = {{}}
    for _c in CASCADE_CHANNELS:
        _ch = HC.with_tree(CHAIN, _c["tree"] or {{}})
        _ang = HC.node_angles(mom, _ch)
        # 顶层：保留 (lam_psi, lam_gamma, lam_f)
        at = HC.node_amplitude(mom, _ch, _ch["top"], [_c["ls"][_ch["top"]][0]],
                               ang=_ang)
        other, _gamma, gamma_first = _squeeze_other(_ch, _c["ls"])
        # f_J 自己的振幅：它的 (l,s) 必须在 ls 表里。以前缺省 [[0, 0]]，
        # 对 J>=1 的 f_J 那个 CG 恒为 0，整条道静默变成 0 —— 现在直接报错。
        ls_other = _c["ls"].get(other)
        if not ls_other:
            raise SystemExit("道 %s 缺少节点 %s 的 (l,s)" % (_c["name"], other))
        # 下面 `ao[:, :, 0, 0]` 只对 f_J 的子粒子都是 J=0 时成立
        for _d in _ch["nodes"][other].get("daughters", []):
            if int(_ch["nodes"][_d].get("J", 0)) != 0:
                raise SystemExit("辐射级联只支持 f_J -> 两个 J=0 末态；%s 的子粒子 %s 的 J=%s"
                                 % (other, _d, _ch["nodes"][_d].get("J")))
        ao = HC.node_amplitude(mom, _ch, other, ls_other, ang=_ang)
        # ao[e, lam_f, lam_k1, lam_k2] -> 对末态 λ 求和 -> (N, lam_f)
        #
        # ⚠️ `node_amplitude` 的**末轴是子粒子的 λ 槽**，不是 (l,s) 索引：
        #    `A = D_lambda(...)` 给 `(N, na, nb, nc)`，`(l,s)` 是经 `g` 缩并掉的。
        #    所以 `at` 的末轴 = f_J 的 `2J+1` 个 λ 槽，`ao` 的轴 1 也是同一组 λ 槽，
        #    这里的 einsum 是**对的**——它对 λ_f 求和。
        #    （曾误以为 `at` 末轴是道索引而"修"成 `at[...,0]*ao[:,lf0]`，
        #      那会只保留 λ_f=0、丢掉 ±1/±2，实测与正确值差 100%。）
        ao = ao[:, :, 0, 0]
        # at 的轴序是 (λ_psi, λ_d0, λ_d1)：光子在前时缩 λ_d1，在后时缩 λ_d0。
        # 以前写死前者；若 spec 写成 [f_J, gamma]，J>=1 会报形状错，J=0 则静默吞掉 λ_gamma 轴。
        if gamma_first:
            w = xp.einsum("eaij,ej->eai", at, ao)
        else:
            w = xp.einsum("eaji,ej->eai", at, ao)
        # lam_psi 轴取 ±1（去掉 0）；lam_gamma 本来就只有 2 个槽
        out[_c["name"]] = w[:, [0, 2]]
    return out


_CASCADES = jit(cascades)


def main():
    ap = argparse.ArgumentParser(description="自动生成的**辐射螺旋度级联**预计算（{name}）")
    ap.add_argument("--momenta", "--npz", dest="momenta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="0 = 全部")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    t0 = time.time()
    mom = _momenta_from_npz(args.momenta, INPUT_KEYS, args.start,
                            args.n or None, order=INPUT_LAYOUT)
    n = mom.shape[0]
    print("[{name}] %d events from %s  backend=%s"
          % (n, args.momenta, _B.backend_name()))

    out = None
    for beg in range(0, n, args.batch):
        end = min(beg + args.batch, n)
        blk = _B.tree_to_numpy(_CASCADES(mom[beg:end]))
        arr = onp.stack([blk[nm] for nm in NAMES], axis=0)   # (n_ch,N,2,2)
        if out is None:
            out = onp.zeros(arr.shape[:1] + (n,) + arr.shape[2:], dtype=arr.dtype)
        out[:, beg:end] = arr
        if beg % (args.batch * 20) == 0 or end == n:
            print("  %7d/%d  %.1f ev/s  elapsed %.1fs"
                  % (end, n, end / max(time.time() - t0, 1e-9),
                     time.time() - t0), flush=True)

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, OUT_NAME)
    onp.save(dest, out)
    print("  saved %-24s %s %s" % (OUT_NAME, out.shape, out.dtype))
    print("done in %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
'''


# --------------------------------------------------------- 辐射侧（两条专用）
def _emit_radiative_covariant(spec, ch, chain, name, out_dir, suffix, basis):
    r"""辐射链的**协变** cache：$(n_ch,N,3,3)$ float。

    存 $U_k^{\mu\nu}$ 的**空间分量**（$\mu,\nu\in\{x,y,z\}$）。

    ⚠️ 为什么 $3\times3$ 够：$\varepsilon_A$（$\psi$ 侧）与
    `photon_pol`（光子侧）的时间分量都恒为 0，所以 $\mu=3$ 或 $\nu=3$ 的
    槽**永远不进强度**。实测 $3\times3$ 与 $4\times4$ 的强度逐位相同（rel 0.0）。

    ⚠️ 但它**不是**"求个模方就能用"：这颗张量还带两个**自由**洛伦兹指标，
    强度必须

        I(e,l_psi) = sum_{l_gamma} | sum_k g_k eps_A[l_psi,mu]
                                      U_k[mu,nu] photon_pol[e,l_gamma,nu] |^2

    即先两侧缩并、再对 $\lambda_\gamma$ 非相干求和。**对 $\mu,\nu$ 求和是错的**
    （会把 $\psi$ 的分量当成观测量）。

    为什么出纯实数：$U^{\mu\nu}$ 由实四动量构成，没有相位。
    这与级联侧的复数形成对照 —— 两侧的 dtype 本来就不该一致。
    """
    import re
    from . import chains as chainsmod

    chain_name = spec["raw"].get("chain", {}).get("chain_name") or spec["name"]
    psi_mass = float(spec["raw"].get("chain", {}).get("psi_mass", 3.686))

    bodies, missing, from_chain = [], [], {}
    all_ch = chainsmod.all_channels()
    for (nm, _l, _s, _f) in ch:
        body = None
        if chain_name in chainsmod.list_chains() and \
                nm in chainsmod.list_channels(chain_name):
            body = _extract_channel_body(chain_name, nm)
            from_chain[nm] = chain_name
        elif nm in all_ch:
            body = _extract_channel_body(all_ch[nm], nm)
            from_chain[nm] = all_ch[nm]
        if body is None:
            body = _extract_channel_body(None, nm)
            missing.append(nm)
        bodies.append(body)

    kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
    for fn_ in ("covariant.py", "radiative.py"):
        shutil.copyfile(os.path.join(kdir, fn_), os.path.join(out_dir, fn_))

    # suffix 必须带上：f0/f2 两份 spec 的 chain_name 都是 "radiative"，
    # 不带 suffix 会写到同一个文件、互相覆盖。
    out_name = "%s%s_rad_cov.npy" % (chain_name or name, suffix)
    script_name = "gen_tensor_%s_covariant.py" % name
    top = chain["nodes"][chain["top"]]
    chain_one_line = "%s (J=%d) -> %s + %s" % (
        chain["top"], top["J"], top["daughters"][0], top["daughters"][1])
    channel_lines = "\n".join(
        "    %-18s (l,s)=(%d,%d)" % (n, l, s) for (n, l, s, _f) in ch)

    # 道名 -> U_fJ_set 的张量下标。`[[channel]].tensor` 显式给出优先；
    # 否则从名字尾部数字解析（`u_gf2_1` -> 0）；没有数字的就是 U_f0（None）。
    _raw_ch = {c.get("name"): c for c in (spec["raw"].get("channel") or [])}
    tensor_index = {}
    for (nm, _l, _s, _f) in ch:
        explicit = (_raw_ch.get(nm) or {}).get("tensor")
        if explicit is not None:
            tensor_index[nm] = int(explicit)
            continue
        m = re.search(r"_gf2_(\d+)$", nm)
        tensor_index[nm] = (int(m.group(1)) - 1) if m else None

    body = _RAD_COV_HEADER.format(
        title="%s —— 自动生成的**辐射协变**预计算" % name,
        spec_name="chain_spec.toml", chain_one_line=chain_one_line,
        channel_lines=channel_lines, n_ch=len(ch), out_name=out_name,
        name=name, chain=chain, tensor_index=tensor_index,
        channels=[(n, l, s) for (n, l, s, _f) in ch],
        channel_trees={n: t for (n, _l, _s, t) in ch},
        channel_imports="\n\n".join(bodies),
        keys=spec["input_keys"], layout=spec["input_layout"],
        psi_mass=psi_mass)

    script_path = os.path.join(out_dir, script_name)
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(body)
    return {"basis": basis["name"], "kernel": "covariant", "script": script_path,
            "suffix": suffix, "env": dict(basis.get("env") or {}),
            "from_chain_dir": chain_name, "from_chain": from_chain,
            "fallback": missing, "radiative": "covariant"}


def _emit_radiative_cascade(spec, ch, chain, name, out_dir, suffix, basis):
    r"""辐射链的**级联** cache：$(n_ch,N,2,2)$ complex。

    存逐道的

        W_k(e,\lambda_\psi,\lambda_\gamma)

    —— 与协变侧**同构**（都走螺度），只是一个从 $(l,s)$ 逐节点算、
    一个从 $U^{\mu\nu}$ 缩并算。

    ⚠️ 与 `_emit_helicity_cascade` 的关键差别：那里 `chain_amplitude` 会把
    顶层 $\lambda_A$ 留下、把内层 $\lambda$ **全部缩并掉**。辐射链要的是
    **保留光子的 $\lambda_\gamma$**，所以这里直接调 `node_amplitude`
    停在顶层节点，只把 $f_J$ 那一段缩掉：

        W_k[l_\psi, l_\gamma]
          = sum_{l_f} A^{(top)}_k[l_\psi, l_\gamma, l_f] * A^{(f)}[l_f]

    这与 `test_radiative_a1.py::_sides` 的构造逐位一致 —— 那边已经用它
    验过 A1（10 个 3-子集残差 ~1e-16）。
    """
    from . import chains as chainsmod

    chain_name = spec["raw"].get("chain", {}).get("chain_name") or spec["name"]
    kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
    for src in ("helicity_cascade.py", "omega.py", "_backend.py"):
        shutil.copyfile(os.path.join(kdir, src), os.path.join(out_dir, src))

    cascade_channels = specmod.cascade_channels(spec)
    # 只保留顶层那层 (l,s)：辐射的 5 条 LS 道是**过完备**的（秩 3），
    # 逐节点内层 (l,s) 由 `spec` 的 ls 显式给出或按宇称枚举。
    ch_tbl = [(c["name"], c["l"], c["s"], c["family"]) for c in cascade_channels]

    out_name = "%s%s_rad_hel.npy" % (chain_name or name, suffix)
    script_name = "gen_tensor_%s_radiative_cascade.py" % name
    top = chain["nodes"][chain["top"]]
    chain_one_line = "%s (J=%d) -> %s + %s" % (
        chain["top"], top["J"], top["daughters"][0], top["daughters"][1])
    channel_lines = "\n".join(
        "    %-18s (l,s)=(%d,%d)  逐节点 %s" % (
            c["name"], c["l"], c["s"],
            " ".join("%s%s" % (k, v) for k, v in c["ls"].items()))
        for c in cascade_channels)

    body = _RAD_CASCADE_HEADER.format(
        title="%s —— 自动生成的**辐射螺旋度级联**预计算" % name,
        spec_name="chain_spec.toml", chain_one_line=chain_one_line,
        channel_lines=channel_lines, n_ch=len(cascade_channels),
        out_name=out_name, name=name, chain=chain,
        cascade_channels=cascade_channels,
        keys=spec["input_keys"], layout=spec["input_layout"])

    script_path = os.path.join(out_dir, script_name)
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(body)
    return {"basis": basis["name"], "kernel": "helicity_cascade",
            "script": script_path, "suffix": suffix,
            "env": dict(basis.get("env") or {}), "from_chain_dir": None,
            "from_chain": {}, "fallback": [], "radiative": "cascade"}


# --------------------------------------------------------------- Omega 侧
def _emit_omega(spec, ch, chain, name, out_dir, suffix, basis):
    """把 spec 编译成 method4_omega 约定的 Omega 预计算脚本。"""
    top = chain["nodes"][chain["top"]]
    jb = chain["nodes"][top["daughters"][0]]["J"]
    jc = chain["nodes"][top["daughters"][1]]["J"]
    nA, nb, nc = 2 * top["J"] + 1, 2 * jb + 1, 2 * jc + 1
    n_ch = len(ch)

    script_name = "gen_tensor_%s.py" % name
    channel_lines = "\n".join(
        "    %-18s (l,s)=(%d,%d)" % (n, l, s) for (n, l, s, _f) in ch)
    chain_one_line = "%s (J=%d) -> %s + %s" % (
        chain["top"], top["J"], top["daughters"][0], top["daughters"][1])

    body = _HEADER.format(
        title="%s —— 自动生成的 Omega 预计算" % name,
        spec_name="chain_spec.toml",
        chain_one_line=chain_one_line,
        channel_lines=channel_lines,
        suffix=suffix,
        nA=nA, nb=nb, nc=nc,
        n_ch=n_ch,
        script_name=script_name,
        name=name,
        chain=chain,
        channels=[(n, l, s) for (n, l, s, _f) in ch],
        keys=spec["input_keys"],
        layout=spec["input_layout"],
    )

    script_path = os.path.join(out_dir, script_name)
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(body)
    return {"basis": basis["name"], "kernel": "omega", "script": script_path,
            "suffix": suffix, "env": dict(basis.get("env") or {})}


# ----------------------------------------------------------- 手写公式侧（协变/螺度/开放自旋）
_COV_HEADER = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""{title}

**本文件由 agent.tensor 从 TOML 自动生成，不要手改**；改参数请改
`{spec_name}` 后重跑 `python -m agent.tensor emit {spec_name}`。

链：{chain_one_line}
道（{n_ch} 条）：
{channel_lines}

产物（写进 --out）：

    {out_names}

`kernel = "{kernel}"`：{kernel_doc}
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _backend as _B     # noqa: E402  后端选择（jax 优先，无 jax 回退 numpy）
{kernel_imports}

xp = _B.xp
jit = _B.jit
to_numpy = _B.to_numpy

CHAIN = {chain!r}
TOP = CHAIN["top"]
CHANNELS = {channels!r}
NAMES = [_n for (_n, _l, _s) in CHANNELS]
LS_LIST = [(l, s) for (_n, l, s) in CHANNELS]
# 道名 -> 该道的 tree；把道函数的参数名解析成四动量时用
CHANNEL_TREES = {channel_trees!r}
# 道名 -> 冻结的可选关键字参数（由链元数据从 spec 推导）
CHANNEL_KWARGS = {channel_kwargs!r}

INPUT_KEYS = {keys!r}
INPUT_LAYOUT = {layout!r}
TARGET_LAYOUT = {target_layout!r}
TOP_MASS = {top_mass!r}
# "static"：顶层母粒子静止系固定质量；"event"：逐事例末态四动量之和
# （spec `[chain].top_from` / `[chain].psi_from`）。
TOP_FROM = {top_from!r}
OUT_NAME = {out_name!r}
SPIN_METADATA = {spin_metadata!r}

# 道名 -> 该道的公式函数；生成时从 chain.<name>/<channel>.py 组装
# （本脚本是组装后的自足产物，运行时不需要框架包）。
{channel_imports}


def _assemble_funcs():
    """把内联进来的道函数收成 {{道名: callable}}。"""
    return {{nm: globals()[nm] for nm in NAMES}}


_FUNCS = _assemble_funcs()


def _top_mom(mom, n):
    """顶层母粒子四动量（布局为 TARGET_LAYOUT）：静态质量或逐事例 Σp。"""
    if TOP_FROM == "event":
        return mom.sum(axis=1)
    vec = [0.0, 0.0, 0.0, 0.0]
    vec[TARGET_LAYOUT.split(",").index("E")] = TOP_MASS
    return onp.broadcast_to(onp.array(vec, dtype=onp.float64), (n, 4))


_SIG = inspect.signature

# 4 体道函数的**统一历史签名**（`phif0`/`phif2` 两族的 7 条道都照抄它）。
# 其中 `f2` 这个名字在 `phif0` 链里其实指 `f0` 节点 —— 签名是为统一而写的，
# 不代表拓扑。所以按名字解析失败时，回退到这个固定绑定。
_LEGACY_SIG = ("phi", "f2", "Kp", "Km", "Pip", "Pim")


def _node_mom(mom, name, pos, chan):
    """把一个参数名解析成 (N,4) 四动量。

    末态直接取；中间节点 = 它的叶子之和（递归）。

    节点拓扑有两个来源，**合并**使用：
      * `CHANNEL_TREES[chan]` —— 该道自己的 tree（三体置换族靠它区分
        哪一对配成共振，如 `rhopi5` 的 `_12`/`_13`/`_23`）；
      * `CHAIN["nodes"]` —— 链的粒子表（4 体 / 5 体 spec 的 tree 可为空，
        靠 `[particles]` 里的 `daughters` 递归求和）。
    """
    if name in pos:
        return mom[:, pos[name]]
    tree = CHANNEL_TREES.get(chan) or {{}}
    daughters = tree.get(name)
    if daughters is None:
        node = CHAIN["nodes"].get(name) or {{}}
        daughters = node.get("daughters")
    if not daughters:
        raise KeyError("道 %s 的参数 %r 既不是末态 %s，也不在 tree / 粒子表里"
                       % (chan, name, list(pos)))
    total = None
    for d in daughters:
        part = _node_mom(mom, d, pos, chan)
        total = part if total is None else total + part
    return total


def _legacy_mom(mom, name, pos):
    """历史 4 体签名的固定绑定：`phi = Kp+Km`、`f2 = Pip+Pim`。"""
    if name in pos:
        return mom[:, pos[name]]
    if name == "phi":
        return mom[:, pos["Kp"]] + mom[:, pos["Km"]]
    if name == "f2":
        return mom[:, pos["Pip"]] + mom[:, pos["Pim"]]
    raise KeyError("历史签名里没有 %r" % name)


def _is_top_param(pname, pos):
    """判断函数参数名是否指代顶层母粒子（兼容历史 J/psi 道里顶层叫 psi2s 而形参叫 psi）。"""
    if pname == TOP:
        return True
    return (pname == "psi" and TOP != "psi"
            and "psi" not in pos and "psi" not in CHAIN["nodes"])


def raw_tensors(mom):
    """逐道按函数形参名绑定四动量并调用道函数，返回 {{道名: array}}。"""
    n = mom.shape[0]
    top_p = _top_mom(mom, n)
    pos = {{k: i for i, k in enumerate(INPUT_KEYS)}}
    out = {{}}
    for nm in NAMES:
        fn = _FUNCS[nm]
        params = list(_SIG(fn).parameters.values())
        req = [p.name for p in params
               if p.default is inspect.Parameter.empty
               and p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                              inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        try:
            args = tuple(top_p if _is_top_param(p, pos)
                         else _node_mom(mom, p, pos, nm) for p in req)
        except KeyError:
            non_top = tuple(p for p in req if not _is_top_param(p, pos))
            if non_top != _LEGACY_SIG:
                raise
            args = tuple(top_p if _is_top_param(p, pos)
                         else _legacy_mom(mom, p, pos) for p in req)
        kw_src = CHANNEL_KWARGS.get(nm) or {{}}
        kw = {{k: v for k, v in kw_src.items() if k in _SIG(fn).parameters}}
        out[nm] = fn(*args, **kw)
    return out


def stored(mom):
    """按 kernel / 链输出模式把原始张量变成要存盘的对象。"""
    raw = raw_tensors(mom)
    {store_body}


# 每个 batch 走一次 jit；numpy 后端下 `jit` 是恒等装饰器，行为不变。
_STORED = jit(stored)


def main():
    ap = argparse.ArgumentParser(description="自动生成的手写振幅预计算（{name}）")
    ap.add_argument("--momenta", "--npz", dest="momenta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="0 = 全部")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    t0 = time.time()
    mom = _momenta_from_npz(args.momenta, INPUT_KEYS, args.start,
                            args.n or None, order=INPUT_LAYOUT)
    n = mom.shape[0]
    print("[{name}] %d events from %s  backend=%s"
          % (n, args.momenta, _B.backend_name()))

    out = None
    for beg in range(0, n, args.batch):
        end = min(beg + args.batch, n)
        blk = _B.tree_to_numpy(_STORED(mom[beg:end]))
        arr = onp.stack([blk[nm] for nm in NAMES], axis=0)
        if out is None:
            out = onp.zeros(arr.shape[:1] + (n,) + arr.shape[2:], dtype=arr.dtype)
        out[:, beg:end] = arr
        if beg % (args.batch * 20) == 0 or end == n:
            print("  %7d/%d  %.1f ev/s  elapsed %.1fs"
                  % (end, n, end / max(time.time() - t0, 1e-9),
                     time.time() - t0), flush=True)

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, OUT_NAME)
    onp.save(dest, out)
    if SPIN_METADATA is not None:
        info = dict(SPIN_METADATA, channels=NAMES, shape=list(out.shape))
        with open(dest + ".json", "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2, ensure_ascii=False)
            fh.write("\\n")
    print("  saved %-22s %s %s" % (OUT_NAME, out.shape, out.dtype))
    print("done in %.1fs" % (time.time() - t0))


def _momenta_from_npz(path, keys, start=0, n=None, order="x,y,z,E"):
    """读 npz 并按需置换到 TARGET_LAYOUT（与输入布局一致时不做拷贝置换）。"""
    d = onp.load(path)
    sl = slice(start, None if n is None else start + n)
    arrs = [onp.asarray(d[k][sl], dtype=onp.float64) for k in keys]
    mom = onp.stack(arrs, axis=1)
    declared = order.replace(" ", "").split(",")
    target = TARGET_LAYOUT.replace(" ", "").split(",")
    if declared != target:
        perm = [declared.index(c) for c in target]
        mom = mom[..., perm]
    return mom


if __name__ == "__main__":
    main()
'''


def _emit_covariant(spec, ch, chain, name, out_dir, suffix, basis):
    """按 `chains/<chain>/<channel>.py` 组装手写振幅预计算脚本（按需拷贝与导入内核）。

    既支持传统的 J/psi 协变张量链（实 `(n_ch, N, 3)` 或经 `EPS_A` 旋转的复 `(n_ch, N, 3)`），
    也支持 B 介子等一般母粒子的开放外线自旋手写公式链（保留原始复形状及 `.npy.json` 元数据）。
    """
    import json

    from . import chains as chainsmod

    kernel = basis.get("kernel", basis["name"])
    raw_chain = spec["raw"].get("chain") or {}
    chain_name = raw_chain.get("chain_name") or spec["name"]

    # 1) 取道函数体 + AST 收集每个道实际用到的内核模块与符号（按需导入）
    bodies, missing, from_chain = [], [], {}
    stdlib_imports, stdlib_from = set(), {}
    kernel_mod_imports, kernel_from_imports = set(), {}
    all_ch = chainsmod.all_channels()
    for (nm, _l, _s, _f) in ch:
        src_chain = None
        if chain_name in chainsmod.list_chains() and \
                nm in chainsmod.list_channels(chain_name):
            src_chain = chain_name
        elif nm in all_ch:
            src_chain = all_ch[nm]
        info = _extract_channel_spec(src_chain, nm)
        if src_chain is not None:
            from_chain[nm] = src_chain
        else:
            missing.append(nm)
        bodies.append(info["body"])
        stdlib_imports.update(info["stdlib_imports"])
        for mod, pairs in info["stdlib_from"].items():
            stdlib_from.setdefault(mod, set()).update(pairs)
        kernel_mod_imports.update(info["kernel_mod_imports"])
        for mod, pairs in info["kernel_from_imports"].items():
            kernel_from_imports.setdefault(mod, set()).update(pairs)

    # 2) 读取链级元数据协议（校验同一脚本内各道布局与输出模式一致）
    used_chains = sorted(set(from_chain.values()))
    metas = [chainsmod.chain_meta(c) for c in used_chains] if used_chains else [chainsmod.chain_meta(None)]
    layouts = {m["layout"] for m in metas}
    output_modes = {m["output_mode"] for m in metas}
    if len(layouts) > 1 or len(output_modes) > 1:
        raise ValueError("同一手写脚本不能混装不同 layout/output_mode 的链：%s -> layouts=%s modes=%s"
                         % (used_chains, sorted(layouts), sorted(output_modes)))
    meta = metas[0]
    target_layout = meta["layout"]
    output_mode = meta["output_mode"]

    if kernel == "helicity" and output_mode != "lorentz_vector":
        raise ValueError('kernel="helicity" 仅适用于 lorentz_vector 链（EPS_A 投影），'
                         '当前链 %s 的 output_mode=%r 请改用 kernel="covariant"'
                         % (used_chains, output_mode))

    top_name = chain["top"]
    top_node = chain["nodes"][top_name]
    default_top_mass = float(top_node.get("mass", 3.686))
    top_mass = float(raw_chain.get("top_mass", raw_chain.get("psi_mass", default_top_mass)))
    default_top_from = "static" if output_mode == "lorentz_vector" else "event"
    top_from = str(raw_chain.get("top_from", raw_chain.get("psi_from", default_top_from)))
    if top_from not in ("static", "event"):
        raise ValueError('[chain] top_from/psi_from 只能是 "static" 或 "event"，收到 %r' % top_from)

    # 3) 按需拷贝内核模块 + 生成最小导入语句
    kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
    needed_kernels = set(kernel_from_imports) | {m for m, _a in kernel_mod_imports}
    for km in sorted(needed_kernels):
        if km in ("_backend", "omega"):
            continue  # emit() 已拷贝 _backend.py 与 omega.py -> runtime.py
        src_path = os.path.join(kdir, km + ".py")
        if os.path.exists(src_path):
            shutil.copyfile(src_path, os.path.join(out_dir, km + ".py"))

    kernel_imports = _format_on_demand_imports(
        stdlib_imports, stdlib_from, kernel_mod_imports, kernel_from_imports)
    channel_imports = "\n\n".join(bodies)

    # 4) 产物文件名、store 体与可选 .npy.json sidecar 元数据
    chain_name_out = raw_chain.get("chain_name") or name
    files = list(basis.get("files") or [])
    spin_meta = None
    if meta.get("spin_metadata") is not None:
        spin_meta = meta["spin_metadata"](spec, chain, ch)
    if kernel == "helicity":
        out_name = files[0] if files else "%s_hel.npy" % chain_name_out
        out_names = "%s   (n_ch, N, 3) complex128" % out_name
        kernel_doc = "预计算 W_i(e,lambda) = EPS_A . T_i，直接存螺旋度振幅"
        store_body = '''EPS_A = onp.array([[1/onp.sqrt(2), -1j/onp.sqrt(2), 0],
                       [0, 0, 1],
                       [-1/onp.sqrt(2), -1j/onp.sqrt(2), 0]], dtype=onp.complex128)
    return {nm: xp.einsum("lm,em->el", EPS_A, raw[nm][..., :3]) for nm in NAMES}'''
    elif output_mode == "raw":
        default_suf = meta.get("default_suffix") or "_paper.npy"
        out_name = files[0] if files else "%s%s" % (chain_name_out, default_suf)
        comp_desc = tuple(spin_meta["component_shape"]) if (spin_meta and "component_shape" in spin_meta) else ("...",)
        out_names = "%s   (n_ch, N, %s) complex128" % (out_name, ", ".join(str(x) for x in comp_desc))
        kernel_doc = "手写解析公式预计算（开放外线自旋轴，保留原始复数与形状）"
        store_body = '''return {nm: xp.asarray(raw[nm], dtype=xp.complex128)
            for nm in NAMES}'''
    else:
        out_name = files[0] if files else "%s_kk.npy" % chain_name_out
        out_names = "%s    (n_ch, N, 3) float64" % out_name
        kernel_doc = "预计算笛卡尔协变张量 T_i(e,mu)，mu = x,y,z"
        store_body = '''return {nm: xp.asarray(raw[nm], dtype=xp.float64)[..., :3]
            for nm in NAMES}'''

    if spin_meta is not None:
        sidecar = dict(spin_meta, channels=[n for (n, _l, _s, _f) in ch])
        with open(os.path.join(out_dir, out_name + ".json"), "w", encoding="utf-8") as fh:
            json.dump(sidecar, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    # 5) 逐道 tree 与可选关键字参数
    tree_map = {c["name"]: dict(c.get("tree") or {}) for c in (spec.get("channels") or [])}
    channel_trees = {n: tree_map.get(n, {}) for (n, _l, _s, _f) in ch}
    kw_fn = meta.get("kwargs_from_chain")
    channel_kwargs = {n: kw_fn(spec, chain, n) for (n, _l, _s, _f) in ch} if kw_fn else {}

    script_name = "gen_tensor_%s_%s.py" % (name, kernel)
    chain_one_line = "%s (J=%g) -> %s + %s" % (
        top_name, top_node["J"], top_node["daughters"][0], top_node["daughters"][1])
    channel_lines = "\n".join(
        "    %-18s (l,s)=(%g,%g)" % (n, l, s) for (n, l, s, _f) in ch)

    title_kind = ("螺度" if kernel == "helicity"
                  else ("开放自旋手写振幅" if output_mode == "raw" else "协变张量"))
    body = _COV_HEADER.format(
        title="%s —— 自动生成的%s预计算" % (name, title_kind),
        spec_name="chain_spec.toml", chain_one_line=chain_one_line,
        channel_lines=channel_lines, n_ch=len(ch), out_names=out_names,
        kernel=kernel, kernel_doc=kernel_doc, chain=chain,
        channels=[(n, l, s) for (n, l, s, _f) in ch],
        channel_trees=channel_trees,
        channel_kwargs=channel_kwargs,
        keys=spec["input_keys"], layout=spec["input_layout"],
        target_layout=target_layout,
        top_mass=top_mass, top_from=top_from, out_name=out_name,
        spin_metadata=spin_meta,
        kernel_imports=kernel_imports,
        channel_imports=channel_imports,
        store_body=store_body, name=name)

    script_path = os.path.join(out_dir, script_name)
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(body)
    return {"basis": basis["name"], "kernel": kernel, "script": script_path,
            "suffix": suffix, "env": dict(basis.get("env") or {}),
            "from_chain_dir": chain_name, "from_chain": from_chain,
            "fallback": missing, "out_name": out_name}


_CASCADE_HEADER = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""{title}

**本文件由 agent.tensor 从 TOML 自动生成，不要手改**；改参数请改
`{spec_name}` 后重跑 `python -m agent.tensor emit {spec_name}`。

链：{chain_one_line}
道（{n_ch} 条，逐节点 (l,s) 已冻结）：
{channel_lines}

产物（写进 --out）：

    {out_name}   {out_shape}

口径：

    A^(n)[lam_a, lam_b, lam_c] = D^{{J_a*}}_{{lam_a, lam_b-lam_c}}(alpha_n,beta_n,0)
        f^{{J_b}}_{{|lam_b|}}(gamma_b) f^{{J_c}}_{{|lam_c|}}(gamma_c)
        sum_{{(l,s)}} g_ls H^(n)_{{(ls)}}[lam_b,lam_c] q_n^l B_l(q_n)

    A_chain[lam_top] = sum_{{内线 lam}} prod_n A^(n)[lam_n, lam_d1, lam_d2]

末轴行序与 cache 的 `EPS_A` 行序 `(lam=+1, 0, -1)` **逐位一致**
（`LAM_SLOTS[J]` 是 `-J..J`，`D_lambda` 第 i 行配 `lam_a[i]`，合起来正好对上），
所以落盘**不需要翻轴**。

**与 `kernel="helicity"` 逐位同格式** —— 拟合侧 `_load_cached_tensor` 零改动。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _backend as _B          # noqa: E402  后端选择（jax 优先，回退 numpy）
import runtime as RT           # noqa: E402  同目录的 omega 运行时副本
import helicity_cascade as HC  # noqa: E402  同目录的级联内核副本

xp = _B.xp
jit = _B.jit
to_numpy = _B.to_numpy

CHAIN = {chain!r}
# 逐道：(名字, [(l,s), ...] 只给顶层), 逐节点 (l,s) 表, 镜像树覆盖
CASCADE_CHANNELS = {cascade_channels!r}
NAMES = [_c["name"] for _c in CASCADE_CHANNELS]
OUT_NAME = {out_name!r}
FORMALISM = {formalism!r}
ADD_COVARIANT_TERM = {add_covariant_term!r}
if FORMALISM == "jacob_wick":
    import helicity_spin as HS
    SPIN_METADATA = HS.metadata(CHAIN, add_covariant_term=ADD_COVARIANT_TERM)

INPUT_KEYS = {keys!r}
INPUT_LAYOUT = {layout!r}
# Chung PRD 57, 431 Eq.(64) 的 W^n（spec `[[basis]] wn = true`）。
# False 时与加这个开关之前的产物逐位相同。
WN = {wn!r}


def _momenta_from_npz(path, keys, start=0, n=None, order="x,y,z,E"):
    """读 npz 并转成 omega/级联内核的 (E,x,y,z) 布局。

    **级联内核走 `kernels/omega.py` 的约定**（`(E,x,y,z)`、度规
    `diag(1,-1,-1,-1)`），与协变内核的 `(x,y,z,E)` 相反 —— 这正是
    `_emit_covariant` 里那条"不做置换"注释的镜像。这里必须置换。
    """
    d = onp.load(path)
    sl = slice(start, None if n is None else start + n)
    arrs = [onp.asarray(d[k][sl], dtype=onp.float64) for k in keys]
    mom = onp.stack(arrs, axis=1)                       # (N, n_part, 4)
    declared = order.replace(" ", "").split(",")
    perm = [declared.index(c) for c in ("E", "x", "y", "z")]
    return _B.to_device(mom[..., perm])


def cascades(mom):
    """逐道计算复振幅；Jacob–Wick 保留母粒子及所有有自旋末态轴。"""
    out = {{}}
    for _c in CASCADE_CHANNELS:
        _ch = HC.with_tree(CHAIN, _c["tree"] or {{}})
        if FORMALISM == "jacob_wick":
            a = HC.chain_amplitude(mom, _ch, _c["ls"], formalism=FORMALISM,
                                   add_covariant_term=ADD_COVARIANT_TERM)
            out[_c["name"]] = a
            continue
        _ang = HC.node_angles(mom, _ch)
        # 内核末轴的行序**已经**是 cache 的 `EPS_A` 行序（`lam=+1, 0, -1`）：
        # `LAM_SLOTS[J]` 是 `-J..J`，而 `D_lambda(ang, J, lam_a, ...)` 的第 i 行
        # 配 `lam_a[i]`，两者合起来正好给出 EPS_A 的行序 —— **不要翻轴**。
        # 实测 13 条道（phif2 5 条 + b1 8 条）逐行 rel < 1e-13。
        out[_c["name"]] = HC.chain_amplitude(mom, _ch, _c["ls"], ang=_ang, wn=WN)
    return out


_CASCADES = jit(cascades)


def main():
    ap = argparse.ArgumentParser(description="自动生成的螺旋度级联预计算（{name}）")
    ap.add_argument("--momenta", "--npz", dest="momenta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="0 = 全部")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    t0 = time.time()
    mom = _momenta_from_npz(args.momenta, INPUT_KEYS, args.start,
                            args.n or None, order=INPUT_LAYOUT)
    n = mom.shape[0]
    print("[{name}] %d events from %s  backend=%s"
          % (n, args.momenta, _B.backend_name()))

    out = None
    for beg in range(0, n, args.batch):
        end = min(beg + args.batch, n)
        blk = _B.tree_to_numpy(_CASCADES(mom[beg:end]))
        arr = onp.stack([blk[nm] for nm in NAMES], axis=0)
        if out is None:
            out = onp.zeros(arr.shape[:1] + (n,) + arr.shape[2:],
                            dtype=arr.dtype)
        out[:, beg:end] = arr
        if beg % (args.batch * 20) == 0 or end == n:
            print("  %7d/%d  %.1f ev/s  elapsed %.1fs"
                  % (end, n, end / max(time.time() - t0, 1e-9),
                     time.time() - t0), flush=True)

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, OUT_NAME)
    onp.save(dest, out)
    if FORMALISM == "jacob_wick":
        import json
        info = dict(SPIN_METADATA, channels=NAMES)
        with open(dest + ".json", "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2)
            fh.write("\\n")
    print("  saved %-22s %s %s" % (OUT_NAME, out.shape, out.dtype))
    print("done in %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
'''


def _emit_helicity_cascade(spec, ch, chain, name, out_dir, suffix, basis):
    """编译成螺旋度级联预计算脚本（`kernel = "helicity_cascade"`）。

    与 `_emit_covariant` 的差别：**不内联手写道函数**，而是把
    `kernels/helicity_cascade.py` 原样拷进产物目录，逐节点 (l,s) 从
    `spec.cascade_channels` 冻结进脚本。产物自足（只依赖 `_backend` /
    `runtime` / `helicity_cascade` 三份同目录副本）。
    """
    kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
    for src, dst in (("helicity_cascade.py", "helicity_cascade.py"),
                     ("omega.py", "runtime.py"),
                     ("_backend.py", "_backend.py")):
        shutil.copyfile(os.path.join(kdir, src), os.path.join(out_dir, dst))
    formalism = basis.get("formalism", "chung")
    if formalism == "jacob_wick":
        for src in ("spin.py", "helicity_spin.py"):
            shutil.copyfile(os.path.join(kdir, src), os.path.join(out_dir, src))

    cascade_channels = specmod.cascade_channels(spec)
    # 逐道 (l,s) 的顶层那一组，用于产物头部/README 的道表
    ch_tbl = [(c["name"], c["l"], c["s"], c["family"]) for c in cascade_channels]

    chain_name_out = spec["raw"].get("chain", {}).get("chain_name") or name
    # 默认落 `_hel.npy` —— 这就是 §4.5 的承诺：**与 helicity cache 逐位同格式**，
    # 生产里直接顶替它，拟合侧 `_load_cached_tensor` 零改动。一份 spec 同时出
    # helicity 与 helicity_cascade 时（只为了验收对拍）会撞名，用
    # `[[basis]] files = ["<名字>.npy"]` 显式区分。
    files = list(basis.get("files") or [])
    if formalism == "jacob_wick":
        multiple = [c["name"] for c in cascade_channels
                    if any(len(ls) > 1 for ls in c["ls"].values())]
        if multiple:
            raise ValueError("jacob_wick cache needs one LS pair per vertex per wave; "
                             "expand explicit channels for %s" % multiple)
    out_name = files[0] if files else "%s_%s.npy" % (
        chain_name_out, "spin" if formalism == "jacob_wick" else "hel")
    if formalism == "jacob_wick":
        import json
        from .kernels.helicity_spin import metadata
        info = dict(metadata(chain, add_covariant_term=basis.get("add_covariant_term", False)),
                    channels=[c["name"] for c in cascade_channels])
        with open(os.path.join(out_dir, out_name + ".json"), "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2)
            fh.write("\n")

    top = chain["nodes"][chain["top"]]
    chain_one_line = "%s (J=%g) -> %s + %s" % (
        chain["top"], top["J"], top["daughters"][0], top["daughters"][1])
    channel_lines = "\n".join(
        "    %-18s (l,s)=(%g,%g)  逐节点 %s" % (
            c["name"], c["l"], c["s"],
            " ".join("%s%s" % (k, v) for k, v in c["ls"].items()))
        for c in cascade_channels)

    body = _CASCADE_HEADER.format(
        title="%s —— 自动生成的螺旋度级联预计算" % name,
        spec_name="chain_spec.toml", chain_one_line=chain_one_line,
        channel_lines=channel_lines, n_ch=len(cascade_channels),
        out_name=out_name, out_shape="(n_ch, N, n_mother, *final_spins) complex128" if formalism == "jacob_wick"
        else "(n_ch, N, 3) complex128",
        chain=chain, cascade_channels=cascade_channels,
        keys=spec["input_keys"], layout=spec["input_layout"], name=name,
        wn=bool(basis.get("wn", False)), formalism=formalism,
        add_covariant_term=basis.get("add_covariant_term", False))
    if formalism == "jacob_wick":
        start, end = body.index('"""'), body.index('"""', body.index('"""') + 3)
        doc = ('Jacob–Wick open-spin cache generated from chain_spec.toml.\n\n'
               'Output: %s, complex (n_wave,N,n_mother,*final_spins).\n'
               'Spin axes and ascending spin projections: %s.json.\n'
               'All external states use the common top-rest canonical spin basis.\n'
               'External spin axes remain separate and open in the cache.\n'
               'Wave combination and external-spin sums belong to the likelihood.\n'
               'Do not use the legacy psi transverse-slot loader.\n'
               'ADD_COVARIANT_TERM controls Chung f_B f_C and per-LS W^n together.\n'
               % (out_name, out_name))
        body = body[:start] + '"""' + doc + body[end:]

    script_name = "gen_tensor_%s_helicity_cascade.py" % name
    script_path = os.path.join(out_dir, script_name)
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(body)
    return {"basis": basis["name"], "kernel": "helicity_cascade",
            "script": script_path, "suffix": suffix,
            "env": dict(basis.get("env") or {}), "from_chain_dir": None,
            "from_chain": {}, "fallback": []}


def _available_kernel_modules():
    """`agent/tensor/kernels/` 下可拷贝的内核模块名集合。"""
    kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
    return {fn[:-3] for fn in os.listdir(kdir)
            if fn.endswith(".py") and fn != "__init__.py"}


def _extract_channel_spec(chain_name, channel):
    """提取道函数体源码，并用 AST 按需收集该函数实际引用的导入。"""
    import ast
    import re

    here = os.path.dirname(os.path.abspath(__file__))
    if chain_name:
        p = os.path.join(here, "chains", chain_name, channel + ".py")
    else:
        p = os.path.join(here, "kernels", "covariant.py")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    src = open(p, encoding="utf-8").read()
    pat = re.compile(r"^def %s\(.*?(?=^def |\Z)" % re.escape(channel),
                     re.M | re.S)
    m = pat.search(src)
    if not m:
        raise LookupError("在 %s 里找不到 def %s" % (p, channel))
    text = m.group(0).rstrip() + "\n"
    if not chain_name:
        text = re.sub(r"\b_(phif\d+)\b", r"\1", text)

    tree = ast.parse(src)
    fn_tree = ast.parse(text)
    fn_node = fn_tree.body[0]
    used_names = {n.id for n in ast.walk(fn_node)
                  if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}

    kernel_mods = _available_kernel_modules()
    stdlib_imports = set()
    stdlib_from = {}
    kernel_mod_imports = set()
    kernel_from_imports = {}
    builtin_header = {"argparse", "inspect", "json", "os", "sys", "time",
                      "numpy", "onp", "_backend", "_B", "xp", "jit", "to_numpy"}

    if not chain_name:
        # 退回 kernels/covariant.py 内的 7 条 legacy 道：按函数体实际引用从 covariant 按需导入
        cov_defs = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                cov_defs.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        cov_defs.add(tgt.id)
        for nm in sorted(used_names & cov_defs):
            if nm not in builtin_header and nm != channel:
                kernel_from_imports.setdefault("covariant", set()).add((nm, None))
        return {
            "body": text,
            "stdlib_imports": stdlib_imports,
            "stdlib_from": stdlib_from,
            "kernel_mod_imports": kernel_mod_imports,
            "kernel_from_imports": kernel_from_imports,
        }

    def _visit_stmt(stmt):
        if isinstance(stmt, ast.Try):
            for s in stmt.body:
                _visit_stmt(s)
            return
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound not in used_names or bound in builtin_header:
                    continue
                if alias.name in kernel_mods:
                    kernel_mod_imports.add((alias.name, alias.asname))
                else:
                    stdlib_imports.add((alias.name, alias.asname))
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            if mod == "__future__":
                return
            parts = mod.split(".") if mod else []
            # 1) from ...kernels import <mod> [as alias]
            if parts and parts[-1] == "kernels":
                for alias in stmt.names:
                    bound = alias.asname or alias.name
                    if bound not in used_names or bound in builtin_header:
                        continue
                    if alias.name in kernel_mods:
                        kernel_mod_imports.add((alias.name, alias.asname))
                return
            # 2) from ...kernels.<mod> import sym [as alias] 或顶层 from <mod> import ...
            kmod = None
            if len(parts) >= 2 and parts[-2] == "kernels" and parts[-1] in kernel_mods:
                kmod = parts[-1]
            elif stmt.level == 0 and mod in kernel_mods:
                kmod = mod
            if kmod is not None:
                if kmod == "omega":
                    kmod = "runtime"
                for alias in stmt.names:
                    bound = alias.asname or alias.name
                    if bound not in used_names or bound in builtin_header:
                        continue
                    kernel_from_imports.setdefault(kmod, set()).add((alias.name, alias.asname))
            elif stmt.level == 0 and mod:
                for alias in stmt.names:
                    bound = alias.asname or alias.name
                    if bound not in used_names or bound in builtin_header:
                        continue
                    stdlib_from.setdefault(mod, set()).add((alias.name, alias.asname))

    for stmt in tree.body:
        _visit_stmt(stmt)

    return {
        "body": text,
        "stdlib_imports": stdlib_imports,
        "stdlib_from": stdlib_from,
        "kernel_mod_imports": kernel_mod_imports,
        "kernel_from_imports": kernel_from_imports,
    }


def _format_on_demand_imports(stdlib_imports, stdlib_from,
                              kernel_mod_imports, kernel_from_imports):
    """把按需收集到的导入格式化为干净、有序的顶层 import 块。"""
    lines = []
    for mod, asname in sorted(stdlib_imports, key=lambda x: (x[0], x[1] or "")):
        lines.append("import %s as %s  # noqa: E402" % (mod, asname)
                     if asname else "import %s  # noqa: E402" % mod)
    for mod in sorted(stdlib_from):
        items = sorted(stdlib_from[mod], key=lambda x: (x[0], x[1] or ""))
        rendered = ", ".join("%s as %s" % (n, a) if a else n for n, a in items)
        lines.append("from %s import %s  # noqa: E402" % (mod, rendered))
    for mod, asname in sorted(kernel_mod_imports, key=lambda x: (x[0], x[1] or "")):
        target = "runtime" if mod == "omega" else mod
        lines.append("import %s as %s  # noqa: E402" % (target, asname)
                     if asname else "import %s  # noqa: E402" % target)
    for mod in sorted(kernel_from_imports):
        items = sorted(kernel_from_imports[mod], key=lambda x: (x[0], x[1] or ""))
        names = ["%s as %s" % (n, a) if a else n for n, a in items]
        if len(names) <= 4:
            lines.append("from %s import %s  # noqa: E402,F401" % (mod, ", ".join(names)))
        else:
            body = ",\n    ".join(names)
            lines.append("from %s import (  # noqa: E402,F401\n    %s,\n)" % (mod, body))
    return "\n".join(lines)


def _extract_channel_body(chain_name, channel):
    """从 chains/<chain>/<channel>.py 或 kernels/covariant.py 取出函数体源码。"""
    return _extract_channel_spec(chain_name, channel)["body"]


def _readme(spec, ch, scripts, suffix):
    rows = "\n".join("| `%s` | (%g, %g) |" % (n, l, s) for (n, l, s, _f) in ch)
    tbl = "\n".join(
        "| `%s` | `%s` | `%s` | `%s` |" % (
            s["basis"], s["kernel"], os.path.basename(s["script"]),
            ", ".join("%s=%s" % kv for kv in sorted((s.get("env") or {}).items())) or "-")
        for s in scripts)
    return textwrap.dedent("""\
        # `%s` 的预计算（自动生成）

        由 `agent.tensor` 从 `chain_spec.toml` 编译而来。**不要手改生成物**；
        改参数请改 TOML 后重跑 `python -m agent.tensor emit <spec>`。

        ## 表象 / 脚本

        | 表象 | kernel | 脚本 | 环境变量 |
        |---|---|---|---|
        %s

        ## 跑

        ```bash
        python <脚本> --momenta <Momentum_kk.npz> --n 20000 --out <数据目录>
        ```

        ## 道表

        | 道 | (l, s) |
        |---|---|
        %s
        """) % (spec["name"], tbl, rows)
