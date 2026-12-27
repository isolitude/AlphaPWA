#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用 JAX likelihood：**一份代码吃所有 case**，只换 `<case>/case.toml` 与盘上的 cache。

它是什么
--------
`kk_dis/run/likelihood_function.py` 是一个**具体的**物理似然（f₀/f₂ 六族、
flatté 传播子、高斯先验、份额罚项混在一起）。这里是它的**结构骨架**：

    A(e) = Σ_族  f_R(e) · Σ_道 g_i · W_i(e)           <- 张量缓存 + 耦合 + 传播子
    I(e) = Σ_{λ=±1} |A_λ(e)|²                          <- 横向极化（e+e- 初态）
    L    = -Σ_data log I + N_data · log(mean_MC I)     <- extended likelihood

**没有**份额罚项、没有高斯先验、没有 flatté：那些是"拟合结果"层面的事，
本分析的第一目标是证明「tensor 缓存 + JAX 高性能计算」这条链路能跑通。
结构留了扩展位（`_family_propagator`）。

参数化
------
每个道一个复耦合 `g_i = const_i + i·theta_i`，拟合向量是**实数**（`const` 与
`theta` 交替排列）。这样 `jax.grad` / `jvp` 都在实空间里，没有复梯度的
共轭约定问题 —— 与 `kk_dis` 的 `dplex_dconstruct` 同构。

两份 cache 的等价性
-------------------
同一个 spec 出两份 cache：

    cartesian         T_i(e, μ)     实数 (n_ch, N, 3)，μ = x,y,z
    helicity_cascade  W_i(e, λ)     复数 (n_ch, N, 3)，λ = +1,0,-1

`W = EPS_A · T` 是**恒等**变换，所以

    |T_x|² + |T_y|²  ==  |W_{+1}|² + |W_{-1}|²

必须**逐事例**成立（1e-15）。`--basis both` 就是跑这条判据。⚠️ 坑：
笛卡尔侧的横向分量**固定**是 (x, y)，与 k 无关；写成 `(x, z)` 会得到
"能跑但错"的数（实测 rel 0.04）。

用法
----
    python -m agent.likelihood.reference <case_dir> --basis both
    python -m agent.likelihood.reference <case_dir> --check --fit
    python -m agent.likelihood.reference <case_dir> --gpu
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))

from agent.likelihood.formulas.propagators import bounds as prop_bounds      # noqa: E402
from agent.likelihood.formulas.propagators import evaluate as prop_evaluate  # noqa: E402
from agent.likelihood.formulas.propagators import required as _prop_required # noqa: E402
from agent.likelihood.build import p4 as _p4                                # noqa: E402
from agent.likelihood.build.resonances import spec_trees as _spec_trees      # noqa: E402
from agent.likelihood import spin as _spin                                   # noqa: E402

try:
    import tomllib as _toml
except ModuleNotFoundError:
    import tomli as _toml

# XLA 的两个环境开关必须在 import jax **之前**设
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as np
from jax import jit, grad, jvp

jax.config.update("jax_enable_x64", True)

# 与 kk_dis/run/base_functions.py 逐位相同的 EPS_A（行序 λ = +1, 0, -1）
EPS_A = onp.array(
    [[1.0 / onp.sqrt(2.0), -1.0j / onp.sqrt(2.0), 0.0],
     [0.0, 0.0, 1.0],
     [-1.0 / onp.sqrt(2.0), -1.0j / onp.sqrt(2.0), 0.0]],
    dtype=onp.complex128,
)

# ⚠️ 两条路线的"横向"槽位**不是**同一件事：
#   * 螺旋度 cache：末轴是 λ 槽位，(0, 2) = (λ=+1, λ=-1)
#   * 笛卡尔 cache：末轴是洛伦兹指标，(0, 1) = (x, y)；即使存了 z 也不参与
#     （`agent/tensor/basis.py` 的 `CARTESIAN_TRANSVERSE` 就是这样定义的）
HEL_TRANSVERSE = (0, 2)
CART_TRANSVERSE = (0, 1)


# ------------------------------------------------------------------ 读 case
def load_case(case_dir):
    with open(os.path.join(case_dir, "case.toml"), "rb") as fh:
        case = _toml.load(fh)
    idx_path = os.path.join(case_dir, "tensors", "index.toml")
    index = {}
    if os.path.exists(idx_path):
        with open(idx_path, "rb") as fh:
            index = _toml.load(fh)
    return case, index


def load_params(case_dir):
    """读 `params/free_params.toml` -> (初值, 固定掩码, 路径, 高斯先验中心与 σ)。

    `error` 在 `kk_dis` 里是两个用途**共用**的一个字段：既当优化器的步长参考，
    又当高斯先验的 σ（`GAUSSIAN_CONSTRAINTS` 是另写的一张表，但数值来自同一
    批 fit 的误差）。这里也照这个约定：`error` 就是先验 σ。

    ⚠️ **先验中心不能拿初值充当**（2026-10-28 修正）。`kk_dis` 的
    `GAUSSIAN_CONSTRAINTS` 是一张独立的表，中心是 **PDG 值**（0.98 / 1.704 /
    1.2755 …），和拟合初值是两个不同的量。早先把"初值当中心"是错的：那样
    `prior_penalty(x0) ≡ 0`，先验在起点永远不起作用 —— 看起来"实现了"，
    实际上这个约束从未参与过任何计算。

    现在中心的取法按优先级：

        1. `[[data]].prior_center`（显式给出，最优先）
        2. `[[data]].range` 的下界（`kk_dis` 的物理界线就是这个意思）
        3. **没有先验**（记 `inf` 的 σ，该项为 0）

    第 3 条是刻意的：没有独立中心就**不要**编一个。σ 仍取 `error`。
    `error <= 0` 也视为"没有先验"。
    """
    path = os.path.join(case_dir, "params", "free_params.toml")
    with open(path, "rb") as fh:
        rows = _toml.load(fh)["data"]
    rows.sort(key=lambda r: r["arg_index"])
    if [r["arg_index"] for r in rows] != list(range(len(rows))):
        raise SystemExit("%s 的 arg_index 不是 0..n-1 连续" % path)
    values = onp.array([r["value"] for r in rows], dtype=onp.float64)
    fixed = onp.array([bool(r.get("fixed", False)) for r in rows])
    sigma = onp.array([float(r.get("error", 0.0) or 0.0) for r in rows])
    # 独立的先验中心：显式 prior_center > range 下界 > 无先验
    #
    # ⚠️ 不用 `inf` 当"没有先验"的哨兵：它要和 `sigma`（无先验时也是 inf）
    # 相乘，`inf*inf` / `0*inf` 会给出 nan。用一个**独立布尔掩码**表达
    # "这一位有没有先验"，中心值本身给 0 占位即可。
    center = onp.zeros(len(rows))
    has_prior = onp.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        if r.get("prior_center") is not None:
            center[i] = float(r["prior_center"])
            has_prior[i] = True
        elif r.get("range"):
            center[i] = float(r["range"][0])
            has_prior[i] = True
    return values, fixed, [r["path"] for r in rows], sigma, center, has_prior


def _split_paths(paths):
    """把 `arg_index` 顺序的路径拆成"耦合位"与"传播子位"。

    返回 `(layout, res_index)`：

        layout     [("coupling", 族名, 道名, "const"|"theta")
                    | ("resonance", 族名, id, 参数名)]
        res_index  {(族名, id, 参数名): 在拟合向量里的下标}

    顺序**必须**与 `case.py:stage_params` 写文件的顺序一致：先各族传播子，
    再各族耦合，逐族交替。以前只有耦合，所以可以靠"每族 2×n_ch 连续"硬编码
    切片；现在中间插了传播子行，必须按 path 解析，否则会把传播子参数当成
    耦合读进 `g_i`（症状：拟合发散，但梯度自检仍"通过"，因为两边都错）。
    """
    layout, res_index = [], {}
    for i, p in enumerate(paths):
        parts = p.split(".")
        if parts[0] == "resonances":
            # resonances.<族>.propagators.<id>.<参数>
            if len(parts) < 5 or parts[2] != "propagators":
                raise SystemExit("不认识的传播子参数路径：%s" % p)
            key = (parts[1], parts[3], parts[4])
            if key in res_index:
                raise SystemExit("传播子参数重复：%s" % p)
            res_index[key] = i
            layout.append(("resonance", parts[1], parts[3], parts[4]))
        elif parts[0] == "couplings":
            # couplings.<族>.<道>.const|theta
            if len(parts) != 4 or parts[3] not in ("const", "theta"):
                raise SystemExit("不认识的耦合路径：%s" % p)
            layout.append(("coupling", parts[1], parts[2], parts[3]))
        else:
            raise SystemExit("未知参数类别 %r（%s）：只有 couplings.* 与 "
                             "resonances.* 两类" % (parts[0], p))
    return layout, res_index


def _tensor_path(case_dir, index, family, basis):
    stem = _spec_stem(family)
    fname = None
    for fam in index.get("family", []):
        if fam.get("name") == family or fam.get("spec") == stem:
            fname = fam.get(basis + "_file")
            break
    if fname is None:
        cands = glob.glob(os.path.join(case_dir, "tensors", stem, basis, "*.npy"))
        if not cands:
            raise SystemExit("缺 tensors/%s/%s 的 cache（先跑 case.py build）"
                             % (stem, basis))
        fname = os.path.basename(cands[0])
    path = os.path.join(case_dir, "tensors", stem, basis, fname)
    if not os.path.exists(path):
        raise SystemExit("缺 %s" % path)
    return path


def _cache_path(case_dir, index, family, basis, key):
    """(spec, 表象, source) -> cache 文件。

    `index.toml` 的 `[[cache]]` 是唯一权威（生成侧写、似然侧读）。
    老 index（没有 `[[cache]]`）退回 `[[family]]` 的平面目录 ——
    那时一个 case 只有一份四动量，也就不存在选错 source 的问题。
    """
    stem = _spec_stem(family)
    for c in index.get("cache") or []:
        if (c.get("spec") == stem and c.get("basis") == basis
                and c.get("key") == key):
            path = os.path.join(case_dir, "tensors", c["file"])
            if not os.path.exists(path):
                raise SystemExit("index.toml 指向的 cache 不存在：%s" % path)
            return path
    if key != "default":
        raise SystemExit(
            "index.toml 里没有 (spec=%s, basis=%s, key=%s) 的 [[cache]] 记录 —— "
            "`case.toml` 加了 [[p4]] 之后要重跑 `case.py build --only tensors`"
            % (stem, basis, key))
    return _tensor_path(case_dir, index, family, basis)


def _spec_stem(spec):
    """`[[family]].spec` 写不写 `.toml` 都接受（归一在这里，一次）。"""
    return os.path.splitext(os.path.basename(spec))[0]


def _channel_names(case_dir, spec):
    with open(os.path.join(case_dir, "specs", _spec_stem(spec) + ".toml"),
              "rb") as fh:
        raw = _toml.load(fh)
    chans = raw.get("channel") or []
    if not chans:
        raise SystemExit("%s 没有显式 [[channel]]；耦合需要显式的道名" % spec)
    return [c["name"] for c in chans]


# ------------------------------------------------------------------ 数据结构
class Case:
    """case.toml + 盘上 cache -> 一组不可变数组。**只做一次搬运**。"""

    def __init__(self, case_dir, basis, n_data=0, n_mc=0, with_propagators=True,
                 normalize=True, n_truth=0):
        self.dir = case_dir
        self.case, self.index = load_case(case_dir)
        self.basis = basis
        self.normalize = bool(normalize)
        (self.values, self.fixed, self.paths, self.sigma,
         self.prior_center, self.has_prior) = load_params(case_dir)
        self.free_idx = onp.flatnonzero(~self.fixed)
        # 逐道归一化的换算因子（完整向量长度；非耦合位恒为 1）。
        # `free_params.toml` 里的耦合值是**未归一化坐标**下的；这里记下
        # 从它到本 Case 参数化坐标的换算，循环结束后一次性应用。
        self.param_scale = onp.ones(self.values.size)
        self.values_j = np.asarray(self.values)
        self.layout, self.res_index = _split_paths(self.paths)

        # ---- 四动量来源：data / mc / truth 各自一个文件（或同一份）----
        # 计划来自 `agent/likelihood/build/p4.py`（生成侧 `case.py` 用同一份），所以"哪段事例
        # 进 data、哪段进 mc"只有一处定义。
        self.p4 = _p4.plan(case_dir, self.case)
        self.p4_layout = _p4.role_layout(self.p4, n_data, n_mc, n_truth)
        self.n_data = self.p4_layout["data"]["n"]
        self.n_mc = self.p4_layout["mc"]["n"]
        self.n_truth = self.p4_layout["truth"]["n"]
        #: role -> 张量文件名后缀（`t_data` / `t_mc` / `t_truth`）
        self.role_keys = tuple("t_" + r for r in _p4.ROLES)

        self.families = []
        # 耦合位不再假设"每族连续 2×n_ch"：从布局里按 (族, 道) 取下标。
        coup_slot = {}
        for slot, (kind, fn, ch, part) in enumerate(self.layout):
            if kind == "coupling":
                coup_slot.setdefault((fn, ch), {})[part] = slot

        # 同一个 (spec, 表象, source) 的张量只读一次、只归一一次：
        # 同 spec 的多个族共用同一份 cache（psi_phif_4k 是 7 族 2 份），
        # 以前每个族各读一遍、各乘一遍 scale，白占 7 份显存。
        loaded = {}

        for fam in self.case["family"]:
            chans = _channel_names(case_dir, fam["spec"])
            n_ch = len(chans)
            # 目录按 spec 名（一份 spec = 一组道表）；族名是逻辑分组
            src = _cache_path(case_dir, self.index, fam["spec"], basis,
                              self.p4["primary"])
            arr = onp.load(src)
            if arr.ndim < 3:
                raise SystemExit("%s 的 rank=%d，期望 >= 3 (n_ch, N, *spin_axes)"
                                 % (src, arr.ndim))
            if arr.shape[0] != n_ch:
                raise SystemExit(
                    "%s 有 %d 个道，但 spec 里 %d 个 [[channel]] —— "
                    "改了 spec 却没重跑 case.py build --only tensors"
                    % (src, arr.shape[0], n_ch))
            spec_info = _spec_trees(os.path.join(case_dir, "specs",
                                                 _spec_stem(fam["spec"]) + ".toml"))
            sidecar = _spin.load_sidecar(src)
            spin_layout = _spin.resolve_spin_layout(
                self.case.get("case") or {}, spec_info, basis, arr.shape,
                sidecar=sidecar, source=src)
            # ---- 共用耦合（`case.toml` 的 `tie`：字符串或 `{ lead, sign/factor }`）----
            # tf-pwa 的 `var_equal` / `from_trans`：跟随道乘领头道的复耦合 × sign。
            # 跟随道在参数表里没有行；`expand[i]` = 道 i 用第几个**独立**耦合。
            from agent.likelihood.build.resonances import ResonanceError, parse_tie
            try:
                tie, tie_factors = parse_tie(
                    fam.get("tie"), family=fam["name"], channels=chans)
            except ResonanceError as exc:
                raise SystemExit(str(exc)) from None
            owners = [ch for ch in chans if ch not in tie]
            expand = tuple(owners.index(tie.get(ch, ch)) for ch in chans)
            tie_scale = tuple(1.0 if ch not in tie else float(tie_factors[ch])
                              for ch in chans)
            # 耦合下标：按道名对齐，缺一个就报错（不能靠顺序猜）
            slots = []
            for ch in owners:
                got = coup_slot.get((fam["name"], ch))
                if not got or set(got) != {"const", "theta"}:
                    raise SystemExit(
                        "族 %s 的道 %s 在 free_params.toml 里没有 const/theta 一对"
                        " —— 改了 spec 的道表却没重跑 `case.py build --only params`"
                        % (fam["name"], ch))
                slots.append((got["const"], got["theta"]))
            for ch in tie:
                if coup_slot.get((fam["name"], ch)):
                    raise SystemExit("族 %s 的跟随道 %s 不该有自己的耦合行"
                                     % (fam["name"], ch))
            # 耦合在参数表里是**连续**的一段（`stage_params` 逐族交替写：
            # 先传播子、再该族全部道的 const/theta 交替）。所以可以用
            # Python 静态切片 `full[sl][0::2]`，XLA 会在 tracing 期折叠掉，
            # 比逐元素 `np.stack([full[i] ...])` 快 4 倍（0.010 vs 0.041 ms）。
            first, last = slots[0][0], slots[-1][1]
            if last - first + 1 != 2 * len(owners):
                raise SystemExit(
                    "族 %s 的耦合下标不连续（%d..%d，期望 %d 个）—— "
                    "参数表被手工改过？重跑 `case.py build --only params`"
                    % (fam["name"], first, last, 2 * len(owners)))
            coup_slice = slice(first, last + 1)
            rec = {
                "name": fam["name"], "channels": chans, "slots": slots,
                "coup_slice": coup_slice,
                # 道 -> 独立耦合的下标与相对符号；None = 没有共用 / 全为 +1
                "expand": None if not tie else expand,
                "tie_scale": None if (not tie or all(v == 1.0 for v in tie_scale))
                             else np.asarray(tie_scale, dtype=onp.float64),
                # 每个独立耦合的**领头道**在张量里的下标（归一化因子取它的）
                "owner_ch": tuple(chans.index(ch) for ch in owners),
                "source": src, "tensor": arr, "n_ch": n_ch,
                "raw_shape": tuple(arr.shape), "spin_layout": spin_layout,
                "k": spin_layout["k"], "is_complex": bool(onp.iscomplexobj(arr)),
                "meta": fam,
            }
            self.families.append(rec)

        # 所有族必须共享同一套槽位语义（复/实）与外自旋基/轴顺序
        kinds = {f["is_complex"] for f in self.families}
        if len(kinds) != 1:
            raise SystemExit("同一个 case 里混了实数与复数 cache：%s"
                             % [(f["name"], f["is_complex"]) for f in self.families])
        self.is_complex = kinds.pop()
        sigs = {f["spin_layout"]["signature"] for f in self.families}
        if len(sigs) != 1:
            raise SystemExit(
                "同一个 case 各族的外自旋基或末态自旋轴顺序不一致，无法相干求和：%s"
                % [(f["name"], f["spin_layout"]["signature"]) for f in self.families])
        self.spin_sliced = True

        # ---- 份额约束（`kk_dis` 的 C_frac = 1000·(f_total - 1.1)²）----
        # `case.toml` 的 [case] 段：
        #     fraction_penalty = 1000.0   # 权重；0 = 关掉（默认关，保持向后兼容）
        #     fraction_target  = 1.1      # 目标值；kk_dis 用 1.1
        # 分母 D 用**同一批事例**的相干总和，分子 F_R 是逐族非相干模方和。
        # 权重住在 `case.toml` 的 `[penalties]`；`[case]` 段是历史位置
        # （早期把它写在 `[case]` 里，但 `case.toml` 从来没有那些键，
        # 于是**永远读到 0** —— 罚项"实现了"但从不生效）。
        _c = self.case.get("case") or {}
        _p = self.case.get("penalties") or {}

        def _pen(name, default):
            if name in _p:
                return _p[name]
            return _c.get(name, default)

        self.frac_weight = float(_pen("fraction_penalty", 0.0) or 0.0)
        self.frac_target = float(_pen("fraction_target", 1.1))
        #: 份额用哪一批事例。`kk_dis` 的 `fraction_values` 用 `truth_`，
        #: 而 `truth_ = mc[:n_truth]` —— 所以等价于 mc 段。
        self.frac_prefix = str(_pen("fraction_prefix", "t_data"))
        if self.frac_prefix not in self.role_keys:
            raise SystemExit(
                "fraction_prefix=%r 不认识；只能是 %s"
                % (self.frac_prefix, " / ".join(self.role_keys)))

        # ---- 高斯先验（`kk_dis` 的 C_prior = Σ (x-c)²/2σ²）----
        # 权重同样是"开关 + 缩放"：1.0 表示标准高斯先验，0 表示关掉。
        # ⚠️ 中心 `c` 是 `free_params.toml` 的 `prior_center`（或 `range`
        # 下界），**不是** `value`。早先拿初值当中心是错的：那样在 `x = x0`
        # 处这一项恒为 0，先验从不参与计算。
        self.prior_weight = float(_pen("prior_penalty", 0.0) or 0.0)

        # 切段（data/mc/truth 各自一份 cache）+ 逐道归一化因子
        self._slice_roles()

        # 把 `free_params.toml` 的（未归一化坐标下的）值换算到本参数化坐标：
        # `g -> g * param_scale`（张量被除以 `s`，耦合要乘回来）。
        # 之后 `initial()` / `unpack()` / `bounds()` 都在这个坐标里。
        self.values = self.values * self.param_scale
        self.sigma = self.sigma * self.param_scale
        # 先验中心必须与 `values` 在同一个坐标里：耦合被缩放了，中心也要。
        self.prior_center = self.prior_center * self.param_scale
        self.values_j = np.asarray(self.values)

        self._s_cache = {}          # (source, 道, prop, 子节点) -> 全份 s
        if with_propagators:
            self._setup_propagators()
        else:
            self.prop = {}

    # ------------------------------------------------------------ 切段
    def _slice_roles(self):
        r"""逐道归一化 + 按 role 切出 `t_data` / `t_mc` / `t_truth`。

        `data`/`mc`/`truth` 可以来自**不同的四动量文件**（`[[p4]]`），
        所以它们不再是"同一数组的两段"，而是各自一份 cache 的一个切片。
        切片区间来自 `p4.role_layout`（与生成侧同一份定义）。

        归一化因子 `s_i = 1/mean_e|T_i|` 必须**逐族共用**：
        组内张量相同（同 spec），若各算一次会得到同一个数（确定性），
        但每个族各存一份副本会白占显存 —— 所以按 (spec, source) 缓存。
        """
        # (spec, key) -> {"arr": 归一化后的数组, "scale": 逐道因子, "n": 事例数}
        loaded = {}
        raw = {}

        def _norm(spec, key, path, n_ch, spin_layout, share=None):
            """读 + 归一化一份 cache；同一 (spec, key, keep, k, share) 只做一次。

            `share[i]` = 道 i 的归一化因子取第几道的（共用耦合时 = 领头道）。
            共用一个 g 的两棵树**必须**用同一个因子：`g·(s₁T₁R₁ + s₂T₂R₂)`
            在 s₁ ≠ s₂ 时就不再是原来那个模型（只差一个整体常数才能被 g 吸收）。
            """
            k = (spec, key, spin_layout["keep_axis2"], spin_layout["k"], share)
            if k in loaded:
                return loaded[k]
            if path not in raw:
                raw[path] = onp.load(path)
            a = raw[path]
            if a.ndim < 3 or a.shape[0] != n_ch:
                raise SystemExit("%s 的形状 %s 与 %d 个道不符"
                                 % (path, a.shape, n_ch))
            if tuple(a.shape[2:]) != spin_layout["component_shape"]:
                raise SystemExit("%s 的外自旋形状 %s 与主 source %s 不符"
                                 % (path, tuple(a.shape[2:]),
                                    spin_layout["component_shape"]))
            pk = (spec, self.p4["primary"], spin_layout["keep_axis2"],
                  spin_layout["k"], share)
            if key == self.p4["primary"]:
                sc = (normalize_scale(a) if self.normalize
                      else onp.ones(a.shape[0]))
                if share is not None:
                    sc = sc[list(share)]
            else:
                # 主 source 的归一化因子由它自己定；其余 source 复用**同一个**
                # 因子，否则 data 与 mc 的振幅不在同一个坐标里。
                # 各 source 的事例数**可以不同**（本来就该不同），
                # 共用的只有归一化因子。
                if pk not in loaded:
                    _norm(spec, self.p4["primary"],
                          _cache_path(self.dir, self.index, spec, self.basis,
                                      self.p4["primary"]), n_ch, spin_layout, share)
                sc = loaded[pk]["scale"]
            arr = _spin.scale_raw_tensor(a, sc) if self.normalize else a
            # ---- 投影母粒子自旋轴并展平剩余外自旋轴到单一末尾指标 K ----
            # 协变 cache 存 (x,y,z) 投影到 (x,y)；旧级联 cache 存 (λ=-1,0,+1)
            # 投影到 (±1)；Jacob–Wick 开自旋 cache 按 polarization / mother_spins
            # 投影母粒子轴并保留全部末态自旋轴，reshape 成 (n_ch, N, K)。
            arr = _spin.project_and_flatten(arr, spin_layout)
            loaded[k] = {"arr": arr, "scale": sc, "n": int(a.shape[1])}
            return loaded[k]

        for fam in self.families:
            spec, n_ch = fam["meta"]["spec"], fam["n_ch"]
            share = (None if fam["expand"] is None
                     else tuple(fam["owner_ch"][j] for j in fam["expand"]))
            ent = _norm(spec, self.p4["primary"], fam["source"], n_ch,
                        fam["spin_layout"], share)
            fam["tensor"] = ent["arr"]
            if self.normalize:
                # 振幅：`A = g_raw · T`。归一化后张量是 `T·s`
                # （`s = 1/mean|T|`），要复原同一个振幅必须
                #
                #     g_norm · (T·s) = g_raw · T   =>   g_norm = g_raw / s
                #
                # 即耦合被**放大** `mean|T|` 倍（张量被缩小同样的倍数）。
                # 于是各道的 `g_norm` 量级相当 —— 这才是归一化要的效果：
                # 张量都 ~1，贡献的差异全部体现在 `g` 上，而 `g` 的初值
                # 现在落在同一个数量级。
                # 记在 `param_scale` 上（与 `free_params.toml` 的值相乘即得
                # 本参数化坐标下的等价初值）。
                # 每个**独立**耦合一次（跟随道没有自己的位，不能再除一遍）
                for (i0, i1), kch in zip(fam["slots"], fam["owner_ch"]):
                    self.param_scale[i0] /= ent["scale"][kch]
                    self.param_scale[i1] /= ent["scale"][kch]
            fam["normalize_scale"] = ent["scale"]
            # 每个 role 一段：key 决定读哪份 cache，start/stop 由 p4 定义
            for role, lay in self.p4_layout.items():
                path = _cache_path(self.dir, self.index, spec, self.basis,
                                   lay["key"])
                src_ent = _norm(spec, lay["key"], path, n_ch,
                                fam["spin_layout"], share)
                if lay["stop"] > src_ent["n"]:
                    raise SystemExit(
                        "role=%s 要事例 [%d,%d)，但 %s 只有 %d 个 —— "
                        "case.toml 的 [[p4]].n 与实际 cache 不符（重跑 --only tensors）"
                        % (role, lay["start"], lay["stop"], lay["key"],
                           src_ent["n"]))
                fam["t_" + role] = np.asarray(
                    src_ent["arr"][:, lay["start"]:lay["stop"]])


    # ------------------------------------------------------------ 传播子
    def _setup_propagators(self):
        r"""把 `resonances_config.toml` + 四动量 -> 逐事例的 $s_i(e)$。

        为什么现在才做：$s$ 需要**四动量**，而 `Case` 之前只读 cache。
        传播子逐事例取值，所以它不能是一个常数因子 —— 这正是旧
        `_family_propagator` 只能返回 1 的原因（"签名里没有 s"）。

        这里一次算完 $s$（data / mc 两段都切好），之后每次似然求值只做
        "查数组 + 代入 $f(s)$"；参数 (m, Γ) 仍然跟着拟合向量动，因为
        $s$ 是常量数组、$f(\cdot)$ 每次重算 —— 所以传播子参数可以自由拟合。
        """
        from agent.likelihood.build.resonances import (channels_of, family_spec, load_config,
                                load_momenta, node_leaves, s_of_node,
                                spec_trees)

        conf = load_config(self.dir)
        have = bool(conf.get("resonances"))
        for fam in self.families:
            fam["prop"] = None
        self.prop = {}
        if not have:
            # 没配传播子 = 恒等 1（与加入此功能之前完全一致，老 case 不受影响）
            return

        for fam in self.families:
            spec_path = os.path.join(self.dir, "specs",
                                     _spec_stem(fam["meta"]["spec"]) + ".toml")
            info = spec_trees(spec_path)
            fam_conf = family_spec(conf, fam["name"])
            if fam_conf is None or not fam_conf["propagators"]:
                continue

            # ⚠️ s 要**逐 role** 从各自的四动量文件算：data/mc/truth 是
            # 不同文件、不同事例数时，用同一份 momenta 会静默错位。
            moms = {}
            for role, lay in self.p4_layout.items():
                if lay["key"] in moms:
                    continue
                mom = load_momenta(self.dir, info, np=onp, path=lay["path"])
                if mom.shape[0] != lay["total"]:
                    raise SystemExit(
                        "族 %s 的 source %s 有四动量 %d 个事例，但 case.toml "
                        "声明 %d 个 —— 传播子要逐事例的 s，两边必须同源"
                        "（先重跑 --only momenta/tensors）"
                        % (fam["name"], lay["key"], mom.shape[0], lay["total"]))
                moms[lay["key"]] = mom
            # ⚠️ s 要**逐道**算，不能按 prop_id 算一次然后共用：
            # ex6 的 `_b` 道用的是**另一套配对**（`sigA = Pip+Pim2`），
            # 同一个节点名在不同道里展开成不同的末态子集。按 prop_id 缓存
            # 会让所有 `_b` 道拿到 `_a` 道的 s —— 数值上表现为"某些道的
            # 线形整体错位"，而且只在有多套配对时才出现，很难查。
            # 缓存键所以是 (道名, prop_id)。
            per_ch = channels_of(fam_conf, fam["channels"])
            s_full, plan = {}, []          # {(源, 道, prop): 全份数组}
            for ch in fam["channels"]:
                row = []
                for pid in per_ch[ch]:
                    p = fam_conf["propagators"][pid]
                    if p["kind"] == "none":
                        continue
                    for skey, mom in moms.items():
                        ck = (skey, ch, pid, p["s"])
                        if ck not in self._s_cache:
                            leaves = node_leaves(info, ch, p["s"])
                            self._s_cache[ck] = s_of_node(
                                mom, info["layout"], info["keys"], leaves,
                                np=onp)
                        s_full[(skey, ch, pid)] = self._s_cache[ck]
                        if p.get("s2"):
                            # 第二个不变量（K*→φπ 的 s_φ），同样逐道、逐 source
                            ck2 = (skey, ch, pid, p["s2"], "s2")
                            if ck2 not in self._s_cache:
                                leaves2 = node_leaves(info, ch, p["s2"])
                                self._s_cache[ck2] = s_of_node(
                                    mom, info["layout"], info["keys"], leaves2,
                                    np=onp)
                            s_full[(skey, ch, pid + "#s2")] = self._s_cache[ck2]
                    slots = {}
                    for nm in _prop_required(p["kind"]):
                        k = (fam["name"], pid, nm)
                        if k not in self.res_index:
                            raise SystemExit(
                                "族 %s 的道 %s 用了传播子 %s，但 free_params.toml "
                                "里没有 resonances.%s.propagators.%s.%s —— "
                                "重跑 `case.py build --only params`"
                                % (fam["name"], ch, pid, fam["name"], pid, nm))
                        slots[nm] = self.res_index[k]
                    row.append(((ch, pid), p["kind"], slots,
                                dict(p.get("static") or {}),
                                (ch, pid + "#s2") if p.get("s2") else None))
                plan.append(row)

            # 每个 role 一份切片后的 s（区间来自 p4.role_layout）
            s_by_role = {}
            for role, lay in self.p4_layout.items():
                s_by_role[role] = {
                    k[1:]: np.asarray(v[lay["start"]:lay["stop"]])
                    for k, v in s_full.items() if k[0] == lay["key"]}
            fam["prop"] = {"plan": plan, "s": s_by_role, "spec": fam_conf}
            self.prop[fam["name"]] = fam["prop"]

    def prop_eval(self, x, prefix):
        """扁平实参 -> 每族 `(n_ch, N)` 的传播子乘积（没有传播子的族不返回）。

        `prefix` 是 `"t_data"` / `"t_mc"` / `"t_truth"`（决定用哪个 role 的 s）。
        返回 `{族名: complex (n_ch, N)}` —— **每一行是一个道**，
        所以"每个道可以有自己的传播子"在结构上就成立了。
        """
        if not getattr(self, "prop", None):
            return {}
        # `values_j` 是实 dtype；传入复数 `x`（复步长微分/复平面延拓）时，
        # `.at[].set` 会**静默**把虚部丢掉。所以按 x 的 dtype 重新铺一次。
        x = np.asarray(x)
        base = self.values_j
        if np.iscomplexobj(x):
            base = base.astype(np.complex128)
        else:
            x = x.astype(base.dtype)
        full = base.at[self.free_idx].set(x)
        role = prefix[2:] if prefix.startswith("t_") else prefix
        out = {}
        for name, pr in self.prop.items():
            s_seg = pr["s"].get(role) or {}
            if not s_seg:
                continue
            rows = []
            any_s = next(iter(s_seg.values()))
            for row in pr["plan"]:
                fac = None
                for skey, kind, slots, static, s2key in row:
                    params = {nm: full[sl] for nm, sl in slots.items()}
                    f = prop_evaluate(kind, params, s_seg[skey], np,
                                      static=static,
                                      s2=None if s2key is None else s_seg[s2key])
                    fac = f if fac is None else fac * f
                # 这条道没有任何传播子 -> 恒等 1
                rows.append(np.ones_like(any_s) if fac is None else fac)
            out[name] = np.stack(rows, axis=0)
        return out

    # -------------------------------------------------- 参数 -> 每族复耦合
    def unpack(self, x):
        r"""扁平**实**参 -> `[每族 (n_ch,) complex]`，`g_i = c_i + i·t_i`。

        `full` 是"自由位填 x、固定位用文件值"的完整向量；耦合下标来自
        `layout`（不再假设"每族连续 2·n_ch"）。

        ⚠️ **不要**把这里"优化"成 `np.take(full, ic)`。它确实能把 jaxpr
        从 988 个方程压到 240 个（基线 250），但**运行更慢**：实测 `unpack`
        单独计时 0.026 ms（take）vs 0.010 ms（逐元素 stack），整个似然因此
        慢约 8%。`take` 在 CPU/GPU 上都走 gather，而这里索引是**编译期常量**，
        逐元素取值会被 XLA 直接折叠成切片，反而更快。

        结论：这个文件的性能不能靠"方程数少"判断，必须实测 —— 我因为想当然
        改了 take，被 `psi_phi4pi` 的 0.85x 反弹回来才发现的。
        """
        full = self.values_j.at[self.free_idx].set(x)
        out = []
        for fam in self.families:
            sl = fam["coup_slice"]
            seg = full[sl]                       # 静态切片，tracing 期就折叠
            g = seg[0::2] + 1j * seg[1::2]       # 每个**独立**耦合一个
            if fam["expand"] is not None:
                # 共用耦合：按道展开（静态下标，`g[[0,0,1,1,...]]`），有相对符号时再乘系数
                g = g[np.asarray(fam["expand"])]
                if fam.get("tie_scale") is not None:
                    g = g * fam["tie_scale"]
            out.append(g)
        return out

    def prop_params(self, x):
        """扁平实参 -> `{族: {prop_id: {参数名: 标量}}}`（供 `propagators.evaluate`）。"""
        full = self.values_j.at[self.free_idx].set(x)
        out = {}
        for name, pr in (self.prop or {}).items():
            out[name] = {}
            for pid, p in pr["spec"]["propagators"].items():
                out[name][pid] = {
                    nm: full[self.res_index[(name, pid, nm)]]
                    for nm in p["params"]}
        return out

    def initial(self):
        return np.asarray(self.values[self.free_idx])

    def bounds(self):
        r"""每自由参数的 `(lo, hi)`，给 L-BFGS-B 的 `bounds=`；耦合是 `(None, None)`。

        为什么要界线：传播子参数进无约束优化会跑到荒谬处（实测
        `psi_kkpi0` 80 步后 $m_{K^*}\to-2078$ GeV），因为 BW 的 $|f|$ 只依赖
        $m^2$ 与 $m\Gamma$ 的组合，远处存在"似然更好"的假极小。
        界线来自 `propagators.PARAM_RANGES`，与 `kk_dis` 的 `range` 同源。
        """
        out = [(None, None)] * int(self.free_idx.size)
        for name, pr in (getattr(self, "prop", None) or {}).items():
            for pid, p in pr["spec"]["propagators"].items():
                for nm in p["params"]:
                    k = (name, pid, nm)
                    if k not in self.res_index:
                        continue
                    slot = self.res_index[k]
                    pos = onp.flatnonzero(self.free_idx == slot)
                    if pos.size:
                        out[int(pos[0])] = prop_bounds(p["kind"], nm)
        return out


# ------------------------------------------------------------------ 物理
def _propagator_product(c, x, prefix):
    """逐族的传播子乘积 `Π_j f_j(s_j(e))` → `{族名: complex (n_ch, N)}`。

    只在 `Case` 配了传播子时才返回内容；没配的 case 拿到空 dict，
    `_amplitude` 就退回"不乘任何因子"，与加入传播子之前逐位相同。
    """
    return c.prop_eval(x, prefix) if getattr(c, "prop", None) else {}


def _family_scale(prop_rows, fam_name):
    """取某族的传播子行；没有就返回 None（= 恒等 1）。

    单独一个函数是因为 `_amplitude` 要在**同一个族循环**里既乘传播子
    又乘耦合，写在一起容易把 `None` 当成"传 1 个道"读错。
    """
    if not prop_rows:
        return None
    return prop_rows.get(fam_name)


def _family_amplitudes(families, cpls, prefix, prop_rows=None):
    r"""逐族振幅 `A_R(e,k)` -> `[(族名, (N,k)), ...]`，顺序 = `families`。

    这是 `kk_dis` 的 `component_*` 的对应物：**不对族求和**，每族留一份。
    `_amplitude` 只是把它们相加；份额（fraction）则必须分别用它们。

        A_R(e,k) = Σ_{i∈C_R} g_i · f_i(s_i(e)) · W_i(e,k)

    与 `kk_dis` 的 `_coupled_components` 同构：

        kk_dis:  weighted = Σ_i g_i W_i ; 再 × 传播子 ; 再逐族相加
        这里   :  同上，只是传播子是 (n_ch, N) 的**逐道**数组，不是 (N,) 标量

    区别来自"每个道可以有自己的传播子"：所以传播子乘在 `(n_ch, N)` 上，
    而不是乘整族一个标量。当所有道共享同一个传播子时两者数值完全相同。
    """
    out = []
    for fam, cpl in zip(families, cpls):
        fac = _family_scale(prop_rows, fam["name"])
        if fac is None:
            # ---- 快速路径：没有传播子，直接一次收缩到 (N, k) ----
            #
            # 必须单独走这条路，不能统一写成"先造 (n_ch,N,k) 再乘 1 再求和"：
            # 那个中间量是 n_ch 倍大，且 `Σ_i g_i W_i` 本来就能在一个 einsum
            # 里做完。实测（`psi_phi4pi`，14/14/10 道，GPU）：
            #     逐道块 + 求和   0.363 ms
            #     直接收缩        0.311 ms   （= 基线，1.17 倍）
            # 而 `psi_kkpipi`（2/8/2/8 道）两者都是 0.41 ms —— 道数少、族数多，
            # 中间量不成瓶颈，所以那条 case 上看不出差别。
            # 换句话说：**慢只在"每族道数多"时才显形**，正是 `psi_phi4pi`。
            out.append((fam["name"], np.einsum("iek,i->ek", fam[prefix], cpl)))
            continue
        # ---- 有传播子：必须先造逐道块，再逐道乘 f_i，最后对道求和 ----
        # 顺序不能反：`Σ_i g_i W_i` 与 `f_i` 都不是常数（每个道一个 f_i），
        # 先求和再乘会把"所有道共用同一个 f"偷偷假设进去 —— 那正是旧代码的
        # 行为（整族一个常数因子），也正是"每道可独立设传播子"要解决的问题。
        blk = np.einsum("iek,i->iek", fam[prefix], cpl)      # (n_ch, N, k)
        # fac 是 (n_ch, N)：加一个末轴再广播，形状严格对齐 `blk`。
        # 直接 `fac * amp` 在 n_ch==1 时会广播成 (N, N)，症状是"内存爆"。
        blk = blk * fac[:, :, None]
        out.append((fam["name"], np.sum(blk, axis=0)))       # (N, k)
    return out


def _sum_families(parts):
    """把 `_family_amplitudes` 的结果相干求和 -> `(N, k)`。

    所有族共用同一个末轴（`k`）：cartesian 是 μ = x,y,z，螺旋度是 λ = +1,0,-1。
    这是"同一批末态、不同共振族能相干"的前提 —— 与 `kk_dis` 的
    `_total_amplitude`（四类振幅逐 k 相加）同构。

    ⚠️ 求和顺序沿用 `parts`。浮点加法不结合，换顺序会在 1e-16 量级上变 ——
    所以"一步算总振幅"与"先逐族再相加"必须共用这个函数，否则
    `I(总和) == Σ I(逐族)` 这类判据会看到假差异。
    """
    total = None
    for _name, amp in parts:
        total = amp if total is None else total + amp
    return total


def _amplitude(families, cpls, prefix, prop_rows=None):
    """`A(e,k) = Σ_族 A_R(e,k)`。见 `_family_amplitudes` / `_sum_families`。"""
    return _sum_families(_family_amplitudes(families, cpls, prefix, prop_rows))


def _intensity(amp, is_complex):
    """I(e) = Σ_{横向槽位} |A|²。槽位是承重约定，见文件头的 ⚠️。

    **两侧都取 |A|²**，不是 Re²：耦合 g_i 是复数，所以即使是实张量
    `T_i(e,μ)`，`A_μ = Σ_i g_i T_i,μ` 也是复数。丢掉虚部会得到一个
    "能跑但错"的强度（在纯实耦合时恰好对，掩盖 bug）。

    等价性的来源是线性：`W = EPS_A·T` 逐分量线性，所以
    `Σ_{λ=±1} |Σ_i g_i W_i,λ|² = Σ_{μ=x,y} |Σ_i g_i T_i,μ|²` 逐事例成立。
    """
    # ⚠️ 槽位已在 `Case._slice_roles` 装载时切掉（只留 (x,y) / (±1)），
    # 这里对**全部**剩余列求和。原先写 `amp[:, slots]` 也能对，但那是
    # "算 3 列再丢 1 列"—— 白算 1/3，且 XLA 不会替你收窄 einsum。
    a = amp
    # ⚠️ 用 `re²+im²` 而不是 `abs(a)**2`：数学等价，但 `abs` 走 `hypot`（含
    # sqrt），平方之后那个 sqrt 完全是白算的。实测 200k 事例、amp (N,2)：
    #     np.abs(a)**2            0.057 ms
    #     a.real**2 + a.imag**2   0.030 ms      （快 1.9 倍）
    # 这是全文件最热的一行（逐事例都跑），1.9 倍直接体现到端到端。
    return np.sum(a.real ** 2 + a.imag ** 2, axis=-1)


def _tensor_magnitude(arr):
    """逐 (道, 事例) 的张量模长（支持任意 `ndim >= 3` 开自旋张量）。"""
    return _spin.tensor_magnitude(arr)


def normalize_scale(arr):
    """每道一个归一化因子 `1/mean_e(|T_c(e)|)`，在投影前原始张量上计算。"""
    return _spin.normalize_scale(arr)


def fractions(c, x, prefix=None):
    r"""逐族份额 `f_R = F_R / D` 与总和，返回 `(f, f_total, F, D)`。

    逐式对应 `kk_dis` 的 `fraction_values`（`combined_likelihood_math.md` §6）：

        D   = Σ_{e,k} | Σ_R A_R(e,k) |²        ← 先相干求和，再取模平方
        F_R = Σ_{e,k} | A_R(e,k)     |²        ← 每族各自取模方，**不**相干
        f_R = F_R / D,   f_total = Σ_R f_R

    ⚠️ 两者对 `R` 的处理**不同**是定义如此，不是笔误：分母相干、分子不相干，
    所以 `Σ_R f_R` 不必等于 1（`kk_dis` 因此把目标值定在 1.1 而不是 1）。
    把它写成"先算份额再归一"就抹掉了这个信息。

    `prefix` 默认取 `case.toml` 的 `fraction_prefix`（默认 data 段）。
    """
    prefix = prefix or getattr(c, "frac_prefix", "t_data")
    cpls = c.unpack(x)
    parts = _family_amplitudes(c.families, cpls, prefix,
                              _propagator_product(c, x, prefix))
    total = _sum_families(parts)
    tiny = np.finfo(np.float64).tiny
    D = np.maximum(np.sum(_intensity(total, c.is_complex)), tiny)
    F = np.stack([np.sum(_intensity(amp, c.is_complex)) for _n, amp in parts])
    return F / D, np.sum(F) / D, F, D


def make_functions(c):
    """返回 (intensity_data, intensity_mc, likelihood, fraction_penalty)。

    第 4 个返回值单独给出，是为了让自检能**只**验罚项（不然它混在似然里，
    有限差分会把两项的误差混在一起，看不出是哪一项错）。
    """

    def intensity_data(x):
        return _intensity(
            _amplitude(c.families, c.unpack(x), "t_data",
                       _propagator_product(c, x, "t_data")),
            c.is_complex)

    def intensity_mc(x):
        return _intensity(
            _amplitude(c.families, c.unpack(x), "t_mc",
                       _propagator_product(c, x, "t_mc")),
            c.is_complex)

    def fraction_penalty(x):
        r"""`C_frac = w·(f_total - target)²`；`w = 0` 时**不计算**份额。

        权重为 0 时直接返回 0 而不是"算了再乘 0"：份额要多做一遍逐族振幅
        （内存与时间都不小），而绝大多数现存 case 没开罚项。返回 0 与
        "算了再乘 0"在数值上完全相同（有限值下），但对 `jax.grad` 也相同。
        """
        if not c.frac_weight:
            return 0.0
        _f, f_total, _F, _D = fractions(c, x)
        return c.frac_weight * (f_total - c.frac_target) ** 2

    def prior_penalty(x):
        r"""`C_prior = w · Σ_r (x_r - x_r⁰)² / (2σ_r²)`，只对**自由**参数求和。

        与 `kk_dis` 的 `gaussian_penalty` 同构（`combined_likelihood_math.md` §2）：

            C_prior = Σ_r (x_r - x_r,0)² / (2 σ_r²)

        $x_r^0$ 是**独立的中心值**（`prior_center` / `range` 下界），
        $\sigma_r$ 取 `error`。

        ⚠️ **不是**初值。早先写成"中心 = 初值"是错的：
        `d = full - values_j` 在 `x = x0` 处恒为 0，于是先验在起点永远不起
        作用 —— 一个从不参与计算的"约束"。`kk_dis` 的 `GAUSSIAN_CONSTRAINTS`
        中心是 PDG 值（0.98 / 1.704 / 1.2755 …），与初值无关。

        没有独立中心的项（`prior_center = inf`）**跳过**：不编一个。
        `error <= 0` 也跳过（σ→0 会让该项发散）。
        """
        if not c.prior_weight:
            return 0.0
        full = c.values_j.at[c.free_idx].set(x)
        d = full - c.prior_center
        # 参与求和的位：自由 ∧ 有中心 ∧ σ>0。三者都不满足就**不加这一项**，
        # 而不是构造 inf 让它自然为 0 —— 后者在 `0*inf` / `inf*inf` 处会出 nan。
        mask = (~c.fixed) & c.has_prior & (c.sigma > 0)
        d2 = np.where(mask, d * d, 0.0)
        sig = np.where(mask, c.sigma, 1.0)
        return c.prior_weight * 0.5 * np.sum(d2 / (sig * sig))

    def likelihood(x):
        tiny = np.finfo(np.float64).tiny
        return (-np.sum(np.log(np.maximum(intensity_data(x), tiny)))
                + c.n_data * np.log(np.maximum(np.mean(intensity_mc(x)), tiny))
                + fraction_penalty(x) + prior_penalty(x))

    return (intensity_data, intensity_mc, likelihood, fraction_penalty,
            prior_penalty)


# ------------------------------------------------------------------ 自检
def _rel(a, b):
    a, b = onp.asarray(a), onp.asarray(b)
    return float(onp.abs(a - b).max() / max(onp.abs(b).max(), 1e-300))


def _fd_grad(f, x, eps=1e-6):
    """中心差分。参数是**实数**，所以这里没有 jax 复梯度的共轭约定问题 ——
    那正是"把复耦合拆成 const/theta 两个实参"的额外好处之一。
    """
    x = onp.asarray(x)
    g = onp.zeros(x.size)
    for i in range(x.size):
        e = onp.zeros_like(x)
        e[i] = eps
        g[i] = (float(f(x + e)) - float(f(x - e))) / (2 * eps)
    return g


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_dir")
    ap.add_argument("--basis", default="both",
                    choices=["both", "cartesian", "helicity_cascade"])
    ap.add_argument("--n-data", type=int, default=0)
    ap.add_argument("--n-mc", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="grad/HVP 有限差分自检")
    ap.add_argument("--frac-weight", type=float, default=None,
                    help="覆盖 case.toml 的 fraction_penalty（0 = 关）")
    ap.add_argument("--frac-target", type=float, default=None,
                    help="覆盖 case.toml 的 fraction_target（kk_dis 用 1.1）")
    ap.add_argument("--prior-weight", type=float, default=None,
                    help="覆盖 case.toml 的 prior_penalty（0 = 关，1 = 标准高斯）")
    ap.add_argument("--fit", action="store_true", help="短跑一次 L-BFGS-B")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--gpu", action="store_true",
                    help="要求 jax 看到 GPU（看不到就报错，不静默降级）")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    devs = jax.devices()
    if args.gpu and not any(d.platform == "gpu" for d in devs):
        raise SystemExit("--gpu 要求 GPU，但 jax 只看到 %s" % (devs,))

    case_dir = os.path.abspath(args.case_dir)
    bases = (["cartesian", "helicity_cascade"] if args.basis == "both"
             else [args.basis])
    out = {"case": os.path.basename(case_dir),
           "dir": case_dir,
           "devices": [str(d) for d in devs],
           "jax": jax.__version__, "x64": bool(jax.config.jax_enable_x64)}

    loaded = {}
    for b in bases:
        c = Case(case_dir, b, args.n_data, args.n_mc)
        if args.frac_weight is not None:
            c.frac_weight = float(args.frac_weight)
        if args.frac_target is not None:
            c.frac_target = float(args.frac_target)
        if args.prior_weight is not None:
            c.prior_weight = float(args.prior_weight)
        (inten, inten_mc, lik, frac_pen,
         prior_pen) = make_functions(c)
        loaded[b] = {"case": c, "intensity": inten, "intensity_mc": inten_mc,
                     "likelihood": lik, "fraction_penalty": frac_pen}
        out.setdefault("setup", {})[b] = {
            "families": [f["name"] for f in c.families],
            "n_ch": sum(f["n_ch"] for f in c.families),
            "n_free": int(c.free_idx.size), "n_data": c.n_data,
            "n_mc": c.n_mc, "k": c.families[0]["k"],
            "dtype": "complex128" if c.is_complex else "float64",
            "sources": {f["name"]: os.path.relpath(f["source"], case_dir)
                        for f in c.families},
            # 份额罚项的开关与目标值必须出现在输出里：否则"罚项有没有生效"
            # 只能靠翻 case.toml，而 run 之间的差异会被误当成物理。
            "fraction_penalty": c.frac_weight,
            "fraction_target": c.frac_target,
            "fraction_prefix": c.frac_prefix,
            # 单族时 f_total ≡ 1，罚项是个常数 —— 明确标出来，
            # 免得有人对着"|g|=0"去找 bug。
            "fraction_active": bool(c.frac_weight) and len(c.families) > 1,
            # 先验：权重、有多少项真的有 σ（σ>0 且自由）、σ 的量级
            "prior_penalty": c.prior_weight,
            "prior_terms": int(((c.sigma > 0) & (~c.fixed)).sum()),
            "prior_sigma_range": (
                [float(c.sigma[(c.sigma > 0) & (~c.fixed)].min()),
                 float(c.sigma[(c.sigma > 0) & (~c.fixed)].max())]
                if ((c.sigma > 0) & (~c.fixed)).any() else []),
        }

    # ⚠️ 每个 basis 有自己的 `x0`：逐道归一化把 `free_params.toml` 的原始值
    # 换算到各自的参数化坐标，两边的 `param_scale` 不同（每份 cache 的
    # `mean|T|` 不同）。混用等于拿 A 坐标的数喂 B 的似然 —— 不会报错，
    # 只会给出一个看似合理的错数字。
    x0_of = {b: onp.asarray(loaded[b]["case"].initial()) for b in bases}
    x0 = x0_of[bases[0]]
    rng = onp.random.default_rng(0)
    x_alt = x0 * 0.37 + 0.02 * rng.normal(size=x0.size)

    # ---- 1) 跨表象：**不在这一层比**
    #
    # 两份 cache 的逐事例恒等式 `|T_x|²+|T_y|² == |W_{+1}|²+|W_{-1}|²` 是
    # `EPS_A` 的性质，与参数化无关 —— 所以它属于**cache 层**，
    # 由 `agent/likelihood/verify/verify_math.py` 的两个张量直接验（不经 `Case`、不经耦合）。
    #
    # 曾经在这里比过"同一 x 下两基 I 相同"，那需要先乘跨表象标定常数 `c_i`。
    # 但 `c_i` 是**cache 构建期**的事（`case.py --only calibrate` 写进
    # index.toml），likelihood 层不该读它、更不该乘它 —— 见 `math.md` §4.1。
    # 去掉之后，两基的 `g_i` 坐标不再可比，这一层就不该有跨基判据。

    # ---- 2) 有限性 / 量级（L3）
    san = {}
    for b in bases:
        xb = x0_of[b]
        i = onp.asarray(loaded[b]["intensity"](xb))
        v = float(loaded[b]["likelihood"](xb))
        san[b] = {"likelihood": v, "I_min": float(i.min()),
                  "I_max": float(i.max()),
                  "finite": bool(onp.isfinite(i).all() and onp.isfinite(v))}
    out["sanity"] = san

    # ---- 3) grad / HVP 自检
    if args.check:
        chk = {}
        for b in bases:
            lik = loaded[b]["likelihood"]
            gfun = jit(grad(lik))
            xb = x0_of[b]
            g = onp.asarray(gfun(xb))
            vec = onp.asarray(rng.normal(size=xb.size))
            hv = onp.asarray(jit(lambda v: jvp(gfun, (xb,), (v,))[1])(vec))
            eps = 1e-6
            fd = (onp.asarray(gfun(xb + eps * vec))
                  - onp.asarray(gfun(xb - eps * vec))) / (2 * eps)
            chk[b] = {"grad_vs_fd_rel": _rel(g, _fd_grad(lik, xb)),
                      "hvp_vs_fd_rel": _rel(hv, fd),
                      "hvp_max": float(onp.abs(hv).max())}
        out["derivative_check"] = chk

    # ---- 4) 计时（先编译，再只量执行）
    #
    # ⚠️ 必须等**梯度**也 ready：异步分发下 `v.block_until_ready()` 只等前半个
    # 计算，测出来的"value+grad"其实是"value"的时间，会系统性偏小 2 倍。
    timing, throughput = {}, {}
    n_ev = loaded[bases[0]]["case"].n_data + loaded[bases[0]]["case"].n_mc
    for b in bases:
        lik = loaded[b]["likelihood"]
        f = jit(lambda x: (lik(x), grad(lik)(x)))
        jax.block_until_ready(f(x0))          # 触发编译并等待
        t0 = time.time()
        out_last = None
        for _ in range(args.iters):
            out_last = f(x0)                  # 异步分发，不等待
        jax.block_until_ready(out_last)       # 只等最后一次，前面必然已完成
        dt = (time.time() - t0) / args.iters
        timing[b] = dt
        throughput[b] = n_ev / dt
    out["seconds_per_value_grad"] = timing
    out["events_per_s_value_grad"] = throughput

    # ---- 5) 短跑优化器
    if args.fit:
        from scipy.optimize import minimize
        b = bases[-1]
        lik = loaded[b]["likelihood"]
        gfun = jit(grad(lik))
        t0 = time.time()
        res = minimize(lambda x: float(lik(x)), x0,
                       jac=lambda x: onp.asarray(gfun(x)),
                       method="L-BFGS-B", bounds=loaded[b]["case"].bounds(),
                       options={"maxiter": args.iters})
        out["fit"] = {"basis": b, "success": bool(res.success),
                      "nit": int(res.nit), "nfev": int(res.nfev),
                      "f0": float(res.fun), "seconds": round(time.time() - t0, 3),
                      "note": "短跑，未收敛是预期的"}
        os.makedirs(os.path.join(case_dir, "output"), exist_ok=True)
        onp.save(os.path.join(case_dir, "output", "fitted_%s.npy" % b),
                 onp.asarray(res.x))

    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
