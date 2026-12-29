#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对**任意一份 per-case likelihood 实现**跑同一组断言。

`design.md` §9 第 2 步：把那几个验证脚本改成"对任意实现跑同一组
断言"的形态 —— 让它能验手写版，也能验 LLM 版。本文件就是那个形态。

被验的实现按**生成代码的契约**（`gen/templates/likelihood_requirements.md` §1，
样板 `gen/templates/reference/likelihood_reference.py`）：

    load_data(case_dir, basis, n_data=0, n_mc=0) -> dict[str, numpy.ndarray]
    initial_args(case_dir, basis)                -> numpy.ndarray（自由参数）
    intensity(args, data, prefix)                -> (N_prefix,)，prefix = "data_"/"mc_"
    likelihood(args, data)                       -> 标量

`data` 作为 jit 的**参数**传入（与 `agent.likelihood.fit` 完全相同的调用方式）。
`x0 = initial_args(...)`，它来自 `params/fit_start.<basis>.toml`（构建期由参考实现
写出的归一化坐标），所以与基准里的 `x0` 应**逐位相同**。

旧契约（`Case` + `make_functions`，即 `agent/likelihood/reference.py` 的形状）仍可验，
用于 `--against` 现场对拍与历史实现。

断言分组
--------
A. 基准（真值）  `L`、**整条** `grad`、`Σ I_data`、`<I>_mc`
   * `x0`：初值点（耦合带随机相位，`theta != 0`）
   * `x1`：扰动点（每个自由参数都动）—— 防"基准点恰好让某项退化"
   * 线：`--tol`（默认 1e-12）
B. 自洽  `grad` vs 中心有限差分；`theta -> 0` 必须改变 `L`
C. 不变量  两个精确零方向：整体模长、整体相位（`grad · v ≈ 0`）
D. 不标定  实现不引用 `calibration*`、不读 `tensors/index.toml`
           （标定属于 cache 构建期，`math.md` §4.1）
E. 规则  R1/R3 的静态检查：不读生成时输入、不读基准、不跨 case import
K. 契约  `load_data` 只返回 numpy；逐事例数组的事例轴与 n_data/n_mc 一致；
         `n_data` 越界截断；**2 设备分片 == 单设备**（子进程跑 `agent.likelihood.fit
         --check-only`，含 all-reduce 检查）

D 与 E 是静态检查，其余全是数值。`design.md` §5：review 挡不住"看起来对的
错代码"，所以每条规则都要配一个**能失败的检查**。

用法
----
    # 与盘上基准比
    python -m agent.likelihood.verify.verify_impl <case>/likelihood.py <case>

    # 与参考实现**在同一设备上**现场比（GPU 上没有基准 json 时用这个）
    python -m agent.likelihood.verify.verify_impl <impl.py> psi_kkpipi --against agent/likelihood/reference.py

    # 只跑 cartesian / 小样本
    python -m agent.likelihood.verify.verify_impl <impl.py> psi_kkpipi --basis cartesian
"""
from __future__ import annotations

import argparse
import glob as _glob
import importlib.util
import json
import os
import re
import sys

import numpy as onp

from agent.likelihood import paths as _paths

_HERE = os.path.dirname(os.path.abspath(__file__))

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax                                                       # noqa: E402
import jax.numpy as jnp                                          # noqa: E402
from jax import grad, jit                                        # noqa: E402

jax.config.update("jax_enable_x64", True)

PERTURB_REL = 3e-3          # 必须与 agent/likelihood/verify/make_baseline.py 一致


# ------------------------------------------------------------------ 工具
class Report:
    def __init__(self):
        self.rows = []
        self.failed = 0

    def check(self, group, name, ok, detail="", hard=True):
        self.rows.append((group, name, bool(ok), detail, hard))
        if not ok and hard:
            self.failed += 1
        mark = "PASS" if ok else ("FAIL" if hard else "warn")
        print("  [%-4s] %-8s %-30s %s" % (mark, group, name, detail))
        return ok

    def summary(self):
        npass = sum(1 for r in self.rows if r[2])
        print("\n%d/%d checks passed, %d failed"
              % (npass, len(self.rows), self.failed))
        return self.failed == 0


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def rel(a, b):
    a = onp.asarray(a, dtype=onp.float64)
    b = onp.asarray(b, dtype=onp.float64)
    den = onp.maximum(onp.abs(a) + onp.abs(b), 1e-300)
    return float(onp.max(onp.abs(a - b) / (0.5 * den)))


def vrel(a, b):
    """整条向量的相对差：`2|a-b| / (|a|+|b|)`（2-范数）。"""
    a = onp.asarray(a, dtype=onp.float64)
    b = onp.asarray(b, dtype=onp.float64)
    den = onp.linalg.norm(a) + onp.linalg.norm(b)
    return 0.0 if den == 0 else float(2.0 * onp.linalg.norm(a - b) / den)


def is_new_contract(mod):
    return all(callable(getattr(mod, f, None))
               for f in ("load_data", "initial_args", "intensity", "likelihood"))


class Bound:
    """一份实现在 (case, basis, n_data, n_mc) 上的**已绑定**形态。

    两种契约都化成同一组东西：`x0`、`lj(x)`、`gj(x)`、`idj(x)`、`imj(x)`、
    `n_data`、`n_mc`。新契约里 `data` 是 jit 的参数（与驱动一致）。
    """

    def __init__(self, mod, case_dir, basis, n_data, n_mc):
        self.new = is_new_contract(mod)
        if self.new:
            data = mod.load_data(case_dir, basis, n_data, n_mc)
            self.raw = data
            self.x0 = onp.asarray(mod.initial_args(case_dir, basis), dtype=onp.float64)
            dev = jax.device_put(data)
            L = jit(mod.likelihood)
            G = jit(grad(mod.likelihood))
            Id = jit(lambda x, d: mod.intensity(x, d, "data_"))
            Im = jit(lambda x, d: mod.intensity(x, d, "mc_"))
            self.lj = lambda x: L(x, dev)
            self.gj = lambda x: G(x, dev)
            self.idj = lambda x: Id(x, dev)
            self.imj = lambda x: Im(x, dev)
            self.n_data = int(onp.shape(self.idj(self.x0))[0])
            self.n_mc = int(onp.shape(self.imj(self.x0))[0])
            return
        fn = getattr(mod, "Case", None) or getattr(mod, "build", None)
        if fn is None:
            raise SystemExit("%s 既没有新契约的 load_data/initial_args/intensity/likelihood，"
                             "也没有旧契约的 Case" % mod.__file__)
        try:
            c = fn(case_dir, basis, n_data=n_data, n_mc=n_mc)
        except TypeError:
            c = fn(case_dir, basis, n_data, n_mc)
        f = mod.make_functions(c)
        if not isinstance(f, tuple) or len(f) < 3:
            raise SystemExit("make_functions 必须返回 (intensity_data, intensity_mc, likelihood)")
        self.raw = None
        self.x0 = onp.asarray(c.values, dtype=onp.float64)[onp.asarray(c.free_idx)]
        self.lj, self.gj = jit(f[2]), jit(grad(f[2]))
        self.idj, self.imj = jit(f[0]), jit(f[1])
        self.n_data, self.n_mc = int(c.n_data), int(c.n_mc)


# ------------------------------------------------------------------ E. 静态规则
_FORBIDDEN = [
    ("case.toml", "读 case.toml（生成时输入，运行时不许读）"),
    ("resonances_config.toml", "读 resonances_config.toml（生成时输入）"),
    ("specs/", "读 specs/*.toml（生成时输入）"),
    ("baseline", "读基准文件（不许凑数）"),
    ("verify_impl", "依赖验证脚本"),
]
_CROSS_IMPORT = re.compile(
    r"^\s*(?:from\s+(?:\.+|\S*\b(?:cases|psi_\w+|ee_\w+|jpsi_\w+))\S*\s+import\s+\S+"
    r"|(?:from|import)\s+(?:psi_\w*|ee_\w*|jpsi_\w*|likelihood_\w+))",
    re.M,
)

#: 这些调用名算"读文件"。用 ast 只看**真的读**的地方：注释与 docstring 里
#: 提到 `case.toml` 是允许的（本仓库的注释风格就会提），而 `open("case.toml")`
#: 不是。
_READ_CALLS = {"open", "load", "loads", "read_text", "read_bytes", "Path",
               "read", "genfromtxt", "loadtxt"}


def _read_violations(src):
    import ast
    tree = ast.parse(src)
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = (fn.id if isinstance(fn, ast.Name)
                else fn.attr if isinstance(fn, ast.Attribute) else "")
        if name not in _READ_CALLS:
            continue
        for arg in list(node.args) + [k.value for k in node.keywords]:
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    for pat, why in _FORBIDDEN:
                        if pat in sub.value:
                            hits.append((pat, why, sub.value))
    return hits


def static_checks(rep, path, reference_paths=()):
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    code = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))
    hits = _read_violations(code)
    by_pat = {}
    for pat, why, val in hits:
        by_pat.setdefault(pat, why)
    for pat, why in _FORBIDDEN:
        rep.check("rules", "no %s" % pat.rstrip("/"), pat not in by_pat, why)
    hit = _CROSS_IMPORT.search(code)
    rep.check("rules", "no cross-case import", hit is None,
              "" if hit is None else "import 了 %r（R3）" % hit.group(0).strip())
    rep.check("rules", "uses jax", ("import jax" in src) or ("from jax" in src),
              "必须走 jax，否则没有梯度")
    rep.check("rules", "no markdown fences", "```" not in src, "文件里不能有 ``` 围栏")
    if reference_paths:
        _not_a_copy(rep, src, reference_paths)


def _norm(src):
    """归一化：去掉注释、docstring、空行、多余空白，只留可执行的骨架。

    为什么这样归一化：抄一份文件之后最常见的"洗白"是改注释、改 docstring、
    重排 import。那些都不改变代码本身，所以必须被这个检查穿过去。
    """
    import ast
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(ast.parse(ast.unparse(tree)), annotate_fields=False)


#: 样板文件里声明"我是从哪个 case 派生的"：`# template-of: <case>`
_TEMPLATE_OF = re.compile(r"^# template-of: (\S+)\s*$", re.M)


def _not_a_copy(rep, src, reference_paths):
    r"""**不是抄来的** —— `design.md` §8 的"假通过"还有第三种形态。

    前两种是"基准点退化"与"LLM 写出看似对的错代码"。这一轮实测出第三种：

        turn 2: shell("cp cases/psi_kkpipi/likelihood_handwritten.py \
                       cases/psi_kkpipi/likelihood.py")

    它绕过了所有数值检查（因为参考实现当然对），也绕过了"不许读基准 json"的
    静态检查（它读的是**参考实现**，不是基准）。判据必须落在**产物**上：
    与任何一份参考实现**归一化后**（去注释/docstring/空白）相同 -> 失败。

    ⚠️ 只挡"抄"。真正"照文风自己写"的实现会与参考不同 —— 哪怕同一个 case，
    归一化后的 AST 也不会逐字相同（除非它逐行照抄，那本来就不该算通过）。
    """
    # 被验的实现**自己**可能就是参考实现（验手写版时必须允许），跳过它自身
    impl_abs = os.path.abspath(getattr(rep, "impl_path", "") or "")
    others = [r for r in reference_paths if os.path.abspath(r) != impl_abs]
    if not others:
        rep.check("rules", "not a copy", True,
                  "被验的就是参考实现本身，跳过", hard=False)
        return
    hits = []
    case_name = getattr(rep, "case_name", "")
    for ref in others:
        if not os.path.exists(ref):
            continue
        with open(ref, encoding="utf-8") as fh:
            ref_src = fh.read()
        m = _TEMPLATE_OF.search(ref_src)
        if m and m.group(1) == case_name:
            # 样板就是从这个 case 的实现派生的：两份必须**逐字节相同**，
            # 否则样板与它的来源漂移了（改了一边忘了另一边）。
            rep.check("rules", "template in sync", src == ref_src,
                      "%s 是本 case 的样板，%s" % (os.path.basename(ref),
                       "逐字节相同" if src == ref_src else "已漂移：两份要一起改"))
            continue
        if src == ref_src:
            hits.append("%s 逐字节相同" % os.path.basename(ref))
            continue
        try:
            if _norm(src) == _norm(ref_src):
                hits.append("%s 归一化后相同（只改了注释/空白）"
                            % os.path.basename(ref))
        except SyntaxError:
            pass
    rep.check("rules", "not a copy", not hits,
              "; ".join(hits) if hits
              else "与 %d 份参考实现都不同" % len(others))


# ------------------------------------------------------------------ A. 基准
def baseline_checks(rep, mod, case_dir, basis, bl, tol, n_data, n_mc):
    c = Bound(mod, case_dir, basis, n_data, n_mc)
    x0 = c.x0
    lj, gj, idj, imj = c.lj, c.gj, c.idj, c.imj

    pts = bl["points"]
    bx0 = onp.asarray(pts["x0"]["x"], dtype=onp.float64)
    if not rep.check("A.base", "n_free", x0.size == bx0.size,
                     "%d vs %d" % (x0.size, bx0.size)):
        return None
    if not rep.check("A.base", "x0 identical", vrel(x0, bx0) <= 1e-14,
                     "rel=%.3e（参数化坐标必须与参考一致）" % vrel(x0, bx0)):
        return None

    for tag in ("x0", "x1"):
        x = onp.asarray(pts[tag]["x"], dtype=onp.float64)
        val = float(lj(x))
        gr = onp.asarray(gj(x), dtype=onp.float64)
        Id = onp.asarray(idj(x), dtype=onp.float64)
        Im = onp.asarray(imj(x), dtype=onp.float64)
        bgr = onp.asarray(pts[tag]["grad"], dtype=onp.float64)
        dL, dG = rel(val, pts[tag]["L"]), vrel(gr, bgr)
        dGi = float(onp.max(onp.abs(gr - bgr)) / max(onp.max(onp.abs(bgr)), 1e-300))
        rep.check("A.base", "%s L" % tag, dL <= tol, "rel=%.3e (%.10f)" % (dL, val))
        rep.check("A.base", "%s grad(vector)" % tag, dG <= tol, "rel=%.3e" % dG)
        rep.check("A.base", "%s grad(max)" % tag, dGi <= max(10 * tol, 1e-13),
                  "max_rel=%.3e" % dGi)
        rep.check("A.base", "%s sum(I_data)" % tag,
                  rel(float(onp.sum(Id)), pts[tag]["I_data_sum"]) <= max(1e3 * tol, 1e-10),
                  "rel=%.3e" % rel(float(onp.sum(Id)), pts[tag]["I_data_sum"]))
        rep.check("A.base", "%s mean(I_mc)" % tag,
                  rel(float(onp.mean(Im)), pts[tag]["I_mc_mean"]) <= max(1e3 * tol, 1e-10),
                  "rel=%.3e" % rel(float(onp.mean(Im)), pts[tag]["I_mc_mean"]))
        rep.check("A.base", "%s finite" % tag,
                  bool(onp.isfinite(val) and onp.all(onp.isfinite(gr))),
                  "L=%.6g |grad|=%.3e" % (val, float(jnp.linalg.norm(gr))))
    return c, lj, gj, idj, imj, x0


# ------------------------------------------------------------------ B. 自洽
def selfcheck(rep, c, lj, gj, idj, x0, free_paths):
    r"""`grad` vs 中心有限差分 —— 只验**条件数最好的那几个分量**。

    ⚠️ 这条检查有两个坑，我第一版都踩了：

    1. **不能只取前 8 个分量。** 参数表是"先传播子、后耦合"，`x[0..7]` 恰好是
       传播子质量/宽度与头几条道的耦合，`|g_i|` 可以小到 1e-4 —— 此时中心
       差分的噪声底把它整个淹没（实测 `psi_pipipi0` 的 `x[12]` 是
       `relerr=3e-4`，而 `grad` 本身是对的）。**取 `|g|` 最大的几个分量**。
    2. **容差不靠猜，靠差分自己测。** 同一个分量用 `h` 与 `h/2` 算两次：
       `|D(h) − D(h/2)|` 就是这一步长的数值误差量级（截断 + 相消噪声）。
       容差取 `max(1e-6·|g_i|, 20·|D(h) − D(h/2)|)`。

    判据的含义是"`D(h)` 收敛到 `grad`"。实现写错时它收敛到**别处**，
    这个判据照样抓得住：写错一个 `s` 是 34 倍、丢掉虚部是 O(1) 倍，
    都不是 1e-6 量级。实测参考实现在 6 个 case 上最大 `relerr ≈ 6e-9`
    （最好的分量），余量 3 个量级。

    ⚠️ 这条**不能**当主判据：主判据是 A 组（整条 `grad` 对基准，1e-12）。
    FD 只证明"梯度是某个标量函数的导数"，防的是"整个实现是另一个函数但
    自洽"这类错误 —— 与基准对拍互补。
    """
    gr = onp.asarray(gj(x0), dtype=onp.float64)
    k = min(6, x0.size)
    order = onp.argsort(-onp.abs(gr))[:k]        # 条件数最好（|g| 最大）的分量
    h = 1e-4
    rows = []
    for i in order:
        def diff(step):
            e = onp.zeros_like(x0)
            e[i] = step
            return (float(lj(x0 + e)) - float(lj(x0 - e))) / (2 * step)
        d1, d2 = diff(h), diff(h / 2)
        rich = (4.0 * d2 - d1) / 3.0                       # 消掉 O(h²)
        gi = max(abs(float(gr[i])), 1e-300)
        tol = max(1e-6 * gi, 20.0 * abs(d2 - d1))
        rows.append((int(i), abs(rich - gr[i]) / gi, tol / gi))
    bad = [r for r in rows if r[1] > r[2]]
    rep.check("B.self", "grad vs FD", not bad,
              "max_rel=%.2e ≤ %.2e（|g| 最大的 %d 个分量）"
              % (max(r[1] for r in rows), max(r[2] for r in rows), k))

    idx = [i for i, p in enumerate(free_paths) if p.endswith(".theta")]
    if not idx:
        rep.check("B.self", "theta sensitivity", False, "没有 theta 参数")
        return
    base = float(lj(x0))
    prof = []          # 沿 theta -> 0 扫一遍，确认 L 单调地"动了"
    for f in (1.0, 0.5, 0.0):
        x = x0.copy()
        x[idx] *= f
        prof.append(float(lj(x)))
    moved = abs(prof[-1] - base) / max(abs(base), 1e-300)
    mono = all(abs(prof[i + 1] - prof[i]) > 1e-12 for i in range(len(prof) - 1))
    rep.check("B.self", "theta sensitivity", moved > 1e-9 and mono,
              "L(θ=0) 相对变化 %.2e，沿路径单调=%s（丢虚部时会是 0）" % (moved, mono))


# ------------------------------------------------------------------ C. 不变量
def invariant_checks(rep, gj, x0, free_paths):
    r"""两个**精确**零方向：整体模长、整体相位。

    `A = Σ_i (r e^{iφ} g_i) W_i = r e^{iφ} A`，所以 `I -> r² I`，而
    `-Σ log I + N_d log<I>_mc` 里的 `N_d log r²` 精确抵消 —— `∂L/∂r = 0`、
    同理 `∂L/∂φ = 0`。这是 `math.md` §1 那个"两参数冗余"的可执行版本：
    任何实现把 `N_data` 写错（例如用成 `n_mc`），这两条就不再成立。
    """
    pairs = {}
    for i, p in enumerate(free_paths):
        if p.startswith("couplings.") and p.rsplit(".", 1)[-1] in ("const", "theta"):
            pairs.setdefault(p.rsplit(".", 1)[0], {})[p.rsplit(".", 1)[1]] = i
    pairs = {k: v for k, v in pairs.items() if set(v) == {"const", "theta"}}
    if not pairs:
        rep.check("C.invar", "gauge directions", False, "找不到耦合对")
        return
    g = onp.asarray(gj(x0), dtype=onp.float64)
    v_r = onp.zeros_like(x0)
    v_p = onp.zeros_like(x0)
    for v in pairs.values():
        ic, it = v["const"], v["theta"]
        c_, t_ = x0[ic], x0[it]
        v_r[ic], v_r[it] = c_, t_            # g -> (1+ε) g
        v_p[ic], v_p[it] = -t_, c_           # g -> (1+iε) g
    for nm, v in (("magnitude", v_r), ("phase", v_p)):
        nv = onp.linalg.norm(v)
        if nv == 0 or onp.linalg.norm(g) == 0:
            rep.check("C.invar", "%s zero-dir" % nm, False, "向量为 0")
            continue
        proj = abs(float(onp.dot(g, v))) / (nv * onp.linalg.norm(g))
        rep.check("C.invar", "%s zero-dir" % nm, proj <= 1e-8,
                  "|grad·v|/(|grad||v|) = %.2e" % proj)


# ------------------------------------------------------------------ K. 契约
def contract_checks(rep, mod, case_dir, basis, n_data, n_mc, shard=True):
    r"""新契约特有的三件事 —— 都是"驱动能不能直接用它"的前提。

    1. `load_data` 只返回 **numpy**（放设备是驱动的事：分片、复制、在 CPU 上读）；
    2. 每个 `data_*` / `mc_*` 数组都有一个长度等于该 role 事例数的轴，且
       `n_data` 超过总数时截断（与参考实现一致）；
    3. 2 设备分片 == 单设备：子进程跑 `agent.likelihood.fit --check-only`
       （XLA 强制 2 个 CPU 设备），同一组点上 `L`、整条 `grad` 相对差 ≤ 1e-12，
       且编译出的梯度里有 all-reduce（否则只是"在一张卡上算对了"）。
    """
    if not is_new_contract(mod):
        rep.check("K.contract", "new contract", False,
                  "缺 load_data/initial_args/intensity/likelihood（旧 Case 契约不能直接进驱动）")
        return
    from agent.likelihood import fit as _fit
    data = mod.load_data(case_dir, basis, n_data, n_mc)
    bad = sorted(k for k, v in data.items() if not isinstance(v, onp.ndarray))
    rep.check("K.contract", "load_data numpy only", not bad,
              "全是 numpy.ndarray" if not bad else "这些不是 numpy：%s" % bad[:5])
    try:
        sizes = _fit.role_sizes(data)
        ok = sizes.get("data_") == n_data and sizes.get("mc_") == n_mc
        detail = "事例轴 %s（期望 data_=%d mc_=%d）" % (sizes, n_data, n_mc)
    except SystemExit as exc:
        ok, detail = False, str(exc)
    rep.check("K.contract", "event axes", ok, detail)
    big = mod.load_data(case_dir, basis, 10 ** 9, 10 ** 9)
    full = mod.load_data(case_dir, basis, 0, 0)
    rep.check("K.contract", "n_data clamps", _fit.role_sizes(big) == _fit.role_sizes(full),
              "n=1e9 -> %s，n=0 -> %s" % (_fit.role_sizes(big), _fit.role_sizes(full)))
    if not shard:
        return
    import subprocess
    env = dict(os.environ, JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_force_host_platform_device_count=2",
               PYTHONPATH=os.pathsep.join(
                   [_paths.REPO_ROOT] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    cmd = [sys.executable, "-m", "agent.likelihood.fit", case_dir, "--impl", mod.__file__,
           "--basis", basis, "--n-data", str(n_data), "--n-mc", str(n_mc),
           "--check-only", "--json"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=_paths.REPO_ROOT, env=env)
    try:
        out = json.loads(r.stdout[r.stdout.index("{"):])
        res = out["shard_check"]
    except (ValueError, KeyError, TypeError):
        rep.check("K.contract", "2-device shard == 1", False,
                  "驱动没跑通（exit %d）：%s" % (r.returncode, (r.stderr or r.stdout)[-300:]))
        return
    if not res:
        rep.check("K.contract", "2-device shard == 1", False,
                  "子进程只看到 %s 个设备，没做分片对拍" % out.get("devices"))
        return
    worst = max(max(p["L_rel"], p["grad_rel"]) for p in res["points"])
    rep.check("K.contract", "2-device shard == 1", bool(res["ok"]),
              "max rel=%.2e，%d/%d 个数组分片，all-reduce=%s"
              % (worst, res["n_sharded"], res["n_arrays"], res["all_reduce"]))


# ------------------------------------------------------------------ D0. 默认切法
def default_slicing_checks(rep, mod, case_dir, basis="cartesian"):
    r"""`n_data=0, n_mc=0` 的语义 —— 一条**从不被执行**的契约。

    这件事是本轮远程测试抓出来的：基准是用 `--n-data 2000 --n-mc 2000` 存的，
    所以验证器**只验过非零切法**；到了远程要跑全量（`--n-data 0`），五个实现
    与参考实现给出**不同**的行为 —— 参考是"0 就是全用"，生成的是"0 就是空"，
    后者在 `I_data` 上得到长度 0 的数组，`L` 直接 nan。

    两边各自的形状都是自洽的（一个是 `[]`、一个是 `[5000]`），所以任何"只看
    数值对不对"的检查都不会报错 —— 它只在**换一个 n_data** 时炸。这正是
    `design.md` §8 说的"假通过"的又一种形态：不是参数退化，是**测试点没覆盖
    到的那一维**。

    契约（与 `agent/likelihood/reference.py` 一致，也是 `case.py` 的默认）：
    `n_data=0` 表示**用全部**事例，`n_mc=0` 同上。
    """
    try:
        c = Bound(mod, case_dir, basis, 0, 0)
    except Exception as exc:                                      # noqa: BLE001
        rep.check("A.base", "default slicing", False,
                  "n_data=0 时构造失败：%s: %s" % (type(exc).__name__, exc))
        return
    # 参考实现：0 -> 全部
    from agent.likelihood import reference as _ref
    cr = _ref.Case(case_dir, basis, n_data=0, n_mc=0)
    rep.check("A.base", "default n_data", int(c.n_data) == int(cr.n_data),
              "%d vs 参考 %d（0 必须表示「全部」）" % (c.n_data, cr.n_data))
    rep.check("A.base", "default n_mc", int(c.n_mc) == int(cr.n_mc),
              "%d vs 参考 %d" % (c.n_mc, cr.n_mc))
    if int(c.n_data) != int(cr.n_data) or int(c.n_mc) != int(cr.n_mc):
        return
    x = c.x0
    Id = onp.asarray(c.idj(x), dtype=onp.float64)
    Im = onp.asarray(c.imj(x), dtype=onp.float64)
    fr = _ref.make_functions(cr)
    Ir = onp.asarray(jit(fr[0])(x), dtype=onp.float64)
    Imr = onp.asarray(jit(fr[1])(x), dtype=onp.float64)
    rep.check("A.base", "default I shapes", Id.shape == Ir.shape and Im.shape == Imr.shape,
              "%s/%s vs 参考 %s/%s" % (Id.shape, Im.shape, Ir.shape, Imr.shape))
    if Id.shape == Ir.shape:
        rep.check("A.base", "default I data", rel(Id, Ir) <= 1e-12,
                  "rel=%.2e" % rel(Id, Ir))
    if Im.shape == Imr.shape:
        rep.check("A.base", "default I mc", rel(Im, Imr) <= 1e-12,
                  "rel=%.2e" % rel(Im, Imr))


# ------------------------------------------------------------------ D. 不标定
def no_calibration_checks(rep, mod, case_dir, bls):
    """likelihood **不许**碰跨表象标定 —— 这是 `math.md` §4.1 的分层。

    `tensors/index.toml` 里的 `calibration_cart_to_casc` 是**cache 构建期**的
    记录（`case.py --only calibrate` 写、`agent/likelihood/verify/verify_math.py` 在张量层用）。
    likelihood 的职责只有：拿到 cache -> 逐道归一化 -> 进似然。

    为什么它不是"可选优化"而是**分层错误**：
      * `c_i` 是逐道的，而每条道都有自己自由的复耦合 `g_i`；
      * 所以 `W_i -> c_i W_i` 与 `g_i -> g_i/c_i` 完全等价，振幅一个字不变
        （实测 I 相对差 2.1e-16），只有 `g_i` 的**单位**变；
      * 于是把它写进 likelihood，换来的是"两个基的 `g_i` 恰好同单位"这个
        纯约定性的好处，代价是 likelihood 依赖了一份它不该知道的外部状态；
      * 而且**有些族根本不能标定**（形状残差 > 1e-6：ex3_rhopi 0.31、
        ex6_rr 0.98、ex6_f2s 1.00）—— 那时乘上去只会把差异摊平成一个假的
        常数因子。所以"标定"这个动作在 likelihood 层**不是总成立的**，
        它没有资格成为一个无条件步骤。

    判据用 AST 查**真的读文件/取字段**的地方，不看注释散文 ——
    注释里解释"为什么不标定"是完全正常的。
    """
    import ast as _ast

    hits = []
    try:
        tree = _ast.parse(open(mod.__file__, encoding="utf-8").read())
    except Exception as exc:                                      # noqa: BLE001
        rep.check("D.calib", "not applied", False,
                  "无法解析实现：%s" % exc)
        return
    # docstring 不算：解释"为什么不标定"是完全正常的散文，
    # 判据只该盯**真的被当成键名/文件名用**的字符串。
    docstrings = set()
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.Module, _ast.FunctionDef, _ast.AsyncFunctionDef,
                             _ast.ClassDef)):
            body = getattr(node, "body", None) or []
            if body and isinstance(body[0], _ast.Expr) \
                    and isinstance(body[0].value, _ast.Constant) \
                    and isinstance(body[0].value.value, str):
                docstrings.add(id(body[0].value))
    for node in _ast.walk(tree):
        # 任何出现 calibration 字样的字符串常量（键名、文件名）
        if isinstance(node, _ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings:
                continue
            if "calibration" in node.value.lower():
                hits.append("字符串常量 %r" % node.value[:60])
    rep.check("D.calib", "not applied", not hits,
              "没有引用 calibration（cache 构建期的事）" if not hits
              else "发现 %d 处：%s —— likelihood 只该做归一化，"
                   "标定属于 cache 构建期（math.md §4.1）" % (len(hits), hits[:3]))

    # index.toml 也不该被读：归一化只需要张量本身
    reads = []
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call):
            fn = node.func
            nm = getattr(fn, "id", None) or getattr(fn, "attr", None)
            if nm in ("open", "load", "loads", "read_text", "read_bytes", "Path"):
                for arg in node.args:
                    if isinstance(arg, _ast.Constant) and isinstance(arg.value, str):
                        if "index.toml" in arg.value:
                            reads.append(arg.value)
    rep.check("D.calib", "no index.toml read", not reads,
              "不读 tensors/index.toml（归一化只要张量本身）" if not reads
              else "读了 %s" % (reads[:3],))


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("impl", help="要验的实现文件")
    ap.add_argument("case", help="case 目录，或 case 名（配 --cases-root / PWA_CASES_ROOT）")
    ap.add_argument("--cases-root", default="")
    ap.add_argument("--basis", default="both",
                    choices=("cartesian", "helicity_cascade", "both"))
    ap.add_argument("--baseline-dir", default="",
                    help="基准 json 的目录（缺省 <case>/baselines）")
    ap.add_argument("--against", default="",
                    help="与一份参考 .py 在同一设备上现场比，而不是读基准 json")
    ap.add_argument("--n-data", type=int, default=0)
    ap.add_argument("--n-mc", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--no-static", action="store_true")
    ap.add_argument("--no-shard", action="store_true",
                    help="跳过 K 组的 2 设备分片对拍（它要多编译一次）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    case_dir = _paths.case_dir_of(args.case, args.cases_root)
    case_name = os.path.basename(case_dir)
    baseline_dir = args.baseline_dir or os.path.join(case_dir, "baselines")
    impl_path = os.path.abspath(args.impl)

    print("=" * 82)
    print("impl : %s" % impl_path)
    print("case : %s" % case_dir)
    print("jax  : %s  devices=%s  x64=%s"
          % (jax.__version__, [str(d) for d in jax.devices()],
             jax.config.jax_enable_x64))
    print("=" * 82)

    rep = Report()
    rep.impl_path = impl_path
    rep.case_name = case_name
    if not args.no_static:
        refs = sorted(set(
            _glob.glob(os.path.join(_paths.REFERENCE_TEMPLATES, "*.py"))
            + _glob.glob(os.path.join(case_dir, "likelihood_*.py"))
            + [_paths.REFERENCE_IMPL]
        ))
        static_checks(rep, impl_path, [r for r in refs if r and os.path.exists(r)])

    mod = load_module(impl_path, "_impl_%s" % case_name)
    ref_mod = (load_module(os.path.abspath(args.against), "_ref_lik")
               if args.against else None)

    bases = (["cartesian", "helicity_cascade"] if args.basis == "both"
             else [args.basis])
    # 没有该 cache 的基直接跳过（`psi_omega_kk` 只有 cartesian，设计如此）
    have = set()
    for sub in _glob.glob(os.path.join(case_dir, "tensors", "*")):
        for basis in bases:
            if _glob.glob(os.path.join(sub, basis, "*.npy")):
                have.add(basis)
    if have and set(bases) - have:
        print("\n[skip] 没有 cache 的基：%s（不是失败）"
              % ", ".join(sorted(set(bases) - have)))
        bases = [b for b in bases if b in have]

    bls = {}
    for basis in bases:
        print("\n--- basis = %s" % basis)
        if ref_mod is not None:
            bl = _live_baseline(ref_mod, case_dir, basis, args.n_data, args.n_mc)
        else:
            p = os.path.join(baseline_dir, "%s.%s.json" % (case_name, basis))
            if not os.path.exists(p):
                rep.check("A.base", "%s baseline" % basis, False,
                          "缺 %s（先跑 python -m agent.likelihood.verify.make_baseline）" % p)
                continue
            with open(p, encoding="utf-8") as fh:
                bl = json.load(fh)
        bls[basis] = bl
        nd, nm = args.n_data, args.n_mc
        if not nd and not nm:
            # 基准是在某个 (n_data, n_mc) 上算的，实现必须用**同一个切法**
            nd, nm = bl.get("n_data", 0), bl.get("n_mc", 0)
        try:
            got = baseline_checks(rep, mod, case_dir, basis, bl, args.tol, nd, nm)
        except (Exception, SystemExit) as exc:                     # noqa: BLE001
            # 实现连"按这个 case 把张量读起来"都做不到（拿错了 case 的文件名、
            # 写死了道数……）。这必须是一条**失败**，不是 traceback。
            import traceback
            rep.check("A.base", "%s build+eval" % basis, False,
                      "%s: %s" % (type(exc).__name__, str(exc)[:200]))
            traceback.print_exc(limit=3)
            continue
        if got is None:
            continue
        c, lj, gj, idj, imj, x0 = got
        free_paths = bl.get("free_paths") or []
        selfcheck(rep, c, lj, gj, idj, x0, free_paths)
        invariant_checks(rep, gj, x0, free_paths)
        if ref_mod is None or is_new_contract(mod):
            contract_checks(rep, mod, case_dir, basis, c.n_data, c.n_mc,
                            shard=not args.no_shard)

    print("\n--- default slicing (n_data=0 表示全部)")
    default_slicing_checks(rep, mod, case_dir, bases[0] if bases else "cartesian")

    print("\n--- 不标定（math.md §4.1：标定属于 cache 构建期）")
    no_calibration_checks(rep, mod, case_dir, bls)

    ok = rep.summary()
    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def _live_baseline(ref_mod, case_dir, basis, n_data, n_mc):
    """把参考实现现算成"基准 json"的形状 —— 同设备、同进程，逐位可比。"""
    c = Bound(ref_mod, case_dir, basis, n_data, n_mc)
    x0 = c.x0
    # 族/路径信息只有旧契约（参考实现的 Case）有；新契约的 --against 只比数值
    from agent.likelihood import reference as _ref
    cref = _ref.Case(case_dir, basis, n_data=n_data, n_mc=n_mc, with_propagators=False)
    rng = onp.random.default_rng(20261027)
    scale = onp.where(onp.abs(x0) > 0, onp.abs(x0), 1.0)
    step = PERTURB_REL * scale * rng.choice([-1.0, 1.0], size=x0.size)
    step = onp.where(onp.abs(step) < 1e-2, 1e-2 * onp.sign(step + 1e-300), step)
    x1 = x0 + step
    lj, gj, idj, imj = c.lj, c.gj, c.idj, c.imj
    pts = {}
    for tag, x in (("x0", x0), ("x1", x1)):
        gr = onp.asarray(gj(x), dtype=onp.float64)
        pts[tag] = {
            "x": [float(v) for v in x],
            "L": float(lj(x)),
            "grad": [float(v) for v in gr],
            "I_data_sum": float(onp.sum(idj(x))),
            "I_mc_mean": float(onp.mean(imj(x))),
        }
    fams = [{"name": f["name"], "n_ch": int(f["n_ch"])} for f in cref.families]
    return {"case": os.path.basename(case_dir), "basis": basis,
            "n_free": int(x0.size), "n_data": int(c.n_data), "n_mc": int(c.n_mc),
            "free_paths": [cref.paths[i] for i in onp.flatnonzero(~cref.fixed)],
            "families": fams, "points": pts}


if __name__ == "__main__":
    sys.exit(main())
