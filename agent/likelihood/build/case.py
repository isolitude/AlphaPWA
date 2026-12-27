#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""**一个 case 的确定性构建**：spec -> 四动量 -> 协变/螺度张量 -> 参数表。

设计原则：能确定性做的事不要交给 LLM。

    1. 复制 spec（冻结输入，附 provenance）
    2. tf-pwa 造四动量（`build/make_momenta.py`，独立实现）
    3. `agent.tensor emit` -> 自足产物脚本 -> 跑出 cartesian / helicity_cascade 两份 cache
    4. 从 spec 的 `[[channel]]` 自动生成 `params/free_params.toml` 与
       `params/resonances_config.toml`（每个 (family, channel) 一对实参 =
       一个复耦合，随机初值，可冻结）
    5. 反解两份 cache 的逐道复常数（`--only calibrate`），写进 `tensors/index.toml`
    6. 写 `<case>/README.md`（这个 case 的自述，全部数字来自盘上产物）

**不写** `case.toml`：那是人手写的输入（族、道、冻结标记），生成器只读它。

一个 **case = 一个末态**。同一个末态下的多个共振族（例 1 的 ρ/ρ₃/ρ₅、例 6 的
f₀/f₂ 子分支）是**多份 spec、同一批四动量、同一个 likelihood 里相干求和** ——
这才是真实拟合的结构，所以目录按 case 分，不按 spec 分。

用法
----
    # 一个 case（读 <case_dir>/case.toml）；cwd = 仓库根
    python -m agent.likelihood.build.case build <case_dir>

    # 只重建某一环
    ... build <case> --only momenta
    ... build <case> --only tensors
    ... build <case> --only params
    ... build <case> --only start       # params/fit_start.<basis>.toml（归一化坐标的起点）
    ... build <case> --only calibrate

⚠️ **cwd 必须是仓库根** `AlphaPWA/`：产物脚本按相对路径读 `data/momenta.npz`，
`python -m agent.tensor` 也要求根目录在 sys.path 上。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as onp

try:
    import tomllib as _toml
except ModuleNotFoundError:                              # python < 3.11
    import tomli as _toml

from agent.likelihood import paths as _paths

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = _paths.REPO_ROOT                                  # 含 agent/ 的目录

# 表象 -> (emit 用的 [[basis]] 名, 产物子目录)
BASES = {"cartesian": "covariant", "helicity_cascade": "helicity_cascade"}

# 传播子：公式与"需要哪些参数"的唯一出处（likelihood.py 也读这里）
from agent.likelihood.formulas.propagators import PROPAGATORS as _PROPAGATORS  # noqa: E402
from agent.likelihood.formulas.propagators import required as _prop_required   # noqa: E402
from agent.likelihood.formulas.propagators import static_required as _prop_static  # noqa: E402
from agent.likelihood.formulas.propagators import needs_s2 as _prop_needs_s2   # noqa: E402
# 四动量来源（data/mc/truth 各自一个文件）与 cache 路径的唯一约定
from agent.likelihood.build import p4 as _p4               # noqa: E402
from agent.likelihood import spin as _spin                 # noqa: E402


def _momenta_python():
    """选择运行 `make_momenta.py` 的 Python 解释器（优先当前环境，否则 `.venv_tfpwa`）。"""
    import importlib.util
    if importlib.util.find_spec("tf_pwa") is not None:
        return sys.executable
    cand = os.environ.get("TFPWA_PYTHON") or os.path.join(_ROOT, ".venv_tfpwa", "bin", "python")
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    return sys.executable


# ------------------------------------------------------------------ 读配置
def load_case(case_dir):
    path = os.path.join(case_dir, "case.toml")
    with open(path, "rb") as fh:
        case = _toml.load(fh)
    case.setdefault("family", [])
    for fam in case["family"]:
        fam["spec"] = _spec_name(fam["spec"])
    return case


def _spec_path(case_dir, spec):
    """spec 的搜索顺序见 `agent.likelihood.paths.spec_dirs`：
    `<case>/specs` -> `<case>` -> `PWA_SPEC_DIRS` -> `agent/tensor/specs`。

    接受带/不带 `.toml`（`load_case` 已把 `[[family]].spec` 归一成不带扩展名，
    但直接调用时也可能带）。
    """
    name = _spec_name(spec)
    dirs = _paths.spec_dirs(case_dir)
    for d in dirs:
        cand = os.path.join(d, name + ".toml")
        if os.path.exists(cand):
            return os.path.abspath(cand)
    raise SystemExit("找不到 spec %r（试过 %s；新 spec 的目录用 PWA_SPEC_DIRS 指定）"
                     % (spec, [os.path.join(d, name + ".toml") for d in dirs]))


def _spec_name(p):
    """去掉 `.toml` 的 spec 名 —— case.toml 里写不写扩展名都接受。

    `[[family]].spec` 是**人写的**，写成 `ex3_rhopi` 或 `ex3_rhopi.toml` 都
    自然；拼接处若不做归一，就会出现 `ex3_rhopi.toml.toml`（第一次就踩了）。
    """
    return os.path.splitext(os.path.basename(p))[0]


# ------------------------------------------------------------------ 1) spec
def stage_specs(case_dir, case, log):
    dst = os.path.join(case_dir, "specs")
    os.makedirs(dst, exist_ok=True)
    rows, seen = [], set()
    for fam in case["family"]:
        if fam["spec"] in seen:          # 一份 spec 多个族：拷一次就够
            continue
        seen.add(fam["spec"])
        src = _spec_path(case_dir, fam["spec"]) if os.path.exists(
            os.path.join(case_dir, fam["spec"])) else _spec_path(case_dir, fam["spec"])
        name = _spec_name(src)
        target = os.path.join(dst, name + ".toml")
        if os.path.abspath(src) != os.path.abspath(target):
            shutil.copyfile(src, target)
        rel = os.path.relpath(src, _ROOT)
        rows.append({"family": fam["name"], "spec": name, "source": rel,
                     "sha1": _sha1(target)})
        log("  spec %-24s <- %s" % (name, rel))
    return rows


def _sha1(path):
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()[:12]


# ------------------------------------------------------------------ 2) 四动量
def _n_events_in(npz):
    """npz 里各末态的事例数（要求一致）。"""
    with onp.load(npz) as d:
        ns = {int(onp.asarray(d[k]).shape[0]) for k in d.files}
    if len(ns) != 1:
        raise SystemExit("%s 里各末态事例数不一致：%s" % (npz, ns))
    return ns.pop()


def stage_momenta(case_dir, case, log, force=False):
    """按 `p4.plan` 逐个**文件**造四动量（data / mc / truth 可以是不同文件）。

    每个文件有自己的 `n` 与 `seed`，所以三批事例**互相独立**（不是同一样本
    切三段）。旧布局（没有 `[[p4]]`）仍然是一个 `data/momenta.npz`。
    """
    pl = _p4.plan(case_dir, case)
    spec0 = os.path.join(case_dir, "specs", _spec_name(
        _spec_path(case_dir, case["family"][0]["spec"])) + ".toml")
    if not os.path.exists(spec0):
        stage_specs(case_dir, case, log)
    out_paths = []
    for fe in pl["files"]:
        npz = fe["path"]
        roles = ",".join(fe["roles"])
        out_paths.append(npz)
        if os.path.exists(npz) and not force:
            have = _n_events_in(npz)
            log("  四动量已存在 %-28s n=%-8d roles=%s"
                % (os.path.relpath(npz, case_dir), have, roles))
            if have != fe["n"]:
                log("  !! 声明 n=%d，盘上是 %d —— 要按新事例数重造请加 --force"
                    % (fe["n"], have))
            continue
        mom_py = _momenta_python()
        cmd = [mom_py, os.path.join(_HERE, "make_momenta.py"),
               "--spec", spec0, "--n", str(fe["n"]), "--seed", str(fe["seed"]),
               "--out", npz]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        log("  $ " + " ".join(cmd))
        log("  " + r.stdout.strip().replace("\n", "\n  "))
        if r.returncode != 0:
            err = r.stderr[-3000:]
            if "tf_pwa" in err or "No module named" in err:
                # 这是**环境**问题，不是配置问题。给出可以直接粘贴的命令，
                # 而不是让人对着 traceback 猜要挂哪个镜像。
                raise SystemExit(
                    "四动量生成需要 tf_pwa，解释器 %s 里没有：\n%s\n\n"
                    "两条路：\n"
                    "  1) 在仓库根目录创建持久化 .venv_tfpwa（或设 TFPWA_PYTHON）：\n"
                    "     python3 -m venv .venv_tfpwa && .venv_tfpwa/bin/pip install -U pip wheel \"git+https://github.com/jiangyi15/tf-pwa.git@dev\"\n"
                    "  2) 已经有四动量的话，从现成 npz 切/取：\n"
                    "     make_momenta.py --spec <spec> --n <N> --from-npz <src.npz> "
                    "--out <dst.npz>\n"
                    "（`agent/likelihood/build/gen_phsp_tfpwa.py` 是零依赖版，按 jobs.json 批量生成。）"
                    % (mom_py, err))
            raise SystemExit("四动量生成失败 %s\n%s" % (npz, err))
        log("  %.1fs" % (time.time() - t0))
    return out_paths


# ------------------------------------------------------------------ 3) 张量
def stage_tensors(case_dir, case, log, force=False, n_max=None, env=None):
    """按 (spec, basis, 四动量文件) 生成 cache。

    两个曾经踩过的坑，这里都修掉了：

    1. **按 spec 去重**。以前是 `for fam in case.family`，同一份 spec 被 7 个族
       引用时会跑 7 遍（`psi_phif_4k` 的 build.log 里 `emit ex8_phif0_4k`
       出现 3 次、`ex8_phif2_4k` 4 次）。张量只依赖 (spec, 动量文件)，
       与"几个族用这份张量"无关。
    2. **按 source 生成**。data/mc/truth 用不同文件时，各要一份 cache；
       主 source（含 data 的那份）落在 `tensors/<spec>/<basis>/`，
       其余落在 `tensors/<spec>/<basis>/<key>/`。
    """
    pl = _p4.plan(case_dir, case)
    gen_root = os.path.join(case_dir, "gen")
    out_root = os.path.join(case_dir, "tensors")
    report = []
    specs = []
    for fam in case["family"]:
        if fam["spec"] not in specs:
            specs.append(fam["spec"])
    for name in specs:
        # `--only tensors` 时 specs/ 可能是空的：先自愈一次（幂等），
        # 否则会以 "找不到 spec" 收场 —— 而真实原因只是"跳过了上一环"。
        spec = os.path.join(case_dir, "specs", name + ".toml")
        if not os.path.exists(spec):
            stage_specs(case_dir, case, log)
        if not os.path.exists(spec):
            raise SystemExit("spec 仍然不存在：%s" % spec)
        gdir = os.path.join(gen_root, name)
        if force or not glob.glob(os.path.join(gdir, "gen_tensor_*.py")):
            r = subprocess.run([sys.executable, "-m", "agent.tensor", "emit", spec,
                                "--out-dir", gdir], cwd=_ROOT,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit("emit 失败 %s\n%s" % (spec, r.stderr[-3000:]))
            log("  emit %-24s -> %s" % (name, os.path.relpath(gdir, case_dir)))
        for basis, suffix in BASES.items():
            script = os.path.join(gdir, "gen_tensor_%s_%s.py" % (name, suffix))
            if not os.path.exists(script):
                log("  !! %s 没有 %s 产物（该 spec 未声明这个 [[basis]]）"
                    % (name, basis))
                continue
            for fe in pl["files"]:
                odir = _p4.tensor_dir(case_dir, name, basis, fe["key"], pl)
                os.makedirs(odir, exist_ok=True)
                want_n = int(n_max or fe["n"])
                old = sorted(glob.glob(os.path.join(odir, "*.npy")))
                if old and not force:
                    arr0 = onp.load(old[-1], mmap_mode="r")
                    if int(arr0.shape[1]) == want_n:
                        log("  %-24s %-17s %-9s 复用（n=%d）"
                            % (name, basis, fe["key"], want_n))
                        report.append(_report_row(
                        name, basis, fe, os.path.basename(old[-1]), arr0, None))
                        continue
                cmd = [sys.executable, script, "--momenta", fe["path"],
                       "--out", odir]
                if n_max:
                    cmd += ["--n", str(n_max)]
                t0 = time.time()
                r = subprocess.run(cmd, capture_output=True, text=True,
                                   env=dict(os.environ, **(env or {})))
                dt = time.time() - t0
                if r.returncode != 0:
                    raise SystemExit("张量生成失败 %s\n%s"
                                     % (script, r.stderr[-3000:]))
                files = sorted(os.path.basename(f)
                               for f in glob.glob(odir + "/*.npy"))
                arr = onp.load(os.path.join(odir, files[-1]))
                report.append(_report_row(name, basis, fe, files[-1], arr, dt))
                log("  %-24s %-17s %-9s %-14s %-9s %5.2fs  max=%.3g"
                    % (name, basis, fe["key"], str(tuple(arr.shape)),
                       str(arr.dtype).replace("128", ""), dt,
                       float(onp.abs(arr).max())))
    with open(os.path.join(case_dir, "tensors", "report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    return report


def _report_row(spec_name, basis, fe, filename, arr, seconds):
    return {"spec": spec_name, "basis": basis, "key": fe["key"],
            "roles": list(fe["roles"]), "file": filename,
            "shape": list(arr.shape), "dtype": str(arr.dtype),
            "seconds": None if seconds is None else round(seconds, 2),
            "finite": bool(onp.isfinite(arr).all()),
            "max": float(onp.abs(arr).max())}


# ------------------------------------------------------------------ 4) 参数表
def _channel_names(spec):
    with open(spec, "rb") as fh:
        raw = _toml.load(fh)
    chans = raw.get("channel") or []
    if not chans:
        raise SystemExit("%s 没有显式 [[channel]]；参数表需要显式的道名" % spec)
    return [c["name"] for c in chans]


def _prop_defaults(kind, fam):
    """某族在 `case.toml` 里能提供的默认参数值（质量/宽度/额外线形参数）。

    `case.toml` 的 `[[family]]` 目前只有 `mass`/`width`；`g_pipi`/`rg`/`b1..b5`
    这类额外参数没有默认值 —— 需要 flatte 时在 `case.toml` 里显式写
    （`g_pipi = 0.2` 之类），否则 `stage_params` 会报错而不是猜一个。
    """
    out = {}
    for nm in _prop_required(kind):
        if nm in fam:
            out[nm] = float(fam[nm])
    if "mass" not in out and "mass" in fam:
        out["mass"] = float(fam["mass"])
    if "width" not in out and "width" in fam:
        out["width"] = float(fam["width"])
    return out


def _make_resonance_config(case_dir, case):
    """从 `case.toml` + spec 建 `resonances_config.toml` 的**结构化**内容。

    每个族一份：

        [resonances.<族>]
        spec  = "<spec 名>"
        node  = "<共振节点名>"          # 默认: spec 顶层里那个不在末态的 daughter
        default = ["<prop id>", ...]    # 该族所有道默认乘哪几个

        [resonances.<族>.propagators.<id>]
        propagator_type = "BW" | "flatte980" | ...
        s    = "<节点名>"              # 逐事例 s 用哪个子系统（默认 = node）
        mass = { value = …, fixed = …, error = … }

        [resonances.<族>.channels]
        <道名> = ["<prop id>", ...]     # 逐道覆盖；未列出的走 default

    ⚠️ 与旧版的区别：旧版每个族**只有一个** `A_propagator`，且 `Sbc` 写的是
    族名（旧 cache 文件名约定），既不能表达"每族两个传播子"（φ × f_J），
    也不能表达"逐道不同的传播子"。新版 `s` 写**节点名**，由
    `resonances.s_of_node` 从四动量现算 —— 不再依赖外部 cache 命名。
    """
    from agent.likelihood.build.resonances import infer_resonance_node, spec_trees

    out = {}
    for fam in case["family"]:
        spec = os.path.join(case_dir, "specs", fam["spec"] + ".toml")
        info = spec_trees(spec)
        node = fam.get("node") or infer_resonance_node(info)
        kind = fam.get("propagator", "BW")

        # 逐族的传播子列表：默认一个（共振本身）。`[[family.aux_propagator]]`
        # 用来加第二个/第三个（比如 φ 的 BW × f_J 的线形，或 4π 的 σ）。
        props = []
        main = {"id": fam.get("propagator_id", "R"), "type": kind, "node": node,
                "note": fam.get("note", ""),
                "fixed": dict(fam.get("propagator_fixed") or {}),
                "free": dict(fam.get("propagator_free") or {}),
                # 静态参数（l、d、子粒子质量…）与第二个逐事例不变量 s2：
                # 只有 `propagators.STATIC_PARAMS` / `NEEDS_S2` 里的种类用得到
                "static": dict(fam.get("static") or {}),
                "s2": fam.get("s2")}
        main.update(_prop_defaults(kind, fam))
        props.append(main)
        for i, ap in enumerate(fam.get("aux_propagator") or []):
            ak = ap.get("type", ap.get("propagator", "BW"))
            props.append({"id": ap.get("id", "aux%d" % i), "type": ak,
                          "node": ap.get("node") or infer_resonance_node(info),
                          "s": ap.get("s", ap.get("node")),
                          "note": ap.get("note", ""),
                          "fixed": dict(ap.get("fixed") or {}),
                          "free": dict(ap.get("free") or {}),
                          "static": dict(ap.get("static") or {}),
                          "s2": ap.get("s2"),
                          **_prop_defaults(ak, ap)})

        for p in props:
            if p["type"] not in _PROPAGATORS:
                raise SystemExit(
                    "族 %s 的传播子 %s 用了未知 type=%r（可用：%s）"
                    % (fam["name"], p["id"], p["type"],
                       ", ".join(sorted(_PROPAGATORS))))
            need = _prop_required(p["type"])
            miss = [n for n in need if n not in p]
            if miss:
                raise SystemExit(
                    "族 %s 的传播子 %s（%s）缺参数 %s —— 在 case.toml 的 "
                    "[[family]] 里补上（例如 g_pipi = 0.2）"
                    % (fam["name"], p["id"], p["type"], miss))
            smiss = [n for n in _prop_static(p["type"]) if n not in p["static"]]
            sextra = sorted(set(p["static"]) - set(_prop_static(p["type"])))
            if smiss or sextra:
                raise SystemExit(
                    "族 %s 的传播子 %s（%s）的 static 不对：缺 %s、多 %s"
                    % (fam["name"], p["id"], p["type"], smiss, sextra))
            if _prop_needs_s2(p["type"]) != bool(p.get("s2")):
                raise SystemExit(
                    "族 %s 的传播子 %s（%s）%s s2 = \"<节点>\""
                    % (fam["name"], p["id"], p["type"],
                       "必须给" if _prop_needs_s2(p["type"]) else "不该有"))
            # `s` 缺省 = node（转子系统的 s）；显式写成别的节点也可以（K-matrix 之类）
            if p.get("s") is None:
                p["s"] = p["node"]

        tie_map, tie_factors = family_tie_spec(fam, list(info["channel_order"]))
        out[fam["name"]] = {
            "spec": fam["spec"],
            "node": node,
            "default": list(fam.get("propagators") or [p["id"] for p in props]),
            "propagators": props,
            "channels": {k: list(v) for k, v in
                         (fam.get("channel_propagators") or {}).items()},
            "tie": tie_map,
            "tie_factors": tie_factors,
        }
    return out


def family_tie_spec(fam, channels):
    """`[[family]].tie` -> 校验后的 `(tie_map, tie_factors)`。"""
    from agent.likelihood.build.resonances import ResonanceError, parse_tie
    try:
        return parse_tie(fam.get("tie"), family=fam["name"], channels=channels)
    except ResonanceError as exc:
        raise SystemExit(str(exc)) from None


def family_tie(fam, channels):
    """`[[family]].tie = { 跟随道 = "领头道" }` -> 校验后的 dict。

    共用耦合（tf-pwa 的 `var_equal`）：跟随道的振幅乘**领头道**的复耦合。
    规则：两边都是该 spec 的道名；领头道自己不能是跟随道（不许链式）。
    带符号/系数写法 `{ lead = "领头道", sign = -1 }` 由 `family_tie_spec` 额外返回系数。
    """
    return family_tie_spec(fam, channels)[0]


def _write_resonances(case_dir, conf, log):
    """把结构化配置写成 TOML（保序、带注释、可手改）。"""
    rpath = os.path.join(case_dir, "params", "resonances_config.toml")
    L = ["# 由 agent.likelihood.build.case 自动生成（可手改：改完重跑",
         "# `case.py build <case> --only params --force` 会用 case.toml 覆盖回来）。",
         "#",
         "# 每个族一份 [resonances.<族>]：",
         "#   default  该族所有道默认乘哪几个传播子（顺序无关，乘法可交换）",
         "#   channels 逐道覆盖（未列出的道走 default）",
         "#   propagators.<id>.s  逐事例 s 用哪个**子系统**（= 该节点所有末态之和）",
         "#",
         "# 传播子参数是**拟合向量的一部分**：fixed = false 就是自由参数，",
         "# 它的初值同时写在 `free_params.toml` 的 resonances.* 行里（同一份值）。",
         ""]
    for fam_name, ent in conf.items():
        L.append("[resonances.%s]" % fam_name)
        L.append('spec = "%s"' % ent["spec"])
        L.append('node = "%s"' % ent["node"])
        L.append("default = [%s]" % ", ".join('"%s"' % x for x in ent["default"]))
        L.append("")
        for p in ent["propagators"]:
            L.append("[resonances.%s.propagators.%s]" % (fam_name, p["id"]))
            L.append('propagator_type = "%s"' % p["type"])
            L.append('s = "%s"' % p["s"])
            if p.get("s2"):
                L.append('s2 = "%s"' % p["s2"])
            if p.get("static"):
                L.append("static = { %s }" % ", ".join(
                    "%s = %s" % (k, repr(p["static"][k])) for k in _prop_static(p["type"])))
            if p.get("note"):
                L.append('note = "%s"' % p["note"])
            for nm in _prop_required(p["type"]):
                v = p[nm]
                L.append("%s = { value = %.10g, fixed = %s, error = %.6g }"
                         % (nm, v, "false" if _free(p, nm) else "true",
                            0.05 * abs(v) if v else 0.01))
            L.append("")
        if ent["channels"]:
            L.append("[resonances.%s.channels]" % fam_name)
            for ch, ids in ent["channels"].items():
                L.append('%s = [%s]' % (_toml_key(ch),
                                        ", ".join('"%s"' % x for x in ids)))
            L.append("")
        if ent.get("tie"):
            factors = ent.get("tie_factors") or {}
            L.append("# 共用耦合：跟随道 = 领头道（可选 sign/factor；跟随道在 free_params.toml 里没有行）")
            L.append("[resonances.%s.tie]" % fam_name)
            for ch, lead in ent["tie"].items():
                fac = float(factors.get(ch, 1.0))
                if fac == 1.0:
                    L.append('%s = "%s"' % (_toml_key(ch), lead))
                else:
                    L.append('%s = { lead = "%s", sign = %.10g }'
                             % (_toml_key(ch), lead, fac))
            L.append("")
    os.makedirs(os.path.dirname(rpath), exist_ok=True)
    with open(rpath, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    log("  传播子配置 %s（%d 个族）"
        % (os.path.relpath(rpath, case_dir), len(conf)))
    return rpath


def _free(p, nm):
    """该传播子参数是否自由。

    默认：**质量/宽度自由，额外线形参数（g_pipi/rg/b1..b5）也自由** ——
    这正是"允许将传播子需要的参数设为变量"的落点。单个参数可以显式
    `fixed = true` 冻掉（例如把 φ 的 (m, Γ) 钉在 PDG 值上）。
    """
    if nm in (p.get("fixed") or {}):
        return not bool(p["fixed"][nm])
    if nm in (p.get("free") or {}):
        return bool(p["free"][nm])
    return True


def _toml_key(k):
    """TOML 的裸键只允许 `[A-Za-z0-9_-]`；道名里有别的字符就加引号。"""
    ok = all(c.isalnum() or c in "_-" for c in k)
    return k if ok else '"%s"' % k


def _balanced_magnitudes(case_dir, case, fam, channels):
    r"""逐道 `m_i = sqrt(mean_e|T_cart,i| · mean_e|T_casc,i|)`（主 source 的 cache）。

    为什么要它：基准点 `x0` 来自参数表的耦合初值。张量量级在道之间可以差
    8 个数量级（例如高自旋 K*₅ 的协变张量 ~4e8、φf₀ ~1），统一的
    `|g| = 0.1` 让 K2400 占 `⟨I⟩` 的 100%，其余 13 族的份额只有 1e-9…1e-15
    —— 远低于验证器 1e-12 的线，**那些族写错了也测不出来**。

    取两个基的几何平均而不是只用一个：同一组原始耦合在两个基里都要用，
    两份 cache 逐道差一个常数 c_i（这里 |c_i| 3.5…870），几何平均让两个基里
    的偏差都只剩 sqrt|c_i| 量级。
    """
    pl = _p4.plan(case_dir, case)
    out = None
    found = 0
    for basis in BASES:
        d = _p4.tensor_dir(case_dir, fam["spec"], basis, pl["primary"], pl)
        got = sorted(glob.glob(os.path.join(d, "*.npy")))
        if not got:
            continue
        a = onp.load(got[-1], mmap_mode="r")
        if a.shape[0] != len(channels):
            raise SystemExit("%s 有 %d 道，spec 有 %d 道" % (got[-1], a.shape[0], len(channels)))
        m = onp.mean(_spin.tensor_magnitude(onp.asarray(a)), axis=1)
        out = m if out is None else out * m
        found += 1
    if not found:
        raise SystemExit("coupling_init = \"balanced\" 要先有 %s 的张量 cache（先跑 --only tensors）"
                         % fam["spec"])
    return onp.where(out > 0, out ** (1.0 / found), 1.0)


def stage_params(case_dir, case, log, seed=None, force=False):
    """从 spec 的道表生成 `params/free_params.toml` + `params/resonances_config.toml`。

    标准字段结构为 `path/value/range/error/arg_index`，
    三类参数都进同一张表：

        couplings.<族>.<道>.const/.theta          每道一个复耦合（Re/Im 两个实参）
        resonances.<族>.propagators.<id>.<参数>    传播子的 (m, Γ, g_pipi, …)

    后一类**可以自由也可以冻结**：`fixed = false` 就进拟合向量，与耦合一样
    走 `jax.grad`。这解决了"传播子恒等于 1"的两个问题 —— 既有了线形，
    又允许线形的参数被拟合。

    初值：`|g|` 在全道统一（随机相位），默认 0.1，可用
    `[case].coupling_scale` 覆盖；传播子参数取自 `case.toml` 的
    `mass`/`width`（或 `g_pipi` 等）。
    """
    path = os.path.join(case_dir, "params", "free_params.toml")
    if os.path.exists(path) and not force:
        log("  参数表已存在 %s（--force 覆盖）" % os.path.relpath(path, case_dir))
        return path
    seed = int(seed if seed is not None else case["case"].get("seed", 0))
    rng = onp.random.default_rng(seed + 1000)
    scale = float(case["case"].get("coupling_scale", 0.1))
    #: "uniform"（默认）：所有道 |g| = coupling_scale。
    #: "balanced"：|g_i| = coupling_scale / sqrt(mean|T_cart,i| · mean|T_casc,i|)，
    #:   让各道在两个基里的贡献都在同一量级（见 `_balanced_magnitudes`）。
    init = str(case["case"].get("coupling_init", "uniform"))
    if init not in ("uniform", "balanced"):
        raise SystemExit("[case].coupling_init 只能是 uniform / balanced，收到 %r" % init)

    conf = _make_resonance_config(case_dir, case)

    # 顺序：先传播子参数，再耦合 —— arg_index 0..k 是
    # "物理参数"，耦合在后面，读拟合结果时一眼能看出线形动没动。
    rows, arg = [], 0
    for fam in case["family"]:
        ent = conf[fam["name"]]
        for p in ent["propagators"]:
            for nm in _prop_required(p["type"]):
                v = float(p[nm])
                row = {
                    "path": "resonances.%s.propagators.%s.%s"
                            % (fam["name"], p["id"], nm),
                    "value": v,
                    "error": 0.05 * abs(v) if v else 0.01,
                    "arg_index": arg,
                    "fixed": not _free(p, nm)}
                # 先验中心是**独立**于初值与 error 的一个值（如 PDG 值）。
                # `case.toml` 里 `prior_center = { mass = 0.98, width = 1.0 }` 或
                # `prior_center = { mass = 0.98, width = 1.0 }` 或
                # `prior_sigma = { ... }` 可覆盖默认 error。
                pc = (fam.get("prior_center") or {}).get(nm)
                if pc is not None:
                    row["prior_center"] = float(pc)
                ps = (fam.get("prior_sigma") or {}).get(nm)
                if ps is not None:
                    row["error"] = float(ps)
                rows.append(row)
                arg += 1
        names = _channel_names(os.path.join(case_dir, "specs",
                                           fam["spec"] + ".toml"))
        # 共用耦合的跟随道没有自己的耦合行（它乘领头道的 g）
        all_names = list(names)
        names = [ch for ch in names if ch not in ent["tie"]]
        mags = _balanced_magnitudes(case_dir, case, fam, all_names) \
            if init == "balanced" else None
        for ch in names:
            phase = float(rng.uniform(0.0, 2.0 * onp.pi))
            r = scale if mags is None else scale / mags[all_names.index(ch)]
            re, im = r * float(onp.cos(phase)), r * float(onp.sin(phase))
            base = "couplings.%s.%s" % (fam["name"], ch)
            for part, val in (("const", re), ("theta", im)):
                rows.append({"path": "%s.%s" % (base, part), "value": val,
                             "error": 0.01 * scale, "arg_index": arg,
                             "fixed": bool(fam.get("frozen", False))})
                arg += 1
        log("  %-12s %2d 道 -> %2d 道耦合 + %d 个传播子参数"
            % (fam["name"], len(names), 2 * len(names),
               sum(len(_prop_required(p["type"])) for p in ent["propagators"])))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# 由 agent.likelihood.build.case 自动生成（不要手改）\n")
        fh.write("# couplings.*    每个道一个复耦合：.const = Re g, .theta = Im g\n")
        fh.write("# resonances.*   传播子参数（BW 的 mass/width、flatté 的 g_pipi/rg…）\n")
        fh.write("# fixed = true 的项不进拟合向量；range/error 供先验使用\n\n")
        for r in rows:
            fh.write("[[data]]\n")
            fh.write('path = "%s"\n' % r["path"])
            # `%.17g`：float64 往返无损。以前是 `%.12g`，固定的质量/宽度被截到
            # 12 位（1.6998114389127226 -> 1.69981143891），共振峰附近 |f| 差
            # 3.5e-11 —— 与外部模型对拍时就是那 1e-10 的 ΔL。
            fh.write("value = %.17g\n" % r["value"])
            fh.write("error = %.17g\n" % r["error"])
            if r.get("prior_center") is not None:
                fh.write("prior_center = %.12g\n" % r["prior_center"])
            fh.write("arg_index = %d\n" % r["arg_index"])
            fh.write("fixed = %s\n\n" % ("true" if r["fixed"] else "false"))

    _write_resonances(case_dir, conf, log)
    log("  参数表 %s（%d 个实参，其中 %d 个自由）"
        % (os.path.relpath(path, case_dir), len(rows),
           sum(1 for r in rows if not r["fixed"])))
    return path


def _scan_tensors(case_dir, case):
    """不改文件、只把**盘上已有的**产物扫成 report 结构（幂等）。

    行格式与 `stage_tensors` 一致（`spec`/`basis`/`key`/`roles`），
    所以 `write_index` 只认一种形状。
    """
    pl = _p4.plan(case_dir, case)
    specs = []
    for fam in case["family"]:
        if fam["spec"] not in specs:
            specs.append(fam["spec"])
    report = []
    for name in specs:
        for basis in BASES:
            for fe in pl["files"]:
                d = _p4.tensor_dir(case_dir, name, basis, fe["key"], pl)
                cands = sorted(glob.glob(os.path.join(d, "*.npy")))
                if not cands:
                    continue
                arr = onp.load(cands[-1], mmap_mode="r")
                report.append(_report_row(name, basis, fe,
                                          os.path.basename(cands[-1]), arr, None))
    return report


# ------------------------------------------------------------------ 4b) 标定
def _tensor_path(case_dir, family, basis):
    """(族, 表象) -> 唯一的 .npy。多份就报错 —— 静默取第一个会选错族。"""
    cands = sorted(glob.glob(os.path.join(case_dir, "tensors", family, basis,
                                          "*.npy")))
    if not cands:
        raise SystemExit("缺 tensors/%s/%s/*.npy" % (family, basis))
    if len(cands) > 1:
        raise SystemExit("tensors/%s/%s/ 下有 %d 个 .npy：%s"
                         % (family, basis, len(cands),
                            [os.path.basename(c) for c in cands]))
    return cands[0]


def stage_calibrate(case_dir, case, log):
    """反解 cartesian 与 helicity_cascade 两份 cache 的逐道复常数，写进 index.toml。

    这是**跨表象比较的前提**：两份 cache 不是同一个数组，差一个逐道复常数。
    不标定就在固定参数点比 likelihood，会得到"差几个百分点"的假失败。

    残差是**判据**而不是附带信息：
        rel ~ 1e-15  -> 同一振幅，只差常数（标定有效）
        rel 大        -> 形状不同，是**真问题**（已知：ex3_rhopi、ex6 rr/f2s）
    所以每份 cache 的 `calib_max_rel` 都记下来，README 引用它。
    """
    out = {}
    for fam in case["family"]:
        try:
            # 目录按 **spec 名** 分（不是族名）：一份 spec = 一组道表 = 一组 cache。
            # 族名只在 case.toml / free_params.toml 里用来分组，是**逻辑**名字。
            pc = _tensor_path(case_dir, fam["spec"], "cartesian")
            ph = _tensor_path(case_dir, fam["spec"], "helicity_cascade")
        except SystemExit as e:
            log("  %-12s 跳过（%s）" % (fam["name"], str(e).splitlines()[0]))
            continue
        import numpy as onp
        T = onp.load(pc)
        C = onp.load(ph)
        if T.ndim == 3 and T.shape[-1] == 3 and C.shape == T.shape:
            EPS = onp.array([[1 / onp.sqrt(2), -1j / onp.sqrt(2), 0],
                             [0, 0, 1],
                             [-1 / onp.sqrt(2), -1j / onp.sqrt(2), 0]])
            W = onp.einsum("lm,iem->iel", EPS, T.astype(onp.complex128))
        elif (T.shape[:2] == C.shape[:2]
              and int(onp.prod(T.shape[2:] or (1,))) == 1
              and int(onp.prod(C.shape[2:] or (1,))) == 1):
            W = T.reshape(C.shape).astype(onp.complex128)
        else:
            log("  %-12s 跳过跨表象标定（外自旋形状 %s vs %s 不适用 1-- EPS_A 恒等变换）"
                % (fam["name"], T.shape, C.shape))
            continue
        cs, worst = [], 0.0
        for i in range(W.shape[0]):
            c = onp.vdot(C[i], W[i]) / max(abs(onp.vdot(C[i], C[i])), 1e-300)
            cs.append(c)
            worst = max(worst, float(onp.abs(W[i] - c * C[i]).max()
                                     / max(onp.abs(W[i]).max(), 1e-300)))
        out[fam["name"]] = {"c": cs, "max_rel": worst}
        if worst < 1e-9:
            verdict = "OK"
        elif worst < 1e-6:
            verdict = "OK（~1e-7：中间态离壳）"
        else:
            verdict = "**形状不同（已知边界）**"
        log("  %-12s 标定 |c| = %s  max_rel = %.2e  %s"
            % (fam["name"], " ".join("%.4g" % abs(c) for c in cs),
               worst, verdict))
    return out


# ------------------------------------------------------------------ 5) 事实清单
def write_index(case_dir, case, specs, tensors, log, calib=None):
    """把**实测事实**（形状、文件名、dtype、耗时）写成 `tensors/index.toml`。

    ⚠️ 不写回 `case.toml`：那是**人手写**的输入（族、道、冻结标记），
    build 覆盖它等于把配置吃掉。生成物与输入必须分开（配置是冻结输入，
    `index.toml` 是产物清单）。
    """
    # ⚠️ `calib={}` 意味着"这一轮没算标定"，**不是**"标定不存在"。
    # 张量一重建就必须重算标定；其余阶段（`--only params/readme`）必须把
    # 盘上已有的那份留住 —— 否则 index.toml 会被悄悄清空，下游
    # `likelihood.py` 会把所有族判成"不可比"，表现得像"跨表象对不上"。
    calib = dict(calib or {})
    old = os.path.join(case_dir, "tensors", "index.toml")
    if os.path.exists(old):
        with open(old, "rb") as fh:
            prev = _toml.load(fh)
        for f in prev.get("family", []):
            nm, raw = f.get("name"), f.get("calibration_cart_to_casc")
            if nm and nm not in calib and raw:
                arr = onp.asarray(raw, dtype=float)
                calib[nm] = {"c": arr[:, 0] + 1j * arr[:, 1],
                             "max_rel": float(f.get("calibration_max_rel", 1.0)),
                             "carried_over": True}

    pl = _p4.plan(case_dir, case)
    layout = _p4.role_layout(pl)          # 只取 key/path/total，与事例数无关
    by = {(t["spec"], t["basis"], t["key"]): t for t in tensors}
    lines = ["# 由 agent.likelihood.build.case 生成：实测事实（形状/文件名/dtype）。不要手改。",
             "# 人手写的输入在 case.toml。", "",
             "# 一个 case 可以有多份 cache：data / mc / truth 用不同四动量文件时，",
             "# 每份文件一套张量。`[[family]]` 里记的是**主 source**（含 data 的那份）",
             "# 的文件名（向后兼容）；完整的映射见文件末尾的 [[cache]]。", ""]
    lines.append("[case]")
    lines.append('name = %s' % json.dumps(case["case"]["name"]))
    lines.append('p4_mode = %s' % json.dumps(pl["mode"]))
    lines.append("")
    for fam in case["family"]:
        lines.append("[[family]]")
        lines.append('name = %s' % json.dumps(fam["name"]))
        lines.append('spec = %s' % json.dumps(fam["spec"]))
        for b in BASES:
            t = by.get((fam["spec"], b, pl["primary"]))
            if t:
                lines.append('%s_file = %s' % (b, json.dumps(t["file"])))
                lines.append('%s_shape = %s' % (b, json.dumps(t["shape"])))
                lines.append('%s_dtype = %s' % (b, json.dumps(t["dtype"])))
                lines.append('%s_max = %.10g' % (b, t["max"]))
        cal = calib.get(fam["name"])
        if cal:
            # ⚠️ TOML **没有复数标量** —— 写 `(1+2j)` 会直接 TOMLDecodeError。
            # 存成 [[re, im], ...]。
            lines.append("calibration_cart_to_casc = [%s]"
                         % ", ".join("[%.12g, %.12g]" % (c.real, c.imag)
                                     for c in cal["c"]))
            lines.append("calibration_max_rel = %.6e" % cal["max_rel"])
        lines.append("")

    # ---- 四动量来源：role -> 文件 + 事例数 ----
    # 似然侧**只**从 index.toml 拿这个映射（不读 case.toml，见 design.md R1）。
    # 旧布局只有一条 `default`，似然侧仍按"前端/后端切分"处理。
    for role in _p4.ROLES:
        lay = layout[role]
        lines.append("[[source]]")
        lines.append('role = %s' % json.dumps(role))
        lines.append('file = %s' % json.dumps(
            os.path.relpath(lay["path"], case_dir)))
        lines.append("n = %d" % int(lay["total"]))
        lines.append("")

    # ---- 每个 (spec, 表象, source) 一份记录：似然侧只认这张表 ----
    written = set()
    for t in tensors:
        k = (t["spec"], t["basis"], t["key"])
        if k in written:
            continue
        written.add(k)
        lines.append("[[cache]]")
        lines.append('spec = %s' % json.dumps(t["spec"]))
        lines.append('basis = %s' % json.dumps(t["basis"]))
        lines.append('key = %s' % json.dumps(t["key"]))
        lines.append("roles = [%s]" % ", ".join(json.dumps(r) for r in t["roles"]))
        lines.append('file = %s' % json.dumps(
            _p4.cache_rel(t["spec"], t["basis"], t["key"], t["file"], pl)))
        lines.append("n = %d" % int(t["shape"][1]))
        lines.append("shape = %s" % json.dumps(t["shape"]))
        lines.append("dtype = %s" % json.dumps(t["dtype"]))
        lines.append("")

    path = os.path.join(case_dir, "tensors", "index.toml")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    log("  tensors/index.toml 已更新（%d 个族）" % len(case["family"]))
    return path


# ------------------------------------------------------------------ 6) 自述
def stage_readme(case_dir, case, log):
    """从**盘上已有产物**写 `<case>/README.md`。不重算任何东西，幂等。

    数字全部现场读（`data/momenta.meta.json`、`tensors/report.json`、
    `params/*.toml`、`logs/likelihood.json`），所以 README 不会与产物漂移。
    缺哪份就不写那一节 —— 而不是写一个猜测值。
    """
    name = case["case"]["name"]
    L = ["# case `%s`" % name, "",
         case["case"].get("title", ""), "",
         "> 本文件由 `python -m agent.likelihood.build.case build <case> --only readme` 生成。"
         "人手写的输入在 `case.toml`；实测事实在 `tensors/index.toml`。", ""]

    # ---- 族与道
    L += ["## 共振族（相干求和）", "",
          "| 族 | spec | 道数 | 复耦合 | m (GeV) | Γ (GeV) | 传播子 |",
          "|---|---|---|---|---|---|---|"]
    n_ch_total = 0
    n_coupl_total = 0
    has_tie = False
    for fam in case["family"]:
        n_ch = _n_channels(case_dir, fam["spec"])
        names = _channel_names(os.path.join(case_dir, "specs",
                                            _spec_name(fam["spec"]) + ".toml"))
        # `tie` 的跟随道没有自己的耦合行（乘领头道的 g），不能计入复耦合数。
        n_follow = sum(1 for ch in (fam.get("tie") or {}) if ch in names)
        has_tie = has_tie or bool(n_follow)
        n_coupl = n_ch - n_follow
        n_ch_total += n_ch
        n_coupl_total += n_coupl
        L.append("| `%s` | `%s` | %d | %d | %.4g | %.4g | %s |"
                 % (fam["name"], fam["spec"], n_ch, n_coupl,
                    float(fam.get("mass", 0)), float(fam.get("width", 0)),
                    fam.get("propagator", "-")))
    L += ["", "合计 **%d 道 -> %d 个复耦合**（%d 个实参，每道 "
          "`g = const + i·theta`）。" % (n_ch_total, n_coupl_total,
                                         2 * n_coupl_total), ""]
    if has_tie:
        L += ["`tie` 的跟随道乘领头道的 `g`（见 `case.toml`），不单独计耦合。", ""]

    # ---- 四动量（每个 source 一份）
    pl = _p4.plan(case_dir, case)
    metas = []
    for fe in pl["files"]:
        mp = os.path.splitext(fe["path"])[0] + ".meta.json"
        if os.path.exists(mp):
            metas.append((fe, json.load(open(mp, encoding="utf-8"))))
    if metas:
        L += ["## 四动量（tf-pwa 相空间）", "",
              "布局 `%s`，键 `%s`。data / mc / truth 可以用**不同的文件**"
              "（各自的事例数与 seed），这里是实际用到的每一份。"
              % (metas[0][1]["layout"], ", ".join(metas[0][1]["keys"])), "",
              "| roles | 文件 | 事例数 | seed | 生成器 | 守恒(rel) | 在壳 max | 最紧阈值余量 |",
              "|---|---|---|---|---|---|---|---|"]
        for fe, d in metas:
            # meta 可能来自别的生成器（`gen_phsp_tfpwa.py` / 远端 GPU 脚本），
            # 字段不一定齐 —— 缺就当"未记录"，不要替它编一个数。
            worst = (min(d["two_body_min"].values(), key=lambda v: v["margin"])
                     if d.get("two_body_min") else None)
            L.append("| %s | `%s` | %d | %s | `%s` | %.2e | %s | %s |"
                     % (",".join(fe["roles"]),
                        os.path.relpath(fe["path"], case_dir), d["n"],
                        d.get("seed", "-"), d.get("generator", d.get("source", "-")),
                        d.get("conservation_rel", float("nan")),
                        ("%.2e" % max(d["onshell_max_abs"].values()))
                        if d.get("onshell_max_abs") else "-",
                        ("%.2e" % worst["margin"]) if worst else "-"))
        L += ["", "余量为正是**必要条件**：`Qabc` 变负会让 `B1/B2` 的 `sqrt` 出 NaN。", ""]

    # ---- 张量
    rp = os.path.join(case_dir, "tensors", "report.json")
    if os.path.exists(rp):
        rep = json.load(open(rp, encoding="utf-8"))
        L += ["## 张量 cache", "",
              "| spec | source | roles | 表象 | 形状 | dtype | max abs | 生成 |",
              "|---|---|---|---|---|---|---|---|"]
        for t in rep:
            sec = ("%.2f s" % t["seconds"]) if t.get("seconds") else "-"
            # 老 report.json（本次改动之前生成的）只有 `family`，没有
            # `spec/key/roles` —— 兼容读，别让 `--only readme` 直接崩。
            L.append("| `%s` | `%s` | %s | `%s` | `%s` | `%s` | %.3g | %s |"
                     % (t.get("spec") or t.get("family"), t.get("key", "-"),
                        ",".join(t.get("roles") or []), t["basis"], t["shape"],
                        t["dtype"], t["max"], sec))
        bases_here = sorted({t["basis"] for t in rep})
        L.append("")
        csec = case.get("case") or {}
        all_rank3_vec = all(len(t["shape"]) == 3 and t["shape"][2] == 3 for t in rep)
        pol_cfg = csec.get("polarization")
        mspins_cfg = csec.get("mother_spins")
        if (len(bases_here) == 2 and all_rank3_vec
                and pol_cfg in (None, "ee_transverse") and mspins_cfg is None):
            L += ["槽位语义是**承重约定**：协变侧末轴 = `(x, y, z)`，"
                  "级联侧末轴 = `(λ=+1, 0, -1)`。横向强度取 `(x,y)` 与 `(±1)`，"
                  "两边由 `W = EPS_A · T` 联系。", ""]
        else:
            pol_desc = ("`mother_spins = %s`" % (list(mspins_cfg),)
                        if mspins_cfg is not None
                        else "`polarization = %r`" % (pol_cfg or "auto"))
            extra = ""
            if rep:
                t0 = rep[0]
                t0_dir = _p4.tensor_dir(case_dir, t0.get("spec") or t0.get("family"),
                                        t0["basis"], t0.get("key", pl["primary"]), pl)
                sc = _spin.load_sidecar(os.path.join(t0_dir, t0["file"]))
                if sc and sc.get("axes"):
                    ax_txt = " × ".join(
                        "%s%s" % (ax.get("particle") or ax.get("quantity"), ax.get("slots"))
                        for ax in sc["axes"])
                    extra = "外自旋轴（`%s`）：%s；" % (sc.get("spin_basis", "-"), ax_txt)
            if len(bases_here) == 1:
                L += ["本 case 只有 `%s` 一份 cache（%s初态极化：%s）。"
                      % (bases_here[0], extra, pol_desc), ""]
            else:
                L += ["本 case 含 %s 缓存（%s初态极化：%s）。"
                      % (", ".join("`%s`" % b for b in bases_here), extra, pol_desc), ""]

        idx = os.path.join(case_dir, "tensors", "index.toml")
        if os.path.exists(idx):
            with open(idx, "rb") as fh:
                ix = _toml.load(fh)
            rows = [f for f in ix.get("family", [])
                    if f.get("calibration_max_rel") is not None]
            if rows:
                L += ["### 跨表象标定", "",
                      "`c_i` 定义为 `W_i = c_i · C_i`（协变侧经 `EPS_A` 后与级联侧比较）。"
                      "残差 ~1e-15 说明两份 cache 是**同一振幅**、只差逐道复常数；"
                      "残差大说明形状不同（真问题）。", "",
                      "⚠️ 这一节是**cache 构建期**的事实记录，只给 `verify_math` 的张量层"
                      "检查用。likelihood **不读 `index.toml`、不乘 `c_i`**："
                      "拿到 cache 只做逐道归一化（`math.md` §4.1）。", "",
                      "| 族 | max_rel | 结论 |", "|---|---|---|"]
                for f in rows:
                    r = f["calibration_max_rel"]
                    # 三档，与 `likelihood.py` 的可比阈值（1e-6）一致：
                    #   <1e-9        逐位同一振幅
                    #   1e-9..1e-6   同一振幅，残差来自中间态离壳（已知边界）
                    #   >1e-6        形状不同，两份 cache 不是同一个振幅
                    if r < 1e-9:
                        verdict = "只差常数"
                    elif r < 1e-6:
                        verdict = "只差常数（~1e-7：中间态离壳）"
                    else:
                        verdict = "**形状不同**"
                    L.append("| `%s` | %.2e | %s |" % (f["name"], r, verdict))
                L.append("")

    # ---- 参数表
    fp = os.path.join(case_dir, "params", "free_params.toml")
    if os.path.exists(fp):
        with open(fp, "rb") as fh:
            pars = _toml.load(fh).get("data", [])
        n_fixed = sum(1 for p in pars if p.get("fixed"))
        res_pars = [p for p in pars if str(p.get("path", "")).startswith("resonances.")]
        res_free = sum(1 for p in res_pars if not p.get("fixed"))
        res_fixed = len(res_pars) - res_free
        if not res_pars:
            res_note = "`params/resonances_config.toml`：未配置传播子参数。"
        elif res_free == 0:
            res_note = ("`params/resonances_config.toml`：只写传播子（%d 个传播子参数均冻结）。"
                        % len(res_pars))
        else:
            res_note = ("`params/resonances_config.toml`：传播子配置（%d 项：%d 项自由、%d 项冻结）。"
                        % (len(res_pars), res_free, res_fixed))
        c_scale = case["case"].get("coupling_scale", "-")
        c_init = case["case"].get("coupling_init", "uniform")
        if c_init == "balanced":
            init_note = ("初值是 `coupling_scale = %s`、`coupling_init = \"balanced\"` "
                         "下的**随机相位**，不是拟合结果。" % c_scale)
        else:
            init_note = ("初值是 `coupling_scale = %s` 下的**随机相位**，不是拟合结果。"
                         % c_scale)
        L += ["## 参数表", "",
              "`params/free_params.toml`：%d 项，其中 %d 项冻结。"
              % (len(pars), n_fixed),
              init_note,
              "", res_note,
              ""]

    # ---- 似然测试结果
    lp = os.path.join(case_dir, "logs", "likelihood.json")
    if os.path.exists(lp):
        d = json.load(open(lp, encoding="utf-8"))
        L += ["## 似然测试结果", "",
              "设备 `%s`，jax %s（x64=%s）。"
              % (", ".join(d["devices"]), d["jax"], d["x64"]), ""]
        L += ["| 表象 | 值+梯度 (s) | 事例/秒 |", "|---|---|---|"]
        for b, v in d["seconds_per_value_grad"].items():
            L.append("| `%s` | %.2e | %.3g |"
                     % (b, v, d.get("events_per_s_value_grad", {}).get(b, 0)))
        L.append("")
        if "derivative_check" in d:
            L += ["| 表象 | grad vs FD | HVP vs FD |", "|---|---|---|"]
            for b, v in d["derivative_check"].items():
                L.append("| `%s` | %.1e | %.1e |"
                         % (b, v["grad_vs_fd_rel"], v["hvp_vs_fd_rel"]))
            L.append("")
        if "cart_vs_casc" in d:
            e = d["cart_vs_casc"].get("initial", {})
            if "intensity_rel_on_comparable" in e:
                L += ["跨表象强度残差（仅可比族）**%.2e**。" %
                      e["intensity_rel_on_comparable"]]
            if e.get("excluded"):
                L += ["", "已排除（两份 cache 形状不同，不可比）：%s —— "
                      "这是 spec 层面的已知差异，不是 cache 构建错误。" % e["excluded"]]
            L.append("")
        if "fit" in d:
            f = d["fit"]
            L += ["短跑 L-BFGS-B（%d 次迭代，**未收敛是预期的**）："
                  "L 从初值到 %.1f，%.2f s。" % (f["nit"], f["f0"], f["seconds"]), ""]

    # ---- 怎么重跑
    # `--basis both` 只在该 case **两份** cache 都在时才对；`psi_omega_kk`
    # 没有级联产物，写 `both` 会直接报 "缺 cache"。这里按盘上实际情况给命令。
    has = {b for b in BASES
           if any(glob.glob(os.path.join(case_dir, "tensors", fam["spec"],
                                         b, "*.npy"))
                  for fam in case["family"])}
    basis = "both" if len(has) == 2 else (sorted(has)[0] if has else "both")
    rel = os.path.relpath(os.path.abspath(case_dir), _ROOT)
    L += ["## 重跑", "", "```bash",
          "# cwd = 仓库根（含 agent/ 的目录）",
          "python -m agent.likelihood.build.case build %s" % rel,
          "python -m agent.likelihood.verify.verify_impl %s/likelihood.py %s --basis %s"
          % (rel, rel, basis),
          "```", ""]

    path = os.path.join(case_dir, "README.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log("  README.md 已更新（%d 行）" % len(L))
    return path


def _n_channels(case_dir, spec):
    with open(os.path.join(case_dir, "specs", _spec_name(spec) + ".toml"),
              "rb") as fh:
        raw = _toml.load(fh)
    return len(raw.get("channel") or [])


# ------------------------------------------------------------------ 7) jobs
def emit_jobs(case_dirs, out, log):
    """把若干 case 的相空间请求写成 `gen_phsp_tfpwa.py --jobs` 的格式。

    这是**离线再生**的入口：本机没有 tf-pwa，所以造四动量必须走 docker。
    把"要造什么"（`p4.plan` 的每个文件：n/seed + spec 的末态质量）抽成
    一个纯数据文件，docker 里那一侧就完全不需要读仓库代码。

    data/mc/truth 各自一个文件时就是**多个 job**，各自的事例数与 seed
    互不相干 —— 这正是"三批事例来自不同文件、数目也不同"的落点。
    """
    jobs = []
    for cd in case_dirs:
        case = load_case(cd)
        pl = _p4.plan(cd, case)
        fam0 = case["family"][0]
        spec = _spec_path(cd, fam0["spec"])
        with open(spec, "rb") as fh:
            raw = _toml.load(fh)
        keys = raw["input"]["keys"]
        layout = raw["input"].get("layout", "x,y,z,E")
        top_nm = raw["chain"]["top"]
        default_m0 = (raw.get("particles", {}).get(top_nm) or {}).get("mass", 3.686)
        m0 = float(raw["chain"].get("psi_mass", default_m0))
        masses = []
        for k in keys:
            p = raw["particles"].get(k, {})
            if "mass" not in p:
                raise SystemExit("%s 的粒子 %s 没有 mass" % (spec, k))
            masses.append(float(p["mass"]))
        for fe in pl["files"]:
            name = case["case"]["name"]
            jobs.append({
                "name": name if len(pl["files"]) == 1 else "%s:%s" % (name, fe["key"]),
                "m0": m0, "masses": masses, "keys": keys,
                "n": int(fe["n"]), "seed": int(fe["seed"]),
                "layout": layout, "out": os.path.abspath(fe["path"]),
            })
            log("  job %-22s n=%-8d seed=%-4d roles=%s"
                % (jobs[-1]["name"], fe["n"], fe["seed"],
                   ",".join(fe["roles"])))
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(jobs, fh, indent=2, ensure_ascii=False)
    log("  已写 %s（%d 个 job）" % (out, len(jobs)))
    return out


# ------------------------------------------------------------------ 拟合起点
def stage_start(case_dir, case, log):
    r"""每个表象一份 `params/fit_start.<basis>.toml`：**归一化坐标**下的拟合起点。

    为什么要这一份产物
    ------------------
    生成的 likelihood 只吃**自由参数**向量 `x`，而且张量是逐道归一化过的
    （`T_i -> s_i·T_i`，`s_i = 1/mean_e|T_i|`）。同一个物理点在归一化坐标里是
    `g_i / s_i`。这个换算以前写在每份生成代码里（`param_scale`），是漂移最多的
    地方之一；现在由构建期**一次**算好：

    * `[scale]`：逐族、逐道的 `s_i`（共用耦合的跟随道已取领头道的因子）；
    * `[[free]]`：`x` 的每一位 —— `x0`、σ（同样换算过）、可选的先验中心。

    两个表象的 `s_i` 不同，所以一个表象一份。数值直接取自
    `agent.likelihood.reference.Case`（判据真值），因此生成代码读这份文件得到的
    `x0` 与基准**逐位相同**。`free_params.toml` 仍是物理坐标、给人看的那张表。
    """
    from agent.likelihood import reference as _ref      # 要 jax；只有这一步需要

    out = []
    for basis in BASES:
        have = any(glob.glob(os.path.join(case_dir, "tensors", fam["spec"], basis, "*.npy"))
                   for fam in case["family"])
        if not have:
            log("  fit_start: 没有 %s cache，跳过" % basis)
            continue
        c = _ref.Case(case_dir, basis, with_propagators=False)
        free = onp.flatnonzero(~c.fixed)
        lines = [
            "# 由 agent.likelihood.build.case 生成（不要手改；改 case.toml 后重跑 build）",
            "# 归一化坐标下的拟合起点：x[i] = [[free]][i].value",
            "# 张量按 [scale] 逐道缩放：T_i -> scale[i] * T_i",
            "basis = %s" % json.dumps(basis),
            "n_free = %d" % free.size,
            "",
            "[scale]",
        ]
        for fam in c.families:
            lines.append("%s = [%s]" % (fam["name"], ", ".join(
                "%.17g" % float(v) for v in fam["normalize_scale"])))
        for i, k in enumerate(free):
            lines += ["", "[[free]]", "i = %d" % i, "arg_index = %d" % int(k),
                      "path = %s" % json.dumps(c.paths[k]),
                      "value = %.17g" % float(c.values[k]),
                      "error = %.17g" % float(c.sigma[k])]
            if bool(c.has_prior[k]):
                lines.append("prior_center = %.17g" % float(c.prior_center[k]))
        path = os.path.join(case_dir, "params", "fit_start.%s.toml" % basis)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        log("  fit_start.%s.toml  n_free=%d" % (basis, free.size))
        out.append(path)
    return out


# ------------------------------------------------------------------ main
def build(case_dir, only="", force=False, n_max=None):
    case = load_case(case_dir)
    logs = []

    def log(msg):
        print(msg, flush=True)
        logs.append(msg)

    log("== case %s（%s）" % (case["case"]["name"], case_dir))
    t0 = time.time()
    if only in ("", "specs"):
        specs = stage_specs(case_dir, case, log)
    else:
        specs = []
    if only in ("", "momenta"):
        stage_momenta(case_dir, case, log, force=force)
    if only in ("", "tensors"):
        tensors = stage_tensors(case_dir, case, log, force=force, n_max=n_max)
    else:
        # `--only calibrate` / `--only params` 时也要能把**已有**的产物事实
        # 重新写进 index.toml，所以从盘上重扫一遍（不重算任何东西）。
        tensors = _scan_tensors(case_dir, case)
    if only in ("", "params"):
        stage_params(case_dir, case, log, force=force)
    calib = {}
    # 张量重建后旧标定立刻失效（cache 换了），所以 tensors 阶段也要重算。
    if only in ("", "tensors", "calibrate"):
        calib = stage_calibrate(case_dir, case, log)
    if tensors:
        write_index(case_dir, case, specs, tensors, log, calib)
    # 起点依赖张量（归一化因子）与参数表，二者任何一个变了都要重写。
    # 必须在 write_index 之后：参考实现按 index.toml 的 [[cache]] 找张量，
    # 新 case 第一次 build 时那张表是在上一行才写出来的。
    if only in ("", "tensors", "params", "start"):
        stage_start(case_dir, case, log)
    # README 读的是 index.toml / report.json / params，必须放在它们之后；
    # 放在 write_index 之前会让「从零重建」的 README 丢掉标定那一节。
    if only in ("", "readme"):
        stage_readme(case_dir, case, log)
    os.makedirs(os.path.join(case_dir, "logs"), exist_ok=True)
    with open(os.path.join(case_dir, "logs", "build.log"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(logs) + "\n")
    print("== %.1fs" % (time.time() - t0))
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "jobs"])
    ap.add_argument("case_dir", nargs="+")
    ap.add_argument("--only", default="",
                    choices=["", "specs", "momenta", "tensors", "params",
                             "start", "calibrate", "readme"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-max", type=int, default=None,
                    help="张量只算前 n 个事例（调试用；产物会与四动量不一致）")
    ap.add_argument("--out", default="jobs.json",
                    help="`jobs` 子命令的输出路径")
    args = ap.parse_args()
    if args.cmd == "jobs":
        def log(msg):
            print(msg, flush=True)
        emit_jobs([os.path.abspath(p) for p in args.case_dir], args.out, log)
        return 0
    if len(args.case_dir) != 1:
        raise SystemExit("build 只接受一个 case 目录（收到 %d 个）"
                         % len(args.case_dir))
    return build(os.path.abspath(args.case_dir[0]), args.only, args.force,
                 args.n_max)


if __name__ == "__main__":
    sys.exit(main())
