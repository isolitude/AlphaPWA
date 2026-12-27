#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把一个 case 的**全部事实**摊成一份 markdown 简报，交给 LLM。

为什么要有这一层
----------------
`design.md` §6 的关键刀口是：`spec.toml` / `case.toml` /
`resonances_config.toml` 是**生成时输入**，代码**不读**它们。但"代码不读"
不等于"LLM 不用知道" —— 恰恰相反，它们里面的信息必须被**写进代码**：

    A_R(e,k) = sum_{i in R} g_i * [prod_j f_j(s_j(e))] * W_i(e,k)

要把这个式子写死，LLM 必须知道（而且**不能靠猜**）：

* 每个族有几条道、道名的**顺序**（= 张量第 0 维的顺序）；
* 每条道乘**哪几个**传播子、类型是什么、参数在拟合向量的**哪个下标**；
* 每个传播子用哪个**子系统**的 s —— 而 s 由该节点的叶子展开决定
  （`design.md` §8.6 的坑①：`_1`/`_2` 配哪组 s，各族约定相反，不能从名字推）；
* 张量文件在哪、形状/dtype（**不做任何标定**：cache 拿来只归一化）；
* 每个自由参数的 `arg_index`、初值、`fixed`、误差。

这些东西**全部**能从盘上产物确定性地算出来（`agent/likelihood/build/resonances.py` +
`agent/likelihood/reference.py` 的同一套解析）。所以本脚本把它们摊平成人能读、
LLM 能照抄的清单 —— 而不是让 LLM 去解释 TOML 的嵌套结构（那正是
`design.md` 要砍掉的"运行时读行为配置"）。

本脚本**只读**输入与产物，不写任何 case 文件。

用法
----
    python -m agent.likelihood.gen.make_brief cases/psi_kkpipi              # 打到 stdout
    python -m agent.likelihood.gen.make_brief <case_dir> --out <file.md>
    python -m agent.likelihood.gen.make_brief <cases>/* --out-dir <dir>
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))

try:
    import tomllib as _toml
except ModuleNotFoundError:                                # python < 3.11
    import tomli as _toml

from agent.likelihood.build.resonances import (  # noqa: E402
    channels_of, family_spec, family_tie, family_tie_factors,
    load_config, node_leaves, spec_trees)
from agent.likelihood import spin as _spin  # noqa: E402


# ------------------------------------------------------------------ 小工具
def _load_toml(path):
    with open(path, "rb") as fh:
        return _toml.load(fh)


def _case_name(case_dir):
    return os.path.basename(os.path.abspath(case_dir).rstrip("/"))


def _spec_stem(spec):
    return os.path.splitext(os.path.basename(spec))[0]


def _channel_names(case_dir, spec):
    raw = _load_toml(os.path.join(case_dir, "specs", _spec_stem(spec) + ".toml"))
    return [c["name"] for c in (raw.get("channel") or [])]


def _tensor_file(case_dir, index, spec, basis):
    """返回 (相对路径, 文件名)；规则与 `agent/likelihood/reference.py:_tensor_path` 一致。"""
    stem = _spec_stem(spec)
    fname = None
    for fam in index.get("family", []):
        if fam.get("name") == stem or fam.get("spec") == stem:
            fname = fam.get(basis + "_file")
            break
    if fname is None:
        cands = sorted(glob.glob(os.path.join(case_dir, "tensors", stem, basis,
                                              "*.npy")))
        if not cands:
            return None, None
        fname = os.path.basename(cands[0])
    rel = os.path.join("tensors", stem, basis, fname)
    return rel, fname


# ------------------------------------------------------------------ 简报正文
def build_brief(case_dir):
    case_dir = os.path.abspath(case_dir)
    name = _case_name(case_dir)
    case = _load_toml(os.path.join(case_dir, "case.toml"))
    csec = case.get("case") or {}
    params = _load_toml(os.path.join(case_dir, "params", "free_params.toml"))["data"]
    params.sort(key=lambda r: r["arg_index"])
    index = {}
    idx_path = os.path.join(case_dir, "tensors", "index.toml")
    if os.path.exists(idx_path):
        index = _load_toml(idx_path)
    conf = load_config(case_dir)
    meta_path = os.path.join(case_dir, "data", "momenta.meta.json")
    meta = None
    if os.path.exists(meta_path):
        import json
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)

    by_path = {r["path"]: r for r in params}
    # 自由参数向量 x 的下标来自构建期产物 fit_start.<basis>.toml（两个表象的
    # 路径与顺序相同，只有数值不同）
    starts = {}
    for _b in ("cartesian", "helicity_cascade"):
        _p = os.path.join(case_dir, "params", "fit_start.%s.toml" % _b)
        if os.path.exists(_p):
            starts[_b] = _load_toml(_p)
    if not starts:
        raise SystemExit("%s 没有 params/fit_start.*.toml —— 先跑 "
                         "`python -m agent.likelihood.build.case build <case> --only start`"
                         % case_dir)
    start0 = next(iter(starts.values()))
    free_i = {r["path"]: r["i"] for r in start0["free"]}
    L = []
    w = L.append

    w("# case `%s` 的生成简报" % name)
    w("")
    w("> 由 `agent/likelihood/gen/make_brief.py` 从盘上产物确定性生成，**不要手改**。")
    w("> 本文件是**生成时输入**：写代码时照着抄，运行时不要读它，")
    w("> 也不要读 `case.toml` / `specs/*.toml` / `params/resonances_config.toml`。")
    w("> 运行时**只读**：张量 `.npy`、四动量 `.npz`、`params/fit_start.<basis>.toml`。")
    w("")

    # ------------------------------------------------ 1. 总体
    w("## 1. 这个 case")
    w("")
    w("| 项 | 值 |")
    w("|---|---|")
    w("| name | `%s` |" % name)
    w("| title | %s |" % (csec.get("title") or "（无）"))
    if (index.get("source") or []) and len({s.get("file") for s in index["source"]}) > 1:
        w("| 事例数 | data / mc / truth 各自独立，见 §2 |")
    else:
        w("| 事例数（单份 cache） | %s |" % csec.get("n_events"))
    w("| 族数 | %d |" % len(case.get("family") or []))
    n_free = sum(1 for r in params if not r.get("fixed", False))
    w("| 参数表行数 / 自由参数（= `x` 的长度） | %d / %d |" % (len(params), n_free))
    # ⚠️ 罚项权重住在 `case.toml` 的 `[penalties]`（旧版读的是 `[case]` 里的
    # 同名字段，那个位置从来没有过这些键，于是永远打印 "0"）。
    pen = case.get("penalties") or {}
    w("| 罚项 | fraction_penalty=%s, fraction_target=%s, fraction_prefix=%s, "
      "prior_penalty=%s |"
      % (pen.get("fraction_penalty", 0.0), pen.get("fraction_target", 1.1),
         pen.get("fraction_prefix", "t_data"),
         pen.get("prior_penalty", 0.0)))
    w("| 耦合初值尺度 coupling_scale | %s |" % csec.get("coupling_scale"))
    w("")

    # ------------------------------------------------ 2. 数据布局
    w("## 2. 四动量与 s 的来源")
    w("")
    bases = [f["name"] for f in case.get("family") or []]
    spec0 = _spec_stem(case["family"][0]["spec"])
    info0 = spec_trees(os.path.join(case_dir, "specs", spec0 + ".toml"))
    _srcs = index.get("source") or []
    if len({x.get("file") for x in _srcs}) > 1:
        w("四动量**按 role 分文件**（见下表）：每个 `npz` 里每个末态一个 `(N,)` 的 4 分量数组。")
    else:
        w("读 `<case>/data/momenta.npz`（numpy 的 `npz`，每个末态一个 `(N,)` 的 4 分量数组）。")
    w("")
    w("* `[input].keys` 的顺序（**这是列序，不能按名字重排**）：")
    w("  `%s`" % (", ".join(info0["keys"])))
    w("* `[input].layout`：`%s` —— 末轴分量顺序，**s = E² − (x²+y²+z²)**；"
      "写成 `(E,x,y,z)` 会得到 2.3 而不是 0.49 的质量（见 `agent/likelihood/build/resonances.py`）。"
      % info0["layout"])
    if meta:
        w("* 生成记录：守恒残差 %s、在壳 max %s、最紧两体余量 %s GeV"
          % (meta.get("conservation_abs"), meta.get("onshell_max_abs"),
             min(v["margin"] for v in meta.get("two_body_min", {}).values())
             if meta.get("two_body_min") else "n/a"))
    w("")
    srcs = index.get("source") or []
    multi = len({s.get("file") for s in srcs}) > 1
    if multi:
        w("**这个 case 用三个不同的四动量文件**（data / mc / truth 各自一批，"
          "事例数也不同）。映射全在 `tensors/index.toml` 里：")
        w("")
        w("| role | 四动量文件 | 事例数 | 张量 cache |")
        w("|---|---|---|---|")
        for s in srcs:
            role = s["role"]
            got = [c for c in (index.get("cache") or [])
                   if c.get("basis") == "cartesian" and role in (c.get("roles") or [])]
            w("| `%s` | `%s` | %d | %s |"
              % (role, s["file"], s.get("n", 0),
                 ", ".join("`%s`" % c["file"] for c in got) or "（缺）"))
        w("")
        w("所以**不要**按「一份数组切两段」来写：`data_*` / `mc_*` / `truth_*` "
          "分别来自各自的 cache，各自用自己的 `n`（`0` = 全部，超过就截断）。")
        w("上面的路径要**写死**进代码（照抄）；运行时不要读 `index.toml`。")
        w("逐事例的 `s(e)` 也必须对每个 role 用**它自己的**四动量文件算。")
        w("逐道归一化因子三个 role 共用，取自 `fit_start` 的 `[scale]`（§6），不要自己算。")
        w("")
    else:
        w("⚠️ **data / mc 的切法不对称**（`design.md` §8.6 坑②，写错照样跑）：")
        w("")
        w("```")
        w("data = 前 n_data 个        # t[:, :n_data]")
        w("mc   = 整份张量的末尾 n_mc 个   # t[:, N - n_mc:]   <- 不是 [:n_data+n_mc] 的后半段")
        w("```")
        w("")

    # ------------------------------------------------ 3. 族 / 道 / 张量
    w("## 3. 族、道表与张量")
    w("")
    w("**道在张量第 0 维的顺序 = spec 里 `[[channel]]` 的书写顺序**，逐族如下。")
    w("耦合参数名在同一行给出，参数下标见 §5。")
    w("")

    fam_rows = []
    for fam in case.get("family") or []:
        fname = fam["name"]
        spec = fam["spec"]
        chans = _channel_names(case_dir, spec)
        rel, base = _tensor_file(case_dir, index, spec, "cartesian")
        rel_c, base_c = _tensor_file(case_dir, index, spec, "helicity_cascade")
        ent = None
        for e in index.get("family", []):
            if e.get("name") == fname or e.get("spec") == _spec_stem(spec):
                ent = e
                break
        fam_rows.append((fam, spec, chans, ent, base, base_c))

    any_tie = False
    for fam, spec, chans, ent, base, base_c in fam_rows:
        fname = fam["name"]
        tie = family_tie(conf, fname)
        tie_fac = family_tie_factors(conf, fname)
        any_tie = any_tie or bool(tie)
        w("### 族 `%s`（spec `%s`，%d 条道%s）"
          % (fname, _spec_stem(spec), len(chans),
             "，%d 个独立耦合" % (len(chans) - len(tie)) if tie else ""))
        w("")
        w("| # | 道名 | 耦合参数（const / theta） |")
        w("|---|---|---|")
        for i, ch in enumerate(chans):
            if ch in tie:
                fac = float(tie_fac.get(ch, 1.0))
                if fac == 1.0:
                    w("| %d | `%s` | **共用** 道 `%s` 的耦合（本道在参数表里没有行） |"
                      % (i, ch, tie[ch]))
                else:
                    w("| %d | `%s` | **共用** 道 `%s` 的耦合 × (%.6g)（本道在参数表里没有行） |"
                      % (i, ch, tie[ch], fac))
            else:
                w("| %d | `%s` | `couplings.%s.%s.const` / `.theta` |"
                  % (i, ch, fname, ch))
        w("")
        if tie:
            w("⚠️ **共用耦合**（tf-pwa 的 `var_equal` / `from_trans`）：上表标「共用」的道乘的是领头道的")
            w("**同一个**复耦合 `g`（可带相对符号/实系数），不是各自一个。这一族的振幅是")
            w("")
            w("```")
            for f, lead in tie.items():
                fac = float(tie_fac.get(f, 1.0))
                if fac == 1.0:
                    w("g[%s] · (V[%s] + V[%s])" % (lead, lead, f))
                elif fac == -1.0:
                    w("g[%s] · (V[%s] - V[%s])" % (lead, lead, f))
                else:
                    w("g[%s] · (V[%s] + (%.6g) · V[%s])" % (lead, lead, fac, f))
            w("```")
            w("")
            w("其中每个 `V` 有**自己的**传播子与 s（见 §4）。归一化因子见 §6。")
            w("")
        if ent:
            if ent.get("cartesian_file"):
                w("* cartesian：`%s`，shape=`%s`，dtype=`%s`"
                  % (ent.get("cartesian_file"), ent.get("cartesian_shape"),
                     ent.get("cartesian_dtype")))
            else:
                w("* cartesian：**没有这份 cache**（本 case 未声明 cartesian 表象）")
            if base_c:
                w("* helicity_cascade：`%s`，shape=`%s`，dtype=`%s`"
                  % (ent.get("helicity_cascade_file"),
                     ent.get("helicity_cascade_shape"),
                     ent.get("helicity_cascade_dtype")))
                rel_hc, _ = _tensor_file(case_dir, index, spec, "helicity_cascade")
                sc_hc = _spin.load_sidecar(os.path.join(case_dir, rel_hc)) if rel_hc else None
                if sc_hc and sc_hc.get("axes"):
                    ax_desc = " × ".join(
                        "%s%s" % (ax.get("particle") or ax.get("quantity"), ax.get("slots"))
                        for ax in sc_hc["axes"])
                    w("* 外自旋轴（`%s`）：%s（`%s.json` 仅供生成期参考，运行时不要读）"
                      % (sc_hc.get("spin_basis", "-"), ax_desc,
                         ent.get("helicity_cascade_file")))
            else:
                w("* helicity_cascade：**没有这份 cache**（本 case 只能跑 ")
                w("  cartesian；这是设计如此，不是缺产物）")
        w("")

    # ------------------------------------------------ 4. 传播子
    w("## 4. 每个道乘哪些传播子、用哪个 s（承重约定，不能猜）")
    w("")
    w("⚠️ 这一节是 `design.md` §8.6 的坑①：**同一个族里 `_1`/`_2` 道可能配不同的")
    w("子系统 s，各族约定还相反**。下面逐道写死，照抄即可；不要按道名推断。")
    w("")
    w("公式（`BW`，`s` 是**不变质量的平方**）：")
    w("")
    w("```")
    w("BW(m, G, s) = 1 / ((m*m - s) - 1j*m*G)")
    w("```")
    w("")
    from agent.likelihood.formulas import propagators as _P
    kinds = []
    for fam in case.get("family") or []:
        fc = family_spec(conf, fam["name"]) or {"propagators": {}}
        for p in fc["propagators"].values():
            if p["kind"] not in ("BW", "none") and p["kind"] not in kinds:
                kinds.append(p["kind"])
    if kinds:
        w("本 case 还用到下面这些线形。**公式照抄 `agent/likelihood/formulas/propagators.py` 的同名函数**")
        w("（或直接 import 调用 —— 那是公式库，R2 允许；它返回原生复数，")
        w("要 dplex 时用 `dconstruct(f.real, f.imag)`）。静态参数以关键字传入：")
        w("")
        w("| 类型 | 函数 | 拟合参数 | 静态参数 | 需要 s2 |")
        w("|---|---|---|---|---|")
        for k in kinds:
            fn = _P.PROPAGATORS[k][0]
            w("| `%s` | `propagators.%s` | %s | %s | %s |"
              % (k, fn.__name__, ", ".join(_P.required(k)) or "—",
                 ", ".join(_P.static_required(k)) or "—",
                 "是" if _P.needs_s2(k) else "否"))
        w("")
    for fam, spec, chans, ent, base, base_c in fam_rows:
        fname = fam["name"]
        fam_conf = family_spec(conf, fname)
        spec_path = os.path.join(case_dir, "specs", _spec_stem(spec) + ".toml")
        info = spec_trees(spec_path)
        if not fam_conf or not fam_conf["propagators"]:
            w("### 族 `%s`：**没有传播子**（恒等 1）" % fname)
            w("")
            continue
        w("### 族 `%s`" % fname)
        w("")
        has_static = any(p.get("static") or p.get("s2")
                         for p in fam_conf["propagators"].values())
        if has_static:
            w("| 传播子 id | 类型 | 参数（拟合向量路径） | 静态参数（**写死**，不进拟合向量） |")
            w("|---|---|---|---|")
        else:
            w("| 传播子 id | 类型 | 参数（拟合向量路径） |")
            w("|---|---|---|")
        for pid, p in fam_conf["propagators"].items():
            ps = []
            for nm in p["params"]:
                key = "resonances.%s.propagators.%s.%s" % (fname, pid, nm)
                row = by_path.get(key)
                if row is None:
                    ps.append("%s=**缺行**" % nm)
                elif row.get("fixed"):
                    ps.append("%s = **%r**（固定，写死成常数）" % (nm, float(row["value"])))
                else:
                    ps.append("%s ← `x[%d]`" % (nm, free_i[key]))
            if has_static:
                st = ", ".join("`%s = %r`" % (k, v) for k, v in (p.get("static") or {}).items())
                if p.get("s2"):
                    st = (st + "<br>" if st else "") + "s2 = 节点 `%s`（见下表）" % p["s2"]
                w("| `%s` | `%s` | %s | %s |" % (pid, p["kind"], "<br>".join(ps), st or "—"))
            else:
                w("| `%s` | `%s` | %s |" % (pid, p["kind"], "<br>".join(ps)))
        w("")
        per_ch = channels_of(fam_conf, chans)
        w("| # | 道名 | 乘的传播子（按此顺序） | 每个传播子的 s = 这些末态之和 |")
        w("|---|---|---|---|")
        for i, ch in enumerate(chans):
            pids = per_ch[ch]
            if not pids:
                w("| %d | `%s` | （无，恒等 1） | — |" % (i, ch))
                continue
            pieces = []
            for pid in pids:
                p = fam_conf["propagators"][pid]
                if p["kind"] == "none":
                    pieces.append("`%s`: 恒等 1" % pid)
                    continue
                leaves = node_leaves(info, ch, p["s"])
                piece = "`%s`(`%s`, s=%s" % (pid, p["kind"], " + ".join(leaves))
                if p.get("s2"):
                    piece += "; s2=%s" % " + ".join(node_leaves(info, ch, p["s2"]))
                pieces.append(piece + ")")
            w("| %d | `%s` | %s | %s |" % (i, ch,
                                           " × ".join(pids), "<br>".join(pieces)))
        w("")
        # 明确点出"同族两道 s 不同"的族，最容易错
        sig = {}
        for ch in chans:
            key = tuple(tuple(node_leaves(info, ch, fam_conf["propagators"][pid]["s"]))
                        for pid in per_ch[ch]
                        if fam_conf["propagators"][pid]["kind"] != "none")
            sig.setdefault(key, []).append(ch)
        if len(sig) > 1:
            w("⚠️ **本族的道用了不止一套 s 配对**（最容易写错的地方）：")
            for key, chs in sig.items():
                w("* %s → %s" % (", ".join("`%s`" % c for c in chs),
                                 " | ".join(" + ".join(k) for k in key) or "（无）"))
            w("")

    # ------------------------------------------------ 5. 参数表
    w("## 5. 拟合向量 `x` 与固定参数")
    w("")
    w("`likelihood(args, data)` 的 `args` **只含自由参数**，顺序与")
    w("`params/fit_start.<basis>.toml` 的 `[[free]]` 一致（`args[i]` ↔ `[[free]].i = i`）。")
    w("`initial_args` 返回那份文件里的 `value`（**已是归一化坐标**，不要再换算）。")
    w("固定参数**不进** `args`，在代码里写成常数（下面第二张表）。")
    w("")
    # ⚠️ prior_center 必须单独一列：它是先验的**中心**，不是初值。
    w("| `x[i]` | path | 先验中心（`fit_start` 的 `prior_center`） |")
    w("|---|---|---|")
    for r in start0["free"]:
        pc = r.get("prior_center")
        w("| %d | `%s` | %s |" % (r["i"], r["path"],
                                   repr(float(pc)) if pc is not None else "无"))
    w("")
    fixed_rows = [r for r in params if r.get("fixed")]
    if fixed_rows:
        w("固定参数（**写死**，数值逐位照抄）：")
        w("")
        w("| path | 值 |")
        w("|---|---|")
        for r in fixed_rows:
            w("| `%s` | %r |" % (r["path"], float(r["value"])))
        w("")
    if any(r.get("prior_center") is not None for r in start0["free"]):
        w("⚠️ 先验中心是 `C_prior` 的**中心**，不是初值。没有中心的位**不加先验**；")
        w("σ 取同一行的 `error`（`fit_start` 里已换算到归一化坐标）。")
        w("")

    # ------------------------------------------------ 6. 归一化
    w("## 6. 逐道归一化：因子在 `fit_start` 的 `[scale]` 里")
    w("")
    w("每个族一行，逐道一个实数 `scale[i]`（构建期由参考实现算好）。振幅里写")
    w("")
    w("```")
    w("A_R = Σ_i (g_i · scale_R[i]) · f_i · W_i        # 乘在耦合上，张量保持原样")
    w("```")
    w("")
    w("**不要自己算** `1/mean|T|`，也不要换算 `x0`：`fit_start` 里的 `value` 已经是")
    w("同一套坐标。乘在耦合上（而不是预先缩放张量）的好处是同一份张量可以被")
    w("多个族共用，不用复制。")
    w("")
    if any_tie:
        w("⚠️ **共用耦合的道**：`[scale]` 里跟随道的因子**已经**取成领头道的，")
        w("照表用即可；跟随道乘领头道的 `g`（§3 标「共用」）。")
        w("")
    w("⚠️ **归一化就是全部**。`tensors/index.toml` 里的 `calibration_*` 是 cache")
    w("构建期的记录，likelihood **不读、不乘**（`agent/likelihood/docs/math.md` §4.1）。")
    w("")
    # ------------------------------------------------ 7. 似然
    w("## 7. 要实现的式子")
    w("")
    # 解析各表象的外自旋布局（判断是经典 1-- 三分量横向布局还是通用开自旋布局）
    spin_layouts = {}
    if fam_rows:
        _fam0, spec_first, _chs0, ent0, _bc0, _bh0 = fam_rows[0]
        _info_first = spec_trees(os.path.join(case_dir, "specs", _spec_stem(spec_first) + ".toml"))
        for _b in ("cartesian", "helicity_cascade"):
            if _b not in starts:
                continue
            _rel, _fname = _tensor_file(case_dir, index, spec_first, _b)
            if not _rel:
                continue
            _shape = (ent0.get(_b + "_shape") if ent0 else None)
            if _shape is None:
                _p_arr = os.path.join(case_dir, _rel)
                if os.path.exists(_p_arr):
                    _shape = list(onp.load(_p_arr, mmap_mode="r").shape)
            if _shape is None:
                continue
            _sc = _spin.load_sidecar(os.path.join(case_dir, _rel))
            _dtype = ((ent0.get(_b + "_dtype") if ent0 else None)
                      or ("complex128" if _b == "helicity_cascade" else "float64"))
            spin_layouts[_b] = (
                _spin.resolve_spin_layout(
                    csec, _info_first, _b, _shape, sidecar=_sc, source=_rel),
                _dtype,
            )

    is_legacy_ee = (
        bool(spin_layouts)
        and all((not ly["has_sidecar"]) and ly["mode"] == "ee_transverse"
                and ly["component_shape"] == (3,)
                for ly, _dt in spin_layouts.values())
    )

    if is_legacy_ee:
        w("```")
        w("V_i(e,k) = [prod_{j in props(i)} f_j(s_j(e))] * W_i(e,k)     # 先逐道乘线形")
        w("A_R(e,k) = sum_{i in R} g_i * V_i(e,k)                       # 道相干，逐族")
        w("A(e,k)   = sum_R A_R(e,k)                                    # 族间相干")
        w("I(e)     = sum_{k in transverse} |A(e,k)|^2")
        w("L        = -sum_{e in data} log I(e) + N_data * log( <I>_mc )")
        w("```")
        w("")
        w("横向槽位（**承重**，写错不报错只是算错）：")
        w("")
        w("| basis | 末轴含义 | 取哪些槽位 | 张量 dtype |")
        w("|---|---|---|---|")
        w("| `cartesian` | 洛伦兹指标 (x,y,z) | `(0, 1)` = (x,y) | float64 |")
        w("| `helicity_cascade` | 螺旋度槽位 (λ=+1,0,-1) | `(0, 2)` = (+1,−1) | complex128 |")
        w("")
    else:
        w("```")
        w("V_i(e,k) = [prod_{j in props(i)} f_j(s_j(e))] * W_i(e,k)     # 先逐道乘线形")
        w("A_R(e,k) = sum_{i in R} g_i * V_i(e,k)                       # 道相干，逐族")
        w("A(e,k)   = sum_R A_R(e,k)                                    # 族间相干")
        w("I(e)     = sum_{k=0..K-1} |A(e,k)|^2                         # 对投影后的全部外自旋槽位求和")
        w("L        = -sum_{e in data} log I(e) + N_data * log( <I>_mc )")
        w("```")
        w("")
        w("外自旋投影与展平（**写死在 `load_data` 里**，运行时不要读 `.npy.json`）：")
        w("")
        w("| basis | 原始外自旋形状 | 初态极化 | 母粒子轴切片 (`axis=2`) | 展平宽度 `K` | dtype |")
        w("|---|---|---|---|---|---|")
        for _b, (ly, _dt) in spin_layouts.items():
            _keep_txt = ("全部保留" if ly["keep_axis2"] is None
                         else "`%s`（%s）" % (list(ly["keep_axis2"]), list(ly["active_mother"])))
            w("| `%s` | `%s` | `%s` | %s | `%d` | %s |"
              % (_b, list(ly["component_shape"]), ly["mode"], _keep_txt, ly["k"], _dt))
        w("")
        w("`load_data` 中的切片与展平示例：")
        w("")
        w("```python")
        for _b, (ly, _dt) in spin_layouts.items():
            w("# basis == %r" % _b)
            if ly["keep_axis2"] is not None:
                w("t = t[:, sl][:, :, %s]" % list(ly["keep_axis2"]))
            else:
                w("t = t[:, sl]")
            if ly["needs_reshape"]:
                w("t = t.reshape(t.shape[0], t.shape[1], %d)" % ly["k"])
        w("```")
        w("")
    w("⚠️ `I` 必须取 `|A|^2`（`re²+im²`），**不是** `Re(A)²`：耦合是复数，")
    w("纯实耦合时两者恰好相等，于是这个 bug 会被掩盖到用上复相位为止。")
    w("")
    pen = case.get("penalties") or {}
    fw = float(pen.get("fraction_penalty", 0.0) or 0.0)
    pw = float(pen.get("prior_penalty", 0.0) or 0.0)
    if fw or pw:
        w("本 case 的罚项**是开着的**，必须写进 `likelihood`：")
        w("")
        w("| 项 | 权重 | 说明 |")
        w("|---|---|---|")
        if fw:
            _pref = str(pen.get("fraction_prefix", "t_data"))
            _pref = _pref[2:] + "_" if _pref.startswith("t_") else _pref
            w("| `C_frac` | `%g`（写死） | 目标 `f_total = %s`，用 `%s*` 那批事例算份额 |"
              % (fw, pen.get("fraction_target", 1.1), _pref))
        if pw:
            w("| `C_prior` | `%g`（写死） | 中心取 `prior_center`，σ 取 `error`（都在 `fit_start` 里） |" % pw)
        w("")
        w("关掉它们等于换了一个模型 —— 例如 `lambda_tfc=1000` 是强约束。")
    else:
        w("本 case 的两条罚项权重都是 0，所以 `L` 就是上面两项：**不要写**")
        w("`C_frac` / `C_prior`（开关是生成时的决定，不是运行时的 if）。")
    w("")

    # ------------------------------------------------ 7.5 本 case 的 notes
    # `cases/<case>/notes/*.md` 是**人写**的、"这个 case 特有的是什么"。
    # 与通用要求（`agent/likelihood/gen/templates/likelihood_requirements.md`）分开：
    # 通用规则每个 case 都一样，写五遍必然漂移；这里只放推不出来的东西
    # （`_1`/`_2` 配对哪族相反、哪族的 s 全部相同、哪个基设计上没有）。
    notes_dir = os.path.join(case_dir, "notes")
    note_files = sorted(glob.glob(os.path.join(notes_dir, "*.md"))) \
        if os.path.isdir(notes_dir) else []
    if note_files:
        w("## 7.5 这个 case 特有的东西（人写，**必须遵守**）")
        w("")
        w("下面是这个 case 的 `notes/` 目录，逐份贴出。它们记录的是"
          "**不能从通用规则推导、")
        w("也不能从道名推断**的事实与坑。")
        w("")
        for nf in note_files:
            with open(nf, encoding="utf-8") as fh:
                body = fh.read().strip()
            w("<!-- 来自 cases/%s/notes/%s -->" % (name, os.path.basename(nf)))
            w("")
            w(body)
            w("")
        w("")

    # ------------------------------------------------ 8. 参考数值
    w("## 8. 参考数值（自检用，**不许硬编码**）")
    w("")
    w("完整基准在 `<case>/baselines/%s.json`，由 `agent.likelihood.verify.verify_impl` 自动比对：" % name)
    w("`L`、`|grad|`、`grad` 全向量、以及一个**扰动点**上的同样三项（防止")
    w("「基准点恰好让某项退化」）。验收线：相对差 ≤ 1e-12（同一设备同一 jax 版本）。")
    w("")
    w("**不要读那个 json 去凑数** —— 比对是双向的（`L` 与整条 `grad`），")
    w("硬编码一个标量只会在梯度上立刻暴露。")
    w("")
    return "\n".join(L)


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case_dirs", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args(argv)

    if args.out and len(args.case_dirs) != 1:
        raise SystemExit("--out 只能配一个 case（用 --out-dir 处理多个）")

    for cd in args.case_dirs:
        text = build_brief(cd)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
            print("wrote %s (%d chars)" % (args.out, len(text)))
        elif args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            p = os.path.join(args.out_dir, _case_name(cd) + ".md")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
            print("wrote %s (%d chars)" % (p, len(text)))
        else:
            print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
