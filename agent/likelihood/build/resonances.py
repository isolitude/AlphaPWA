#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐道传播子的**配置解析**与**逐事例 $s$ 的计算**。

分工
----
* `agent/likelihood/formulas/propagators.py`  公式 $f_R(s)$（纯数学，无 I/O）
* `agent/likelihood/build/resonances.py`   本文件：配置结构、按道解析"哪个子系统"、算 s
* `agent/likelihood/build/case.py`         生成 `params/resonances_config.toml` 与 `free_params.toml`
* `agent/likelihood/reference.py`   读配置、把 $f_i(s_i(e))$ 乘进每一道的振幅

数据流
------
    momenta.npz + spec 的树
        └─> s_data / s_mc        每个 (族, 传播子) 一条 (N,) 数组，只算一次
    resonances_config.toml
        └─> 每族 default 列表 + 逐道覆盖
    free_params.toml 里的 resonances.* 行
        └─> 传播子的 (m, Γ, …) 是**拟合向量的一部分**（可以 fixed，也可以自由）

于是振幅是

    A(e, k) = Σ_族 Σ_{i∈族} [ Π_{j∈prop(i)} f_j(s_j(e)) ] g_i W_i(e, k)

`Π_j` 就是"这个道要几个传播子就乘几个"，例如 φ 的 BW × f_J 的线形，
这里由配置决定，乘 0 个也行（`propagator_type="none"`）。
"""
from __future__ import annotations

import math
import os

try:
    import tomllib as _toml
except ModuleNotFoundError:                                # python < 3.11
    import tomli as _toml

from agent.likelihood.formulas.propagators import PROPAGATORS, required as prop_required
from agent.likelihood.formulas.propagators import needs_s2 as prop_needs_s2
from agent.likelihood.formulas.propagators import static_required as prop_static


class ResonanceError(ValueError):
    """传播子配置不合法（未知类型 / 缺参数 / 节点解析不到）。"""


# ------------------------------------------------------------------ spec 侧
def spec_trees(spec_path):
    """从 spec 取出 `[input]`、`[particles]` 与逐道的树覆盖。

    返回::

        {"keys": [...], "layout": "x,y,z,E",
         "particles": {名: {"J":…, "daughters": [...] , "mass":…}},
         "channels": {道名: {节点: [d1, d2]}},   # 只含**覆盖**过的节点
         "channel_order": [道名, ...]}

    `channels` 的顺序就是 cache 的行序 —— 传播子必须按同一个顺序逐道绑定，
    否则会把 A 道的线形乘到 B 道上（数值上表现为"某个道整体差几倍"）。
    """
    with open(spec_path, "rb") as fh:
        raw = _toml.load(fh)
    inp = raw.get("input") or {}
    keys = list(inp.get("keys") or [])
    if not keys:
        raise ResonanceError("%s 缺 [input].keys" % spec_path)
    layout = (inp.get("layout") or "x,y,z,E").replace(" ", "")
    parts = {}
    for nm, p in (raw.get("particles") or {}).items():
        _j = float(p.get("J", 0))
        parts[nm] = {"J": int(_j) if _j.is_integer() else _j,
                     "parity": (int(p["parity"]) if p.get("parity") is not None else None),
                     "mass": float(p.get("mass", 0.0)),
                     "daughters": list(p["daughters"]) if p.get("daughters") else []}
    chans, order = {}, []
    for c in (raw.get("channel") or []):
        nm = c["name"]
        order.append(nm)
        chans[nm] = {k: list(v) for k, v in (c.get("tree") or {}).items()}
    return {"keys": keys, "layout": layout, "particles": parts,
            "channels": chans, "channel_order": order,
            "top": (raw.get("chain") or {}).get("top")}


def infer_resonance_node(info):
    """猜"这个族的共振是哪个节点"—— 只在 `case.toml` 没写 `node` 时用。

    规则（按顺序，都是这些退役拓扑的实际形状）：

      1. 顶层的 daughter 里，**不在末态**里的那个 —— `ψ → R + spectator`；
      2. 都是末态（如 `ψ → ω + f₂` 两边都是中间态）时，取第一个；
      3. 顶层只有一个 daughter、或根本没有 daughter 时报错。

    ⚠️ 这是**猜测**，`case.toml` 里显式写 `node = "..."` 永远优先。
    """
    top, parts, keys = info.get("top"), info["particles"], set(info["keys"])
    if not top or top not in parts:
        raise ResonanceError("spec 里找不到顶层节点 %r" % top)
    ds = parts[top]["daughters"]
    if not ds:
        raise ResonanceError("顶层 %s 没有 daughter，无法猜共振节点" % top)
    for d in ds:
        if d not in keys:
            return d
    return ds[0]


# ------------------------------------------------------------------ 树遍历
def node_leaves(info, channel, node, _stack=None):
    """把节点展开成末态名列表。

    节点拓扑有两个来源，**合并**使用（与 `emitter._node_mom` 同一条规则）：

      * 该道的 `tree` 覆盖（`[[channel]].tree`）—— 三体置换族/镜像道靠它
        区分"哪一对配成共振"；
      * spec 的 `[particles].daughters` —— 没覆盖的节点走它。

    解析不到就报错，不静默返回空列表（空列表会让该道的传播子恒等于 1，
    看起来"跑通了"，其实少乘了一个线形）。
    """
    keys = set(info["keys"])
    parts = info["particles"]
    tree = info["channels"].get(channel) or {}
    _stack = _stack or []

    def walk(nm):
        if nm in keys:
            return [nm]
        if nm in _stack:
            raise ResonanceError("树里有环：%s" % " -> ".join(_stack + [nm]))
        ds = tree.get(nm) or (parts.get(nm) or {}).get("daughters")
        if not ds:
            # 旧风格配置可能把 `Sbc` 写成 cache 文件名（"phi_kk"/"f_kk"），
            # 那不是节点名。给出能直接照做的修法，而不是 KeyError。
            hint = ""
            if nm.endswith("_kk") or nm not in parts:
                hint = ("\n  （看起来像旧 cache 名而不是节点名。"
                        "`s` 要写成 spec `[particles]` 里的一个**衰变节点**，"
                        "例如 b1 / phi / Kstar —— 它的末态由树的 daughters 展开。）")
            raise ResonanceError(
                "道 %s 的节点 %r 既不是末态，也没有 daughter"
                "（该道 tree 与 [particles].daughters 都没有它）%s"
                % (channel, nm, hint))
        out = []
        for d in ds:
            out += walk(d)
        return out

    return walk(node)


def s_of_node(mom, layout, keys, leaves, np):
    r"""$s = (\sum p_\text{leaf})^2$，返回 `(N,)` **实数**（不含开方）。

    `mom` 是 `(N, n_part, 4)`；`keys` 是 `[input].keys`（列 -> 末态名，
    与 `mom` 的列一一对应）；`layout` 说明末轴的分量顺序。

    末轴顺序是**承重约定**：协变侧是 `x,y,z,E`，写死任何一个都会"自洽地算错"
    （把 `(E,x,y,z)` 当 `(x,y,z,E)` 用，质量会变成 2.3 而不是 0.49）。
    """
    order = layout.replace(" ", "").split(",")
    if sorted(order) != ["E", "x", "y", "z"]:
        raise ResonanceError("[input].layout 只能含 E/x/y/z，收到 %r" % layout)
    pos = {c: i for i, c in enumerate(order)}
    col = {k: i for i, k in enumerate(keys)}
    miss = [lf for lf in leaves if lf not in col]
    if miss:
        raise ResonanceError("s 的末态 %s 不在 [input].keys（%s）里"
                             % (miss, list(keys)))
    total = mom[:, col[leaves[0]], :]
    for lf in leaves[1:]:
        total = total + mom[:, col[lf], :]
    e = total[:, pos["E"]]
    px = total[:, pos["x"]]
    py = total[:, pos["y"]]
    pz = total[:, pos["z"]]
    return e * e - (px * px + py * py + pz * pz)


def load_momenta(case_dir, info, np=None, path=None):
    """读四动量 npz → `(N, n_part, 4)`，按 `[input].keys` 堆叠。

    `path` 缺省是 `<case>/data/momenta.npz`（旧布局）；`[[p4]]` 声明了
    data/mc/truth 各自的文件时由调用方显式给出 —— 拼接点只有这一处。

    `np` 默认 numpy；拟合侧要 jax 数组时传 `jax.numpy`。读盘部分始终用 numpy
    （jax 不能读 npz），再 `np.asarray` 搬上设备。
    """
    import numpy as onp
    if path is None:
        path = os.path.join(case_dir, "data", "momenta.npz")
    if not os.path.exists(path):
        raise ResonanceError(
            "缺 %s —— 传播子要逐事例的 s，必须有四动量。"
            "先跑 `case.py build <case> --only momenta`" % path)
    d = onp.load(path)
    keys = info["keys"]
    miss = [k for k in keys if k not in d.files]
    if miss:
        raise ResonanceError("%s 缺末态 %s（有 %s）"
                             % (path, miss, list(d.files)))
    arrs = [onp.asarray(d[k], dtype=onp.float64) for k in keys]
    n = {a.shape[0] for a in arrs}
    if len(n) != 1:
        raise ResonanceError("%s 里各末态事例数不一致：%s" % (path, n))
    mom = onp.stack(arrs, axis=1)                      # (N, n_part, 4)
    return mom if np is None else np.asarray(mom)


# ------------------------------------------------------------------ 配置
def load_config(case_dir):
    """读 `params/resonances_config.toml` → `{"resonances": {...}}`。

    缺文件时返回空 dict —— 那是"这个 case 没配传播子"，等价于恒等 1，
    与加入此功能之前的行为一致（老 case 不会因为没写这个文件就跑不了）。
    """
    path = os.path.join(case_dir, "params", "resonances_config.toml")
    if not os.path.exists(path):
        return {"resonances": {}}
    with open(path, "rb") as fh:
        raw = _toml.load(fh)
    raw.setdefault("resonances", {})
    return raw


def parse_tie(raw, family="", channels=None):
    """解析 `[[family]].tie` -> `(tie_map, tie_factors)`。

    兼容三种写法：
      * `"跟随道" = "领头道"`                         -> 系数 `+1.0`
      * `"跟随道" = { lead = "领头道", sign = -1.0 }` -> 也接受 `factor` 键
      * `"跟随道" = ["领头道", -1.0]`                 -> 二元序列

    规则：系数必须有限且非零；若给出 `channels`，两边道名都必须在其中；
    不许自指，不许链式绑定。
    """
    tie = {}
    factors = {}
    for k, v in (raw or {}).items():
        f = str(k)
        if isinstance(v, str):
            lead, fac = v, 1.0
        elif isinstance(v, dict):
            if "lead" not in v:
                raise ResonanceError(
                    "族 %s 的 tie[%r] 是 dict 时必须含 lead 字段（收到 %r）"
                    % (family, f, v))
            lead = str(v["lead"])
            raw_fac = v.get("sign", v.get("factor", 1.0))
            if isinstance(raw_fac, bool):
                raise ResonanceError(
                    "族 %s 的 tie[%r] 系数不能是 bool（收到 %r）"
                    % (family, f, raw_fac))
            fac = float(raw_fac)
        elif isinstance(v, (list, tuple)) and len(v) == 2:
            lead = str(v[0])
            if isinstance(v[1], bool):
                raise ResonanceError(
                    "族 %s 的 tie[%r] 系数不能是 bool（收到 %r）"
                    % (family, f, v[1]))
            fac = float(v[1])
        else:
            raise ResonanceError(
                "族 %s 的 tie[%r] 无法解析：%r（应为领头道名、"
                "{ lead = \"...\", sign = -1 } 或 [\"...\", -1]）"
                % (family, f, v))
        if not math.isfinite(fac) or fac == 0.0:
            raise ResonanceError(
                "族 %s 的 tie[%r] 系数必须有限且非零（收到 %r）"
                % (family, f, fac))
        tie[f] = lead
        factors[f] = fac
    for f, lead in tie.items():
        if channels is not None and (f not in channels or lead not in channels):
            raise ResonanceError(
                "族 %s 的 tie %s -> %s 点到了不存在的道（有 %s）"
                % (family, f, lead, list(channels)))
        if f == lead:
            raise ResonanceError("族 %s 的 tie 把 %s 绑到自己" % (family, f))
        if lead in tie:
            raise ResonanceError("族 %s 的 tie 不许链式：%s -> %s -> %s"
                                 % (family, f, lead, tie[lead]))
    return tie, factors


def family_spec(conf, family):
    """取某族的配置项，并把 `propagators` 规范化成**有序**的 `{id: {...}}`。

    TOML 的 table 保序（tomllib dict 保插入序），但 `default` 列表显式给出
    乘的顺序 —— 乘法可交换，顺序不影响数值，只影响可读性与日志。
    """
    ent = (conf.get("resonances") or {}).get(family)
    if not ent:
        return None
    props = {}
    for pid, p in (ent.get("propagators") or {}).items():
        kind = p.get("propagator_type", "BW")
        if kind not in PROPAGATORS:
            raise ResonanceError(
                "族 %s 的传播子 %s 用了未知 propagator_type=%r（可用：%s）"
                % (family, pid, kind, ", ".join(sorted(PROPAGATORS))))
        node = p.get("node") or p.get("s") or p.get("Sbc") or pid
        params = {}
        for nm in prop_required(kind):
            if nm not in p:
                raise ResonanceError(
                    "族 %s 的传播子 %s（%s）缺参数 %r（需要 %s）"
                    % (family, pid, kind, nm, list(prop_required(kind))))
            params[nm] = p[nm]
        static = dict(p.get("static") or {})
        need_static = prop_static(kind)
        if set(static) != set(need_static):
            raise ResonanceError(
                "族 %s 的传播子 %s（%s）的 static 应为 %s，收到 %s"
                % (family, pid, kind, list(need_static), sorted(static)))
        if prop_needs_s2(kind) != bool(p.get("s2")):
            raise ResonanceError("族 %s 的传播子 %s（%s）%s s2"
                                 % (family, pid, kind,
                                    "缺" if prop_needs_s2(kind) else "不该有"))
        props[pid] = {"id": pid, "kind": kind, "node": node,
                      # `s` = 用哪个子系统的不变质量；缺省与 node 相同。
                      # 老风格配置可能只有 `Sbc = "<族名>"`（旧 cache 命名约定），
                      # 不是节点名 —— 那种配置会被 `node_leaves` 拒绝并给出提示。
                      "s": p.get("s") or p.get("node") or p.get("Sbc") or pid,
                      # 第二个逐事例不变量（只有 `NEEDS_S2` 的种类有）
                      "s2": p.get("s2"),
                      # 不进拟合向量的常数（l、d、子粒子质量…）
                      "static": {k: static[k] for k in need_static},
                      "params": params, "doc": p.get("note", "")}
    default = list(ent.get("default") or list(props))
    for pid in default:
        if pid not in props:
            raise ResonanceError("族 %s 的 default 点到了不存在的传播子 %r"
                                 "（已定义：%s）" % (family, pid, list(props)))
    per_ch = {k: list(v) for k, v in (ent.get("channels") or {}).items()}
    for ch, ids in per_ch.items():
        for pid in ids:
            if pid not in props:
                raise ResonanceError(
                    "族 %s 的道 %s 点到了不存在的传播子 %r（已定义：%s）"
                    % (family, ch, pid, list(props)))
    tie, tie_factors = parse_tie(ent.get("tie"), family=family)
    return {"spec": ent.get("spec"), "default": default, "propagators": props,
            "channels": per_ch, "tie": tie, "tie_factors": tie_factors}


def family_tie(conf, family):
    """`{跟随道: 领头道}`（共用复耦合）；没配就是空 dict。"""
    ent = (conf.get("resonances") or {}).get(family) or {}
    return parse_tie(ent.get("tie"), family=family)[0]


def family_tie_factors(conf, family):
    """`{跟随道: 实系数}`（共用复耦合的相对符号/比例）；没配就是空 dict。"""
    ent = (conf.get("resonances") or {}).get(family) or {}
    return parse_tie(ent.get("tie"), family=family)[1]


def channels_of(fam_conf, channel_names):
    """逐道展开成 `{道名: [prop_id, ...]}`，顺序与 cache 行序一致。"""
    if not fam_conf:
        return {ch: [] for ch in channel_names}
    out = {}
    for ch in channel_names:
        out[ch] = list(fam_conf["channels"].get(ch, fam_conf["default"]))
    return out
