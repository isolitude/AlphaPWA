#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四动量来源（data / mc / truth）与张量 cache 路径的**唯一**约定。

生成侧（`agent/likelihood/build/case.py`）与似然侧（`agent/likelihood/reference.py`）都从这里取，
不各写一份 —— 早先"哪段事例进 data、哪段进 mc"散在两个文件里，改一处忘另一处
就会得到"似然用错了事例但看起来自洽"的结果。

两代布局
--------
**旧（split）**：一个文件 `data/momenta.npz`，`n_events` 一批。
    data  = 前段 `[0, n_data)`
    mc    = 后段 `[n-n_mc, n)`
    truth = mc 段的**前缀**（`mc[:n_truth]`）
没有 `[[p4]]` 的 case 自动走这条，**数值与行为完全不变**。

**新（sources）**：`case.toml` 里逐个 role 声明自己的文件与事例数::

    [[p4]]
    role = "data"
    file = "data/momenta_data.npz"
    n = 10000
    seed = 101

    [[p4]]
    role = "mc"
    file = "data/momenta_mc.npz"
    n = 1200000
    seed = 102

    [[p4]]                    # 可省；省略时 truth = mc（前缀）
    role = "truth"
    file = "data/momenta_truth.npz"
    n = 200000

    `file` 相对 case 目录（绝对路径也接受）。两个 role 可以指向**同一个**
    `file`（事例数必须相同），此时共用一份缓存。`existing = true` 表示
    "这份文件我自己准备，不要生成"。

张量 cache 目录
---------------
    tensors/<spec>/<basis>/             主 source（含 data 的那份文件）
    tensors/<spec>/<basis>/<key>/       其余 source，`key` = 文件名（不含扩展名）

`index.toml` 的 `[[cache]]` 段把 (spec, basis, roles) -> 相对路径 记全，
似然侧只认那张表；拿不到就退回旧布局的 `[[family]]` 字段。
"""
from __future__ import annotations

import os

try:
    import tomllib as _toml
except ModuleNotFoundError:                                   # python < 3.11
    import tomli as _toml

#: 角色。顺序即"份额/先验/切段"的检查顺序，不要随意改。
ROLES = ("data", "mc", "truth")


# ------------------------------------------------------------------ 读
def load_case_toml(case_dir):
    with open(os.path.join(case_dir, "case.toml"), "rb") as fh:
        return _toml.load(fh)


# ------------------------------------------------------------------ 计划
def plan(case_dir, case=None):
    """`case.toml` -> 来源计划。

    返回::

        {"mode": "split" | "sources",
         "files": [{"key", "path", "n", "seed", "roles", "generate"}],
         "primary": <key>,                    # 落在 tensors/<spec>/<basis>/ 的那份
         "roles": {role: {"key", "split", "prefix_of"?}}}

    `files` 按 case.toml 里出现的顺序；同一个 path 出现两次会合并成一个文件
    （roles 累加）。
    """
    raw = case.get("p4") or []
    cfg = case.get("case") or {}
    if not raw:
        n = int(cfg.get("n_events", 2000) or 2000)
        return {"mode": "split",
                "files": [{"key": "default",
                           "path": os.path.abspath(os.path.join(
                               case_dir, "data", "momenta.npz")),
                           "n": n, "seed": int(cfg.get("seed", 0) or 0),
                           "roles": list(ROLES), "generate": True}],
                "primary": "default",
                "roles": {r: {"key": "default", "split": True} for r in ROLES}}

    files, seen_role = [], {}
    for i, ent in enumerate(raw):
        role = str(ent.get("role", "") or "")
        if role not in ROLES:
            raise SystemExit(
                "[[p4]] #%d 的 role=%r 不认识；可选 %s"
                % (i + 1, role, " / ".join(ROLES)))
        if role in seen_role:
            raise SystemExit("[[p4]] 里 role=%r 重复（第 %d 条）" % (role, i + 1))
        seen_role[role] = True
        fn = ent.get("file")
        if not fn:
            raise SystemExit("[[p4]] role=%s 缺 `file`" % role)
        path = fn if os.path.isabs(fn) else os.path.abspath(
            os.path.join(case_dir, fn))
        n = int(ent.get("n") or 0)
        if n <= 0:
            raise SystemExit("[[p4]] role=%s 缺 `n`（必须是正的事例数）" % role)
        seed = int(ent.get("seed", cfg.get("seed", 0) or 0))
        for fe in files:
            if fe["path"] == path:
                if fe["n"] != n:
                    raise SystemExit(
                        "同一个文件 %s 被两个 role 引用，但 n 不同（%d vs %d）—— "
                        "一个 npz 里只能有一个事例数" % (path, fe["n"], n))
                fe["roles"].append(role)
                break
        else:
            key = os.path.splitext(os.path.basename(path))[0]
            base, k = key, 2
            while any(f["key"] == key for f in files):
                key = "%s_%d" % (base, k)
                k += 1
            files.append({"key": key, "path": path, "n": n, "seed": seed,
                          "roles": [role],
                          "generate": not bool(ent.get("existing", False))})

    if "data" not in seen_role:
        raise SystemExit("[[p4]] 至少要有一条 role=\"data\"")
    if "mc" not in seen_role:
        raise SystemExit("[[p4]] 至少要有一条 role=\"mc\"（mc 归一化项要用它）")

    primary = next(f["key"] for f in files if "data" in f["roles"])
    roles = {}
    for fe in files:
        for r in fe["roles"]:
            roles[r] = {"key": fe["key"], "split": False}
    if "truth" not in roles:
        # 省略 truth 时 = mc 的前缀（mc[:n_truth]）
        roles["truth"] = {"key": roles["mc"]["key"], "split": False,
                          "prefix_of": "mc"}
    return {"mode": "sources", "files": files, "primary": primary, "roles": roles}


def role_layout(pl, n_data=0, n_mc=0, n_truth=0):
    """(计划, 请求事例数) -> `{role: {key, start, stop, n, total, path}}`。

    `n_data/n_mc/n_truth` 为 0 表示"用这份文件的全部"。切片规则：

    * split：data 取前端、mc 取后端（为了不重叠），truth 取 mc 的**前缀**
    * sources：各取自己文件的前缀（文件本来就是分开的，没有重叠问题）
    """
    files = {f["key"]: f for f in pl["files"]}
    out = {}
    for role in ROLES:
        r = pl["roles"][role]
        f = files[r["key"]]
        total = int(f["n"])
        if pl["mode"] == "split":
            if role == "data":
                n, start = min(n_data or total, total), 0
            elif role == "mc":
                n = min(n_mc or total, total)
                start = total - n
            else:
                nm = min(n_mc or total, total)
                n = min(n_truth or nm, nm)
                start = total - nm
        else:
            want = {"data": n_data, "mc": n_mc, "truth": n_truth}[role]
            if role == "truth" and r.get("prefix_of") == "mc":
                want = want or n_mc
            n, start = min(want or total, total), 0
        out[role] = {"key": r["key"], "start": start, "stop": start + n,
                     "n": n, "total": total, "path": f["path"]}
    return out


# ------------------------------------------------------------------ 路径
def cache_subdir(pl, key):
    """主 source 用空串（落在 `tensors/<spec>/<basis>/`），其余用 key 作子目录。"""
    return "" if key == pl["primary"] else key


def tensor_dir(case_dir, spec, basis, key, pl):
    d = os.path.join(case_dir, "tensors", spec, basis)
    sub = cache_subdir(pl, key)
    return os.path.join(d, sub) if sub else d


def cache_rel(spec, basis, key, filename, pl):
    """写进 `index.toml` 的相对路径（相对 `tensors/`）。"""
    sub = cache_subdir(pl, key)
    parts = [spec, basis] + ([sub] if sub else []) + [filename]
    return "/".join(parts)
