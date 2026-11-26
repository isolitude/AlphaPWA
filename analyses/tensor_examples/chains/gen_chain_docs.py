#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""从 spec 自动生成链文档的**事实部分**，手工部分从 `.notes.md` 合并。

用法（仓库根）：

    python analyses/tensor_examples/chains/gen_chain_docs.py            # 全部写盘
    python analyses/tensor_examples/chains/gen_chain_docs.py --check    # 只查是否同步
    python analyses/tensor_examples/chains/gen_chain_docs.py --stdout phif2

## 为什么这样切

链文档里有两类内容：

* **事实**（会随 spec 改动而过期）：拓扑、逐节点 (l,s)、道表、表象可用性、
  计数律、emit 可行性、粒子表、树里的手写道清单。
  → 本脚本从 TOML **自动生成**，不手写。
* **叙述**（只有人知道）：这条链为什么重要、踩过什么坑、遗留问题、
  复现命令。→ 手写在 `chains/notes/<chain>.notes.md`，本脚本**原样嵌入**。

所以每份 `chains/<chain>.md` 都是**生成物**：不要直接编辑，
改 `notes/<chain>.notes.md` 或 spec，再重跑本脚本。

## 自动导出的事实

| 小节 | 来源 |
|---|---|
| 1. 拓扑 | `spec.to_chain` + `helicity_cascade.tree_order` |
| 2. 粒子表 | `spec["particles"]` |
| 3. 道表与逐节点 (l,s) | `spec.resolve_channels` / `cascade_channels` |
| 4. 计数律 | `spec.allowed_ls` 逐节点相乘 |
| 5. 表象与 emit 可行性 | `spec["bases"]` + 手写道目录是否存在 |
| 6. 深度与 omega 可用性 | `spec["depth"]` + spec.py 的分级规则 |

`--check` 会在生成物与磁盘不一致时**非零退出**，可以挂进 CI，
防止 spec 改了而文档没跟上。
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agent.tensor import spec as S                                   # noqa: E402
from agent.tensor.kernels import helicity_cascade as HC              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NOTES = os.path.join(HERE, "notes")

#: 共享笔记：显示名 -> 实际的 notes 文件名（不带 `.notes.md`）。
#:
#: 一份 spec 对应一份笔记是默认。但当**同一条物理链**被拆成多份 spec 时
#: （例 7 的 `ex7_radiative_f0` / `_f2`：顶层 daughters 不同，不能靠 `tree`
#: 覆盖混装），叙述部分（§3 A1 的几何结论等）是**共有**的，逐份复制只会
#: 制造两份要同步的文本。这里让它们指向同一份笔记。
NOTE_ALIAS = {
    "ex7_radiative_f0": "ex7_radiative",
    "ex7_radiative_f2": "ex7_radiative",
}

# 要生成文档的链：显示名 -> (spec 路径, 手写道目录, 备注)
CHAINS = [
    ("phif0", "agent/tensor/specs/phif0.toml", "agent/tensor/chains/phif0"),
    ("phif2", "agent/tensor/specs/phif2.toml", "agent/tensor/chains/phif2"),
    ("b1pi", "analyses/tensor_examples/specs/ex3_b1pi.toml",
     "agent/tensor/chains/b1pi"),
    ("rhopi", "analyses/tensor_examples/specs/ex3_rhopi.toml",
     "agent/tensor/chains/rhopi"),
    ("rhof2_generic", "agent/tensor/specs/rhof2_generic.toml", "auto"),
    ("ex5_kst2", "analyses/tensor_examples/specs/ex5_kst2.toml",
     "agent/tensor/chains/kstpi"),
    ("ex5_kst0", "analyses/tensor_examples/specs/ex5_kst0.toml",
     "agent/tensor/chains/kstpi"),
    # J=5 / l=5 级联与协变道（与 wn=True 级联对拍）
    ("ex5_kst5", "analyses/tensor_examples/specs/ex5_kst5.toml",
     "agent/tensor/chains/kstpi"),
    # 例 1/2 是**真三体**（末态 3 个粒子）。2026-10-21 起 18 个手写协变道
    # 全部补齐，所以它们现在也是三条路线都能 emit（此前只有 cascade）。
    # `hand_dir` 统一由 spec 的 `[chain].chain_name` 推出来 —— 别再手写
    # `None`，那会让文档误报"没有手写道目录"（2026-10-21 修）。
    ("ex1_rho", "analyses/tensor_examples/specs/ex1_pipipi0_rho.toml", "auto"),
    ("ex1_rho3", "analyses/tensor_examples/specs/ex1_pipipi0_rho3.toml",
     "auto"),
    ("ex2_rho", "analyses/tensor_examples/specs/ex2_kkpi0_rho.toml", "auto"),
    ("ex2_kstar", "analyses/tensor_examples/specs/ex2_kkpi0_kstar.toml", "auto"),
    # J=5 / l=5（2026-10-20 把级联内核上限从 4 扩到 6）
    ("ex1_rho5", "analyses/tensor_examples/specs/ex1_pipipi0_rho5.toml",
     "auto"),
    ("ex2_kstar5", "analyses/tensor_examples/specs/ex2_kkpi0_kstar5.toml",
     "auto"),
    ("ex2_kstar3", "analyses/tensor_examples/specs/ex2_kkpi0_kstar3.toml",
     "auto"),
    # 例 4（真三体节点，只有协变/螺度）与例 6（深度 4，三条路线都行）；例 4 的树是二叉占位。
    ("ex4_omega_kk", "analyses/tensor_examples/specs/ex4_omega_kk.toml",
     "auto"),
    # 例 6 拆成三份 spec（一份一个子分支）：A1 状态不同，混在一份里没法回答
    # "这份 spec 过不过 A1"。三份共用 chains/ex6_phi4pi/（道名不重叠）。
    #
    # 链文档只给 `ss` 那份出拓扑/道表 —— 另外两份的树与它同构，逐份重复只会
    # 制造三份要同步的文档。逐份的 A1 状态记在 notes 与 README 的索引表里。
    ("ex6_phi4pi_ss", "analyses/tensor_examples/specs/ex6_phi4pi_ss.toml",
     "agent/tensor/chains/ex6_phi4pi"),
    ("ex6_phi4pi_rr", "analyses/tensor_examples/specs/ex6_phi4pi_rr.toml",
     "agent/tensor/chains/ex6_phi4pi"),
    ("ex6_phi4pi_f2s", "analyses/tensor_examples/specs/ex6_phi4pi_f2s.toml",
     "agent/tensor/chains/ex6_phi4pi"),
    # 例 7（辐射衰变）：**已按 f0/f2 拆成两份 spec**（2026-10-23，对齐
    # `agent/tensor/specs/phif0.toml`/`phif2.toml` 的做法 —— 顶层 daughters
    # 不同就不该靠 `tree` 覆盖混装）。两份各自出两种 rank-2 cache：
    #   协变 (n_ch,N,3,3) float、级联 (n_ch,N,2,2) complex。
    # ⚠️ A1 那一栏写"不适用"：协变空间需 4 条 LS 道才装得下（notes §3）。
    ("ex7_radiative_f0", "analyses/tensor_examples/specs/ex7_radiative_f0.toml",
     "agent/tensor/chains/radiative"),
    ("ex7_radiative_f2", "analyses/tensor_examples/specs/ex7_radiative_f2.toml",
     "agent/tensor/chains/radiative"),
]


def resolve_hand_dir(spec_path, hand_dir):
    """`hand_dir == "auto"` 时按 spec 的 `[chain].chain_name` 推手写道目录。

    跨目录取道是允许的（`emitter` 会 `all_channels()` 兜底），但**主目录**
    就是 `chain_name` —— 文档里列"手写道"时用它。
    """
    if hand_dir != "auto":
        return hand_dir
    sp = S.load_spec(os.path.join(ROOT, spec_path))
    cn = (sp["raw"].get("chain", {}) or {}).get("chain_name") or sp["name"]
    return os.path.join("agent", "tensor", "chains", cn)


def _rel(p):
    return os.path.relpath(p, ROOT).replace(os.sep, "/")


def _from_chains(target):
    """从 chains/ 目录到 `target`（仓库相对路径）的相对链接。

    用 `os.path.relpath` 而不是手数 `../` —— 手工版少一层，导致 5 条
    spec 链接全断（已由链接检查发现）。
    """
    return os.path.relpath(os.path.join(ROOT, target), HERE).replace(os.sep, "/")


def _rebase_note_links(text):
    r"""把笔记正文里的相对链接从 `notes/` 层级改到 `chains/` 层级。

    ## 为什么需要

    笔记写在 `chains/notes/*.notes.md`，正文被**原样嵌入** `chains/*.md`。
    同一条相对路径在两个目录下的含义不同，少一层就断链。

    ## 判据（按目标文件的**实际位置**，不能无脑加前缀）

    1. 目标在 `chains/<target>` 存在 → 已经是产物层级的正确写法，
       **保持原样**（例：`b1pi.notes.md` 里的 `[链 rhopi](rhopi.md)`，
       指的是 `chains/rhopi.md`，本来就对）。
    2. 目标在 `notes/<target>` 存在 → 指的是同目录的**私有**文件
       （如 `archive/...` 下的归档文件只在 `notes/` 下），
       在 `chains/` 层级需加 `notes/` 前缀。
    3. 两者都不存在 → 保持原样，交给链接检查器报错，
       **不要**用前缀掩盖真正的断链。
    """
    import re as _re

    def _fix(m):
        target = m.group(1)
        if (target.startswith(("http://", "https://", "#", "mailto:"))
                or target.startswith("../") or target.startswith("/")):
            return m.group(0)
        bare = target[len("notes/"):] if target.startswith("notes/") else target
        # ① 产物层级已存在 ⇒ 不动
        if os.path.exists(os.path.join(HERE, target)):
            return m.group(0)
        # ② 只在 notes/ 下存在 ⇒ 加前缀
        if os.path.exists(os.path.join(NOTES, bare)):
            return "](notes/%s)" % bare
        # ③ 都不存在 ⇒ 原样（让检查器报错，别掩盖）
        return m.group(0)

    return _re.sub(r"\]\(([^)\s]+)\)", _fix, text)


# ----------------------------------------------------------------- 事实导出
def topology_block(spec, chain):
    """拓扑：树的文字图 + 深度 + 逐节点表。"""
    parts = spec["particles"]
    order = HC.tree_order(chain)
    dep = {spec["top"]: 0}

    def walk(n, k):
        for d in parts[n].get("daughters", []):
            dep[d] = k + 1
            walk(d, k + 1)

    walk(spec["top"], 0)
    depth = max(dep.values()) if dep else 0

    lines = []
    lines.append("```text")
    pt = parts[spec["top"]]
    ppar = pt.get("parity")
    ppar = ("%+d" % ppar) if isinstance(ppar, int) else str(ppar)
    lines.append("%s  J=%s  P=%s" % (spec["top"], pt["J"], ppar))
    for n in order[1:]:
        p = parts[n]
        ds = p.get("daughters")
        leaf = "" if ds else "   （末态）"
        par = p.get("parity")
        par = ("%+d" % par) if isinstance(par, int) else str(par)
        lines.append("%s├── %-10s J=%s  P=%s%s"
                     % ("│  " * (dep[n] - 1), n, p["J"], par,
                        ("  → %s + %s" % (ds[0], ds[1])) if ds else leaf))
    lines.append("```")
    lines.append("")
    lines.append("**深度 = %d**（最长路径上的边数）。" % depth)
    return "\n".join(lines), depth, dep


def particle_block(spec):
    parts = spec["particles"]
    lines = ["| 粒子 | $J$ | 宇称 | 质量 | 角色 | 允许的 $l$ |",
             "|---|---|---|---|---|---|"]
    for nm in HC.tree_order(S.to_chain(spec)):
        p = parts[nm]
        ds = p.get("daughters")
        role = "顶层" if nm == spec["top"] else ("节点" if ds else "末态")
        ls = "-"
        if ds:
            try:
                ls = ", ".join("%d" % l for l in
                               sorted({l for l, _ in S.allowed_ls(spec, nm)}))
            except S.SpecError:
                ls = "?"
        lines.append("| `%s` | %s | %s | %s | %s | %s |"
                     % (nm, p["J"], p.get("parity"),
                        ("%.6g" % p["mass"]) if p.get("mass") else "-",
                        role, ls))
    return "\n".join(lines)


def channel_block(spec):
    """道表：显式还是枚举，每条的顶层 (l,s) 与逐节点 (l,s)。"""
    explicit = bool(spec["channels"])
    try:
        casc = S.cascade_channels(spec)
    except S.SpecError as e:
        return "**道表解析失败**：%s" % e, 0
    lines = []
    lines.append("道表来源：**%s**（%d 条）。"
                 % ("显式 `[[channel]]`" if explicit else "自动枚举", len(casc)))
    lines.append("")
    # 逐节点列：用第一条道能看到的节点集合
    nodes = [n for n in casc[0]["ls"]] if casc else []
    head = ["道", "顶层 $(l,s)$"] + ["`%s`" % n for n in nodes if n != spec["top"]]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for c in casc:
        cells = ["`%s`" % c["name"], "(%d,%d)" % (c["l"], c["s"])]
        for n in nodes:
            if n == spec["top"]:
                continue
            v = c["ls"].get(n) or []
            cells.append("  ".join("(%d,%d)" % t for t in v) if v else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines), len(casc)


def _omega_tree_ok(spec):
    """omega 只支持"所有道共用同一棵树"的 spec。

    它的 `omega_from_momenta(mom, chain)` 只吃 **base chain**
    （`to_chain(spec)`），返回**一份逐道共用**的 `Omega`。若某些道的
    `[[channel]].tree` 与 base 树不同（置换族、旁观者交换），那些道会被
    **静默算错** —— `emit` 不报错、跑得出数。

    实测：

    | spec | 与 base 树不同的道 | 残差 |
    |---|---|---|
    | `ex1_pipipi0_rho`  | `u_rho_13` `u_rho_23`   | 0.30 / 0.27 |
    | `ex1_pipipi0_rho3` | `u_rho3_13` `u_rho3_23` | 1.06 / 1.36 |
    | `ex2_kkpi0_kstar`  | `u_kstar_23`            | 0.17 |

    ⚠️ "顶层两个子节点都衰变"**不是**正确判据 —— 它会把
    `ex2_kkpi0_rho`（单道、树与 base 相同、实测残差 3e-16）误判为不安全。
    """
    try:
        base = S.to_chain(spec)
    except S.SpecError:
        return False

    def sig(tree):
        return tuple(sorted((k, tuple(v)) for k, v in tree.items() if v))

    base_sig = sig({n: base["nodes"][n].get("daughters")
                    for n in base["nodes"]})
    for c in spec["channels"]:
        if c.get("tree") and sig(c["tree"]) != base_sig:
            return False
    return True


def counting_block(spec):
    """计数律 ∏_n N_n。"""
    nodes = S.decaying_nodes(spec)
    prod = 1
    lines = ["| 节点 | 允许的 $(l,s)$ | $N$ |", "|---|---|---|"]
    for n in nodes:
        try:
            ls = S.allowed_ls(spec, n)
        except S.SpecError as e:
            lines.append("| `%s` | **无法枚举**：%s | ? |" % (n, e))
            continue
        prod *= len(ls)
        lines.append("| `%s` | %s | %d |"
                     % (n, "  ".join("(%d,%d)" % t for t in ls), len(ls)))
    lines.append("| **合计** | | **%d** |" % prod)
    lines.append("")
    non_top = [n for n in nodes if n != spec["top"]]
    multi = [n for n in non_top if len(S.allowed_ls(spec, n)) > 1]
    # omega 除了"非顶层只能一个 (l,s)"，还硬性只算深度 <= 2（D0*D1*D2）。
    # 深度 >= 3 时它**静默丢掉**最内层的角分布，所以哪怕 (l,s) 都唯一也不能用。
    too_deep = spec["depth"] > 2
    if multi:
        lines.append("⚠️ 非顶层节点 %s **有多个** $(l,s)$ ⇒ omega 的信息容量"
                     "**不够**（它的 cache 里非顶层节点只有标量 $K_i$）。"
                     % "、".join("`%s`" % n for n in multi))
    elif too_deep:
        lines.append("⚠️ 深度 = %d > 2 ⇒ omega **不可用**（它只算 `D0*D1*D2`，"
                     "会静默丢掉最内层的角分布）；即使非顶层节点都只有一个 "
                     "$(l,s)$ 也一样。" % spec["depth"])
    elif _omega_tree_ok(spec):
        lines.append("✅ 非顶层节点都只有 **1 个** $(l,s)$，且深度 = %d ≤ 2 "
                     "⇒ omega 的信息容量够用。" % spec["depth"])
    else:
        lines.append("⚠️ 有道的树与 base chain 不同 ⇒ omega **不可用**"
                     "（实测残差 0.17–1.36，**静默错**：emit 不报错、跑得出数）。"
                     "`omega_from_momenta` 只对 base chain 算一份逐道共用的 "
                     "`Omega`。置换族 / 旁观者交换用 `helicity_cascade`。")
    return "\n".join(lines), prod


def _try_emit(spec, basis):
    """**实测**某个表象能不能 emit（不靠"手写道目录存在"来推断）。

    写到临时目录 —— 生成文档不该在仓库里留产物。
    """
    import shutil
    import tempfile

    from agent.tensor import emitter as E
    s2 = dict(spec)
    s2["bases"] = [basis]
    tmp = tempfile.mkdtemp(prefix="chaindoc_")
    try:
        r = E.emit(s2, out_dir=tmp)
        return True, "%d 个脚本" % len(r["scripts"])
    except Exception as e:                                       # noqa: BLE001
        return False, "%s" % type(e).__name__
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def basis_block(spec, chain, hand_dir):
    """表象表 + emit 可行性（**实测**）。"""
    depth = spec["depth"]
    hand = []
    if hand_dir and os.path.isdir(os.path.join(ROOT, hand_dir)):
        hand = sorted(f[:-3] for f in os.listdir(os.path.join(ROOT, hand_dir))
                      if f.endswith(".py") and f != "__init__.py")
    names = [c[0] for c in S.resolve_channels(spec)]
    missing = [n for n in names if n not in hand] if hand_dir else names

    lines = ["| 表象 | kernel | 需要手写道 | 实测 `emit` | 说明 |",
             "|---|---|---|---|---|"]
    for b in spec["bases"] or [{"name": "omega", "kernel": "omega"}]:
        kern = b.get("kernel") or b["name"]
        need = kern in ("covariant", "helicity")
        ok, why = _try_emit(spec, b)
        lines.append("| `%s` | `%s` | %s | %s | %s |"
                     % (b["name"], kern, "是" if need else "否",
                        "✅" if ok else "❌", why))
    lines.append("")
    lines.append("（`emit` 一列是**实测**结果 —— 逐表象单独调 "
                 "`emitter.emit`，不是靠文件存在推断。）")
    lines.append("")
    if hand_dir:
        lines.append("手写道（`%s/`，%d 条）：%s"
                     % (_rel(os.path.join(ROOT, hand_dir)), len(hand),
                        ", ".join("`%s`" % h for h in hand) or "（无）"))
        if missing:
            lines.append("")
            lines.append("⚠️ 协变/螺度路线**缺** %d 条手写公式：%s —— "
                         "所以这两条路线的 `emit` 会报 `LookupError`，"
                         "只有 omega 能出产物。"
                         % (len(missing),
                            ", ".join("`%s`" % m for m in missing)))
    else:
        lines.append("⚠️ 本链**没有**手写道目录，所以 `cartesian`/`helicity` "
                     "两条路线的 `emit` 会报 `LookupError`；"
                     "只有 `omega` 能出产物。")
    lines.append("")
    lines.append("深度 = %d ⇒ omega %s。"
                 % (depth, "**可用**" if depth <= 2 else
                    "**不可用**（`spec.py` 的分级检查会直接报错，不是静默出错）"))
    return "\n".join(lines)


def generate(name, spec_path, hand_dir):
    spec = S.load_spec(os.path.join(ROOT, spec_path))
    hand_dir = resolve_hand_dir(spec_path, hand_dir)
    chain = S.to_chain(spec)
    topo, depth, dep = topology_block(spec, chain)
    parts = particle_block(spec)
    chans, nch = channel_block(spec)
    counting, prod = counting_block(spec)
    bases = basis_block(spec, chain, hand_dir)

    note_name = NOTE_ALIAS.get(name, name)
    notes_path = os.path.join(NOTES, "%s.notes.md" % note_name)
    if os.path.exists(notes_path):
        notes = _rebase_note_links(
            open(notes_path, encoding="utf-8").read().rstrip())
    else:
        notes = ("<!-- 还没有手工笔记：在 chains/notes/%s.notes.md 里写 -->\n"
                 % note_name)

    out = []
    spec_rel = _rel(os.path.join(ROOT, spec_path))
    out.append("# 链 `%s` —— %s\n" % (name, _title(spec)))
    out.append("> **本文件是生成物**，不要直接编辑。\n"
               "> 事实部分由 [`gen_chain_docs.py`](gen_chain_docs.py) 从 "
               "[`%s`](%s) 自动导出；\n"
               "> 叙述部分来自 [`notes/%s.notes.md`](notes/%s.notes.md)。\n"
               "> 改完重跑：`python analyses/tensor_examples/chains/"
               "gen_chain_docs.py`\n"
               % (spec_rel, _from_chains(spec_rel), note_name, note_name))
    out.append("---\n")
    out.append("## 1. 拓扑（自动导出）\n")
    out.append(topo + "\n")
    out.append("## 2. 粒子表（自动导出）\n")
    out.append(parts + "\n")
    out.append("## 3. 道表与逐节点 $(l,s)$（自动导出）\n")
    out.append(chans + "\n")
    out.append("## 4. 计数律（自动导出）\n")
    out.append(counting + "\n")
    out.append("## 5. 表象与 `emit` 可行性（自动导出）\n")
    out.append(bases + "\n")
    out.append("---\n")
    out.append("## 6. 叙述：做了什么、还有什么问题（手工）\n")
    out.append(notes + "\n")
    return "\n".join(out)


def _title(spec):
    """一行式拓扑，只展开**衰变节点**（末态不展开），例如
    `psi2s → b1 π⁻ ; b1 → φ π⁺ ; φ → K⁺K⁻`。"""
    parts = spec["particles"]
    try:
        order = HC.tree_order(S.to_chain(spec))
    except Exception:                                            # noqa: BLE001
        return spec["name"]
    segs = []
    for n in order:
        ds = parts[n].get("daughters")
        if not ds:
            continue
        segs.append("%s → %s" % (n, " + ".join(ds)))
    return " ; ".join(segs) if segs else spec["name"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="只检查磁盘上的文档是否与生成结果一致")
    ap.add_argument("--stdout", metavar="CHAIN", default=None,
                    help="打印到 stdout 而不写盘")
    a = ap.parse_args()

    os.makedirs(NOTES, exist_ok=True)
    bad = []
    for name, sp, hd in CHAINS:
        txt = generate(name, sp, hd)
        if a.stdout:
            if a.stdout == name:
                sys.stdout.write(txt)
            continue
        dst = os.path.join(HERE, "%s.md" % name)
        if a.check:
            old = open(dst, encoding="utf-8").read() if os.path.exists(dst) else ""
            if old != txt:
                bad.append(name)
            continue
        with open(dst, "w", encoding="utf-8") as f:
            f.write(txt)
        print("  写 %s" % _rel(dst))

    if a.check:
        if bad:
            print("**不同步**：%s\n  重跑 gen_chain_docs.py" % ", ".join(bad))
            return 1
        print("OK：%d 份链文档与 spec 同步" % len(CHAINS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
