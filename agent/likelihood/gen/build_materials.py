#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把「一份任务模板 × 六个 case 的简报」渲染成六份完整 prompt。

为什么需要它（而不是让引擎的 foreach 干活）
-------------------------------------------
引擎的 `foreach` 只在 `kind="llm"` 上生效（`config_loader` 会拒绝 python/agent
带 foreach），而这里需要的是 **agent** stage —— 它要能读文件、写代码、跑验证器。
所以"一个模板跑六个 case"只能表达成六条显式 stage，它们的 `prompt` 各指向
一个文件。

于是问题变成"这五个文件从哪来"。手抄五份 = `design.md` §8 风险 1 说的漂移，
所以：

    agent/likelihood/gen/prompts/likelihood_task.txt   ← 唯一的模板（人写，含 {{CASE}}/{{BRIEF}}）
    <out-dir>/prompt_<case>.md                         ← 本脚本的产物（确定性，可 diff）

改模板里一个字 → 跑一次本脚本 → 每个 case 的 prompt 一起变。**入库的只有模板**，
prompt 是产物（分析目录的 `gen_llm/fragments/`，已在 .gitignore 的分层规则里）。

为什么必须在跑 pipeline **之前**跑一次
--------------------------------------
`agent/validator.py` 的静态检查要求 stage 的 `prompt` 文件**已经存在**
（那是对的：它挡的是"配了一个不存在的 prompt"）。而 prompt 又是上面这套
确定性材料的产物，所以顺序是固定的：

    python -m agent.likelihood.gen.build_materials --cases-root <分析>/cases \
        --out-dir <分析>/gen_llm/fragments          # 先出材料
    python -m agent.cli --workdir <分析> --config gen_llm/llm_config_likelihood.toml

pipeline 里的 `render_prompts` stage 会**重新算一遍并逐字节比对**：如果有人
改了模板却忘了重跑本脚本，它会在生成之前就报错（而不是让六个 case 用旧
prompt 跑完、再在 verify 阶段发现对不上）。

用法
----
    python -m agent.likelihood.gen.build_materials --cases-root C --out-dir D        # 写 prompt
    python -m agent.likelihood.gen.build_materials --cases-root C --out-dir D --check  # 只比对

`--cases-root` 缺省取 `PWA_CASES_ROOT`。case 列表缺省是 cases root 下所有
带 `case.toml`、名字不以 `_` 开头的目录（`_bench_*` 之类是临时目录）。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

from agent.likelihood import paths as _paths
from agent.likelihood.gen.make_brief import _case_name, build_brief  # noqa: F401

_HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(_HERE, "prompts", "likelihood_task.txt")
#: 通用写法要求（每个 case 都适用）。放在 templates/ 而不是某个 case 里 ——
#: 它是**规格**，不是某个 case 的附带材料；写五遍必然漂移。
REQUIREMENTS = os.path.join(_HERE, "templates", "likelihood_requirements.md")


def list_cases(cases_root):
    """cases root 下所有带 `case.toml`、名字不以 `_` 开头的 case（排序）。"""
    return sorted(d for d in os.listdir(cases_root)
                  if not d.startswith("_")
                  and os.path.exists(os.path.join(cases_root, d, "case.toml")))


def render(case, cases_root):
    with open(TEMPLATE, encoding="utf-8") as fh:
        tmpl = fh.read()
    with open(REQUIREMENTS, encoding="utf-8") as fh:
        reqs = fh.read().strip()
    brief = build_brief(os.path.join(cases_root, case))
    return (tmpl.replace("{{CASE}}", case)
                .replace("{{REQUIREMENTS}}", reqs)
                .replace("{{BRIEF}}", brief))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="只比对盘上内容与渲染结果，不写（有差异则退出码 1）")
    ap.add_argument("--cases-root", default="",
                    help="case 目录的父目录（缺省 PWA_CASES_ROOT）")
    ap.add_argument("--out-dir", required=True,
                    help="prompt 写到哪（分析目录的 gen_llm/fragments）")
    ap.add_argument("cases", nargs="*", help="只渲染这些 case（缺省：全部）")
    args = ap.parse_args(argv)

    root = _paths.cases_root(args.cases_root)
    os.makedirs(args.out_dir, exist_ok=True)
    stale = []
    for case in (args.cases or list_cases(root)):
        text = render(case, root)
        out = os.path.join(args.out_dir, "prompt_%s.md" % case)
        old = None
        if os.path.exists(out):
            with open(out, encoding="utf-8") as fh:
                old = fh.read()
        if args.check:
            if old != text:
                stale.append(case)
                print("STALE %s" % out)
            else:
                print("ok    %s" % out)
            continue
        if old == text:
            print("same  %s (%d chars)" % (out, len(text)))
            continue
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print("write %s (%d chars)" % (out, len(text)))

    if args.check and stale:
        print("\n%d 份 prompt 已过期：改过 likelihood_task.txt / make_brief.py，"
              "但没重跑 build_materials.py。重跑：\n"
              "    python -m agent.likelihood.gen.build_materials --cases-root %s --out-dir %s"
              % (len(stale), root, args.out_dir))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
