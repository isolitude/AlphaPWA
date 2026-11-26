"""pipeline stage：重新渲染每个 case 的 prompt，并**逐字节比对**盘上已有的那份。

它不写文件（写文件是 `agent.likelihood.gen.build_materials` 的事）—— 它只防止一件事：
有人改了 `likelihood_task.txt` 或 `make_brief.py`，忘了重跑 build_materials，
于是各个 agent 用**旧 prompt** 跑完，而错误要到 verify 阶段才以"数值不对"
的形式出现（那时已经烧掉若干次 LLM 调用）。

在 pipeline 里放在 `generate_*` 之前，成本是零（纯本地渲染）。

约定（相对 pipeline 的 workdir，即分析目录）：

    cases/<case>/case.toml               case 输入
    gen_llm/fragments/prompt_<case>.md   build_materials 的产物
"""
from __future__ import annotations

import os

from agent.config_accessor import ConfigAccessor


def check_prompts_handler(cfg: ConfigAccessor):
    from agent.likelihood.gen import build_materials as mod

    root = str(cfg.workdir)
    cases_root = os.path.join(root, "cases")
    frag = os.path.join(root, "gen_llm", "fragments")
    cases = mod.list_cases(cases_root)

    stale = []
    for case in cases:
        text = mod.render(case, cases_root)
        out = os.path.join(frag, "prompt_%s.md" % case)
        if not os.path.exists(out):
            stale.append((case, "缺失"))
            continue
        with open(out, encoding="utf-8") as fh:
            old = fh.read()
        if old != text:
            stale.append((case, "内容过期（%d vs %d 字符）" % (len(old), len(text))))

    if stale:
        raise RuntimeError(
            "gen_llm/fragments/prompt_*.md 与模板不一致：\n  "
            + "\n  ".join("%s: %s" % s for s in stale)
            + "\n改了 likelihood_task.txt / make_brief.py？重跑：\n"
            "    python -m agent.likelihood.gen.build_materials "
            "--cases-root %s --out-dir %s" % (cases_root, frag)
        )
    print("[check_prompts] %d 份 prompt 与模板一致" % len(cases))
    return {c: {"type": "file",
                "path": "gen_llm/fragments/prompt_%s.md" % c} for c in cases}
