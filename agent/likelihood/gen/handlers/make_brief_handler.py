"""把 `agent/likelihood/gen/make_brief.py` 包成 pipeline 的 python stage。

为什么用 handler 而不是让 LLM 自己读 TOML
----------------------------------------
`design.md` §6：`spec.toml` / `case.toml` / `resonances_config.toml` 是**生成
时输入**，运行时不许读。但"运行时不读"不等于"LLM 不用知道" —— 它们的内容
必须写进代码。所以先由这个确定性的 handler 把事实摊平成一份可照抄的清单，
LLM 只负责**把它翻译成显式代码**，不负责解释嵌套配置。

handler 的 `path` 参数是 case 目录（相对 pipeline 的 workdir）。输出是 markdown 文本。
"""
from __future__ import annotations

import os

from agent.config_accessor import ConfigAccessor


def make_brief_handler(cfg: ConfigAccessor):
    from agent.likelihood.gen import make_brief as mod

    case_dir = cfg.read_input("path")
    # 统一成绝对路径，免得 stage 的 cwd 与工作目录不一致时读错 case。
    root = os.path.abspath(str(cfg.workdir))
    abs_case = case_dir if os.path.isabs(case_dir) else os.path.join(root, case_dir)
    if not os.path.isdir(abs_case):
        raise FileNotFoundError(
            "stage make_brief: 找不到 case 目录 %r（解析成 %r）"
            % (case_dir, abs_case))
    return mod.build_brief(abs_case)
