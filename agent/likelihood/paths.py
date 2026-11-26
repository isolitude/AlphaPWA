"""`agent.likelihood` 的路径约定 —— 只有这一处知道"东西在哪"。

包本身**不依赖** `analyses/`（release 不带它）；下面报错示例里的
`analyses/fit_examples/cases` 只是本仓库的一个例子。所有指向某个分析目录
的位置都由调用方给出：命令行参数，或下面两个环境变量。

    PWA_CASES_ROOT   case 目录的父目录（`<root>/<case>/case.toml`）。
                     只有"按名字找 case"的工具需要它（`verify_math` 等）；
                     直接传 case 目录的工具（`verify_impl`、`build.case`）不需要。
    PWA_SPEC_DIRS    额外的 spec 搜索目录，`os.pathsep` 分隔。
                     搜索顺序：`<case>/specs` -> `<case>` -> PWA_SPEC_DIRS ->
                     `agent/tensor/specs`。已 build 过的 case 的 spec 都拷在
                     `<case>/specs` 里，所以只有**新建** case 时才需要它。

所有入口都按 `python -m agent.likelihood.<...>` 从仓库根运行（仓库根要在
`sys.path` 上），生成的 `likelihood.py` 也按 `agent.likelihood.formulas`
import 公式库。
"""
from __future__ import annotations

import os

#: `agent/likelihood/`
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
#: 含 `agent/` 的目录（源码树里是 `AlphaPWA/`）
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))
#: `agent/tensor/specs`
TENSOR_SPECS = os.path.join(REPO_ROOT, "agent", "tensor", "specs")
#: 生成材料（模板、规范、prompt）
GEN_DIR = os.path.join(PKG_DIR, "gen")
TEMPLATES_DIR = os.path.join(GEN_DIR, "templates")
REFERENCE_TEMPLATES = os.path.join(TEMPLATES_DIR, "reference")
#: 通用参考实现（判据真值）
REFERENCE_IMPL = os.path.join(PKG_DIR, "reference.py")


def spec_dirs(case_dir=None):
    """spec 的搜索目录，按优先级。"""
    out = []
    if case_dir:
        out += [os.path.join(case_dir, "specs"), case_dir]
    extra = os.environ.get("PWA_SPEC_DIRS", "")
    out += [d for d in extra.split(os.pathsep) if d]
    out.append(TENSOR_SPECS)
    return out


def cases_root(arg=None):
    """`--cases-root` 参数优先，其次 `PWA_CASES_ROOT`；都没有就报错。"""
    root = arg or os.environ.get("PWA_CASES_ROOT", "")
    if not root:
        raise SystemExit(
            "不知道 case 目录在哪：传 --cases-root，或设 PWA_CASES_ROOT"
            "（例如 export PWA_CASES_ROOT=analyses/fit_examples/cases）")
    if not os.path.isdir(root):
        raise SystemExit("cases root 不存在：%s" % root)
    return os.path.abspath(root)


def case_dir_of(name_or_dir, cases_root_arg=None):
    """case 名或 case 目录 -> 绝对路径的 case 目录。"""
    if os.path.isdir(name_or_dir):
        return os.path.abspath(name_or_dir)
    d = os.path.join(cases_root(cases_root_arg), name_or_dir)
    if not os.path.isdir(d):
        raise SystemExit("找不到 case：%s（cases root = %s）"
                         % (name_or_dir, os.path.dirname(d)))
    return d
