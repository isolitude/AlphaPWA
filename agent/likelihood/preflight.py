#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""拟合前的依赖自检：版本不符就明确报错，不静默使用漂移环境。

M01 要求"依赖检查失败应在拟合前明确报错；不能静默使用漂移缓存"。本模块
不 import jax/numpy（只查元数据），所以缺包时也能给出可读报告。

用法
----
    python -m agent.likelihood.preflight                     # 只查必需包是否存在
    python -m agent.likelihood.preflight --lock ENVIRONMENT.lock.json
    python -m agent.likelihood.preflight --lock ... --allow-optional-missing

锁文件 JSON 格式示例::

    {"python": "3.11.16", "jax": "0.10.2", "jaxlib": "0.10.2",
     "numpy": "2.4.6", "scipy": "1.17.1"}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import metadata

#: 拟合路径必需的包（缺任一即失败）
REQUIRED = ("numpy", "jax", "jaxlib", "scipy")

#: 只在部分子命令用到的包；缺失只警告
OPTIONAL = {
    "pandas": "读取/汇总部分实验表格",
    "iminuit": "备用最小化器",
    "pynvml": "GPU 显存采样",
    "matplotlib": "出图脚本",
}

#: 解释器低于此版本时 struct/tomllib 行为不同
MIN_PYTHON = (3, 11)


def _version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _python_version():
    return ".".join(str(v) for v in sys.version_info[:3])


def check(lock=None, allow_optional_missing=True, quiet=False):
    """返回报告 dict；失败时抛 SystemExit(2) 而不是让拟合带病开始。"""
    rows = []
    failures = []
    warnings = []

    if sys.version_info[:2] < MIN_PYTHON:
        failures.append("python %s < %d.%d" % (_python_version(), *MIN_PYTHON))

    for pkg in REQUIRED:
        got = _version(pkg)
        rows.append((pkg, got, "ok" if got else "missing"))
        if got is None:
            failures.append("%s 未安装" % pkg)

    for pkg, why in OPTIONAL.items():
        got = _version(pkg)
        rows.append((pkg, got, "ok" if got else "optional-missing"))
        if got is None:
            msg = "%s 未安装（%s）" % (pkg, why)
            (warnings if allow_optional_missing else failures).append(msg)

    pinned = {}
    if lock:
        with open(lock, encoding="utf-8") as fh:
            pinned = json.load(fh)
        for pkg, want in pinned.items():
            if pkg == "python":
                got = _python_version()
            else:
                got = _version(pkg)
            if got is None:
                continue                     # 已在上面记 missing
            if got != want:
                failures.append("%s 版本 %s ≠ 锁定 %s" % (pkg, got, want))
                rows.append((pkg + " (locked)", got, "mismatch"))

    if not quiet:
        print("%-16s %-12s %s" % ("package", "version", "status"))
        for pkg, got, st in rows:
            print("%-16s %-12s %s" % (pkg, got or "-", st))
        if pinned:
            print("lock file: %s" % os.path.abspath(lock))
        for w in warnings:
            print("warning: %s" % w)
        for f in failures:
            print("FAIL: %s" % f)

    report = dict(python=_python_version(), lock=lock, rows=rows,
                  pinned=pinned, failures=failures, warnings=warnings)
    if failures:
        if not quiet:
            print("\n依赖检查失败：拟合未开始。用 `--lock <ENVIRONMENT.lock.json>` "
                  "对齐锁定版本，或显式安装缺失包。", file=sys.stderr)
        raise SystemExit(2)
    if not quiet:
        print("\n依赖检查通过。")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="拟合前依赖自检")
    ap.add_argument("--lock", default=os.environ.get("PWACG_DEPS_LOCK", ""),
                    help="锁文件 JSON（缺省读 $PWACG_DEPS_LOCK）")
    ap.add_argument("--strict-optional", action="store_true",
                    help="可选包缺失也算失败")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        rep = check(lock=args.lock or None,
                    allow_optional_missing=not args.strict_optional,
                    quiet=args.json)
    except SystemExit as exc:
        if args.json:
            print(json.dumps(dict(ok=False, code=exc.code), ensure_ascii=False))
        raise
    if args.json:
        print(json.dumps(dict(ok=True, **rep), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
