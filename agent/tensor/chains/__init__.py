#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`chain.<name>/chain.<channel>.py` 存储层。

用户指定的存储约定（原话）：

    协变张量部分代码可以由 `chain.name/chain.channel.py` 的方式储存，生成时组装。

也就是**一条道一个文件**，按链名分目录：

    chains/
      phif0/                 chain.name = "phif0"（f0 族）
        __init__.py
        phif001.py           chain.channel = "phif001"
        phif021.py
      phif2/
        __init__.py
        phif201.py
        phif221.py
        phif222.py
        phif223.py
        phif243.py

每个 `chain.<channel>.py` 导出一个与文件同名的函数

    def <channel>(psi, phi, f2, Kp, Km, Pip, Pim) -> (N, 4)

`emitter` 在生成时把道表里点到的那些文件拼成一个自足的脚本；`load_chain()`
则在进程内动态装配（测试 / 直跑用）。
"""
from __future__ import annotations

import importlib
import os
import pkgutil

HERE = os.path.dirname(os.path.abspath(__file__))


def list_chains():
    """返回所有 chain 名（子包名），排序。"""
    return sorted(m.name for m in pkgutil.iter_modules([HERE])
                  if m.ispkg)


def chain_pkg(chain):
    """返回链包的模块对象（用来读 `RADIATIVE` 这类链级标记）。

    ⚠️ `chain` 为空时**报 KeyError**，不要让它变成 `chains.` 的导入尝试 ——
    `import_module("agent.tensor.chains.")` 会抛 `ModuleNotFoundError`，
    而调用方（`spec.validate`）想知道的是"这个名字不存在"，不是"导入失败"。
    实参来自 `find_channel(...) or ""`，空串是**合法输入**（表示不是手写道）。
    """
    if not chain:
        raise KeyError("空链名（不是手写道）")
    return importlib.import_module("%s.%s" % (__name__, chain))


DEFAULT_META = {
    "kind": "lorentz_vector",
    "layout": "x,y,z,E",
    "output_mode": "lorentz_vector",
    "default_suffix": None,
    "spin_metadata": None,
    "kwargs_from_chain": None,
}


def chain_meta(chain):
    """返回链级元数据协议（兼容旧链，默认 lorentz_vector / x,y,z,E）。

    链包可在 `__init__.py` 里定义 `CHAIN_META = {...}` 来声明自己的约定：
      * kind              : "lorentz_vector" | "radiative" | "open_spin"
      * layout            : 道函数期望的四动量分量顺序（"x,y,z,E" 或 "E,x,y,z"）
      * output_mode       : "lorentz_vector"（实 [...,:3] 或 EPS_A）
                            | "radiative_rank2" | "raw"（原样保留复数与开放自旋轴）
      * default_suffix    : 默认落盘后缀（如 "_paper.npy"），None 时按 kernel 决定
      * spin_metadata     : 可选 callable(spec, chain, channels) -> dict（写 .npy.json）
      * kwargs_from_chain : 可选 callable(spec, chain, channel_name) -> dict
    """
    meta = dict(DEFAULT_META)
    if not chain:
        return meta
    try:
        pkg = chain_pkg(chain)
    except ImportError:
        return meta
    if getattr(pkg, "RADIATIVE", False):
        meta.update(kind="radiative", output_mode="radiative_rank2")
    extra = getattr(pkg, "CHAIN_META", None)
    if isinstance(extra, dict):
        meta.update(extra)
    return meta


def is_radiative(chain):
    """该链是否是辐射链（链包上有 `RADIATIVE = True` 或 kind == 'radiative'）。"""
    return chain_meta(chain)["kind"] == "radiative"


def is_open_spin(chain):
    """该链是否是开放外线自旋链（kind == 'open_spin'）。"""
    return chain_meta(chain)["kind"] == "open_spin"


def list_channels(chain):
    """返回某条链下的全部道名（模块名），排序。"""
    pkg = importlib.import_module("%s.%s" % (__name__, chain))
    d = os.path.dirname(os.path.abspath(pkg.__file__))
    return sorted(m.name for m in pkgutil.iter_modules([d])
                  if not m.ispkg and not m.name.startswith("_"))


def load_channel(chain, channel):
    """导入并返回 `chain.channel.py` 里的同名函数。"""
    mod = importlib.import_module("%s.%s.%s" % (__name__, chain, channel))
    fn = getattr(mod, channel, None)
    if fn is None:
        raise AttributeError("%s.%s 里没有定义 %s()" % (__name__, chain, channel))
    return fn


def load_chain(chain):
    """返回 {channel: callable} —— 生成时组装用的道表。"""
    return {c: load_channel(chain, c) for c in list_channels(chain)}


def find_channel(channel):
    """跨链找一条道，返回链名；找不到返回 None。

    一份 spec 可以跨多个 chain 目录取道（例 3 同时用 `rhopi` 的 rho' 与
    `b1pi` 的 b1 —— 两条链的树不同，不能合成一个目录）。道名全局唯一，
    所以按名扫描即可；若有重名，返回**第一个**（按链名排序）。
    """
    for c in list_chains():
        if channel in list_channels(c):
            return c
    return None


def all_channels():
    """{道名: 链名}，跨全部链目录（重名时保留链名排序最靠前的那个）。"""
    out = {}
    for c in list_chains():
        for nm in list_channels(c):
            out.setdefault(nm, c)
    return out


__all__ = ["DEFAULT_META", "list_chains", "list_channels", "load_channel", "load_chain",
           "find_channel", "all_channels", "chain_pkg", "chain_meta",
           "is_radiative", "is_open_spin"]
