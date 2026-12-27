#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""外自旋轴解析、初态极化投影与任意阶张量展平（纯 Python + NumPy，不引 JAX）。

`agent/tensor` 的 `formalism = "jacob_wick"` 会输出变维张量缓存：

    <chain>_spin.npy       complex128, (n_ch, N, n_mother, *final_spins)
    <chain>_spin.npy.json  sidecar 元数据，记录 canonical_top_rest 基与各轴 slots

而传统 `cartesian` / `helicity_cascade`（`chung`）输出固定三维缓存：

    (n_ch, N, 3)  # cartesian: (x, y, z)；helicity: (λ = -1, 0, +1) 或 (+1, 0, -1)

本模块把两者统一映射成似然侧的标准三维布局 `(n_ch, N, K)`：
  1. 归一化因子 `normalize_scale(arr)` 始终在**投影前**的原始张量上计算，
     保证既有三维 `1--` 案例的 `fit_start.*.toml` / `baselines/*.json` 逐位不变；
  2. `resolve_spin_layout` 按 `[case].polarization` / `[case].mother_spins`
     决定保留哪些母粒子自旋槽位（`keep_axis2`），其余末态开自旋轴全部保留；
  3. `project_and_flatten` 切掉被投影掉的母粒子槽位，并把剩余外自旋轴展平为
     单一末尾指标 `K`（之后相干求和、非相干模方和、梯度闭式与多卡分片全无改动）。
"""
from __future__ import annotations

import json
import os

import numpy as onp


def spin_slots(j):
    """返回升序自旋投影 `[-J, ..., +J]`（与 `agent/tensor/kernels/spin.py::slots` 一致）。"""
    jf = float(j)
    two_j = int(round(2.0 * jf))
    if jf < 0 or abs(two_j - 2.0 * jf) > 1e-9:
        raise ValueError("J must be a nonnegative integer or half-integer, got %r" % (j,))
    return [m // 2 if m % 2 == 0 else m / 2.0 for m in range(-two_j, two_j + 1, 2)]


def load_sidecar(tensor_path):
    """读取 `<tensor_path>.json` sidecar 元数据；不存在则返回 `None`。"""
    path = tensor_path + ".json"
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def tensor_magnitude(arr):
    """逐 (道, 事例) 的原始外自旋张量模长 `(n_ch, N)`。

    对三维 `(n_ch, N, 3)` 张量，`reshape(n_ch, N, -1)` 是零拷贝视图，
    结果与旧版逐位一致；对高阶开自旋张量 `(n_ch, N, n_mother, *finals)`，
    对全部外自旋轴求 Frobenius 模长。
    """
    arr = onp.asarray(arr)
    if arr.ndim < 3:
        raise ValueError("tensor must have ndim >= 3, got shape %s" % (arr.shape,))
    flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
    if onp.iscomplexobj(flat):
        return onp.sqrt(onp.sum(flat.real ** 2 + flat.imag ** 2, axis=-1))
    return onp.sqrt(onp.sum(flat ** 2, axis=-1))


def normalize_scale(arr):
    """每道一个归一化因子 `1 / mean_e(|T_c(e)|)`（在投影前原始张量上计算）。"""
    m = onp.mean(tensor_magnitude(arr), axis=1)
    return onp.where(m > 0, 1.0 / onp.where(m > 0, m, 1.0), 1.0)


def scale_raw_tensor(arr, scale):
    """按道轴（axis=0）缩放任意阶 `ndim >= 3` 的原始张量。"""
    arr = onp.asarray(arr)
    sc = onp.asarray(scale, dtype=onp.float64).reshape((-1,) + (1,) * (arr.ndim - 1))
    return arr * sc.astype(arr.dtype)


def _slot_idx(val, slots):
    hits = [i for i, s in enumerate(slots) if abs(float(val) - float(s)) < 1e-9]
    if len(hits) != 1:
        raise SystemExit(
            "mother_spins 中的值 %r 不在母粒子自旋槽位 %s 中（或槽位不唯一）"
            % (val, slots))
    return hits[0]


def resolve_spin_layout(case_cfg, spec_info, basis, raw_shape, sidecar=None, source=""):
    """解析外自旋轴语义、母粒子极化投影与展平后的宽度 `K`。

    返回 dict：
      - `mode`: `"ee_transverse"` | `"unpolarized"` | `"mother_spins"`
      - `top`, `j_top`, `has_sidecar`, `component_shape`, `has_mother_axis`
      - `mother_slots`: tuple，原始母粒子槽位
      - `active_mother`: tuple，投影后保留的母粒子槽位
      - `final_axes`: list[dict]，末态开自旋轴元数据
      - `keep_axis2`: tuple[int, ...] | None，沿 axis=2 要保留的下标（None 表示全留）
      - `needs_reshape`: bool，`len(component_shape) != 1`
      - `k`: int，展平后的末尾槽位宽度 `K`
      - `signature`: tuple，用于校验同 case 各族外自旋基与轴顺序一致
    """
    if len(raw_shape) < 3:
        raise SystemExit("%s 的 rank=%d，期望 >= 3 (n_ch, N, *spin_axes)"
                         % (source or "tensor", len(raw_shape)))
    comp_shape = tuple(int(x) for x in raw_shape[2:])
    top = spec_info["top"]
    top_node = spec_info["particles"][top]
    j_top = float(top_node["J"])
    p_top = top_node.get("parity", -1)
    default_mother_slots = spin_slots(j_top)

    if sidecar is not None:
        if "component_shape" in sidecar:
            want = tuple(int(x) for x in sidecar["component_shape"])
            if want != comp_shape:
                raise SystemExit(
                    "%s 的外自旋形状 %s 与 sidecar .json 的 component_shape %s 不一致"
                    % (source or "tensor", comp_shape, want))
        axes = list(sidecar.get("axes") or [])
        if axes and axes[0].get("particle") == top:
            has_mother_axis = True
            mother_slots = list(axes[0]["slots"])
            final_axes = axes[1:]
        else:
            if j_top != 0.0:
                raise SystemExit(
                    "%s 的顶层母粒子 %s 自旋 J=%g != 0，sidecar axes[0] 必须是母粒子自旋轴（收到 %s）"
                    % (source or "tensor", top, j_top, axes))
            has_mother_axis = False
            mother_slots = [0]
            final_axes = axes
    else:
        has_mother_axis = True
        final_axes = []
        mother_slots = default_mother_slots
        if basis == "cartesian" and abs(j_top - 1.0) < 1e-9:
            if comp_shape != (3,):
                raise SystemExit(
                    "%s 的 cartesian 外自旋形状应为 (3,) (x, y, z)，收到 %s"
                    % (source or "tensor", comp_shape))
        else:
            if len(comp_shape) != 1 or comp_shape[0] != len(mother_slots):
                raise SystemExit(
                    "%s 的外自旋形状 %s 与顶层 %s（J=%g，槽位数 %d）不符"
                    % (source or "tensor", comp_shape, top, j_top, len(mother_slots)))

    cfg = case_cfg or {}
    pol = cfg.get("polarization")
    mspins = cfg.get("mother_spins")
    if pol is not None and mspins is not None:
        raise SystemExit("[case] 中 polarization 与 mother_spins 只能二选一，不要同时指定")

    if mspins is not None:
        if not isinstance(mspins, (list, tuple)) or len(mspins) == 0:
            raise SystemExit("[case].mother_spins 必须是非空列表，收到 %r" % (mspins,))
        raw_idx = [_slot_idx(v, mother_slots) for v in mspins]
        if len(set(raw_idx)) != len(raw_idx):
            raise SystemExit("[case].mother_spins 不能含重复槽位：%r" % (list(mspins),))
        picked_idx = tuple(sorted(raw_idx))
        active_mother = tuple(mother_slots[i] for i in picked_idx)
        mode = "mother_spins"
        if basis == "cartesian" and sidecar is None and abs(j_top - 1.0) < 1e-9:
            mset = {float(x) for x in active_mother}
            if mset == {-1.0, 1.0}:
                keep_axis2 = (0, 1)
            elif mset == {0.0}:
                keep_axis2 = (2,)
            elif mset == {-1.0, 0.0, 1.0}:
                keep_axis2 = None
            else:
                raise SystemExit(
                    "cartesian 表象不支持不对称母粒子自旋子集 mother_spins=%s；请用 helicity_cascade"
                    % (list(mspins),))
        else:
            keep_axis2 = (None if (not has_mother_axis or len(picked_idx) == len(mother_slots))
                          else picked_idx)
    else:
        if pol is None:
            pol = ("ee_transverse"
                   if (abs(j_top - 1.0) < 1e-9 and (p_top is None or int(p_top) == -1))
                   else "unpolarized")
        if pol not in ("ee_transverse", "unpolarized"):
            raise SystemExit(
                "[case].polarization 只能是 'ee_transverse' 或 'unpolarized'，收到 %r"
                % (pol,))
        mode = pol
        if pol == "ee_transverse":
            if abs(j_top - 1.0) > 1e-9:
                raise SystemExit(
                    "polarization = 'ee_transverse' 要求顶层母粒子 J=1，但 %s 的 J=%g"
                    % (top, j_top))
            active_mother = (-1, 1)
            if basis == "cartesian" and sidecar is None:
                keep_axis2 = (0, 1)
            else:
                keep_axis2 = (0, 2)
        else:
            active_mother = tuple(mother_slots)
            keep_axis2 = None

    ax2_kept = comp_shape[0] if keep_axis2 is None else len(keep_axis2)
    rest_prod = int(onp.prod(comp_shape[1:])) if len(comp_shape) > 1 else 1
    k = int(ax2_kept * rest_prod)

    final_sig = tuple(
        (ax.get("particle") or ax.get("quantity") or "",
         tuple(float(s) for s in ax.get("slots", ())))
        for ax in final_axes
    )
    if basis == "cartesian" and sidecar is None and abs(j_top - 1.0) < 1e-9:
        basis_kind = "cartesian_vector"
    elif sidecar is not None:
        basis_kind = sidecar.get("spin_basis", "helicity")
    else:
        basis_kind = "helicity_chung"

    signature = (basis_kind, tuple(float(s) for s in active_mother), final_sig)
    return {
        "mode": mode,
        "top": top,
        "j_top": j_top,
        "has_sidecar": sidecar is not None,
        "component_shape": comp_shape,
        "has_mother_axis": has_mother_axis,
        "mother_slots": tuple(mother_slots),
        "active_mother": active_mother,
        "final_axes": final_axes,
        "keep_axis2": keep_axis2,
        "needs_reshape": len(comp_shape) != 1,
        "k": k,
        "signature": signature,
    }


def project_and_flatten(arr, layout):
    """按 `resolve_spin_layout` 切片母粒子自旋轴并展平剩余外自旋轴为 `(n_ch, N, K)`。"""
    keep = layout["keep_axis2"]
    if keep is not None:
        arr = arr[:, :, list(keep)]
    if arr.ndim != 3:
        arr = arr.reshape(arr.shape[0], arr.shape[1], -1)
    return arr
