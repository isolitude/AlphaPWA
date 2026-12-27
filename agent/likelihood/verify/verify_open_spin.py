#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jacob–Wick 开自旋 / 半整数自旋 / 非 1-- 母粒子端到端验证套件。

在临时目录里构建 3 个覆盖不同物理拓扑的单基（`formalism = "jacob_wick"`）案例：
  1. `d0_kspipi`   : 0- 赝标母粒子 D0 -> Ks pi+ pi-（`unpolarized`，K = 1）
  2. `lc_pkpi`     : 1/2+ 半整数重子弱衰变 Lc+ -> p K- pi+（`unpolarized`，K = 4）
  3. `psi_ppbarpi0`: e+e- -> 1-- 横向极化母粒子 psi(3686) -> p pbar pi0（`ee_transverse`，K = 8）

每个案例完整走通：
  * `agent.tensor check`
  * `agent.likelihood.build.case build`（含自动调用 `.venv_tfpwa` 生成精确四动量）
  * `agent.likelihood.verify.make_baseline`
  * `agent.likelihood.gen.make_brief`
  * 按新契约写出 per-case `likelihood.py`
  * `verify_impl`（基准 38/38 + 2 设备 CPU 分片 all-reduce）与 `--against reference.py`
  * `verify_math` 与 `verify_fractions`
  * `fit.py --check-only`（验证 `--basis auto` 自动选 `helicity_cascade`）
  * 若存在 `.venv_tfpwa`（或 `$TFPWA_PYTHON`），以子进程对拍原生 `tf-pwa@dev`：
    逐道单位复张量 `< 1e-12`、相干 `I_data`/`I_mc` `< 1e-12`、
    `|ΔNLL| < 1e-10` 以及完整自由参数梯度向量相对误差 `< 1e-12`。
    对 `psi_ppbarpi0` 额外断言未极化 `spins=[-1, 0, 1]` 与横向极化 `[-1, 1]`
    的强度相对差 `> 1e-2`，确认母粒子极化投影确实生效。

用法（cwd = 仓库根）：
    PYTHONPATH=. .venv/bin/python -m agent.likelihood.verify.verify_open_spin
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap

import numpy as onp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
TFPWA_PY = os.environ.get("TFPWA_PYTHON") or os.path.join(REPO_ROOT, ".venv_tfpwa", "bin", "python")
N_EVENTS = 600
N_DATA = 300
N_MC = 300
DECAY_D = 3.0


# ------------------------------------------------------------------ 3 个测试拓扑定义
CASES = {
    "d0_kspipi": {
        "title": "D0 -> Ks pi+ pi- (0- mother, unpolarized, K=1)",
        "polarization": "unpolarized",
        "n_free": 8,
        "k_expected": 1,
        "raw_comp_shape": [1],
        "keys": ["Ks", "Pip", "Pim"],
        "top_name": "D0",
        "top_J": 0,
        "top_P": -1,
        "top_mass": 1.86484,
        "final_meta": {
            "Ks": {"J": 0, "P": -1, "mass": 0.497611},
            "Pip": {"J": 0, "P": -1, "mass": 0.13957039},
            "Pim": {"J": 0, "P": -1, "mass": 0.13957039},
        },
        "specs": {
            "d0_kstar": textwrap.dedent("""\
                [chain]
                name = "d0_kstar"
                top = "D0"
                l_max = 3
                check_channels = false
                psi_from = "event"

                [input]
                keys = ["Ks", "Pip", "Pim"]
                layout = "x,y,z,E"

                [particles.D0]
                J = 0
                mass = 1.86484
                parity = -1
                parity_conserved = false
                daughters = ["kstar", "Pip"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.kstar]
                J = 1
                mass = 0.8955
                parity = -1
                daughters = ["Ks", "Pim"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.Ks]
                J = 0
                mass = 0.497611
                parity = -1
                [particles.Pip]
                J = 0
                mass = 0.13957039
                parity = -1
                [particles.Pim]
                J = 0
                mass = 0.13957039
                parity = -1

                [[channel]]
                name = "kstar_L1S1"
                l = 1
                s = 1
                ls = { D0 = [[1, 1]], kstar = [[1, 0]] }

                [[basis]]
                name = "helicity_cascade"
                kernel = "helicity_cascade"
                formalism = "jacob_wick"
            """),
            "d0_rho": textwrap.dedent("""\
                [chain]
                name = "d0_rho"
                top = "D0"
                l_max = 3
                check_channels = false
                psi_from = "event"

                [input]
                keys = ["Ks", "Pip", "Pim"]
                layout = "x,y,z,E"

                [particles.D0]
                J = 0
                mass = 1.86484
                parity = -1
                parity_conserved = false
                daughters = ["rho", "Ks"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.rho]
                J = 1
                mass = 0.77526
                parity = -1
                daughters = ["Pip", "Pim"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.Ks]
                J = 0
                mass = 0.497611
                parity = -1
                [particles.Pip]
                J = 0
                mass = 0.13957039
                parity = -1
                [particles.Pim]
                J = 0
                mass = 0.13957039
                parity = -1

                [[channel]]
                name = "rho_L1S1"
                l = 1
                s = 1
                ls = { D0 = [[1, 1]], rho = [[1, 0]] }

                [[basis]]
                name = "helicity_cascade"
                kernel = "helicity_cascade"
                formalism = "jacob_wick"
            """),
        },
        "case_toml": textwrap.dedent("""\
            [case]
            name = "d0_kspipi"
            title = "D0 -> Ks pi+ pi- (0- mother, unpolarized)"
            polarization = "unpolarized"
            n_events = {n_events}
            seed = 101
            coupling_scale = 0.2

            [[family]]
            name = "kstar"
            spec = "d0_kstar"
            node = "kstar"
            propagator = "BWR_tf"
            mass = 0.8955
            width = 0.0473
            static = {{ l = 1, d = 3.0, m1 = 0.497611, m2 = 0.13957039 }}

            [[family]]
            name = "rho"
            spec = "d0_rho"
            node = "rho"
            propagator = "BWR_tf"
            mass = 0.77526
            width = 0.1491
            static = {{ l = 1, d = 3.0, m1 = 0.13957039, m2 = 0.13957039 }}
        """),
        "chains": [
            {
                "name": "kstar_L1S1", "fam": "kstar", "spec": "d0_kstar", "ch_idx": 0,
                "res": "kstar", "res_J": 1, "res_P": -1, "res_m": 0.8955, "res_w": 0.0473,
                "spec_leaf": "Pip", "d1": "Ks", "d2": "Pim",
                "m1": 0.497611, "m2": 0.13957039, "bw_l": 1,
                "top_ls": [1, 1], "res_ls": [1, 0], "top_p_break": True, "res_p_break": False,
                "mw_idx": (0, 1), "g_idx": (2, 3),
            },
            {
                "name": "rho_L1S1", "fam": "rho", "spec": "d0_rho", "ch_idx": 0,
                "res": "rho", "res_J": 1, "res_P": -1, "res_m": 0.77526, "res_w": 0.1491,
                "spec_leaf": "Ks", "d1": "Pip", "d2": "Pim",
                "m1": 0.13957039, "m2": 0.13957039, "bw_l": 1,
                "top_ls": [1, 1], "res_ls": [1, 0], "top_p_break": True, "res_p_break": False,
                "mw_idx": (4, 5), "g_idx": (6, 7),
            },
        ],
        "keep_axis2": None,
        "tfpwa_top_spins": [0],
        "check_alt_pol": False,
    },
    "lc_pkpi": {
        "title": "Lc+ -> p K- pi+ (1/2+ baryon weak decay, unpolarized, K=4)",
        "polarization": "unpolarized",
        "n_free": 16,
        "k_expected": 4,
        "raw_comp_shape": [2, 2],
        "keys": ["p", "Km", "Pip"],
        "top_name": "Lc",
        "top_J": 0.5,
        "top_P": 1,
        "top_mass": 2.28646,
        "final_meta": {
            "p": {"J": 0.5, "P": 1, "mass": 0.9382720813},
            "Km": {"J": 0, "P": -1, "mass": 0.493677},
            "Pip": {"J": 0, "P": -1, "mass": 0.13957039},
        },
        "specs": {
            "lc_kstar": textwrap.dedent("""\
                [chain]
                name = "lc_kstar"
                top = "Lc"
                l_max = 3
                check_channels = false
                psi_from = "event"

                [input]
                keys = ["p", "Km", "Pip"]
                layout = "x,y,z,E"

                [particles.Lc]
                J = 0.5
                mass = 2.28646
                parity = 1
                parity_conserved = false
                daughters = ["kstar", "p"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.kstar]
                J = 1
                mass = 0.8955
                parity = -1
                daughters = ["Km", "Pip"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.p]
                J = 0.5
                mass = 0.9382720813
                parity = 1
                [particles.Km]
                J = 0
                mass = 0.493677
                parity = -1
                [particles.Pip]
                J = 0
                mass = 0.13957039
                parity = -1

                [[channel]]
                name = "kstar_L0S05"
                l = 0
                s = 0.5
                ls = { Lc = [[0, 0.5]], kstar = [[1, 0]] }

                [[channel]]
                name = "kstar_L1S05"
                l = 1
                s = 0.5
                ls = { Lc = [[1, 0.5]], kstar = [[1, 0]] }

                [[channel]]
                name = "kstar_L1S15"
                l = 1
                s = 1.5
                ls = { Lc = [[1, 1.5]], kstar = [[1, 0]] }

                [[channel]]
                name = "kstar_L2S15"
                l = 2
                s = 1.5
                ls = { Lc = [[2, 1.5]], kstar = [[1, 0]] }

                [[basis]]
                name = "helicity_cascade"
                kernel = "helicity_cascade"
                formalism = "jacob_wick"
            """),
            "lc_delta": textwrap.dedent("""\
                [chain]
                name = "lc_delta"
                top = "Lc"
                l_max = 3
                check_channels = false
                psi_from = "event"

                [input]
                keys = ["p", "Km", "Pip"]
                layout = "x,y,z,E"

                [particles.Lc]
                J = 0.5
                mass = 2.28646
                parity = 1
                parity_conserved = false
                daughters = ["delta", "Km"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.delta]
                J = 1.5
                mass = 1.232
                parity = 1
                daughters = ["p", "Pip"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.p]
                J = 0.5
                mass = 0.9382720813
                parity = 1
                [particles.Km]
                J = 0
                mass = 0.493677
                parity = -1
                [particles.Pip]
                J = 0
                mass = 0.13957039
                parity = -1

                [[channel]]
                name = "delta_L1S15"
                l = 1
                s = 1.5
                ls = { Lc = [[1, 1.5]], delta = [[1, 0.5]] }

                [[channel]]
                name = "delta_L2S15"
                l = 2
                s = 1.5
                ls = { Lc = [[2, 1.5]], delta = [[1, 0.5]] }

                [[basis]]
                name = "helicity_cascade"
                kernel = "helicity_cascade"
                formalism = "jacob_wick"
            """),
        },
        "case_toml": textwrap.dedent("""\
            [case]
            name = "lc_pkpi"
            title = "Lc+ -> p K- pi+ (1/2+ baryon weak decay, unpolarized)"
            polarization = "unpolarized"
            n_events = {n_events}
            seed = 202
            coupling_scale = 0.2

            [[family]]
            name = "kstar"
            spec = "lc_kstar"
            node = "kstar"
            propagator = "BWR_tf"
            mass = 0.8955
            width = 0.0473
            static = {{ l = 1, d = 3.0, m1 = 0.493677, m2 = 0.13957039 }}

            [[family]]
            name = "delta"
            spec = "lc_delta"
            node = "delta"
            propagator = "BWR_tf"
            mass = 1.232
            width = 0.117
            static = {{ l = 1, d = 3.0, m1 = 0.9382720813, m2 = 0.13957039 }}
        """),
        "chains": [
            {
                "name": "kstar_L0S05", "fam": "kstar", "spec": "lc_kstar", "ch_idx": 0,
                "res": "kstar_0", "res_J": 1, "res_P": -1, "res_m": 0.8955, "res_w": 0.0473,
                "spec_leaf": "p", "d1": "Km", "d2": "Pip",
                "m1": 0.493677, "m2": 0.13957039, "bw_l": 1,
                "top_ls": [0, 0.5], "res_ls": [1, 0], "top_p_break": True, "res_p_break": False,
                "mw_idx": (0, 1), "g_idx": (2, 3),
            },
            {
                "name": "kstar_L1S05", "fam": "kstar", "spec": "lc_kstar", "ch_idx": 1,
                "res": "kstar_1", "res_J": 1, "res_P": -1, "res_m": 0.8955, "res_w": 0.0473,
                "spec_leaf": "p", "d1": "Km", "d2": "Pip",
                "m1": 0.493677, "m2": 0.13957039, "bw_l": 1,
                "top_ls": [1, 0.5], "res_ls": [1, 0], "top_p_break": True, "res_p_break": False,
                "mw_idx": (0, 1), "g_idx": (4, 5),
            },
            {
                "name": "kstar_L1S15", "fam": "kstar", "spec": "lc_kstar", "ch_idx": 2,
                "res": "kstar_2", "res_J": 1, "res_P": -1, "res_m": 0.8955, "res_w": 0.0473,
                "spec_leaf": "p", "d1": "Km", "d2": "Pip",
                "m1": 0.493677, "m2": 0.13957039, "bw_l": 1,
                "top_ls": [1, 1.5], "res_ls": [1, 0], "top_p_break": True, "res_p_break": False,
                "mw_idx": (0, 1), "g_idx": (6, 7),
            },
            {
                "name": "kstar_L2S15", "fam": "kstar", "spec": "lc_kstar", "ch_idx": 3,
                "res": "kstar_3", "res_J": 1, "res_P": -1, "res_m": 0.8955, "res_w": 0.0473,
                "spec_leaf": "p", "d1": "Km", "d2": "Pip",
                "m1": 0.493677, "m2": 0.13957039, "bw_l": 1,
                "top_ls": [2, 1.5], "res_ls": [1, 0], "top_p_break": True, "res_p_break": False,
                "mw_idx": (0, 1), "g_idx": (8, 9),
            },
            {
                "name": "delta_L1S15", "fam": "delta", "spec": "lc_delta", "ch_idx": 0,
                "res": "delta_0", "res_J": 1.5, "res_P": 1, "res_m": 1.232, "res_w": 0.117,
                "spec_leaf": "Km", "d1": "p", "d2": "Pip",
                "m1": 0.9382720813, "m2": 0.13957039, "bw_l": 1,
                "top_ls": [1, 1.5], "res_ls": [1, 0.5], "top_p_break": True, "res_p_break": False,
                "mw_idx": (10, 11), "g_idx": (12, 13),
            },
            {
                "name": "delta_L2S15", "fam": "delta", "spec": "lc_delta", "ch_idx": 1,
                "res": "delta_1", "res_J": 1.5, "res_P": 1, "res_m": 1.232, "res_w": 0.117,
                "spec_leaf": "Km", "d1": "p", "d2": "Pip",
                "m1": 0.9382720813, "m2": 0.13957039, "bw_l": 1,
                "top_ls": [2, 1.5], "res_ls": [1, 0.5], "top_p_break": True, "res_p_break": False,
                "mw_idx": (10, 11), "g_idx": (14, 15),
            },
        ],
        "keep_axis2": None,
        "tfpwa_top_spins": [-0.5, 0.5],
        "check_alt_pol": False,
    },
    "psi_ppbarpi0": {
        "title": "psi(3686) -> p pbar pi0 (e+e- 1-- transverse mother, K=8)",
        "polarization": "ee_transverse",
        "n_free": 12,
        "k_expected": 8,
        "raw_comp_shape": [3, 2, 2],
        "keys": ["p", "pbar", "Pi0"],
        "top_name": "psi",
        "top_J": 1,
        "top_P": -1,
        "top_mass": 3.6861,
        "final_meta": {
            "p": {"J": 0.5, "P": 1, "mass": 0.9382720813},
            "pbar": {"J": 0.5, "P": -1, "mass": 0.9382720813},
            "Pi0": {"J": 0, "P": -1, "mass": 0.1349768},
        },
        "specs": {
            "psi_rho2150": textwrap.dedent("""\
                [chain]
                name = "psi_rho2150"
                top = "psi"
                l_max = 3
                check_channels = false
                psi_from = "event"

                [input]
                keys = ["p", "pbar", "Pi0"]
                layout = "x,y,z,E"

                [particles.psi]
                J = 1
                mass = 3.6861
                parity = -1
                daughters = ["rho2150", "Pi0"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.rho2150]
                J = 1
                mass = 2.15
                parity = -1
                daughters = ["p", "pbar"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.p]
                J = 0.5
                mass = 0.9382720813
                parity = 1
                [particles.pbar]
                J = 0.5
                mass = 0.9382720813
                parity = -1
                [particles.Pi0]
                J = 0
                mass = 0.1349768
                parity = -1

                [[channel]]
                name = "rho_L0S1"
                l = 1
                s = 1
                ls = { psi = [[1, 1]], rho2150 = [[0, 1]] }

                [[channel]]
                name = "rho_L2S1"
                l = 1
                s = 1
                ls = { psi = [[1, 1]], rho2150 = [[2, 1]] }

                [[basis]]
                name = "helicity_cascade"
                kernel = "helicity_cascade"
                formalism = "jacob_wick"
            """),
            "psi_nstar": textwrap.dedent("""\
                [chain]
                name = "psi_nstar"
                top = "psi"
                l_max = 3
                check_channels = false
                psi_from = "event"

                [input]
                keys = ["p", "pbar", "Pi0"]
                layout = "x,y,z,E"

                [particles.psi]
                J = 1
                mass = 3.6861
                parity = -1
                daughters = ["nstar", "pbar"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.nstar]
                J = 0.5
                mass = 1.44
                parity = 1
                daughters = ["p", "Pi0"]
                barrier_radius = 3.0
                barrier_no_q0 = true

                [particles.p]
                J = 0.5
                mass = 0.9382720813
                parity = 1
                [particles.pbar]
                J = 0.5
                mass = 0.9382720813
                parity = -1
                [particles.Pi0]
                J = 0
                mass = 0.1349768
                parity = -1

                [[channel]]
                name = "nstar_L0S1"
                l = 0
                s = 1
                ls = { psi = [[0, 1]], nstar = [[1, 0.5]] }

                [[channel]]
                name = "nstar_L2S1"
                l = 2
                s = 1
                ls = { psi = [[2, 1]], nstar = [[1, 0.5]] }

                [[basis]]
                name = "helicity_cascade"
                kernel = "helicity_cascade"
                formalism = "jacob_wick"
            """),
        },
        "case_toml": textwrap.dedent("""\
            [case]
            name = "psi_ppbarpi0"
            title = "psi(3686) -> p pbar pi0 (1-- transverse mother)"
            polarization = "ee_transverse"
            n_events = {n_events}
            seed = 303
            coupling_scale = 0.2

            [[family]]
            name = "rho2150"
            spec = "psi_rho2150"
            node = "rho2150"
            propagator = "BWR_tf"
            mass = 2.15
            width = 0.25
            static = {{ l = 0, d = 3.0, m1 = 0.9382720813, m2 = 0.9382720813 }}

            [[family]]
            name = "nstar"
            spec = "psi_nstar"
            node = "nstar"
            propagator = "BWR_tf"
            mass = 1.44
            width = 0.30
            static = {{ l = 1, d = 3.0, m1 = 0.9382720813, m2 = 0.1349768 }}
        """),
        "chains": [
            {
                "name": "rho_L0S1", "fam": "rho2150", "spec": "psi_rho2150", "ch_idx": 0,
                "res": "rho_0", "res_J": 1, "res_P": -1, "res_m": 2.15, "res_w": 0.25,
                "spec_leaf": "Pi0", "d1": "p", "d2": "pbar",
                "m1": 0.9382720813, "m2": 0.9382720813, "bw_l": 0,
                "top_ls": [1, 1], "res_ls": [0, 1], "top_p_break": False, "res_p_break": False,
                "mw_idx": (0, 1), "g_idx": (2, 3),
            },
            {
                "name": "rho_L2S1", "fam": "rho2150", "spec": "psi_rho2150", "ch_idx": 1,
                "res": "rho_1", "res_J": 1, "res_P": -1, "res_m": 2.15, "res_w": 0.25,
                "spec_leaf": "Pi0", "d1": "p", "d2": "pbar",
                "m1": 0.9382720813, "m2": 0.9382720813, "bw_l": 0,
                "top_ls": [1, 1], "res_ls": [2, 1], "top_p_break": False, "res_p_break": False,
                "mw_idx": (0, 1), "g_idx": (4, 5),
            },
            {
                "name": "nstar_L0S1", "fam": "nstar", "spec": "psi_nstar", "ch_idx": 0,
                "res": "nstar_0", "res_J": 0.5, "res_P": 1, "res_m": 1.44, "res_w": 0.30,
                "spec_leaf": "pbar", "d1": "p", "d2": "Pi0",
                "m1": 0.9382720813, "m2": 0.1349768, "bw_l": 1,
                "top_ls": [0, 1], "res_ls": [1, 0.5], "top_p_break": False, "res_p_break": False,
                "mw_idx": (6, 7), "g_idx": (8, 9),
            },
            {
                "name": "nstar_L2S1", "fam": "nstar", "spec": "psi_nstar", "ch_idx": 1,
                "res": "nstar_1", "res_J": 0.5, "res_P": 1, "res_m": 1.44, "res_w": 0.30,
                "spec_leaf": "pbar", "d1": "p", "d2": "Pi0",
                "m1": 0.9382720813, "m2": 0.1349768, "bw_l": 1,
                "top_ls": [2, 1], "res_ls": [1, 0.5], "top_p_break": False, "res_p_break": False,
                "mw_idx": (6, 7), "g_idx": (10, 11),
            },
        ],
        "keep_axis2": [0, 2],
        "tfpwa_top_spins": [-1, 1],
        "check_alt_pol": True,
    },
}


# ------------------------------------------------------------------ 生成 per-case likelihood.py
def _write_case_likelihood(case_dir, cfg):
    """生成符合契约的纯函数 per-case `likelihood.py`（不使用参考实现副本）。"""
    fam_entries = []
    seen = {}
    for ch in cfg["chains"]:
        fam = ch["fam"]
        if fam not in seen:
            seen[fam] = {
                "fam": fam, "spec": ch["spec"],
                "mw_idx": ch["mw_idx"], "g_idx": [],
                "l": ch["bw_l"], "m1": ch["m1"], "m2": ch["m2"],
                "d1": ch["d1"], "d2": ch["d2"],
            }
            fam_entries.append(seen[fam])
        seen[fam]["g_idx"].append(ch["g_idx"])

    keep_expr = repr(cfg["keep_axis2"])
    k_val = cfg["k_expected"]
    n_free = cfg["n_free"]
    fam_lines = []
    for fe in fam_entries:
        g_flat = [i for pair in fe["g_idx"] for i in pair]
        fam_lines.append(
            "    (%r, %r, %r, %r, %d, %.17g, %.17g, %r, %r),"
            % (fe["fam"], fe["spec"], fe["mw_idx"], tuple(g_flat),
               fe["l"], fe["m1"], fe["m2"], fe["d1"], fe["d2"])
        )
    code = textwrap.dedent('''\
        """Auto-generated open-spin test likelihood for {name}."""
        import os
        import tomllib

        import numpy as np

        os.environ.setdefault("JAX_ENABLE_X64", "1")
        import jax                                                       # noqa: E402
        import jax.numpy as jnp                                          # noqa: E402

        jax.config.update("jax_enable_x64", True)

        from agent.likelihood.formulas import propagators                # noqa: E402
        from agent.likelihood.formulas.dplex import (                    # noqa: E402
            dabs, dconstruct, deinsum)

        N_FREE = {n_free}
        KEEP_AXIS2 = {keep_expr}
        K_FLAT = {k_val}
        DECAY_D = {decay_d}
        FAMILIES = (
        {fam_block}
        )


        def _s_pair(p, q):
            tot = np.asarray(p, dtype=np.float64) + np.asarray(q, dtype=np.float64)
            return tot[:, 3] ** 2 - np.sum(tot[:, :3] ** 2, axis=1)


        def _start(case_dir, basis):
            with open(os.path.join(case_dir, "params", "fit_start.%s.toml" % basis), "rb") as fh:
                start = tomllib.load(fh)
            if len(start["free"]) != N_FREE:
                raise SystemExit("fit_start has %d free args, expected %d" % (len(start["free"]), N_FREE))
            return start


        def load_data(case_dir, basis, n_data=0, n_mc=0):
            if basis != "helicity_cascade":
                raise SystemExit("open-spin test case only provides helicity_cascade, got %r" % basis)
            raw = {{}}
            for fam, spec, _mw, _gi, _l, _m1, _m2, _d1, _d2 in FAMILIES:
                path = os.path.join(case_dir, "tensors", spec, basis, spec + "_spin.npy")
                raw[fam] = np.load(path)
            n = int(raw[FAMILIES[0][0]].shape[1])
            n_data = int(min(n_data or n, n))
            n_mc = int(min(n_mc or n, n))
            cuts = {{"data_": slice(0, n_data), "mc_": slice(n - n_mc, n)}}

            with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
                s_map = {{fam: _s_pair(mom[d1], mom[d2])
                         for fam, _sp, _mw, _gi, _l, _m1, _m2, d1, d2 in FAMILIES}}

            out = {{}}
            for pref, sl in cuts.items():
                for fam, _sp, _mw, _gi, _l, _m1, _m2, _d1, _d2 in FAMILIES:
                    arr = raw[fam][:, sl]
                    if KEEP_AXIS2 is not None:
                        arr = arr[:, :, KEEP_AXIS2]
                    arr = arr.reshape(arr.shape[0], arr.shape[1], K_FLAT)
                    out[pref + fam] = np.ascontiguousarray(np.stack([arr.real, arr.imag], axis=0))
                    out[pref + "s_" + fam] = np.ascontiguousarray(s_map[fam][sl])

            start = _start(case_dir, basis)
            for fam, *_rest in FAMILIES:
                out["scale_" + fam] = np.asarray(start["scale"][fam], dtype=np.float64)
            return out


        def initial_args(case_dir, basis):
            return np.array([row["value"] for row in _start(case_dir, basis)["free"]], dtype=np.float64)


        def _sum_components(args, data, prefix):
            total = None
            for fam, _sp, (im, iw), g_idx, l_val, m1, m2, _d1, _d2 in FAMILIES:
                prop = propagators.bwr_tf(
                    jnp, data[prefix + "s_" + fam], args[im], args[iw],
                    l=l_val, d=DECAY_D, m1=m1, m2=m2)
                line = dconstruct(prop.real, prop.imag)
                gi = jnp.asarray(g_idx)
                gre = args[gi[0::2]]
                gim = args[gi[1::2]]
                g = dconstruct(gre, gim) * data["scale_" + fam][None, :]
                weighted = deinsum("c,e->ce", g, line)
                part = deinsum("cek,ce->ek", data[prefix + fam], weighted)
                total = part if total is None else total + part
            return total


        def intensity(args, data, prefix):
            return jnp.sum(dabs(_sum_components(args, data, prefix)), axis=-1)


        def likelihood(args, data):
            tiny = jnp.finfo(jnp.float64).tiny
            i_d = intensity(args, data, "data_")
            i_m = intensity(args, data, "mc_")
            n_d = i_d.shape[0]
            return (-jnp.sum(jnp.log(jnp.maximum(i_d, tiny)))
                    + n_d * jnp.log(jnp.maximum(jnp.mean(i_m), tiny)))
    ''').format(
        name=os.path.basename(case_dir),
        n_free=n_free,
        keep_expr=keep_expr,
        k_val=k_val,
        decay_d=repr(DECAY_D),
        fam_block="\n".join(fam_lines),
    )
    path = os.path.join(case_dir, "likelihood.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(code)
    return path


# ------------------------------------------------------------------ 原生 tf-pwa@dev 对拍子进程
def _build_tfpwa_yaml(cfg, dat_path, mc_path, top_spins=None):
    import yaml

    decay = {cfg["top_name"]: []}
    particle = {
        "$top": {
            cfg["top_name"]: {
                "J": cfg["top_J"], "P": cfg["top_P"],
                "spins": list(top_spins if top_spins is not None else cfg["tfpwa_top_spins"]),
                "mass": cfg["top_mass"],
            }
        },
        "$finals": {k: dict(v) for k, v in cfg["final_meta"].items()},
    }
    var_equal = []
    first_res_for_fam = {}
    for ch in cfg["chains"]:
        r = ch["res"]
        decay[cfg["top_name"]].append([
            r, ch["spec_leaf"],
            {"p_break": bool(ch["top_p_break"]), "ls_list": [ch["top_ls"]],
             "no_q0": True, "barrier_factor_norm": True, "add_covariant_term": False},
        ])
        decay[r] = [
            ch["d1"], ch["d2"],
            {"p_break": bool(ch["res_p_break"]), "ls_list": [ch["res_ls"]],
             "no_q0": True, "barrier_factor_norm": True, "add_covariant_term": False},
        ]
        particle[r] = {
            "J": ch["res_J"], "P": ch["res_P"],
            "mass": ch["res_m"], "width": ch["res_w"],
            "float": "mg", "bw_l": ch["bw_l"],
        }
        if ch["fam"] in first_res_for_fam:
            lead = first_res_for_fam[ch["fam"]]
            var_equal.append([lead + "_mass", r + "_mass"])
            var_equal.append([lead + "_width", r + "_width"])
        else:
            first_res_for_fam[ch["fam"]] = r
    doc = {
        "data": {
            "dat_order": list(cfg["keys"]),
            "data": [dat_path],
            "phsp": [mc_path],
            "nevt": N_DATA,
            "center_mass": True,
            "align_ref": "center_mass",
            "r_boost": True,
            "random_z": False,
            "cp_trans": False,
        },
        "decay": decay,
        "particle": particle,
        "constrains": {
            "decay": {"decay_d": DECAY_D},
            "var_equal": var_equal,
        },
    }
    return yaml.safe_dump(doc, sort_keys=False)


def _tfpwa_parity_worker(payload_path):
    import tensorflow as tf
    from tf_pwa.config_loader import ConfigLoader
    from tf_pwa.breit_wigner import BWR

    with open(payload_path, "r", encoding="utf-8") as fh:
        pl = json.load(fh)
    cfg = CASES[pl["case_name"]]
    case_dir = pl["case_dir"]
    alpha_npz = onp.load(pl["alpha_npz"])

    def write_dat(path, mom, keys, sl):
        arr = onp.stack([mom[k][sl][:, [3, 0, 1, 2]] for k in keys], axis=1)
        with open(path, "w", encoding="utf-8") as fh:
            for ev in arr:
                for p in ev:
                    fh.write("%.17g %.17g %.17g %.17g\n" % (p[0], p[1], p[2], p[3]))

    with onp.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        n_tot = int(mom[cfg["keys"][0]].shape[0])
        with tempfile.TemporaryDirectory() as td:
            dat_p = os.path.join(td, "data.dat")
            mc_p = os.path.join(td, "mc.dat")
            write_dat(dat_p, mom, cfg["keys"], slice(0, N_DATA))
            write_dat(mc_p, mom, cfg["keys"], slice(n_tot - N_MC, n_tot))
            cfg_p = os.path.join(td, "config.yml")
            with open(cfg_p, "w", encoding="utf-8") as fh:
                fh.write(_build_tfpwa_yaml(cfg, dat_p, mc_p))

            cl = ConfigLoader(cfg_p)
            amp = cl.get_amplitude()
            dg = amp.decay_group
            for ch in dg.chains:
                for dec in ch:
                    assert abs(float(dec.d) - DECAY_D) < 1e-12
                    assert dec.no_q0 is True
                part = ch[0].outs[0]
                assert abs(float(part.d) - DECAY_D) < 1e-12
            for k, v in amp.vm.variables.items():
                if k.endswith("_0r"):
                    v.assign(1.0)
                elif k.endswith("_0i"):
                    v.assign(0.0)
            tf_d = cl.get_data("data")[0]
            tf_m = cl.get_data("phsp")[0]

            k_flat = cfg["k_expected"]
            n_ch = len(cfg["chains"])
            al_ud = alpha_npz["unit_d"]
            al_um = alpha_npz["unit_m"]
            tf_ud, tf_um = [], []
            for i, ch in enumerate(dg.chains):
                topo = ch.standard_topology()
                part = ch[0].outs[0]
                dg.set_used_chains([i])
                q2_d = tf_d["decay"][topo][topo[1]]["|q|2"]
                q02_d = ch[1].get_relative_momentum2(tf_d["particle"], False)
                bw_d = onp.asarray(part.get_amp(tf_d["particle"][topo[0].outs[0]], {"|q|": tf.sqrt(q2_d), "|q0|": tf.sqrt(q02_d)}))
                q2_m = tf_m["decay"][topo][topo[1]]["|q|2"]
                q02_m = ch[1].get_relative_momentum2(tf_m["particle"], False)
                bw_m = onp.asarray(part.get_amp(tf_m["particle"][topo[0].outs[0]], {"|q|": tf.sqrt(q2_m), "|q0|": tf.sqrt(q02_m)}))
                tf_ud.append(onp.asarray(dg.get_amp3(tf_d)).reshape(N_DATA, k_flat) / bw_d[:, None])
                tf_um.append(onp.asarray(dg.get_amp3(tf_m)).reshape(N_MC, k_flat) / bw_m[:, None])
            dg.set_used_chains(list(range(n_ch)))

            c_map = onp.zeros(n_ch, dtype=onp.complex128)
            max_unit_rel = 0.0
            for i, cmeta in enumerate(cfg["chains"]):
                c = onp.vdot(tf_ud[i], al_ud[i]) / onp.vdot(tf_ud[i], tf_ud[i])
                c_map[i] = c
                rd = float(onp.max(onp.abs(al_ud[i] - c * tf_ud[i])) / onp.max(onp.abs(al_ud[i])))
                rm = float(onp.max(onp.abs(al_um[i] - c * tf_um[i])) / onp.max(onp.abs(al_um[i])))
                max_unit_rel = max(max_unit_rel, rd, rm)
                if max(rd, rm) >= 1e-12:
                    raise SystemExit(
                        "%s channel %s unit tensor rel=%.3e (data=%.3e mc=%.3e) >= 1e-12"
                        % (pl["case_name"], cmeta["name"], max(rd, rm), rd, rm))

            def eval_point(x_vec):
                x_tf = tf.Variable(x_vec, dtype=tf.float64)
                with tf.GradientTape() as tape:
                    amp_d_tot = tf.zeros((N_DATA, k_flat), dtype=tf.complex128)
                    amp_m_tot = tf.zeros((N_MC, k_flat), dtype=tf.complex128)
                    for i, cmeta in enumerate(cfg["chains"]):
                        ch = dg.chains[i]
                        topo = ch.standard_topology()
                        part = ch[0].outs[0]
                        im, iw = cmeta["mw_idx"]
                        ir, ii = cmeta["g_idx"]
                        m_var, w_var = x_tf[im], x_tf[iw]
                        m1, m2 = cmeta["m1"], cmeta["m2"]
                        q02_in = (m_var * m_var - (m1 + m2) ** 2) * (m_var * m_var - (m1 - m2) ** 2) / (4.0 * m_var * m_var)
                        dg.set_used_chains([i])

                        def ch_eval(tdat):
                            p_res = tdat["particle"][topo[0].outs[0]]
                            q2_in = tdat["decay"][topo][topo[1]]["|q|2"]
                            bw_var = BWR(p_res["m"], m_var, w_var, tf.sqrt(q2_in), tf.sqrt(q02_in), cmeta["bw_l"], DECAY_D)
                            a_raw = tf.reshape(dg.get_amp3(tdat), (-1, k_flat))
                            q02_init = ch[1].get_relative_momentum2(tdat["particle"], False)
                            bw_init = part.get_amp(p_res, {"|q|": tf.sqrt(q2_in), "|q0|": tf.sqrt(q02_init)})
                            return tf.stop_gradient(a_raw / bw_init[:, None]) * bw_var[:, None]

                        g_tf = tf.complex(x_tf[ir], x_tf[ii]) * tf.constant(c_map[i], dtype=tf.complex128)
                        amp_d_tot = amp_d_tot + g_tf * ch_eval(tf_d)
                        amp_m_tot = amp_m_tot + g_tf * ch_eval(tf_m)
                    dg.set_used_chains(list(range(n_ch)))
                    I_d = tf.reduce_sum(tf.math.real(amp_d_tot * tf.math.conj(amp_d_tot)), axis=-1)
                    I_m = tf.reduce_sum(tf.math.real(amp_m_tot * tf.math.conj(amp_m_tot)), axis=-1)
                    L = -tf.reduce_sum(tf.math.log(I_d)) + float(N_DATA) * tf.math.log(tf.reduce_mean(I_m))
                gr = tape.gradient(L, x_tf)
                return I_d.numpy(), I_m.numpy(), float(L.numpy()), gr.numpy()

            results = {"max_unit_rel": max_unit_rel, "points": {}}
            for tag in ("x0", "x1"):
                x_vec = alpha_npz[tag + "_x"]
                I_d_tf, I_m_tf, L_tf, g_tf = eval_point(x_vec)
                I_d_al = alpha_npz[tag + "_Id"]
                I_m_al = alpha_npz[tag + "_Im"]
                L_al = float(alpha_npz[tag + "_L"])
                g_al = alpha_npz[tag + "_grad"]
                rel_id = float(onp.max(onp.abs(I_d_al - I_d_tf)) / onp.max(onp.abs(I_d_tf)))
                rel_im = float(onp.max(onp.abs(I_m_al - I_m_tf)) / onp.max(onp.abs(I_m_tf)))
                dL = abs(L_al - L_tf)
                g_vrel = float(onp.linalg.norm(g_al - g_tf) / max(onp.linalg.norm(g_tf), 1e-300))
                results["points"][tag] = {
                    "rel_Id": rel_id, "rel_Im": rel_im, "dL": dL, "grad_vrel": g_vrel
                }

            if cfg["check_alt_pol"]:
                # 验证未极化 spins=[-1, 0, 1] 与横向极化 [-1, 1] 存在显著物理差异
                cfg_u = os.path.join(td, "config_unpol.yml")
                with open(cfg_u, "w", encoding="utf-8") as fh:
                    fh.write(_build_tfpwa_yaml(cfg, dat_p, mc_p, top_spins=[-1, 0, 1]))
                cl_u = ConfigLoader(cfg_u)
                amp_u = cl_u.get_amplitude()
                dg_u = amp_u.decay_group
                for k, v in amp_u.vm.variables.items():
                    if k.endswith("_0r"):
                        v.assign(1.0)
                    elif k.endswith("_0i"):
                        v.assign(0.0)
                tf_du = cl_u.get_data("data")[0]
                x0 = alpha_npz["x0_x"]
                amp_pol_d = onp.zeros((N_DATA, 3, 2, 2), dtype=onp.complex128)
                for i, cmeta in enumerate(cfg["chains"]):
                    ch = dg_u.chains[i]
                    ir, ii = cmeta["g_idx"]
                    dg_u.set_used_chains([i])
                    g_val = (x0[ir] + 1j * x0[ii]) * c_map[i]
                    amp_pol_d += g_val * onp.asarray(dg_u.get_amp3(tf_du)).reshape(N_DATA, 3, 2, 2)
                dg_u.set_used_chains(list(range(n_ch)))
                I_unpol = onp.sum(onp.abs(amp_pol_d) ** 2, axis=(1, 2, 3))
                I_trans = onp.sum(onp.abs(amp_pol_d[:, [0, 2]]) ** 2, axis=(1, 2, 3))
                rel_diff = float(onp.max(onp.abs(I_unpol - I_trans)) / onp.max(onp.abs(I_trans)))
                results["unpol_vs_trans_rel"] = rel_diff

            with open(pl["out_json"], "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=2)


# ------------------------------------------------------------------ 主流程
def _run_checked(cmd, label, env=None):
    r = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("%s 失败 (rc=%d)\nSTDOUT:\n%s\nSTDERR:\n%s"
                           % (label, r.returncode, r.stdout[-2500:], r.stderr[-2500:]))
    return r.stdout


def _verify_one(case_name, root_tmp, has_tfpwa):
    import importlib.util
    import jax
    jax.config.update("jax_enable_x64", True)
    from jax import grad, jit

    cfg = CASES[case_name]
    case_dir = os.path.join(root_tmp, case_name)
    os.makedirs(os.path.join(case_dir, "specs"), exist_ok=True)
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)

    # 1) 写 spec 与 case.toml，跑 agent.tensor check
    for sp_name, sp_txt in cfg["specs"].items():
        sp_path = os.path.join(case_dir, "specs", sp_name + ".toml")
        with open(sp_path, "w", encoding="utf-8") as fh:
            fh.write(sp_txt)
        _run_checked([sys.executable, "-m", "agent.tensor", "check", sp_path],
                     "%s tensor check %s" % (case_name, sp_name), env=env)

    with open(os.path.join(case_dir, "case.toml"), "w", encoding="utf-8") as fh:
        fh.write(cfg["case_toml"].format(n_events=N_EVENTS))

    # 2) 构建四动量、jacob_wick 缓存、params、fit_start、baseline、brief
    _run_checked([sys.executable, "-m", "agent.likelihood.build.case", "build", case_dir],
                 "%s case.py build" % case_name, env=env)
    _run_checked([sys.executable, "-m", "agent.likelihood.verify.make_baseline",
                  case_dir, "--basis", "helicity_cascade",
                  "--n-data", str(N_DATA), "--n-mc", str(N_MC)],
                 "%s make_baseline" % case_name, env=env)
    brief_out = os.path.join(case_dir, "brief.md")
    _run_checked([sys.executable, "-m", "agent.likelihood.gen.make_brief",
                  case_dir, "--out", brief_out],
                 "%s make_brief" % case_name, env=env)
    with open(brief_out, "r", encoding="utf-8") as fh:
        brief_txt = fh.read()
    assert cfg["polarization"] in brief_txt, "%s brief 缺 polarization" % case_name
    assert "`%d`" % cfg["k_expected"] in brief_txt, "%s brief 缺展平宽度 K=%d" % (case_name, cfg["k_expected"])

    # 校验原始缓存形状与 sidecar
    for sp_name in cfg["specs"]:
        p = os.path.join(case_dir, "tensors", sp_name, "helicity_cascade", sp_name + "_spin.npy")
        arr = onp.load(p, mmap_mode="r")
        assert list(arr.shape[2:]) == cfg["raw_comp_shape"], (
            "%s %s shape=%s != %s" % (case_name, sp_name, arr.shape[2:], cfg["raw_comp_shape"]))
        assert os.path.exists(p + ".json"), "缺 sidecar %s.json" % p

    # 3) 写 likelihood.py，跑全套 AlphaPWA 门禁
    lik_path = _write_case_likelihood(case_dir, cfg)
    out_vi = _run_checked([
        sys.executable, "-m", "agent.likelihood.verify.verify_impl",
        lik_path, case_dir, "--basis", "helicity_cascade",
    ], "%s verify_impl baseline" % case_name, env=env)
    assert "38/38 checks passed, 0 failed" in out_vi and "RESULT: PASS" in out_vi, out_vi

    out_va = _run_checked([
        sys.executable, "-m", "agent.likelihood.verify.verify_impl",
        lik_path, case_dir, "--against", "agent/likelihood/reference.py",
        "--basis", "helicity_cascade",
    ], "%s verify_impl against ref" % case_name, env=env)
    assert "RESULT: PASS" in out_va, out_va

    out_vm = _run_checked([
        sys.executable, "-m", "agent.likelihood.verify.verify_math",
        "--cases-root", root_tmp, "--case", case_name,
    ], "%s verify_math" % case_name, env=env)
    assert "=> 全部通过" in out_vm, out_vm

    out_vf = _run_checked([
        sys.executable, "-m", "agent.likelihood.verify.verify_fractions",
        "--cases-root", root_tmp, "--case", case_name,
    ], "%s verify_fractions" % case_name, env=env)
    assert "=> 全部通过" in out_vf, out_vf

    out_fit = _run_checked([
        sys.executable, "-m", "agent.likelihood.fit", case_dir, "--check-only",
    ], "%s fit --check-only (--basis auto)" % case_name, env=env)
    assert "check-only: done" in out_fit, out_fit

    # 4) 对拍原生 tf-pwa@dev
    parity_txt = "SKIP (no .venv_tfpwa)"
    if has_tfpwa:
        spec = importlib.util.spec_from_file_location("os_lik_" + case_name, lik_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        data = mod.load_data(case_dir, "helicity_cascade", N_DATA, N_MC)
        with open(os.path.join(case_dir, "baselines", case_name + ".helicity_cascade.json")) as fh:
            bl = json.load(fh)
        unit_d, unit_m = [], []
        for cmeta in cfg["chains"]:
            td = data["data_" + cmeta["fam"]][:, cmeta["ch_idx"]]
            tm = data["mc_" + cmeta["fam"]][:, cmeta["ch_idx"]]
            td_c = (td[0] + 1j * td[1]) * float(data["scale_" + cmeta["fam"]][cmeta["ch_idx"]])
            tm_c = (tm[0] + 1j * tm[1]) * float(data["scale_" + cmeta["fam"]][cmeta["ch_idx"]])
            unit_d.append(td_c)
            unit_m.append(tm_c)
        dump = {"unit_d": onp.stack(unit_d), "unit_m": onp.stack(unit_m)}
        j_l = jit(mod.likelihood)
        j_g = jit(grad(mod.likelihood))
        j_id = jit(lambda a, d: mod.intensity(a, d, "data_"))
        j_im = jit(lambda a, d: mod.intensity(a, d, "mc_"))
        d_dev = jax.device_put(data)
        for tag in ("x0", "x1"):
            x = onp.asarray(bl["points"][tag]["x"], dtype=onp.float64)
            dump[tag + "_x"] = x
            dump[tag + "_Id"] = onp.asarray(j_id(x, d_dev), dtype=onp.float64)
            dump[tag + "_Im"] = onp.asarray(j_im(x, d_dev), dtype=onp.float64)
            dump[tag + "_L"] = onp.asarray(float(j_l(x, d_dev)), dtype=onp.float64)
            dump[tag + "_grad"] = onp.asarray(j_g(x, d_dev), dtype=onp.float64)

        alpha_npz = os.path.join(case_dir, "alpha_dump.npz")
        onp.savez(alpha_npz, **dump)
        out_json = os.path.join(case_dir, "tfpwa_res.json")
        payload_path = os.path.join(case_dir, "payload.json")
        with open(payload_path, "w", encoding="utf-8") as fh:
            json.dump({"case_name": case_name, "case_dir": case_dir,
                       "alpha_npz": alpha_npz, "out_json": out_json}, fh)
        _run_checked([
            TFPWA_PY, os.path.abspath(__file__), "--_tfpwa-worker", payload_path,
        ], "%s tf-pwa parity worker" % case_name, env=env)
        with open(out_json, "r", encoding="utf-8") as fh:
            res = json.load(fh)
        assert res["max_unit_rel"] < 1e-12, res
        for tag in ("x0", "x1"):
            pt = res["points"][tag]
            assert pt["rel_Id"] < 1e-12 and pt["rel_Im"] < 1e-12, (tag, pt)
            assert pt["dL"] < 1e-10 and pt["grad_vrel"] < 1e-12, (tag, pt)
        extra = ""
        if cfg["check_alt_pol"]:
            assert res["unpol_vs_trans_rel"] > 1e-2, res
            extra = "  unpol_vs_trans=%.2e" % res["unpol_vs_trans_rel"]
        parity_txt = (
            "unit=%.2e  x0(dI=%.2e,dL=%.2e,dg=%.2e)  x1(dI=%.2e,dL=%.2e,dg=%.2e)%s"
            % (res["max_unit_rel"],
               max(res["points"]["x0"]["rel_Id"], res["points"]["x0"]["rel_Im"]),
               res["points"]["x0"]["dL"], res["points"]["x0"]["grad_vrel"],
               max(res["points"]["x1"]["rel_Id"], res["points"]["x1"]["rel_Im"]),
               res["points"]["x1"]["dL"], res["points"]["x1"]["grad_vrel"],
               extra)
        )

    print("  PASS %-14s  K=%d  verify_impl=38/38  math/frac/fit=OK  tfpwa: %s"
          % (case_name, cfg["k_expected"], parity_txt))


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) == 2 and argv[0] == "--_tfpwa-worker":
        _tfpwa_parity_worker(argv[1])
        return 0
    has_tfpwa = os.path.isfile(TFPWA_PY) and os.access(TFPWA_PY, os.X_OK)
    print("verify_open_spin: tf-pwa python = %s (%s)"
          % (TFPWA_PY, "found" if has_tfpwa else "MISSING - parity skipped"))
    with tempfile.TemporaryDirectory(prefix="alphapwa_open_spin_") as tmp:
        for name in ("d0_kspipi", "lc_pkpi", "psi_ppbarpi0"):
            _verify_one(name, tmp, has_tfpwa)
    print("=> 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
