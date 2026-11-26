# 链 `ex6_phi4pi_rr` —— psi2s → phi + f2 ; phi → Kp + Km ; f2 → sigA + sigB ; sigA → Pip + Pim ; sigB → Pip2 + Pim2

> **本文件是生成物**，不要直接编辑。
> 事实部分由 [`gen_chain_docs.py`](gen_chain_docs.py) 从 [`analyses/tensor_examples/specs/ex6_phi4pi_rr.toml`](../specs/ex6_phi4pi_rr.toml) 自动导出；
> 叙述部分来自 [`notes/ex6_phi4pi_rr.notes.md`](notes/ex6_phi4pi_rr.notes.md)。
> 改完重跑：`python analyses/tensor_examples/chains/gen_chain_docs.py`

---

## 1. 拓扑（自动导出）

```text
psi2s  J=1  P=-1
├── phi        J=1  P=-1  → Kp + Km
│  ├── Kp         J=0  P=-1   （末态）
│  ├── Km         J=0  P=-1   （末态）
├── f2         J=2  P=+1  → sigA + sigB
│  ├── sigA       J=1  P=-1  → Pip + Pim
│  │  ├── Pip        J=0  P=-1   （末态）
│  │  ├── Pim        J=0  P=-1   （末态）
│  ├── sigB       J=1  P=-1  → Pip2 + Pim2
│  │  ├── Pip2       J=0  P=-1   （末态）
│  │  ├── Pim2       J=0  P=-1   （末态）
```

**深度 = 3**（最长路径上的边数）。

## 2. 粒子表（自动导出）

| 粒子 | $J$ | 宇称 | 质量 | 角色 | 允许的 $l$ |
|---|---|---|---|---|---|
| `psi2s` | 1 | -1 | 3.686 | 顶层 | 0, 2, 4 |
| `phi` | 1 | -1 | 1.01946 | 节点 | 1 |
| `Kp` | 0 | -1 | 0.493677 | 末态 | - |
| `Km` | 0 | -1 | 0.493677 | 末态 | - |
| `f2` | 2 | 1 | 1.9 | 节点 | 0, 2, 4 |
| `sigA` | 1 | -1 | 0.775 | 节点 | 1 |
| `Pip` | 0 | -1 | 0.13957 | 末态 | - |
| `Pim` | 0 | -1 | 0.13957 | 末态 | - |
| `sigB` | 1 | -1 | 0.775 | 节点 | 1 |
| `Pip2` | 0 | -1 | 0.13957 | 末态 | - |
| `Pim2` | 0 | -1 | 0.13957 | 末态 | - |

## 3. 道表与逐节点 $(l,s)$（自动导出）

道表来源：**显式 `[[channel]]`**（14 条）。

| 道 | 顶层 $(l,s)$ | `phi` | `f2` | `sigA` | `sigB` |
|---|---|---|---|---|---|
| `u_phif2_rr_01` | (0,1) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif2_rr_01_b` | (0,1) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif2_rr_21` | (2,1) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif2_rr_21_b` | (2,1) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif2_rr_22` | (2,2) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif2_rr_22_b` | (2,2) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif2_rr_23` | (2,3) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif2_rr_23_b` | (2,3) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif2_rr_43` | (4,3) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif2_rr_43_b` | (4,3) | (1,0) | (0,2) | (1,0) | (1,0) |
| `u_phif0_rr_01` | (0,1) | (1,0) | - | (1,0) | (1,0) |
| `u_phif0_rr_01_b` | (0,1) | (1,0) | - | (1,0) | (1,0) |
| `u_phif0_rr_21` | (2,1) | (1,0) | - | (1,0) | (1,0) |
| `u_phif0_rr_21_b` | (2,1) | (1,0) | - | (1,0) | (1,0) |

## 4. 计数律（自动导出）

| 节点 | 允许的 $(l,s)$ | $N$ |
|---|---|---|
| `psi2s` | (0,1)  (2,1)  (2,2)  (2,3)  (4,3) | 5 |
| `phi` | (1,0) | 1 |
| `f2` | (0,2)  (2,0)  (2,1)  (2,2)  (4,2) | 5 |
| `sigA` | (1,0) | 1 |
| `sigB` | (1,0) | 1 |
| **合计** | | **25** |

⚠️ 非顶层节点 `f2` **有多个** $(l,s)$ ⇒ omega 的信息容量**不够**（它的 cache 里非顶层节点只有标量 $K_i$）。

## 5. 表象与 `emit` 可行性（自动导出）

| 表象 | kernel | 需要手写道 | 实测 `emit` | 说明 |
|---|---|---|---|---|
| `helicity_cascade` | `helicity_cascade` | 否 | ✅ | 1 个脚本 |
| `cartesian` | `covariant` | 是 | ✅ | 1 个脚本 |
| `helicity` | `helicity` | 是 | ✅ | 1 个脚本 |

（`emit` 一列是**实测**结果 —— 逐表象单独调 `emitter.emit`，不是靠文件存在推断。）

手写道（`agent/tensor/chains/ex6_phi4pi/`，48 条）：`u_phif0_rr_01`, `u_phif0_rr_01_b`, `u_phif0_rr_21`, `u_phif0_rr_21_b`, `u_phif0_ss_01`, `u_phif0_ss_01_b`, `u_phif0_ss_21`, `u_phif0_ss_21_b`, `u_phif2_f2s_01_f34`, `u_phif2_f2s_01_f36`, `u_phif2_f2s_01_f45`, `u_phif2_f2s_01_f56`, `u_phif2_f2s_21_f34`, `u_phif2_f2s_21_f36`, `u_phif2_f2s_21_f45`, `u_phif2_f2s_21_f56`, `u_phif2_f2s_22_f34`, `u_phif2_f2s_22_f36`, `u_phif2_f2s_22_f45`, `u_phif2_f2s_22_f56`, `u_phif2_f2s_23_f34`, `u_phif2_f2s_23_f36`, `u_phif2_f2s_23_f45`, `u_phif2_f2s_23_f56`, `u_phif2_f2s_43_f34`, `u_phif2_f2s_43_f36`, `u_phif2_f2s_43_f45`, `u_phif2_f2s_43_f56`, `u_phif2_rr_01`, `u_phif2_rr_01_b`, `u_phif2_rr_21`, `u_phif2_rr_21_b`, `u_phif2_rr_22`, `u_phif2_rr_22_b`, `u_phif2_rr_23`, `u_phif2_rr_23_b`, `u_phif2_rr_43`, `u_phif2_rr_43_b`, `u_phif2_ss_01`, `u_phif2_ss_01_b`, `u_phif2_ss_21`, `u_phif2_ss_21_b`, `u_phif2_ss_22`, `u_phif2_ss_22_b`, `u_phif2_ss_23`, `u_phif2_ss_23_b`, `u_phif2_ss_43`, `u_phif2_ss_43_b`

深度 = 3 ⇒ omega **不可用**（`spec.py` 的分级检查会直接报错，不是静默出错）。

---

## 6. 叙述：做了什么、还有什么问题（手工）

### 这条链是什么

例 6 的 **ρρ** 子分支（$f_J\to\rho\rho$）。这是拆分后的三份 spec 之一。

例 6 原本写成一份 spec，2026-10-21 拆成三份，因为 **A1 是逐道判据**，
拆分时三条子分支状态不同。2026-10-31 起三份都过 A1。

| 项 | 值 |
|---|---|
| spec | `analyses/tensor_examples/specs/ex6_phi4pi_rr.toml` |
| 道数 | 14 |
| A1 | ✅ $f_0$ 4 条 5.9e-15；$f_2$ 10 条 ≤ 9.0e-15 |

### 推导、修正与记账

全部写在**共用的那份**笔记里：
[`ex6_phi4pi.notes.md`](notes/ex6_phi4pi.notes.md)。三条子分支共用同一套拓扑
（$\psi\to\phi f_J$、$f_J\to$ 四个 $\pi$、$\phi\to K^+K^-$），放在一起讲。

那份笔记里有：为什么 $\sigma\sigma$ 精确、$f_0\to\rho\rho$ 为什么必须夹 $\tilde g(p_{f_0})$、
$f_2$ 道 2026-10-31 以前为什么失配（缩并 $P^{(2)}$ 前没升指标；f2s 的级联参照抄成了 ρρ）
以及怎么修的。

### 三份 spec 的状态对照

| spec | 子分支 | 道数 | A1 |
|---|---|---|---|
| `ex6_phi4pi_ss` | $f_J\to\sigma\sigma$ | 14 | ✅ 7.0e-15 |
| `ex6_phi4pi_rr` | $f_J\to\rho\rho$ | 14 | ✅ $f_0$ 5.9e-15；$f_2$ ≤ 9.0e-15 |
| `ex6_phi4pi_f2s` | $f_2\to f_2(1270)\sigma$ | 20 | ✅ 8.7e-15 |

### 公式核对

所有公式均已与 Zou & Bugg 协变张量形式核对一致（细节见共用笔记 [`ex6_phi4pi.notes.md`](notes/ex6_phi4pi.notes.md)）。
