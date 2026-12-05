# FasterWAM · A3 饼干夹取（裸模型能力研究）

> **代码在本仓库；权重、视频、评估证据、台账一律归档在 Hugging Face（见下）。**
> 本 README 由归档脚本在每次归档后自动更新（最后更新：2026-12-05）。

---

## 1. 当前状态

| 项 | 内容 |
|---|---|
| 当前阶段 | **P7：2×5 任务理解与完整任务**（P8-MT 2×4/2×6 数据准备中；P9 2×10、P10 统一指令模型待后） |
| 最佳裸模型 | `b1c_l1` = L1 + action-only 300 步（sha256 前缀 `590fa0de`） |
| L1 权重 | `l1_weights.pt`（sha256 前缀 `c77f2648`） |
| 评估协议 | 官方冻结 600 步 / 10 seeds（7500–7509）；诊断模式可加 5-bit 观测量化（逐位可复现） |
| 主判据 | **in-box**（饼干落在盒内）；strict 为重要参考；full-task 率单列 |
| 重要限制 | 同权重多次抽样存在整集 0 与 5 的翻转；任何结论需 ≥2 次独立 10-seed |

## 2. 云端归档（Hugging Face，唯一归档位置）

**数据集仓库**：`wsadwsad6779/fasterwam-a3-cookie-artifacts-public`
（`HF_ENDPOINT=https://hf-mirror.com`，直连 huggingface.co 会超时）

严格目录约定（不可覆盖；新内容进新日期目录）：

```
/weights/<arm>/<file>.pt                 模型权重（单文件 ≤5GB）
/videos/<arm>/<date>/<zip>               评估三合一视频（左腕|前视|力）
/evals/<arm>/<date>/<SUMMARY|JSON>       评估结果、逐 seed 指标
/ledgers/<date>/<*.json|md>              台账、事故记录、审计
/data/<name>/<file>.tgz                  数据集/采集产物
/manifests/ARCHIVE_MANIFEST_<date>.json  每次归档的 sha256/字节/云端路径清单
```

归档流程（强制）：
**上传 → 云端 sha256 校验 → 写 manifest → 更新本 README → 删除本地/pod 副本**。
本地 C 盘禁止落盘；D 盘仅作短暂中转；pod 是工作盘，不是归档。

### 已校验的归档

| 内容 | 云端路径 | 大小 | 校验 |
|---|---|---|---|
| b1c_l1 动作专家 | `weights/b1c_l1/step_000300.pt` | 1,167,498,053 B | LFS oid `590fa0de…`（已验证） |
| L1 权重 | `weights/l1/ l1_weights.pt` | 1,168,574,433 B | LFS oid `c77f2648…`（已验证） |
| p_items 台账 | `p_items/…` | 213 文件 | 已上传 |
| work 非权重产物 | `work/…` | 785 文件 | 已上传 |

### 待归档（首批迁移中）

| 内容 | 本地/pod 位置 | 大小 |
|---|---|---|
| 评估视频包（P6A/P52/P52X/P6E/P7A2/P7C） | `D:\fwv1_artifacts\videos\*.tgz|zip` | ~810 MB |
| F2 15k 基座权重 | pod `/workspace/fwv1/train_runs/t7_21k_v3run/step_015000.pt` | 3.36 GB |
| second_round 数据 | `D:\fwv1_artifacts\pull_20261203\second_round.tgz` | 175 MB |

## 3. 如何取用

```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download --repo-type dataset \
  wsadwsad6779/fasterwam-a3-cookie-artifacts-public \
  --include "weights/b1c_l1/*" --local-dir ./fw_artifacts
```

校验：以 `manifests/ARCHIVE_MANIFEST_<date>.json` 中的 sha256 为准。

## 4. 目录职责

- **GitHub（本仓库）**：代码、配置、文档、README 索引。
- **Hugging Face**：权重、视频、评估 JSON、台账、数据包——所有需要长期保存的产物。
- **本地 / pod**：只放"当前正在用"的工作副本，用完即迁走。

## 5. 研究路线（简）

P7 2×5 基础 → P8-MT 2×4/2×6 → P9 加入 2×10 → P10 统一指令条件化
（One Model, Multiple Instructions, Multiple Task Scales）

---
*本文件为归档索引；详细实验记录见 HF `ledgers/` 与仓库 `docs/`。*