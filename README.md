# FasterWAM · A3 饼干夹取（裸模型能力研究）

> **代码在本仓库；权重、视频、评估证据、台账一律归档在 Hugging Face（见下）。**
> 本 README 由归档流程在每次归档后更新（最后更新：2026-12-05）。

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
（直连 huggingface.co 可用；hf-mirror 视网络情况）

严格目录约定（不可覆盖；新内容进新日期目录）：

```
/weights/<arm>/<file>.pt                 模型权重
/videos/<arm>/<date>/<zip>               评估三合一视频（左腕|前视|力）
/evals/<arm>/<date>/<SUMMARY|JSON>       评估结果
/ledgers/<date>/<*.json|md>              台账、事故记录、审计
/data/<name>/<file>.tgz                  数据集/采集产物
/archive/<date>/...                      历史批次原样镜像
/manifests/ARCHIVE_MANIFEST_<date>.json  每次归档的 sha256/字节/云端路径清单
```

归档流程（强制）：
**上传 → 云端大小/sha 校验 → 写 manifest → 更新本 README → 删除本地/pod 副本**。
本地 C 盘禁止落盘；D 盘仅作短暂中转；pod 是工作盘，不是归档。

### 已校验归档

| 批次 | 云端路径 | 内容 | 大小 | 校验 |
|---|---|---|---|---|
| 2026-12-05 | `weights/f2_15k/step_015000.pt` | F2 15k 基座权重 | 3.37 GB | ✅ (`ARCHIVE_MANIFEST_20261205`) |
| 2026-12-05 | `weights/adapters/` | l1_adapter_1000.pt、b1c_l1_light.pt | 97 MB | ✅ |
| 2026-12-05 | `videos/20261205/<arm>/` | 10 个评估视频包（p6a/p52/p52x/p52c/p6e/p7a2×2/p7x25×2/p7c） | 810 MB | ✅ |
| 2026-12-05 | `archive/20261201/A_BACKUP/` | 154 个文件（COMPOSITES zip、逐 seed composite.mp4、T5 审计、B1P 日志） | 1.4 GB | ✅ |
| 2026-12-05 | `data/second_round/`、`data/p4v/` | second_round.tgz、second_round_parts、p4v_v2.tgz | 250 MB | ✅ |
| 2026-12-05 | `ledgers/20261205/` | p_items 台账/JSON/MD（47 个） | 小 | ✅ |
| 2026-12-05 | `manifests/ARCHIVE_MANIFEST_20261205.json` | 228 件逐件 sha256/字节/云端路径 | — | ✅ |
| 2026-12-03 | `weights/b1c_l1/step_000300.pt` | 当前最佳动作专家 | 1.17 GB | ✅ LFS oid `590fa0de…` |
| 2026-12-03 | `weights/l1/l1_weights.pt` | L1 权重 | 1.17 GB | ✅ LFS oid `c77f2648…` |
| 2026-12-03 | `p_items/`、`work/` | 台账与非权重产物 | 213 + 785 文件 | ✅ |

> 2026-12-05 批次：228/228 文件逐件校验通过（本地 sha256 / 字节 == 云端），本地副本已删除。

## 3. 如何取用

```bash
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