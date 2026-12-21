# VM-LCP V2 — 数据增强与消融实验

本版在 V1 基础上新增完整离线增强、可选在线 D4、自动重算标签、数据审计、
E0–E5 消融训练和多随机种子汇总。原有 prepare/train/infer/benchmark 仍可使用。

## 快速开始
将原始 cost.tif 放在解压后的项目根目录。Python 3.10+。
```
pip install -r requirements.txt
python -m pytest -q
```

### 1. 先制作小规模实验数据
```
python -m vmlcp.ablation prepare --raster cost.tif --out data/ablation --n 1000 --patches 64 128 256 --factors 1 2 4 --data-seed 42
```
默认生成 E0–E5。每组1000个训练任务、200验证、200测试。
先生成共享真实任务，然后对相同的基础任务集合进行不同增强。
每组训练数量固定，不是将增强样本额外追加到基线上。
同一基础任务的窗口、端点、聚合倍数保持匹配；几何变换同步改变端点。
合成地图保留任务尺寸和端点索引，但不保留原地图地理意义。
所有组的验证与测试文件逐字节相同，并通过 SHA256 校验。
原图划分为不重叠象限；不代表独立地理区域，尚无空间缓冲带。
当前334像元影像的最大窗口为167像元。

### 2. 只生成完整增强组（正式训练数据）
```
python -m vmlcp.ablation prepare --raster cost.tif --out data/full --n 20000 --groups E4 --patches 64 128 256 --factors 1 2 4
python -m vmlcp.audit --data data/full/E4 --limit 100
python -m vmlcp.cli train --data data/full/E4 --out runs/full --epochs 50 --batch 4 --device cuda
```
无GPU时使用 --device cpu。先小规模测试显存、磁盘和生成时间。
20000任务并未预先生成或附带。每组另有4000验证和4000测试样本。
若仅有一张地图，样本之间仍有空间相关性。

### 3. 消融实验
```
python -m vmlcp.ablation run --data data/ablation --out runs/ablation --seeds 42 43 44 --epochs 50 --batch 4 --device cuda
```
默认训练全部六组，每组三个模型随机种子，共18次训练。
可通过 --groups E0 E4 分批运行；每次使用相同的其他参数。
输出 per_seed.csv、summary.csv（按种子均值及样本标准差）及各组模型、
训练曲线、测试指标、路径规划 benchmark.csv、run_config.json。
已完成的运行目录不允许覆盖。中断后可移走不完整的 seed 目录，
再用 --groups 和 --seeds 选择尚未完成的组合。汇总：
```
python -m vmlcp.ablation summarize --out runs/ablation
```
测试样本默认最多100个用于路径基准，全部用于模型测试指标。
可用 --limit 调整。运行时间包含推理和搜索，但不含模型加载及文件读取。
训练步数、任务数量、网络配置、训练种子、真实验证/测试集保持一致。
数据随机种子默认固定42；如需研究数据采样不确定性，应另建数据集并重复。
组间是累积混合策略，新增增强会重新分配已有比例，不能解释为单因素独立因果效应。
E4 比例为原始25%、几何25%、空间扰动25%、结构15%、合成10%；
E1–E3 对所包含类别按上述权重重新归一化，E5 全合成。

### 4. 增强规则
- D4：90/180/270度旋转和镜像，要求正方形像元、各向同性标量成本。
- 空间扰动：高斯平滑随机场乘性噪声，--strength 默认0.15，--sigma 默认8像元。
- 结构：随机障碍、高成本区域、低成本带、带缺口的障碍墙。
- 合成：多尺度随机场与随机障碍；不是真实地理影像。
- 原始 NoData 在非合成增强中保持不可通行（几何变换同步移动）。
- 每个离线样本均在增强后的原始分辨率重算双向 Dijkstra 标签，
  然后重新聚合七通道特征和标签。不可达时最多重试40次，失败显式报错。
- augmentation.jsonl 记录增强类型、参数、基础任务、尝试次数和参考成本。
  随机场由固定数据种子及任务编号重建。
- 可选 --online-geometry 用于普通 train 命令；仅训练集、仅完整聚合块，
  同步旋转翻转特征和标签，不改变成本。消融默认禁用，避免污染 E0。
- audit 默认重算全部样本，--limit 为每个划分的最大检查数。

### 5. 实际验证
augmentation_smoke/ 为上传 cost.tif 上的实际测试：
六组各20训练、4验证、4测试，CPU，1 epoch，单种子42，width=8，state=2。
六组训练和路径基准完成，168条样本记录通过重算审计（含重复共享验证测试）。
6个单元测试通过。模型 Dice 均为0，不能据此宣称增强有效或加速。
本包没有正式训练权重。GPU、超大影像磁盘外搜索仍未验证；原仓库栅格成本口径已对齐（见「与原 GitHub 项目集成」）。
原始 V1 流程及限制见下文。

---
# VM-LCP：GIS 成本栅格的 Visual Mamba 风格走廊预测与 Dijkstra

## 项目定位
可复现实验原型，不是已完成科研结论，也不是原 GitHub 仓库的直接补丁。
模型为自行实现的轻量四方向选择性状态空间扫描（SS2D）编码器与卷积解码器，
并非官方 VMamba-Tiny 或官方预训练权重。默认构造仍为纯 PyTorch `reference_scan`
（向后兼容）；2026-12-20 环境已安装 `mamba_ssm`/`triton` 并通过 GPU 一致性验证，
E0–E5 × 3 seeds 共 18 个结果已全部用融合后端（`use_fused=True`）重训并重跑 M4
（见 `GPU融合算子验证与E5重跑_2026-12-20.md`、`融合后端全量重跑_E0-E5_M4_2026-12-20.md`）。
融合算子须显式 `use_fused=True` 启用，缺依赖报错；训练与推理必须同一后端，
checkpoint 记录 `scan_backend`。

## 安装
Python 3.10+，推荐独立虚拟环境。安装适合硬件的 PyTorch 后执行：
```
pip install -r requirements.txt
python -m pytest -q
```

## 数据准备
将自己的 cost.tif 放在项目目录（压缩包不重复包含原始影像）。
输入必须是投影坐标系、无旋转、单波段非负成本栅格。
默认 NoData、负值及非有限值不可通行；零成本允许。
假设成本是每单位地图距离的通行成本；如果你的成本定义不同，必须修改边权。
上传影像：334×334、30m、EPSG:32650、NoData=-9999、有效值1–96。

```
python -m vmlcp.cli prepare --raster cost.tif --out data/pilot --n 1000 --patches 64 128 256 --factors 1 2 4
```
按四个不重叠地理象限划分，训练使用两个象限，验证与测试各一个。
在各自象限中采样窗口及起终点，窗口尺寸不超过象限尺寸。
当前影像象限仅167×167，因此请求256会自动截为167。
标签为原始窗口上双向累计成本场的5%近最优走廊，然后以最大池化投影到粗尺度。
每个 NPZ 包含原始成本、7通道输入、标签、坐标、聚合倍数、参考成本及像元间距。
七通道：平均、最小、最大、标准差、障碍比例、起点、终点。
训练区域拟合归一化尺度；验证和测试使用同一尺度。仅单张地图的空间划分，
不能证明跨区域泛化；正式实验需独立地理区域、缓冲带及多张影像。
窗口内最优不等于全图最优。正式全局任务需另行制作完整区域标签。

## 训练
```
python -m vmlcp.cli train --data data/pilot --out runs/v1 --epochs 50 --batch 4 --width 24 --state 8 --device cpu
```
有 GPU 时改为 --device cuda，先验证融合算子安装及显存。
输出 best.pt、history.csv、test_metrics.json；按验证损失选最优模型，
测试集仅在训练结束后评估。损失为加权 BCE、Dice、障碍惩罚，排除 batch 填充。
参考扫描在大尺寸输入上可能消耗大量内存，建议先使用小窗口和小 batch。
安装 mamba_ssm/triton 后可在 train 加 `--use-fused` 启用融合扫描（默认关闭）；
启用前须先通过 GPU 数值一致性检查（参考 E5/seed42 验证：微基准 max_abs 1.9e-6、
模型概率 max_abs 5.2e-4、推理 5.47→2.05 ms），且训练与推理必须使用同一后端，
best.pt 会记录 `use_fused` / `scan_backend`。

## 推理及 QGIS
起终点为原始栅格的零基行列索引（row col），不是经纬度。
以下端点在上传影像的有效区域内，且已用于冒烟测试。
```
python -m vmlcp.cli infer --raster cost.tif --checkpoint runs/v1/best.pt --out outputs/demo --start 113 22 --goal 227 58 --max-dim 128 --mode exact
```
输出 corridor_probability.tif（原始 CRS、分辨率和范围）、path.geojson（WGS84）、
result.json（成本、路径行列、耗时、回退情况等）。可在 QGIS 中直接加载。
fast：返回走廊内最优候选，无全局最优保证；走廊失败后完整 Dijkstra 回退。
exact：候选路径作为上界，以原图合法欧氏下界进行 A* 剪枝验证。
保证仅针对本项目的非负八邻域图（浮点误差除外），不是连续空间全局最优。

## 对比实验
```
python -m vmlcp.cli benchmark --data data/pilot --checkpoint runs/v1/best.pt --out runs/v1/benchmark.csv --limit 100
```
对比 Dijkstra、A*、VMamba-style fast/exact；报告端到端时间、成本差、回退、
走廊比例、推理时间。expanded_successful_searches 不含失败搜索轮次，
不能用于声称完整节点减少比例。运行时间包含失败轮次。
正式实验还应加入 U-Net、传统多分辨率、真实标签 Oracle、重复计时、峰值内存、
不同随机种子、独立区域和不同规模；本包尚未实现这些额外基线与统计。

## 与原 GitHub 项目集成
成本口径已与 https://github.com/williamsonedward88/GIS-.git 核对：
八邻域，边权=(两端成本均值)×实际距离，禁止障碍切角，零值/NoData 禁行；
原仓库 real/cost.tif 与本项目 cost.tif 相同，5 组 cases.json 的 Dijkstra/A*
总成本与展开数逐位一致（experiments/verify_original_cost_rule.py）。
任意世界坐标端点已补齐为独立兼容层：
- `vmlcp/segment_cost.py`：`segment_cost`/`line_of_sight`/`DirectionModel`（原仓库线积分口径，
  含离像元中心点的 enter/tail 直线段）；
- `vmlcp/point_search.py`：`solve_points(cost, affine, entries, exits, direction_model=None, astar=True)`
  与 `any_angle_points(...)`（任意坐标 A*/Dijkstra/any-angle）。
随机离中心线段与多点任意端点测试中，成本、展开数、路径长度与原仓库逐位一致；
该兼容层尚未接入训练标签与 `guided()` 主流程（训练/引导仍用像元中心 8 邻域）。

已同时在本地原仓库克隆（`_external/GIS_original`，分支 `vmamba-adapter`，未推送）完成两部分：

1. **粗势 A* 正式精确求解器**（`adaptive_lcp/core/solver/coarse_astar.py`，solver 名 `coarse_astar`）：
   自包含移植 b2 块松弛粗图/粗势（不依赖 `vmlcp` 与 torch，scipy 可选），在原边表上跑精确 A*；
   QGIS 模式新增「粗势 A*（精确）」，`preference="coarse"` 可选；实测 100 个 E5 测试窗口
   **11.59 ms / 展开 3234 / 2.14× / gap 0**，5 个真实全图 **223.44 ms / 展开 58005 / 1.62× / gap 0**；
   原仓库测试 37 passed（新增 16 项）。详见 `粗势A星正式求解器与同引擎基线_2026-12-21.md`。
   QGIS 3.44.16 实测（本机，offscreen）：插件已通过目录联接装入用户配置插件目录并可被识别；
   QGIS Python 3.12 下 Dijkstra 326.8 ms、粗势 A* 193.2 ms（1.69×，gap 0，5/5），
   模式选择「粗势 A*（精确）」全流程通过。VMamba 模式在 QGIS Python 中缺 torch/rasterio，
   已改为**外部解释器桥接**：`vmlcp/bridge_worker.py` 在 Lcvlm 子进程里算概率与粗势（GPU 6.21 s /
   CPU 5.27 s 冷启动，成本与进程内一致），QGIS 端不装 torch；配置见 `bridge_config.json` 与
   `QGIS外部环境桥接_VMLCP_2026-12-21.md`。
2. **可选 VMamba 适配器**（`vmlcp_solver.py`，solver 名 `vmamba`）：复用 8 邻域边权表按模型概率重加权
   并配 b2 粗势；100 窗口 gap 均 0.968%/max 9.753%、1.50×，全图 gap 均 3.68%/max 10.87%、1.60×。
   同引擎下被无模型粗势 A* 全面压制（更慢且近似），因此定位为接口可行性验证与探索性对照，
   不声称优于无模型基线；详见 `接入原GIS仓库_VMLCP适配器_2026-12-20.md`。

3. **cost2 实跑与尺度扫描**（2026-12-21）：2004×2004 的 `D:/pku/gis/cost2.tif` 上粗势 A*
   热态 10.23 s（2.20×，gap 0），VMamba 桥接 GPU 17.58 s（gap 0.85%，1.30×）；
   501²–4008² 尺度扫描（0.25M–16M 像元，面积 64×）**未出现模型反超**：VMamba/粗势 A* 热态
   耗时比 0.97–1.02，VMamba gap 0.12%–1.95%，粗势 A* 全尺度精确。详见
   `尺度扫描_模型引导vs粗势A星_2026-12-21.md`。（该轮测于旧上限 400 MB 之下，4008² 需临时放宽；
   新默认上限与 4008² 开箱结果见第 5 条。）

4. **带证书的模型引导**（2026-12-21，`certified_guided.py`，solver 名 `certified_guided`）：
   phase 1 模型引导给出可行上界 UB，phase 2 在原成本边表上跑精确 A*（admissible 粗势）并剪掉
   `f > UB/(1+ε)`，给出 `(UB, LB)` 证书（`(UB−LB)/LB ≤ ε`，ε=0 即精确）；`mode="tie_break"`
   只让模型概率参与等 f 排序（结果精确）。实测证书 530/530 条成立（`LB ≤ C* ≤ UB`、
   `gap ≤ cert_gap ≤ ε`），但**不比无模型粗势 A* 快**：100 窗口 0.88–0.93×、真实 5 图
   0.83–0.87×、cost2 1.19–1.34×，而粗势 A* 2.20×/1.69×/2.35×、加权粗势 ε=2%
   2.26×/1.68×/2.32×；tie-break 几乎不改变展开（16/100 窗口少 1–2 个节点，平均 −0.05%）。
   详见 `带证书的模型引导_2026-12-21.md`。

5. **大图支持**（2026-12-21）：`astar.max_table_bytes()` 默认 1 GiB（`LCP_MAX_TABLE_MB` 覆盖），
   4008²（980.5 MiB）与 4096²（1024 MiB）边表开箱可用；粗势 A* 与引导搜索改为扁平数组
   （`g/parent/done`），4008² 省下数 GB 内存、热态 82.71→69.17 s（约 16%）；`auto_block_size`
   按粗节点预算（默认 800 万，`LCP_COARSE_MAX_NODES` 覆盖）在 b2→b4→b8 中取最细块，4008² 仍用 b2
   （块扫描：b2 冷 72.3 s/热 65.9 s 优于 b4 75.8/72.9、b8 72.8/70.7，全部精确）。
   4008t 默认开箱：粗势 A* 冷 75.60 s / 热 69.17 s（2.04×，gap 0），VMamba 热 70.28 s（gap 1.27%）；
   5120² 边表 1600 MiB，需 `LCP_MAX_TABLE_MB=2048`：粗势 A* 冷 138.77 s / 热 126.89 s（精确），
   VMamba 热 134.32 s（gap 0.54%）。详见 `大图支持_边表上限与自适应粗势_2026-12-21.md`。

路线 B 同引擎基线脚本：`adaptive_lcp/scripts/benchmark_solvers.py`（对比 Dijkstra / A* /
粗势 A* / 加权 A* / 加权粗势 `coarse_w_*` / VMamba / `certified_*` / `tie_break`，
输出逐例 CSV 与 summary JSON；支持 `--entries/--exits` 单对任意栅格），并新增
`WeightedAStarSolver`（有界加权 A*）与 `CoarseAStarSolver(weight=1+ε)` 作无模型有界基线。
搜索/标签/验证已共享同一边成本（search.neighbors/graph）；有向图反向标签使用转置图。
若方向性成本可能低于当前单位成本下界，应重新证明启发式合法性或使用零启发式。
不要把模型概率写回原始成本。

## 大影像限制
prepare 使用 Rasterio Window 读取训练窗口，但拟合归一化尺度时仍读取训练象限。
infer 使用整数倍统计聚合，保持宽高比，粗尺度预测投影回原始分辨率。
当前推理仍完整读取原始成本、构建全尺寸概率与掩码；搜索状态使用字典及堆。
并未实现真正的磁盘外搜索或跨块缓存，不建议直接运行20000×20000影像。
后续需分块统计金字塔、按需读取原始块、统一跨块搜索状态与磁盘缓存。
大图加速、GPU显存和模型泛化均未验证。

## 实测记录
smoke_results/ 中为上传 cost.tif 上 8 个训练、1 个验证、1 个测试样本，
CPU、1 epoch、width=8、state=2 的流程测试。不是训练好的科研模型。
Dice 为0，说明该极小训练尚未学会走廊；不能据此宣称加速或预测有效。
三个单元测试通过；数据制作、训练、测试、基准、整图精确推理成功。
不附带冒烟权重，避免误作正式模型。
