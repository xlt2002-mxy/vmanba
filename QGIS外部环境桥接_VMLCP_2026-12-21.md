# QGIS 外部环境桥接：让插件在 QGIS Python 里调用 Lcvlm 子进程（2026-12-21）

## 0. 结论

QGIS 3.44.16 自带 Python 3.12.16（有 numpy/scipy/osgeo.gdal，**没有 torch、rasterio**）。
本桥接把 VMamba 适配器里**必须用 torch 的部分**（特征构造、模型推理、概率投影回全分辨率、
b2 粗势）交给外部解释器（`D:/condaEnvs/Lcvlm/python.exe`）的子进程执行；路径搜索（原仓库
8 邻域边权表重加权 + 引导 A* + `segment_cost` 线积分）仍在 QGIS 进程内用 numpy 完成。
**QGIS 端不需要装 torch。**

QGIS offscreen 实测（真实 `real/cost.tif` 第 1 例，对话框 `_do_run()`）：

| 设备 | 总成本 | 路径长度 | 访问节点 | 对话框总耗时 | worker 内 infer_ms |
|---|---:|---:|---:|---:|---:|
| 粗势 A*（无模型，对照） | 107779.719 | 11293.006 | 78036 | 0.83 s（首次含 scipy/粗图） | — |
| VMamba 桥接 · GPU（cuda + fused_mamba_ssm） | 111059.360 | 11159.697 | 80932 | 6.21 s（冷启动） | 907.63（含 load） |
| VMamba 桥接 · CPU（reference_scan） | 111059.360 | 11159.697 | 80936 | 5.27 s（冷启动） | 44.54 |

两次成本与 2026-12-20 直接在 Lcvlm 进程内跑出的 `111059.3603` 一致；CPU/GPU 路径长度相同、
访问节点差 4（reference_scan 与融合算子概率差在 1e-3 量级，属已知近似）。

## 1. 架构与数据流

```
QGIS Python (无 torch)
  adaptive_lcp/core/solver/vmlcp_solver.py
    ├─ 写请求: cost.npy + request.json（临时目录）
    ├─ subprocess.run([Lcvlm python, vmlcp/bridge_worker.py, request.json],
    │                 env 清掉 PYTHONHOME/PYTHONEXECUTABLE/STARTUP，PYTHONPATH=home)
    │     worker: 加载 ckpt/模型 → 每个 (s,t) 推理 → prob (float32 HxW)
    │             + 粗势 hmap (float64 HxW, CoarseCache) → out.npz + response.json
    ├─ 读回 prob/hmap
    └─ 进程内：_soft_flat_tables（边权重加权）→ _guided_astar_tables（引导 A*）
               → 路径拼接 + segment_cost 线积分 → PathResult
```

- 同一次 `solve()` 的所有（入口×出口）去重后**一次子进程调用**批量算完（实测 2 个 pair 6.46 s）。
- 传输走临时文件（`cost.npy`、`out.npz`、`response.json`），避免 Windows 管道编码问题；
  临时目录用 `tempfile` 自动清理，可用 `VMLCP_BRIDGE_TMP` 指定位置。
- Windows 子进程带 `CREATE_NO_WINDOW`，不会弹黑框。
- 子进程环境**必须**去掉 `PYTHONHOME`（QGIS 设为自带 Python 目录），否则 conda Python 会加载
  QGIS 的 stdlib/site-packages；代码里已显式清除并把 `PYTHONPATH` 设为 VMLCP home。

## 2. 配置开关

| 变量 / 文件 | 作用 |
|---|---|
| `VMLCP_PYTHON` | 外部解释器路径（优先级最高） |
| `<VMLCP_HOME>/bridge_config.json` | `{"python": "D:/condaEnvs/Lcvlm/python.exe"}`，未设环境变量时使用（已创建） |
| `VMLCP_BRIDGE` | `auto`（默认：本地无 torch 才走桥接，QGIS 即走桥接；Lcvlm 内仍进程内）/ `1` 强制 / `0` 关闭 |
| `VMLCP_DEVICE` | `cuda` / `cpu` / `auto`；桥接模式下由 worker 继承并选择推理设备 |
| `VMLCP_CKPT` / `VMLCP_HOME` | 同进程内模式，默认 `runs/e0_e5_n3000_fused/E5/seed_42/best.pt` |
| `VMLCP_THREADS` | CPU 推理线程数（默认 4） |
| `VMLCP_BRIDGE_TIMEOUT` | 子进程超时秒数（默认 600） |

设备行为（worker 内）：
- GPU（`cuda`）：融合 ckpt 用 `mamba_ssm` 融合算子（`scan=fused_mamba_ssm`）；若环境无 mamba_ssm
  自动退回 `reference_scan`，并在消息的 `scan=` 中如实标注；
- CPU（`cpu`）：**即使 ckpt 标记 `use_fused=True`，也自动用 `use_fused=False` 以
  `reference_scan` 运行**（权重键完全一致，绕开 mamba_ssm 的 CUDA-only 限制）。

成功结果 `PathResult.message` 新增：
`..., backend=bridge(py=Lcvlm, device=cuda, scan=fused_mamba_ssm, sync_ms=5901.9)`
（进程内模式为 `backend=inproc(device=cuda:0)`）。QGIS 对话框“上次运行”面板在阶段行下新增
“模型后端：…”一行，便于确认实际用的是 GPU 还是 CPU、是否走了桥接。

## 3. 代码改动

- 新文件 `VM_LCP_research_v2/vmlcp/bridge_worker.py`：独立 worker，读 `request.json`，写
  `out.npz`（`prob_i`/`hmap_i`）+ `response.json`；任何异常以 `{"ok": false, "error": ...}` 返回。
- 新文件 `VM_LCP_research_v2/bridge_config.json`：指向本机 Lcvlm 解释器。
- `_external/GIS_original/adaptive_lcp/core/solver/vmlcp_solver.py`：
  `_use_bridge()`、`resolve_bridge_python()`、`_run_bridge()`；`solve()` 在桥接模式批量取
  prob/hmap 后沿用原有表重加权与引导 A*；失败路径统一返回
  `VMLCP bridge unavailable: <类型>: <信息>`。
- `adaptive_lcp/dialog.py`：结果面板显示模型后端。
- `adaptive_lcp/tests/test_vmlcp_solver.py`：新增 5 项（环境开关；桥接与进程内成本/长度/展开一致；
  CPU 设备回退 reference_scan；缺解释器明确报错；worker/ckpt 失败明确报错）。

## 4. 验证记录

- 原仓库测试（Lcvlm）：`pytest -q` **42 passed in 23.45s**；
  `test_vmlcp_solver.py` 10 passed in 19.58s。
- QGIS 3.44.16 offscreen（QGIS 自带 Python 3.12.16）：
  - 默认配置（`bridge_config.json` + GPU）：对话框选「VMamba 引导（近似）」成功，见上表；
  - `VMLCP_DEVICE=cpu`：成功，`scan=reference_scan`，见上表；
  - 日志：`runs/v3_qgis_check/qgis_bridge_gpu.log`、`qgis_bridge_cpu.log`。
- 多 pair（2 入口 × 1 出口）：一次 worker 调用 6.46 s，`pairs=2`，成本 92905.261。

## 5. 限制与后续

- **每次求解约 5–6 s 冷启动**（解释器启动 + torch 导入 + CUDA 初始化；实测 `sync_ms≈5.9 s`，
  其中 worker 内 load+infer 约 0.9 s、粗势约 35 ms、导航空搜索约 0.3–0.5 s）。交互频繁时可后续加
  常驻 worker（保持管道复用），当前未做。
- 设备选择仍是环境变量（`VMLCP_DEVICE=cpu/cuda`），对话框未加下拉框；QGIS 需在启动前设好或
  在 QGIS Python 控制台 `os.environ` 设置后再首次调用。
- 模型仍是近似求解器，精确性/速度仍以粗势 A* 为默认推荐；桥接只解决“在 QGIS 里能跑模型”。
- 真实桌面 GUI 点击交互（取点、图层渲染）仍需在 QGIS 里手动确认；本报告为 offscreen 验证。
