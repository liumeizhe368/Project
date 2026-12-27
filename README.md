# Project · 基于视频的帧质量筛选与三维重建

[![CI](https://github.com/liumeizhe368/Project/actions/workflows/ci.yml/badge.svg)](https://github.com/liumeizhe368/Project/actions/workflows/ci.yml)

> 课程项目仓库：**从一段手持视频出发，抽帧 → 帧质量筛选 → 相机标定 → 稀疏 SfM → 稠密 MVS → 网格化**，
> 全流程脚本、输入数据与可复现三维重建产物均已包含在本仓库及 Release 中。

### 效果预览

| 稀疏点云与相机轨迹（COLMAP SfM，247 张奇数帧 / 151,081 点） | 稠密网格模型（MeshLab，390,205 顶点 / 750,108 面片） |
|---|---|
| ![COLMAP 稀疏点云与相机轨迹](docs/screenshots/fig3_sparse_pointcloud_cameras.png) | ![MeshLab 最终稠密网格](docs/screenshots/fig4_dense_mesh_meshlab.png) |

---

## 0. 一句话结论（先看这里）

| 项目 | 值 |
|---|---|
| 输入素材 | 手持拍摄视频 → `ffmpeg` 10 fps 抽帧 |
| 抽帧输出 | **493 帧**（`0001.jpg`–`0493.jpg`，10 fps），见 Release `frames_all_493.zip`；抽帧脚本 `extract_frames.py` |
| 重建输入帧 | **247 张奇数帧**（`0001.jpg`、`0003.jpg`、…、`0493.jpg`，已打包在仓库 `images_247.zip`）：四指标质检标记保留 244 + 待复核 1 + 低清晰度 2，**全部 247 张奇数帧均进入三维重建** |
| 稀疏重建（`workspace/sparse/0`） | 注册 **247 张**、**151,081** 稀疏点、平均重投影误差 1.23 px（COLMAP 3.11.1 + CUDA） |
| 稠密点云（`fused.ply`） | **4,190,662** 点（PatchMatch Stereo ≈ 30.16 min @ RTX 4060） |
| 网格（`dense_mesh.obj`） | **390,205** 顶点 / **750,108** 面片（Screened Poisson, Octree=10）；另附简化版 26,496 顶点 / 49,113 面片 |

---

## 1. 仓库内容

### 1.1 文件清单

| 文件 | 作用 |
|---|---|
| `extract_frames.py` | **抽帧**：视频 → 逐帧 JPG（10 fps，`ffmpeg`） |
| `quality_filter.py` | **帧质量筛选**：清晰度（Laplacian 方差）/ 亮度 / 对比度 / ORB 特征数四指标 + 隔帧采样（`--step 2`）+ 人工复核区间 → 输出 `outputs/quality_report.csv`（支持 `--copy --keep-all` 保留全部 247 张奇数帧） |
| `P1_camera_calibration.py` | **相机标定**：张正友棋盘格 + 分辨率一致性校验 + 迭代剔除坏样本 + 跨分辨率缩放（`--scale-mode stretch/crop`）→ `outputs/camera_intrinsics.json`（含 COLMAP `FULL_OPENCV` 12 参数） |
| `P3_sparse_reconstruction.py` | **稀疏重建**：自动读取 `outputs/camera_intrinsics.json` → COLMAP 特征提取 → 穷举匹配 → 增量式 SfM → `workspace/sparse/0` |
| `P3_dense_reconstruction.py` | **稠密重建**：Undistort → PatchMatch Stereo → Stereo Fusion → `workspace/dense_mvs/fused.ply` |
| `P3_mesh.py` | **网格化**：法线估计 → Screened Poisson → 删除小连通域 → `dense_mesh.obj/.ply`（支持 `--simplify-faces` 导出简化版） |
| `run_all.py` | **全流程调度**：一键串联 1–6 阶段（支持 `--from` / `--to` / `--dry` / `--check` / `--step 2 --keep-all`） |
| `requirements.txt` | **Python 依赖清单**：`opencv-python` / `numpy` / `pymeshlab` 及外部工具说明 |
| `docs/screenshots/` | **重建效果预览图**：稀疏点云与相机轨迹、MeshLab 最终稠密网格（已内嵌到本页顶部） |
| `.github/workflows/ci.yml` | **GitHub Actions CI**：自动语法检查、两个 `--selftest`、`run_all.py --dry` 与 12 参数校验 |
| `images_247.zip` | **247 张奇数编号原始帧**（`0001.jpg`–`0493.jpg` 奇数帧，1920×1080，实际进入三维重建的全部图像） |
| `picture.zip` | 14 张棋盘格标定图（1706×1280） |
| `VIDEO.zip` | 2 段同源视频（压缩版，约 5.5 MB）：`43d4864e….mp4`（26.63 s / 1280×720）+ `560a47e1….mp4`（23.00 s / 960×540） |
| `outputs/` | **实测中间结果**：`camera_intrinsics.json`、`quality_report.csv`（247 张奇数帧质检明细） |
| `LICENSE` | MIT 开源许可证 |
| `README.md` | 项目说明与复现指南 |

### 1.2 目录约定（脚本默认路径）

所有脚本的默认路径均相对于**脚本自身所在的目录**（跨平台，无硬编码绝对路径）：

```
Project/
├─ extract_frames.py          # 1. 视频抽帧
├─ quality_filter.py          # 2. 帧质量评估与奇数帧采样
├─ P1_camera_calibration.py   # 3. 张正友棋盘格相机标定
├─ P3_sparse_reconstruction.py# 4. COLMAP 稀疏 SfM
├─ P3_dense_reconstruction.py # 5. COLMAP 稠密 MVS
├─ P3_mesh.py                 # 6. Screened Poisson 网格化
├─ run_all.py                 # 全流程一键串联调度
├─ requirements.txt           # Python 依赖清单
├─ LICENSE                    # MIT 许可证
├─ images_247.zip / picture.zip / VIDEO.zip
├─ docs/screenshots/          # 重建效果截图
├─ outputs/                   # 标定与质检输出：camera_intrinsics.json / quality_report.csv
├─ data/                      # ← 运行时数据目录（可用环境变量覆盖，见 §3.1）
│  ├─ video/                  #   原始视频（VIDEO.zip 解压至此）
│  ├─ frames_490/             #   全量抽帧输出（frames_all_493.zip 解压至此）
│  ├─ frames_clean/           #   进入重建的 247 张奇数帧（直接解压 images_247.zip 至此，或由 quality_filter.py 生成）
│  └─ calib/                  #   棋盘格标定图（picture.zip 解压至此）
└─ workspace/                 # ← COLMAP 运行工作区
   ├─ database.db
   ├─ sparse/0/               #   cameras.bin / images.bin / points3D.bin
   └─ dense_mvs/
      ├─ fused.ply
      ├─ dense_mesh.obj / .ply
      └─ dense_mesh_simplified.obj
```

### 1.3 执行顺序

```
extract_frames.py  →  quality_filter.py (--step 2 --copy --keep-all)  →  P1_camera_calibration.py
                                                                           ↓（自动读取 outputs/camera_intrinsics.json 的 12 参数）
                      P3_sparse_reconstruction.py  →  P3_dense_reconstruction.py  →  P3_mesh.py
```

---

## 2. 环境依赖

| 组件 | 版本要求 | 说明 |
|---|---|---|
| Python | 3.9+（本机用 3.11.16） | 脚本仅用标准库 + cv2 + numpy |
| opencv-python | ≥ 4.12（本机 5.0.0） | P1 标定、`quality_filter.py` 四指标 |
| numpy | ≥ 2.0（本机 2.4.6） | P1 标定与数值计算 |
| **COLMAP** | **3.11.1（with CUDA）** | 稀疏 + 稠密重建；Windows 默认探测 `D:/COLMAP/bin/colmap.exe` 或 `PATH` |
| GPU | 支持 CUDA 的 NVIDIA 卡 | 本机 RTX 4060 Laptop 8 GB；PatchMatch Stereo 约 30 min |
| `pymeshlab` | ≥ 2023（本机 dip 环境） | 仅 `P3_mesh.py` 需要 |
| `ffmpeg` | 任意较新版本 | 仅 `extract_frames.py` 需要；`winget install Gyan.FFmpeg` |

一键安装（Python 侧）：

```bash
pip install -r requirements.txt
# 或直接安装：
# pip install opencv-python numpy pymeshlab
```

COLMAP 3.11.1 with CUDA：从 <https://github.com/colmap/colmap/releases> 下载解压，
确认 `colmap feature_extractor -h` 能打印 `COLMAP 3.11.1 -- Structure-from-Motion and Multi-View Stereo`；
没有 CUDA 也能通过 `--cpu` / `--gpu-index -2` 运行，但速度会明显下降。

> **实测环境**：Windows 11 + RTX 4060 Laptop + COLMAP 3.11.1 (commit 682ea9a, with CUDA) + Python 3.11.16 + cv2 5.0.0 + numpy 2.4.6。Python 3.9.6（cv2 4.12.0 / numpy 2.0.2）亦实测兼容。

---

## 3. 快速开始（247 张奇数帧全流程）

```bash
# 0) 准备数据（任选一种方式准备 247 张奇数帧）：
#    方式 A（最快）：直接将仓库内的 images_247.zip 解压到 data/frames_clean/，picture.zip 解压到 data/calib/
#    方式 B（从 493 帧采样）：将 Release 的 frames_all_493.zip 解压到 data/frames_490/，用第 2 步抽全部 247 张奇数帧

# 0.5) 一键调度脚本（可预览或顺序运行全部阶段）：
python run_all.py --dry
python run_all.py --from quality --step 2 --copy --keep-all --simplify-faces 50000

# 1) 抽帧（10 fps，从 data/video/ 抽帧到 data/frames_490/）
python extract_frames.py
python extract_frames.py --dry                        # 只打印 ffmpeg 命令

# 2) 帧质量评估与 247 张奇数帧准备
#    若已将 493 帧放在 data/frames_490/：取奇数编号 247 帧评估并全部复制到 data/frames_clean/
python quality_filter.py --step 2 --copy --keep-all
#    若已直接将 images_247.zip 解压到 data/frames_clean/：直接对该目录生成 247 行质检 CSV
python quality_filter.py --img-dir data/frames_clean
python quality_filter.py --selftest                   # 合成帧自测（无需真实数据）

# 3) 相机标定（P3_sparse_reconstruction.py 会自动读取生成的 outputs/camera_intrinsics.json）
python P1_camera_calibration.py                       # 读 data/calib → outputs/camera_intrinsics.json
python P1_camera_calibration.py --scale-mode crop     # 4:3→16:9 等比中心裁切缩放（可选）
python P1_camera_calibration.py --selftest            # 合成棋盘格自测

# 4) 稀疏重建（COLMAP，输入 data/frames_clean 下的 247 张奇数帧）
python P3_sparse_reconstruction.py --dry              # 预览将执行的 COLMAP 命令
python P3_sparse_reconstruction.py --check            # 检查 colmap / 247 张图像 / 内参 / CUDA
python P3_sparse_reconstruction.py --overwrite        # 正式运行 → workspace/sparse/0

# 5) 稠密重建（GPU，约 30 min）
python P3_dense_reconstruction.py --dry
python P3_dense_reconstruction.py                     # → workspace/dense_mvs/fused.ply

# 6) 网格化（pymeshlab）
python P3_mesh.py --dry
python P3_mesh.py --simplify-faces 50000              # → dense_mesh.obj / .ply 及 dense_mesh_simplified.obj
```

### 3.1 路径覆盖方式（三种任选）

| 方式 | 示例 |
|---|---|
| ① 默认相对路径 | 把数据放进脚本旁边的 `data/`，无需改任何参数 |
| ② 环境变量 | `FRAMES_DIR`、`WORKSPACE`、`CALIB_DIR`、`CALIB_OUT`、`QUALITY_CSV`、`CLEAN_DIR`、`MESH_DIR`、`FUSED_PLY`、`COLMAP_EXE` |
| ③ 命令行参数 | `P1_camera_calibration.py --img-dir … --out …`；各脚本均支持 `--dry` / `--check` / `--selftest` |

示例（不改源码切换目录）：

```bash
# bash / Git Bash
FRAMES_DIR=/path/to/frames_clean WORKSPACE=/path/to/workspace python P3_sparse_reconstruction.py

# PowerShell
$env:FRAMES_DIR="D:\work\frames_clean"; $env:WORKSPACE="D:\work\workspace"; python P3_sparse_reconstruction.py

# 指定 colmap 可执行文件位置
COLMAP_EXE="D:/COLMAP/bin/colmap.exe" python P3_sparse_reconstruction.py --dry
```

---

## 4. 数据与产物下载

### 4.1 已在仓库内的数据与结果

| 文件 | 说明 |
|---|---|
| `images_247.zip` | **247 张奇数帧**（`0001.jpg`、`0003.jpg`、…、`0493.jpg`，1920×1080，实际进入三维重建的全部图像） |
| `picture.zip` | 14 张棋盘格标定图（1706×1280） |
| `VIDEO.zip` | 2 段同源视频（5.46 MB）：首帧分别对齐 `0001.jpg`（MAE 3.0）与 `0270.jpg`（MAE 5.0） |
| `outputs/camera_intrinsics.json` | 相机标定结果 JSON（含 COLMAP `FULL_OPENCV` 12 参数） |
| `outputs/quality_report.csv` | 247 张奇数帧的四指标质检明细（247 行） |

### 4.2 Release `v1.0` 中的大体积重建产物

稀疏模型、稠密点云、网格与全量 493 帧原图已发布在 **Release v1.0**：<https://github.com/liumeizhe368/Project/releases/tag/v1.0>（下表 6 个资产均已上传齐全）

| 资产 | 内容 | 体积 |
|---|---|---|
| `sparse_0.zip` | `sparse/0/`：`cameras.bin` / `images.bin` / `points3D.bin`（实测注册 247 张奇数帧、151,081 点、平均重投影 1.23 px）。注：该包为 `image_undistorter` 后的去畸变稀疏模型，`cameras.bin` 为 247 个逐图 `PINHOLE` 相机 | 46.7 MB |
| `fused.ply` | 稠密点云，实测 4,190,662 点（COLMAP PatchMatch Stereo + Stereo Fusion） | 107.9 MB |
| `dense_mesh.zip` | `dense_mesh.obj`（390,205 顶点 / 750,108 面片，Screened Poisson Octree=10）+ `dense_mesh_view.ply`（同网格，MeshLab 查看用）+ `dense_mesh_geo.ply` | 28.6 MB |
| `dense_mesh_simplified.obj` | QEM 简化版网格 OBJ：**26,496 顶点 / 49,113 面片** | 2.2 MB |
| `screenshots.zip` | `fig3_sparse_pointcloud_cameras.png`（COLMAP 稀疏点云与相机轨迹）+ `fig4_dense_mesh_meshlab.png`（MeshLab 最终稠密网格，390,205 顶点 / 750,108 面片） | 0.7 MB |
| `frames_all_493.zip` | 10 fps 全量抽帧结果 `frames_all/`：`0001.jpg`–`0493.jpg` 共 493 张 1920×1080 帧（按奇数编号取帧即为 `images_247.zip` 的 247 张） | 33.2 MB |

下载后按 §1.2 目录结构放入即可直接查看或继续下游步骤：

```
sparse_0.zip       →  workspace/sparse/0/
fused.ply          →  workspace/dense_mvs/fused.ply
dense_mesh.zip     →  workspace/dense_mvs/
screenshots.zip    →  docs/screenshots/
frames_all_493.zip →  data/frames_490/
```

---

## 5. 各脚本说明

### 5.1 `extract_frames.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--video` | `data/video/*.mp4` | 只处理指定单个视频（默认扫描 `data/video/` 下全部视频） |
| `--out` | `data/frames_490` | 输出目录（多视频时自动按文件名分子目录，避免互相覆盖） |
| `--fps` | `10` | 抽帧帧率 |
| `--start` / `--duration` | 无 | 截取片段，如 `--start 00:00:05 --duration 30` |
| `--scale` | 无 | 可选分辨率缩放，如 `1920:1080` |
| `--dry` | — | 只打印 `ffmpeg` 命令，不实际执行 |
| `--list` | — | 只列出待处理的视频文件 |

实际调用的 `ffmpeg` 命令示例：

```bash
ffmpeg -y -hide_banner -loglevel error -i data/video/input.mp4 \
       -vf fps=10 -q:v 2 data/frames_490/%04d.jpg
```

> 全量抽帧结果为 **493 帧**（Release `frames_all_493.zip`，`0001.jpg`–`0493.jpg` 连续）。
> 仓库内的 `VIDEO.zip` 包含 2 段同源视频（26.63 s 1280×720 + 23.00 s 960×540，首帧分别与 `0001.jpg`、`0270.jpg` 对齐，MAE 分别为 3.0 与 5.0）；由于 `VIDEO.zip` 为压缩传输版，如需逐像素复现 1920×1080 重建结果，请直接使用仓库内的 `images_247.zip` 或 Release 中的 `frames_all_493.zip`。

### 5.2 `quality_filter.py`

- **四项评估指标**：清晰度 = Laplacian 方差（`< 100` 标记 `剔除-BLUR`）、亮度 = 灰度均值、对比度 = 灰度标准差、特征数 = ORB 关键点数量；`105 ≤ 清晰度 ≤ 119` 标记 `need_review=Y` 供人工抽检复核。
- **247 张奇数帧采样与保留**：通过 `--step 2` 从 493 帧中采样奇数编号帧（`0001.jpg`、`0003.jpg`、…、`0493.jpg`，共 247 张），输出 `outputs/quality_report.csv`（列：`filename, sharpness, brightness, contrast, orb_features, verdict, need_review`）。配合 `--copy --keep-all` 可将全部 **247 张奇数帧**完整复制到 `data/frames_clean/` 进入三维重建（若不加 `--keep-all`，`--copy` 仅复制未标记剔除的帧）。

### 5.3 `P1_camera_calibration.py`

- 棋盘格 8×5 内角点（9×6 格），格边长 22 mm；
- 标定图 1706×1280 → 缩放到视频分辨率 1920×1080（支持 `--scale-mode stretch` 与 `--scale-mode crop`）；
- 迭代剔除：每轮剔除误差最大的前 40%，最多剔 6 张，至少留 6 张；
- 输出 `outputs/camera_intrinsics.json`，其中 `colmap_full_opencv_params` 为 **COLMAP `FULL_OPENCV` 的 12 个参数**：`fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6`。

### 5.4 `P3_sparse_reconstruction.py`

自动读取 `outputs/camera_intrinsics.json` 中的 12 参数并校验参数个数，随后依次调用 COLMAP：

```bash
colmap database_creator   --database_path workspace/database.db
colmap feature_extractor  --database_path workspace/database.db --image_path data/frames_clean \
       --ImageReader.camera_model FULL_OPENCV \
       --ImageReader.camera_params "3215.959993,2350.543010,1151.209315,824.769270,0.212646,-10.590256,-0.033485,0.002805,55.348940,0,0,0" \
       --ImageReader.single_camera 1 --SiftExtraction.use_gpu 1
colmap exhaustive_matcher --database_path workspace/database.db --SiftMatching.use_gpu 1
colmap mapper             --database_path workspace/database.db --image_path data/frames_clean \
       --output_path workspace/sparse --Mapper.min_num_matches 15
```

### 5.5 `P3_dense_reconstruction.py`

```bash
colmap image_undistorter   --image_path data/frames_clean --input_path workspace/sparse/0 \
                           --output_path workspace/dense_mvs --output_type COLMAP --max_image_size 2000
colmap patch_match_stereo  --workspace_path workspace/dense_mvs --workspace_format COLMAP \
                           --PatchMatchStereo.gpu_index -1 --PatchMatchStereo.geom_consistency 1 \
                           --PatchMatchStereo.max_image_size 2000
colmap stereo_fusion       --workspace_path workspace/dense_mvs --workspace_format COLMAP \
                           --input_type geometric --output_path workspace/dense_mvs/fused.ply
```

### 5.6 `P3_mesh.py`

`compute_normal_for_point_clouds(k=50)` → `generate_surface_reconstruction_screened_poisson(depth=10)` →
`meshing_remove_connected_component_by_face_number(mincomponentsize=25)` → 导出 `dense_mesh.obj` / `dense_mesh.ply`；
如需同时导出约 5 万面片的轻量化网格 `dense_mesh_simplified.obj`：

```bash
python P3_mesh.py --simplify-faces 50000
```

---

## 6. 实测结果汇总

### 6.1 全流程指标

| 阶段 | 脚本 | 输入 | 输出 | 实测结果 | 对应产物 |
|---|---|---|---|---|---|
| 抽帧 | `extract_frames.py` | 手持视频 | 逐帧 JPG（10 fps） | **493 帧**（`0001.jpg`–`0493.jpg`，1920×1080） | Release `frames_all_493.zip` |
| 奇数帧质检 | `quality_filter.py` | 247 张奇数帧 | `quality_report.csv` | 保留 244 + 待复核 1 + 低清晰度 2；**247 张奇数帧全部进入重建** | `images_247.zip` / `outputs/quality_report.csv` |
| 相机标定 | `P1_camera_calibration.py` | 14 张标定图 | `camera_intrinsics.json` | 14 张 → 检出 11 张 → 迭代保留 **7 张**，RMS **2.4304 px** | `picture.zip` / `outputs/camera_intrinsics.json` |
| 稀疏 SfM | `P3_sparse_reconstruction.py` | 247 张奇数帧 | `workspace/sparse/0` | **247 张全部注册成功**、**151,081** 稀疏点、平均重投影 **1.23 px** | Release `sparse_0.zip` |
| 稠密 MVS | `P3_dense_reconstruction.py` | `sparse/0` + 247 张奇数帧 | `fused.ply` | **4,190,662** 稠密点，耗时 **30.16 min**（RTX 4060） | Release `fused.ply` |
| 泊松网格化 | `P3_mesh.py` | `fused.ply` | `dense_mesh.obj/.ply` | **390,205** 顶点 / **750,108** 面片（简化版 26,496 顶点 / 49,113 面片） | Release `dense_mesh.zip` / `dense_mesh_simplified.obj` |

### 6.2 `outputs/quality_report.csv`（247 张奇数帧明细）

| 质检评估标签 | 帧数 | 帧号 | 重建处理方式 |
|---|---|---|---|
| `保留` | 244 | — | 进入三维重建 |
| `保留-待复核`（清晰度 105~119） | 1 | `0191.jpg` | 复核后保留，进入三维重建 |
| `剔除-BLUR`（清晰度 < 100） | 2 | `0491.jpg`（66.29）、`0493.jpg`（27.68） | 作为序列收尾视角保留，**全部 247 张奇数帧一并进入重建**（均成功注册） |

四项指标说明：
- **清晰度（Laplacian 方差）**：默认自动判定阈值 `< 100` 标记低清晰度，`105~119` 标记待复核；247 张奇数帧实测范围 `27.68 ~ 504.66`。
- **亮度（灰度均值） / 对比度（灰度标准差）**：默认记录统计（实测亮度 `60~140`、对比度 `30~60`，均处正常范围）；如需启用自动阈值过滤，可通过 `--min-brightness` / `--max-brightness` / `--min-contrast` 指定。
- **ORB 特征数**：默认 `nfeatures=500` 上限，在 247 张 1920×1080 图像上均达到上限 `500`；如需拉开纹理特征数量分布，运行时可传 `--orb-features 5000`。

### 6.3 `outputs/camera_intrinsics.json`（标定结果）

| 字段 | 值 |
|---|---|
| 标定图像分辨率 | 1706×1280 |
| 目标视频分辨率 | 1920×1080 |
| 检出角点 / 迭代保留 / 剔除 | 11 / 7 / 4 |
| 重投影 RMS | 2.4304 px |
| 视频分辨率内参 | `fx=3215.96, fy=2350.54, cx=1151.21, cy=824.77` |
| `FULL_OPENCV` 12 参数 | `3215.959993,2350.543010,1151.209315,824.769270,0.212646,-10.590256,-0.033485,0.002805,55.348940,0.000000,0.000000,0.000000` |

---

## 7. 关键技术说明与实验细节

### 7.1 COLMAP `FULL_OPENCV` 12 参数校验
COLMAP 的 `FULL_OPENCV` 相机模型严格要求 **12 个参数**（`fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6`）。`P1_camera_calibration.py` 在导出时会自动补齐高阶径向畸变初值 `k4=k5=k6=0` 并做长度断言；`P3_sparse_reconstruction.py` 在启动 COLMAP 前也会自动读取 `outputs/camera_intrinsics.json` 并校验参数个数。

### 7.2 247 张奇数帧采样策略
原始 10 fps 抽帧共得到 493 张连续帧（`0001.jpg`–`0493.jpg`）。考虑到手持缓慢环绕拍摄时相邻帧基线极短、冗余度高，实验按 `--step 2` 取全部 **247 张奇数编号帧**（已直接打包为仓库根目录 `images_247.zip`）。末尾 2 张低清晰度帧（`0491.jpg`、`0493.jpg`）经评估后一并保留进入 SfM，最终 247 张奇数帧全部在 COLMAP 中成功注册，平均重投影误差 1.23 px。

### 7.3 跨分辨率内参缩放模式
标定照片为 1706×1280（约 4:3），重建视频帧为 1920×1080（16:9）。`P1_camera_calibration.py` 提供两种缩放模式：
- `--scale-mode stretch`（默认）：分别按宽高比例缩放 `fx, cx` 与 `fy, cy`，与当前 `outputs/camera_intrinsics.json` 及重建产物保持一致；
- `--scale-mode crop`：假设 16:9 视频画幅由 4:3 传感器等比缩放加中心裁切得到，保持 `fx/fy` 像素长宽比一致，适合新采集数据标定使用。

### 7.4 跨平台路径与免数据自检
所有脚本默认使用相对路径 `data/`、`outputs/`、`workspace/`，同时支持环境变量和命令行参数覆盖。`quality_filter.py` 与 `P1_camera_calibration.py` 均内置 `--selftest` 合成数据自测模式，无需外部数据集即可验证算法链路（已接入 GitHub Actions CI）。

---

## 8. 复现命令速查

### 方式一：直接使用仓库自带的 `images_247.zip`（247 张奇数帧，推荐）

```bash
# 1. 解压 247 张奇数帧与标定图到默认目录
#    images_247.zip -> data/frames_clean/
#    picture.zip    -> data/calib/

# 2. 对 247 张奇数帧运行四指标质检（生成 outputs/quality_report.csv）
python quality_filter.py --img-dir data/frames_clean

# 3. 相机标定（生成 outputs/camera_intrinsics.json）
python P1_camera_calibration.py --img-dir data/calib --out outputs/camera_intrinsics.json

# 4. 稀疏 SfM / 稠密 MVS / 泊松网格化（均使用 data/frames_clean 下的全部 247 张奇数帧）
python P3_sparse_reconstruction.py --overwrite
python P3_dense_reconstruction.py
python P3_mesh.py --simplify-faces 50000
```

### 方式二：从全量 493 帧（或源视频抽帧）出发采样 247 张奇数帧

```bash
# 1. 视频抽帧（或直接把 Release 的 frames_all_493.zip 解压到 data/frames_490）
python extract_frames.py --out data/frames_490 --fps 10

# 2. 按 --step 2 取全部 247 张奇数帧做质检，并全部复制到 data/frames_clean
python quality_filter.py --img-dir data/frames_490 --step 2 --copy --keep-all

# 3. 后续标定与三维重建（也可一键串联：python run_all.py --from calib --simplify-faces 50000）
python P1_camera_calibration.py
python P3_sparse_reconstruction.py --overwrite
python P3_dense_reconstruction.py
python P3_mesh.py --simplify-faces 50000
```

产物核对命令：

```bash
colmap model_analyzer --path workspace/sparse/0      # 核对注册图像数（247）与稀疏点数（151,081）
python -c "import json;d=json.load(open('outputs/camera_intrinsics.json',encoding='utf-8'));print(len(d['colmap_full_opencv_params'].split(',')))"   # 应输出 12
```

---

## 9. LICENSE

本仓库采用 **MIT License**，版权归 2026 刘钰萱、高佳瑶、刘美喆、黄铁莹，全文见仓库根目录 [`LICENSE`](./LICENSE)。
