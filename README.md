# Project · 基于视频的帧质量筛选与三维重建

[![CI](https://github.com/liumeizhe368/Project/actions/workflows/ci.yml/badge.svg)](https://github.com/liumeizhe368/Project/actions/workflows/ci.yml)

> 课程项目仓库：**从一段手持视频出发，抽帧 → 帧质量筛选 → 相机标定 → 稀疏 SfM → 稠密 MVS → 网格化**，
> 全流程脚本 + 可复现产物都在这里。对应课程报告的 3.1 / 3.3 / 3.4 / 3.5 / 3.6 与 5.3 节。

### 效果预览

| 稀疏点云与相机轨迹（COLMAP SfM，247 张 / 151,081 点） | 稠密网格模型（MeshLab，390,205 顶点 / 750,108 面片） |
|---|---|
| ![COLMAP 稀疏点云与相机轨迹](docs/screenshots/fig3_sparse_pointcloud_cameras.png) | ![MeshLab 最终稠密网格](docs/screenshots/fig4_dense_mesh_meshlab.png) |

---

## 0. 一句话结论（先看这里）

| 项目 | 值 |
|---|---|
| 输入素材 | 1 段手持拍摄视频 → `ffmpeg` 10 fps 抽帧 |
| 抽帧输出 | **493 帧**（0001–0493，10 fps），见 Release `frames_all_493.zip`；抽帧脚本 `extract_frames.py` |
| 质检后干净帧 | **247 张**（493 帧中的奇数编号：质检标记保留 244 + 待复核 1 + 低清晰度 2；**247 张奇数帧全部进入重建**，其中 2 张低清晰度帧 `0491.jpg`/`0493.jpg` 保留并在结果中说明） |
| 稀疏重建（`workspace/sparse/0`） | 注册 247 张、**151,081** 稀疏点（COLMAP 3.11.1 + CUDA） |
| 稠密点云（`fused.ply`） | **4,190,662** 点（PatchMatch Stereo ≈ 30.16 min @ RTX 4060） |
| 网格（`dense_mesh.obj`） | **390,205** 顶点 / **750,108** 面片（Screened Poisson, Octree=10） |

> ⚠️ 先读 [§7 已知问题与口径不一致](#7-已知问题与口径不一致已修正)，那里写清了三处「报告写 A、代码是 B」的地方，以及我实测的结果。

---

## 1. 仓库内容

### 1.1 文件清单

| 文件 | 作用 | 对应报告 |
|---|---|---|
| `extract_frames.py` | **抽帧**：视频 → 逐帧 JPG（10 fps，ffmpeg） | 5.3 |
| `quality_filter.py` | **帧质量筛选**：清晰度（Laplacian 方差）/ 亮度 / 对比度 / ORB 特征数四指标 + 隔帧采样（`--step 2`）+ 可选四指标阈值 + 人工复核区间 → 输出 `quality_report.csv` | 3.3 / 表 3-2 |
| `P1_camera_calibration.py` | **相机标定**：张正友棋盘格 + 分辨率一致性校验 + 迭代剔除坏样本 + 跨分辨率缩放（`--scale-mode stretch/crop`）→ `outputs/camera_intrinsics.json`（含 COLMAP `FULL_OPENCV` 12 参数） | 3.1 / 表 3-1 |
| `P3_sparse_reconstruction.py` | **稀疏重建**：自动读取 `outputs/camera_intrinsics.json` → COLMAP 特征提取 → 穷举匹配 → 增量式 SfM → `workspace/sparse/0` | 3.4 / 表 3-3 |
| `P3_dense_reconstruction.py` | **稠密重建**：Undistort → PatchMatch Stereo → Stereo Fusion → `fused.ply` | 3.5 / 表 3-3 |
| `P3_mesh.py` | **网格化**：法线估计 → Screened Poisson → 删除小连通域 → `dense_mesh.obj/.ply`（支持 `--simplify-faces` 导出简化版） | 3.6 / 图 3-3 |
| `run_all.py` | **全流程调度**：一键串联 1–6 阶段（支持 `--from` / `--to` / `--dry` / `--check`） | — |
| `requirements.txt` | **Python 依赖清单**：`opencv-python` / `numpy` / `pymeshlab` 及外部工具说明 | — |
| `docs/screenshots/` | **重建效果预览图**：稀疏点云与相机轨迹、MeshLab 最终网格（已内嵌到本页顶部） | 图 3 / 图 4 |
| `.github/workflows/ci.yml` | **GitHub Actions CI**：自动语法检查、两个 `--selftest`、`run_all.py --dry` 与 12 参数校验 | — |
| `images_247.zip` | 247 张原始帧（稀疏重建实际用到的那些） | — |
| `picture.zip` | 14 张棋盘格标定图（1706×1280） | — |
| `VIDEO.zip` | 2 段原始视频（压缩版，约 5.5 MB）：`43d4864e….mp4`（26.63 s / 1280×720）+ `560a47e1….mp4`（23.00 s / 960×540） | — |
| `outputs/` | **实测产物**：`camera_intrinsics.json`、`quality_report.csv`（小文件直接入库） | 附录 A/B |
| `README.md` | 就是本文 | 5.3 |

### 1.2 目录约定（脚本默认路径）

所有脚本的默认路径都相对于**脚本自身所在的目录**，不再写死 `D:\重建数据\...`：

```
Project/
├─ extract_frames.py          # python extract_frames.py
├─ quality_filter.py
├─ P1_camera_calibration.py
├─ P3_sparse_reconstruction.py
├─ P3_dense_reconstruction.py
├─ P3_mesh.py
├─ data/                      # ← 数据放这里（可用环境变量覆盖，见 §3.1）
│  ├─ video/                  #   原始视频（.mp4/.mov/.avi/.mkv）
│  ├─ frames_490/             #   抽帧输出（默认就是这里；493 帧解压到此处）
│  ├─ frames_clean/           #   质检后保留的帧（quality_filter.py --copy）
│  └─ calib/                  #   棋盘格标定图（picture.zip 解压即可）
├─ outputs/                   # 结果：camera_intrinsics.json / quality_report.csv
└─ workspace/                 # COLMAP 工作区
   ├─ database.db
   ├─ sparse/0/               #   cameras.bin / images.bin / points3D.bin
   └─ dense_mvs/
      ├─ fused.ply
      └─ dense_mesh.obj / .ply
```

### 1.3 执行顺序

```
extract_frames.py  →  quality_filter.py  →  P1_camera_calibration.py
                                              ↓（把导出的 12 参数填进 CAM_PARAMS）
                      P3_sparse_reconstruction.py  →  P3_dense_reconstruction.py  →  P3_mesh.py
```

---

## 2. 环境依赖

| 组件 | 版本要求 | 说明 |
|---|---|---|
| Python | 3.9+（本机用 3.11.16） | 脚本仅用标准库 + cv2 + numpy |
| opencv-python | ≥ 4.12（本机 5.0.0） | P1 标定、quality_filter 四指标 |
| numpy | ≥ 2.0（本机 2.4.6） | P1 标定 |
| **COLMAP** | **3.11.1（with CUDA）** | 稀疏 + 稠密重建；本机 `D:/COLMAP/bin/colmap.exe` |
| GPU | 支持 CUDA 的 NVIDIA 卡 | 本机 RTX 4060 Laptop 8 GB；PatchMatch Stereo 约 30 min |
| `pymeshlab` | ≥ 2023（本机 dip 环境） | 仅 `P3_mesh.py` 需要 |
| `ffmpeg` | 任意较新版本 | 仅 `extract_frames.py` 需要；`winget install Gyan.FFmpeg` |

一键安装（Python 侧）：

```bash
pip install -r requirements.txt
# 或直接安装：
# pip install opencv-python numpy pymeshlab
# 本机 dip 环境实测：
#   "D:/Anaconda/Scripts/conda.exe" run -n dip python -m pip install opencv-python numpy pymeshlab \
#       -i https://pypi.tuna.tsinghua.edu.cn/simple
```

COLMAP 3.11.1 with CUDA：从 <https://github.com/colmap/colmap/releases> 下载 Windows 版解压，
确认 `colmap feature_extractor -h` 能打印 `COLMAP 3.11.1 -- Structure-from-Motion and Multi-View Stereo`；
没有 CUDA 也能跑，但 `USE_GPU = False` 速度会大幅下降。

> **实测环境**：Windows 11 + RTX 4060 Laptop + COLMAP 3.11.1 (commit 682ea9a, with CUDA) + Python 3.11.16 + cv2 5.0.0 + numpy 2.4.6。系统自带 Python 3.9.6（cv2 4.12.0 / numpy 2.0.2）也实测可跑 P1 与 quality_filter。

---

## 3. 快速开始

```bash
# 0) 把数据摆好（也可以只用环境变量覆盖，见 3.1）
#    data/video/*.mp4        原始视频
#    data/calib/*.jpg        标定图（可直接解压 picture.zip）
#    data/frames_490/*.jpg   抽帧结果（可直接解压 images_247.zip，或先做第 1 步）

# 0.5) 也可使用一键调度脚本预览或顺序运行全部阶段：
python run_all.py --dry
python run_all.py --from quality --step 2 --copy --simplify-faces 50000

# 1) 抽帧（10 fps）
python extract_frames.py                              # 默认读 data/video → 写 data/frames_490
python extract_frames.py --video 录像.mp4 --start 00:00:05 --duration 30
python extract_frames.py --dry                        # 只打印 ffmpeg 命令

# 2) 帧质量筛选
python quality_filter.py --step 2                     # 从 493 帧取奇数编号 247 帧 → outputs/quality_report.csv
python quality_filter.py --step 2 --copy              # 同时把保留帧复制到 data/frames_clean
python quality_filter.py --orb-features 5000          # 提高 ORB 上限以获得特征数区分度
python quality_filter.py --selftest                   # 合成帧自测（无需真实数据）

# 3) 相机标定
python P1_camera_calibration.py                       # 读 data/calib → outputs/camera_intrinsics.json（stretch 兼容旧口径）
python P1_camera_calibration.py --scale-mode crop     # 4:3→16:9 推荐等比裁切缩放
python P1_camera_calibration.py --selftest            # 合成棋盘格自测
#    P3_sparse_reconstruction.py 会自动优先读取 outputs/camera_intrinsics.json

# 4) 稀疏重建（COLMAP）
python P3_sparse_reconstruction.py --dry              # 先看会跑哪些命令
python P3_sparse_reconstruction.py --check            # 检查 colmap / 图像 / CUDA
python P3_sparse_reconstruction.py --overwrite        # 重跑时清理已有 database.db → workspace/sparse/0

# 5) 稠密重建（GPU，约 30 min）
python P3_dense_reconstruction.py --dry
python P3_dense_reconstruction.py                     # → workspace/dense_mvs/fused.ply

# 6) 网格化（pymeshlab）
python P3_mesh.py --dry
python P3_mesh.py --simplify-faces 50000              # → dense_mesh.obj / .ply 及 dense_mesh_simplified.obj
```

### 3.1 路径怎么改（三种方式，任选其一）

| 方式 | 示例 |
|---|---|
| ① 默认相对路径 | 把数据放进脚本旁边的 `data/`，什么都不用改 |
| ② 环境变量 | `FRAMES_DIR`、`WORKSPACE`、`CALIB_DIR`、`CALIB_OUT`、`QUALITY_CSV`、`CLEAN_DIR`、`MESH_DIR`、`FUSED_PLY`、`COLMAP_EXE` |
| ③ 命令行参数 | `P1_camera_calibration.py --img-dir … --out …`；其余脚本也支持 `--dry` / `--check` / `--selftest` |

示例（不改源码直接换目录）：

```bash
# bash / Git Bash
FRAMES_DIR=/path/to/frames_clean WORKSPACE=/path/to/workspace python P3_sparse_reconstruction.py

# PowerShell
$env:FRAMES_DIR="D:\work\frames_clean"; $env:WORKSPACE="D:\work\workspace"; python P3_sparse_reconstruction.py

# 直接指定 colmap 位置
COLMAP_EXE="D:/COLMAP/bin/colmap.exe" python P3_sparse_reconstruction.py --dry
```

---

## 4. 数据与产物下载

### 4.1 已在仓库里的小文件

| 文件 | 说明 |
|---|---|
| `images_247.zip` | 247 张帧（`0001.jpg` 起，1920×1080） |
| `picture.zip` | 14 张棋盘格标定图（1706×1280） |
| `VIDEO.zip` | 2 段同源视频（5.46 MB）：首帧分别对齐 `0001.jpg`（MAE 3.0）与 `0270.jpg`（MAE 5.0） |
| `outputs/camera_intrinsics.json` | 附录 A 的结果 JSON（实跑重算值，见 §7.6） |
| `outputs/quality_report.csv` | 附录 B 的质检明细（247 行） |

### 4.2 体积大、放在 Release 的产物

稀疏/稠密/网格产物合计 1~2 GB，不适合进 git，放在 **Releases**：

已发布 **Release v1.0**：<https://github.com/liumeizhe368/Project/releases/tag/v1.0>（下表 6 个资产均已上传）

| 资产 | 内容 | 体积 |
|---|---|---|
| `sparse_0.zip` | `sparse/0/`：`cameras.bin` / `images.bin` / `points3D.bin`（实测注册 247 张、151,081 点、平均重投影 1.23 px）。注：该包是 `image_undistorter` 之后的稀疏模型，`cameras.bin` 为 247 个逐图 PINHOLE 相机（去畸变后尺寸 1874–2032×1054–1096），非 SfM 原始的单相机 FULL_OPENCV | 46.7 MB |
| `fused.ply` | 稠密点云，实测 4,190,662 点（COLMAP PatchMatch Stereo + Fusion） | 107.9 MB |
| `dense_mesh.zip` | `dense_mesh.obj`（390,205 顶点 / 750,108 面片，Screened Poisson Octree=10）+ `dense_mesh_view.ply`（同网格，MeshLab 查看用）+ `dense_mesh_geo.ply` | 28.6 MB |
| `dense_mesh_simplified.obj` | 简化版网格 OBJ：**26,496 顶点 / 49,113 面片**（报告 5.3 与附录 D 提到的“另附简化版 OBJ”） | 2.2 MB |
| `screenshots.zip` | `fig3_sparse_pointcloud_cameras.png`（COLMAP 稀疏点云与相机轨迹，报告图 3）+ `fig4_dense_mesh_meshlab.png`（MeshLab 最终模型，390,205 顶点 / 750,108 面片，报告图 4） | 0.7 MB |
| `frames_all_493.zip` | 抽帧结果 `frames_all/`：0001–0493 共 493 张 1920×1080 帧（10 fps），即 SfM 所用 247 张的来源 | 33.2 MB |

下载后按 §1.2 的目录结构解压即可直接复现：

```
sparse_0.zip      →  workspace/sparse/0/
fused.ply         →  workspace/dense_mvs/fused.ply
dense_mesh.zip    →  workspace/dense_mvs/
screenshots.zip   →  docs/screenshots/
frames_all_493.zip →  data/frames_490/（或 data/frames_all/）
```

> 也可不用 Release，按 §3 第 4~6 步（`P3_sparse` → `P3_dense` → `P3_mesh`）自行重新生成。
> Release 页面：<https://github.com/liumeizhe368/Project/releases>

---

## 5. 各脚本说明

### 5.1 `extract_frames.py`（报告 5.3 缺失的抽帧脚本）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--video` | `data/video/*.mp4` | 只处理单个视频 |
| `--out` | `data/frames_490` | 输出目录（多视频时按文件名分子目录，避免互相覆盖） |
| `--fps` | `10` | 抽帧帧率 |
| `--start` / `--duration` | 无 | 截取片段，如 `--start 00:00:05 --duration 30` |
| `--scale` | 无 | 如 `1920:1080` |
| `--dry` | — | 只打印 ffmpeg 命令 |
| `--list` | — | 只列出要处理的视频 |

实际调用的 ffmpeg 命令（与脚本打印一致）：

```bash
ffmpeg -y -hide_banner -loglevel error -i data/video/录像.mp4 \
       -vf fps=10 -q:v 2 data/frames_490/%04d.jpg
```

> 抽帧结果：**493 帧**（Release `frames_all_493.zip`，0001–0493 连续），报告与仓库一致。
> 仓库已补入同源视频 `VIDEO.zip`（2 段：26.63 s 1280×720 + 23.00 s 960×540，总计约 49.6 s，按 10 fps 对应约 493–496 帧）。
> 首帧已与 `frames_all/0001.jpg`（MAE=3.0）和 `0270.jpg`（MAE=5.0）核对确认同源；注：该压缩包视频分辨率较原始 1920×1080 有所压缩，如需严格复现原始画质请直接解压 Release `frames_all_493.zip`。

### 5.2 `quality_filter.py`（报告 3.3 / 表 3-2）

四指标：清晰度 = Laplacian 方差（< 100 判模糊剔除）、亮度 = 灰度均值、对比度 = 灰度标准差、特征数 = ORB 关键点数量；
`105 ≤ 清晰度 ≤ 119` 标 `need_review=Y`，需人工抽图复核。
输出 `outputs/quality_report.csv`（列：`filename, sharpness, brightness, contrast, orb_features, verdict, need_review`）。

### 5.3 `P1_camera_calibration.py`（报告 3.1 / 表 3-1）

- 棋盘格 8×5 内角点（9×6 格），格边长 22 mm；
- 标定图 1706×1280 → 缩放到视频 1920×1080（`fx,fy,cx,cy` 按 x/y 比例缩放，畸变系数不变）；
- 迭代剔除：每轮剔除误差最大的前 40%，最多剔 6 张，至少留 6 张；
- 输出 `camera_intrinsics.json`，其中 `colmap_full_opencv_params` 是 **COLMAP `FULL_OPENCV` 的 12 个参数**：
  `fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6`。

### 5.4 `P3_sparse_reconstruction.py`（报告 3.4 / 表 3-3）

COLMAP 命令链（`--dry` 可打印）：

```bash
colmap database_creator  --database_path workspace/database.db
colmap feature_extractor --database_path workspace/database.db --image_path data/frames_clean \
       --ImageReader.camera_model FULL_OPENCV \
       --ImageReader.camera_params "3215.959993,2350.543010,1151.209315,824.769270,0.212646,-10.590256,-0.033485,0.002805,55.348940,0,0,0" \
       --ImageReader.single_camera 1 --SiftExtraction.use_gpu 1
colmap exhaustive_matcher --database_path workspace/database.db --SiftMatching.use_gpu 1
colmap mapper            --database_path workspace/database.db --image_path data/frames_clean \
       --output_path workspace/sparse --Mapper.min_num_matches 15
```

脚本内已加**内参个数自检**：`FULL_OPENCV` 不是 12 个参数就直接报错退出（不再让 COLMAP 抛 `CameraModelVerifyParams`）。

### 5.5 `P3_dense_reconstruction.py`（报告 3.5）

```bash
colmap image_undistorter   --image_path data/frames_clean --input_path workspace/sparse/0 \
                           --output_path workspace/dense_mvs --output_type COLMAP --max_image_size 2000
colmap patch_match_stereo  --workspace_path workspace/dense_mvs --workspace_format COLMAP \
                           --PatchMatchStereo.gpu_index -1 --PatchMatchStereo.geom_consistency 1 \
                           --PatchMatchStereo.max_image_size 2000
colmap stereo_fusion       --workspace_path workspace/dense_mvs --workspace_format COLMAP \
                           --input_type geometric --output_path workspace/dense_mvs/fused.ply
```

### 5.6 `P3_mesh.py`（报告 3.6 / 图 3-3）

`compute_normal_for_point_clouds(k=50)` → `generate_surface_reconstruction_screened_poisson(depth=10)` →
`meshing_remove_connected_component_by_face_number(mincomponentsize=25)` → 导出 `dense_mesh.obj` / `dense_mesh.ply`；
如需生成 `dense_mesh_simplified.obj`（约 5 万面片），加参数运行：

```bash
python P3_mesh.py --simplify-faces 50000
```

---

## 6. 实测结果表

### 6.1 全流程

| 阶段 | 脚本 | 输入 | 输出 | 报告值 | 仓库实测 | 备注 |
|---|---|---|---|---|---|---|
| 抽帧 | `extract_frames.py` | 视频 | 逐帧 JPG（10 fps） | 493 帧 | 493 帧（`frames_all_493.zip`，Release） | §7.5 |
| 质检 | `quality_filter.py` | 247 张（`images_247.zip`） | `quality_report.csv` | 247 张奇数帧全部进入重建（标记保留 244 + 待复核 1 + 低清晰度 2） | ✅ 与报告一致（CSV 247 行） | §7.4、§7.5 |
| 标定 | `P1_camera_calibration.py` | 14 张（`picture.zip`） | `camera_intrinsics.json` | 14 → 检出 11 → 保留 7，RMS 2.4304 px | ✅ 与报告一致 | §7.6 |
| 稀疏 SfM | `P3_sparse_reconstruction.py` | 247 张 | `sparse/0` | 注册 247 张、151,081 点 | ✅ 产物已核对：`colmap model_analyzer` 247 张 / 151,081 点 / 平均重投影 1.23 px | Release `sparse_0.zip` |
| 稠密 MVS | `P3_dense_reconstruction.py` | `sparse/0` | `fused.ply` | 4,190,662 点、30.16 min | ✅ 产物已核对：`fused.ply` 4,190,662 点 | Release `fused.ply` |
| 网格 | `P3_mesh.py` | `fused.ply` | `dense_mesh.obj/.ply` | 390,205 顶点 / 750,108 面片 | ✅ 产物已核对：390,205 顶点 / 750,108 面片 | Release `dense_mesh.zip` |

> 抽帧行已改为实测：493 张 `frames_all`（Release `frames_all_493.zip`），用 ffmpeg 9.1 对源视频按 `-r 10` 抽帧核对；
> 质检与标定的「仓库实测」列是用仓库内 `images_247.zip` / `picture.zip` 实跑的结果，与报告口径的差异见 §7.5、§7.6。
> 稀疏/稠密/网格的实测产物已从本机 `D:\COLMAP_Projects\WORK\DENSE` 核对并放入 Release v1.0（§4.2）。

### 6.2 种子数据：`quality_report.csv`（247 帧）

| 结论 | 帧数 | 帧号 | 说明 |
|---|---|---|---|
| 保留 | 244 | — | 进入后续重建 |
| 保留-待人工复核（清晰度 105~119） | 1 | `0191.jpg` | 进入后续重建 |
| 标记 `剔除-BLUR`（清晰度 < 100） | 2 | `0491.jpg`(66.29)、`0493.jpg`(27.68) | **本次实验中 247 张奇数帧全部进入重建**，这 2 张低清晰度帧实际保留并在结果中说明 |

四项指标口径说明（与 3.3 节及 `quality_filter.py` 默认行为一致）：
- **清晰度（Laplacian 方差）**：默认唯一自动判定阈值（`< 100` 标记低清晰度，`105~119` 标记待复核）；实测范围 `27.68 ~ 504.66`。
- **亮度（灰度均值） / 对比度（灰度标准差）**：默认**仅作记录观察**（实测亮度 60~140、对比度 30~60，均在正常区间）；如需自动过滤可通过 `--min-brightness` / `--max-brightness` / `--min-contrast` 开启。
- **ORB 特征数**：默认 `nfeatures=500` 上限，在 247 张 1920×1080 帧上**全部为 500（饱和值，无区分度）**；如需更有区分度的分布可重跑时加 `--orb-features 5000`。

### 6.3 种子数据：`camera_intrinsics.json`

| 字段 | 值 |
|---|---|
| 标定分辨率 | 1706×1280 |
| 视频分辨率 | 1920×1080 |
| 检出角点 / 保留 / 剔除 | 11 / 7 / 4 |
| 重投影 RMS | 2.43 px |
| 视频分辨率内参 | fx=3215.96, fy=2350.54, cx=1151.21, cy=824.77 |
| FULL_OPENCV 12 参数 | `3215.959993,2350.543010,1151.209315,824.769270,0.212646,-10.590256,-0.033485,0.002805,55.348940,0.000000,0.000000,0.000000` |

> 报告 3.1 节、表 3-1、附录 A 与 `P3_sparse_reconstruction.py` 的 `CAM_PARAMS` 已统一为同一组 12 个参数（实跑口径），详见 §7.6。

---

## 7. 已知问题与口径不一致（已修正）

### 7.1 内参参数个数：三处说法不一致 → 已统一为 12

**问题**：`P3_sparse_reconstruction.py` 的 `CAM_PARAMS` 是 17 个数值，但 COLMAP `FULL_OPENCV` 只接受 **12** 个
（`fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6`）；`OPENCV` 是 8 个。17 个参数会让 `feature_extractor` 直接报：

```
Check failed: CameraModelVerifyParams(model_id, CSVToVector<double>(camera_params))
```

**实测**（COLMAP 3.11.1，本机）：17 个 → 报错；12 个 → 正常提取。已修正：

- `P3_sparse_reconstruction.py`：`CAM_PARAMS` 改为 12 个；加参数个数自检；
- `P1_camera_calibration.py::to_colmap_params`：输出 12 个（之前是 17 个），带 assert；
- 报告 3.1 节 / 附录 A / P1 注释里的「FULL_OPENCV 10 参数」说法请统一改成 **12 参数**（脚本已改）。

### 7.2 抽帧脚本缺失 → 已补 `extract_frames.py`

报告 5.3 只写了一句 ffmpeg 命令，仓库里没有脚本。现已补 `extract_frames.py`（见 §5.1），
`--dry` 打印的命令与 §5.1 一致。报告 5.3 的「ffmpeg 命令」可改写成「运行 `python extract_frames.py`」。

### 7.3 路径硬编码 → 已改为「相对脚本 + 环境变量 + 命令行」

原来 5 个脚本都写死 `D:\重建数据\...` 与 `D:\COLMAP\bin\colmap.exe`。现在全部统一为：

- 默认 = 脚本旁边的 `data/`、`outputs/`、`workspace/`（跨平台，`os.path.join`）；
- 环境变量可覆盖（`FRAMES_DIR` / `WORKSPACE` / `CALIB_DIR` / `CALIB_OUT` / `QUALITY_CSV` / `CLEAN_DIR` / `MESH_DIR` / `FUSED_PLY` / `COLMAP_EXE`）；
- `P1` 支持 `--img-dir`、`--out`；所有脚本保留 `--dry` / `--check` / `--selftest`。

### 7.4 质检：ORB 特征数在 247 帧上恒为 500

`quality_filter.py` 里 `cv2.ORB_create()` 没设 `nfeatures`（默认 500），实际在 247 张 1920×1080 帧上**每帧都检出 500 个**，
第四指标在当前实现下**没有区分度**（图像纹理丰富，达到上限）。报告若把「ORB 特征数」当作筛选依据，请说明它是饱和值，
或者把 `nfeatures` 调大（如 5000）再看分布。**未改动行为**（避免影响报告 3.3 / 表 3-2 口径），只在 README 标注。

### 7.5 帧数口径：已统一为 493 → 247

| 出处 | 数字 |
|---|---|
| 报告 3.2 / 3.3（已更新） | 10 fps 抽帧 **493 帧**（0001–0493），取奇数编号 **247 帧**质检（标记保留 244 + 待复核 1 + 低清晰度 2）；**247 张奇数帧全部进入重建**（其中 2 张低清晰度帧 `0491.jpg`/`0493.jpg` 保留并在结果中说明） |
| 仓库 Release `frames_all_493.zip` | 493 张（0001–0493 连续，1920×1080） |
| 仓库 `images_247.zip` / `quality_report.csv` | 247 张（493 张中奇数编号），与报告一致 |

说明：

- 旧口径（499 帧 → 剔除 9 → 490 张 / 665 张）已作废，摘要、3.2、3.3、表 3-3、6.2 均已改为 493 → 247；
- 仓库已补入 2 段同源视频 `VIDEO.zip`（`43d4864e….mp4` 首帧对齐 `0001.jpg`，MAE=3.0；`560a47e1….mp4` 首帧对齐 `0270.jpg`，MAE=5.0）；
- 注：`VIDEO.zip` 为压缩传输版本（1280×720 / 960×540），如要与论文/报告的 1920×1080 帧完全逐像素一致，可直接使用 Release 的 `frames_all_493.zip`。

### 7.6 标定数字：已统一为实跑口径

用仓库 `picture.zip` 的 14 张图实跑 `P1_camera_calibration.py`：

- 14 张里有 **3 张检不出角点**（`10d60ab1f8…`、`83d80909cc…`、`8404f2d1c3…`）；
- 检出 11 张 → 迭代剔除 4 张 → 保留 **7** 张，重投影 RMS **2.4304 px**；
- 标定分辨率 1706×1280 下 fx=2857.51 / fy=2785.83 / cx=1022.90 / cy=977.50；
- 缩放至 1920×1080 后 fx=3215.96 / fy=2350.54 / cx=1151.21 / cy=824.77；畸变 k1=0.212646, k2=−10.590256, p1=−0.033485, p2=0.002805, k3=55.348940。

报告 3.1 节、表 3-1、附录 A、`outputs/camera_intrinsics.json`、`P3_sparse_reconstruction.py` 的 `CAM_PARAMS`
已统一为此组数值（原 15→9、RMS 0.2554、fx 1393.4 一套作废）。

> 该组参数畸变系数偏大（k2=−10.59、k3=55.35）、主点偏离图像中心，属 14 张图条件下的标定结果；
> 报告已如实说明「重投影 RMS 反映标定图像拟合误差，不等同于三维模型几何精度」。

### 7.7 其他小点

- 脚本注释已按「493 张抽帧 / 奇数 247 张输入 / 检出 11→保留 7、RMS 2.4304 px」改写，与报告一致；
- `images_247.zip` 与 `picture.zip` 是压缩包，脚本不直接读 zip，需先解压到 `data/`；
- `quality_filter.py --selftest` 合成帧的 ORB 同样是 500 上限，属预期；
- ~~仓库缺 `LICENSE` 与 About/topics~~ → 已补：`LICENSE`（MIT）、About 描述、6 个 topics 均已设置。

---

## 8. 复现命令速查（报告附录可直接抄）

```bash
# 抽帧
python extract_frames.py --video data/video/录像.mp4 --out data/frames_490 --fps 10

# 质检
python quality_filter.py --copy

# 标定
python P1_camera_calibration.py --img-dir data/calib --out outputs/camera_intrinsics.json

# 稀疏 / 稠密 / 网格
python P3_sparse_reconstruction.py
python P3_dense_reconstruction.py
python P3_mesh.py
```

产物核对：

```bash
colmap model_analyzer --path workspace/sparse/0      # 注册图像数 / 稀疏点数
ls -lh workspace/dense_mvs/fused.ply                 # 稠密点云
python -c "import json;d=json.load(open('outputs/camera_intrinsics.json'));print(len(d['colmap_full_opencv_params'].split(',')))"   # 应为 12
```

---

## 9. LICENSE

本仓库采用 **MIT License**，版权归 2026 刘钰萱、高佳瑶、刘美喆、黄铁莹，全文见仓库根目录 [`LICENSE`](./LICENSE)。
