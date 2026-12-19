# -*- coding: utf-8 -*-
"""
P3 稠密重建 —— COLMAP MVS（多视图立体）
==================================================
负责人：刘美喆（P1 标定 / P3 稠密重建）
对应报告：3.5 节 + 表 3-3

前提：已完成 P3-1 增量式 SfM，得到稀疏模型 sparse/0（相机位姿）。

流程（对应报告 3.5）：
  Undistort → PatchMatch Stereo → Stereo Fusion
  输出 fused_clean.ply（报告实测 4,155,042 点，GPU 约 30.16 min）

运行：
  python P3_dense_reconstruction.py            # 正式执行
  python P3_dense_reconstruction.py --dry      # 只打印命令，不执行
  python P3_dense_reconstruction.py --check    # 检查环境与前置模型

环境：COLMAP 3.11.1 (with CUDA)，本机 D:/COLMAP/bin/colmap.exe
"""

import os, sys, subprocess, shutil

# ==================== 配置区 ====================
HERE     = os.path.dirname(os.path.abspath(__file__))
_COLMAP_DEFAULT = r"D:\COLMAP\bin\colmap.exe" if os.name == "nt" else "colmap"
COLMAP   = os.environ.get("COLMAP_EXE", _COLMAP_DEFAULT)

ROOT     = os.environ.get("WORKSPACE", os.path.join(HERE, "workspace"))      # SfM 工作区根目录
IMAGES   = os.environ.get("FRAMES_DIR", os.path.join(HERE, "data", "frames_clean"))  # 干净帧（质检脚本 --copy 的输出）
SPARSE0  = os.path.join(ROOT, "sparse", "0")     # P3-1 SfM 输出的稀疏模型
DENSE    = os.path.join(ROOT, "dense_mvs")       # MVS 工作区（本脚本创建）
FUSED    = os.path.join(DENSE, "fused.ply")      # 稠密点云输出

# PatchMatch Stereo 参数（报告：GPU 加速，约 30 min）
GPU_INDEX        = -1          # -1=自动选择 GPU；-2=纯 CPU；0=第一块 GPU
GEOM_CONSISTENCY = True        # 几何一致性校验（提升精度，耗时更长）
MAX_IMAGE_SIZE   = 2000        # 图像最大边长限制；-1 表示不限制
# ================================================

DRY   = "--dry" in sys.argv
CHECK = "--check" in sys.argv


def run(cmd, desc):
    print("\n" + "=" * 70)
    print("【%s】" % desc)
    print(" ".join(cmd))
    print("=" * 70)
    if DRY:
        return
    subprocess.run(cmd, check=True)


def check_env():
    print("=== 环境检查 ===")
    print("COLMAP 存在:", os.path.isfile(COLMAP))
    if os.path.isfile(COLMAP):
        out = subprocess.run([COLMAP, "--help"], capture_output=True, text=True)
        print(out.stdout.splitlines()[0] if out.stdout else out.stderr.splitlines()[0])
    print("图像目录存在:", os.path.isdir(IMAGES))
    if os.path.isdir(IMAGES):
        n = sum(1 for f in os.listdir(IMAGES) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        print("图像数量:", n)
    print("稀疏模型存在:", os.path.isdir(SPARSE0) or os.path.isfile(SPARSE0 + r"\cameras.bin"))
    print("CUDA 可用（nvidia-smi）:")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True)
        print("  " + (out.stdout.strip() or out.stderr.strip()))
    except FileNotFoundError:
        print("  未找到 nvidia-smi（将使用 CPU，速度会大幅下降）")


def main():
    if CHECK:
        check_env()
        return

    if not DRY:
        if not os.path.isfile(COLMAP):
            print("找不到 COLMAP：%s" % COLMAP); return
        if not os.path.isdir(SPARSE0):
            print("找不到稀疏模型 %s，请先完成 P3-1 SfM。" % SPARSE0); return
        os.makedirs(DENSE, exist_ok=True)

    exe = [COLMAP]

    # 3.1 去畸变（Undistort）：把 SfM 相机模型展开成去畸变图像，供 MVS 使用
    run(exe + [
        "image_undistorter",
        "--image_path", IMAGES,
        "--input_path", SPARSE0,
        "--output_path", DENSE,
        "--output_type", "COLMAP",
        "--max_image_size", str(MAX_IMAGE_SIZE),
    ], "3.1 图像去畸变（Undistort）")

    # 3.2 PatchMatch Stereo 稠密匹配（GPU，约 30 min）
    run(exe + [
        "patch_match_stereo",
        "--workspace_path", DENSE,
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.gpu_index", str(GPU_INDEX),
        "--PatchMatchStereo.geom_consistency", "1" if GEOM_CONSISTENCY else "0",
        "--PatchMatchStereo.max_image_size", str(MAX_IMAGE_SIZE),
    ], "3.2 PatchMatch Stereo 稠密匹配（GPU，约 30 min）")

    # 3.3 Stereo Fusion：融合各视图深度图 -> 稠密点云 fused.ply
    run(exe + [
        "stereo_fusion",
        "--workspace_path", DENSE,
        "--workspace_format", "COLMAP",
        "--input_type", "geometric" if GEOM_CONSISTENCY else "photometric",
        "--output_path", FUSED,
    ], "3.3 深度融合（Stereo Fusion -> 稠密点云）")

    if not DRY:
        size_mb = os.path.getsize(FUSED) / 1024 / 1024 if os.path.isfile(FUSED) else 0
        print("\n完成！稠密点云：%s（%.1f MB）" % (FUSED, size_mb))
        print("下一步（报告 3.6，MeshLab 网格化）：")
        print("  法线估计 K=50 → Screened Poisson Octree=10 → 删除小连通域 → 导出 dense_mesh.obj")
    else:
        print("\n[dry-run] 未实际执行。去掉 --dry 正式运行。")


if __name__ == "__main__":
    main()
