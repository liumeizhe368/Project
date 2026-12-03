# -*- coding: utf-8 -*-
"""
P3 稀疏重建 —— COLMAP 增量式 SfM（Structure-from-Motion）
==================================================
负责人：高佳瑶（P3 稀疏重建 / 质检）
对应报告：3.4 节 + 表 3-3

前提：已完成 P1 标定（拿到内参）+ 质检（490 张干净帧）。

流程（对应报告 3.4）：
  特征提取（固定内参 + single_camera + FULL_OPENCV）
  → 穷举匹配 → 增量式 SfM（三角化 + BA）
  输出稀疏点云 + 相机轨迹（报告实测：注册 247 张、151,081 稀疏点）

运行：
  python P3_sparse_reconstruction.py             # 正式执行
  python P3_sparse_reconstruction.py --dry       # 只打印命令，不执行
  python P3_sparse_reconstruction.py --check     # 检查环境与内参

环境：COLMAP 3.11.1 (with CUDA)，本机 D:/COLMAP/bin/colmap.exe
"""

import os, sys, subprocess

# ==================== 配置区 ====================
COLMAP = r"D:\COLMAP\bin\colmap.exe"

IMAGES   = r"D:\重建数据\frames_clean"       # 490 张干净帧
WORKSPACE = r"D:\重建数据\workspace"         # SfM 工作区（与稠密重建共用，保证链路衔接）
DB       = WORKSPACE + r"\database.db"
SPARSE   = WORKSPACE + r"\sparse"            # 稀疏模型输出

# 相机内参 —— 来自 P1 标定（报告表 3-1，缩放到 1920×1080）
# FULL_OPENCV 17 参数：fx fy cx cy k1 k2 p1 p2 k3 ...
CAM_MODEL  = "FULL_OPENCV"
CAM_PARAMS = "1393.4,1045.7,960.5,535.2,0.131,-0.870,-0.000042,0.000156,1.476,0,0,0,0,0,0,0"

# 匹配 / SfM 参数
USE_GPU          = True
MIN_NUM_MATCHES  = 15       # 两视图最少匹配点数（Mapper.min_num_matches）
SINGLE_CAMERA    = True     # 全部帧共享一组内参（报告：single_camera）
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
        print((out.stdout or out.stderr).splitlines()[0])
    print("图像目录存在:", os.path.isdir(IMAGES))
    if os.path.isdir(IMAGES):
        n = sum(1 for f in os.listdir(IMAGES) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        print("图像数量:", n)
    print("内参模型:", CAM_MODEL)
    print("内参参数:", CAM_PARAMS)
    print("CUDA:")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True)
        print("  " + (out.stdout.strip() or out.stderr.strip()))
    except FileNotFoundError:
        print("  未找到 nvidia-smi（将使用 CPU）")


def main():
    if CHECK:
        check_env()
        return

    if not DRY:
        if not os.path.isfile(COLMAP):
            print("找不到 COLMAP：%s" % COLMAP); return
        if not os.path.isdir(IMAGES):
            print("找不到图像目录 %s" % IMAGES); return
        os.makedirs(WORKSPACE, exist_ok=True)

    exe = [COLMAP]

    # 3.4.1 建立数据库
    run(exe + ["database_creator", "--database_path", DB],
        "3.4.1 建立特征数据库")

    # 3.4.2 特征提取（固定 P1 标定内参，全部帧共享）
    run(exe + [
        "feature_extractor",
        "--database_path", DB,
        "--image_path", IMAGES,
        "--ImageReader.camera_model", CAM_MODEL,
        "--ImageReader.camera_params", CAM_PARAMS,
        "--ImageReader.single_camera", "1" if SINGLE_CAMERA else "0",
        "--SiftExtraction.use_gpu", "1" if USE_GPU else "0",
    ], "3.4.2 特征提取（固定内参 / single_camera / GPU）")

    # 3.4.3 特征匹配（穷举配对）
    run(exe + [
        "exhaustive_matcher",
        "--database_path", DB,
        "--SiftMatching.use_gpu", "1" if USE_GPU else "0",
    ], "3.4.3 特征匹配（穷举 / GPU）")

    # 3.4.4 增量式 SfM（三角化 + 光束法平差 BA）
    run(exe + [
        "mapper",
        "--database_path", DB,
        "--image_path", IMAGES,
        "--output_path", SPARSE,
        "--Mapper.min_num_matches", str(MIN_NUM_MATCHES),
    ], "3.4.4 增量式 SfM 稀疏重建（注册 + BA）")

    if not DRY:
        print("\n完成。稀疏模型在 %s\\0（cameras.bin / images.bin / points3D.bin）" % SPARSE)
        print("下一步：P3 稠密重建脚本 P3_dense_reconstruction.py 会读取该模型。")
        print("统计命令：colmap model_analyzer --path %s\\0" % SPARSE)
    else:
        print("\n[dry-run] 未实际执行。去掉 --dry 正式运行。")


if __name__ == "__main__":
    main()
