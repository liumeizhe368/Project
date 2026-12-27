# -*- coding: utf-8 -*-
"""
P3 稠密重建 —— COLMAP MVS（多视图立体）
==================================================
负责人：刘美喆（P1 标定 / P3 稠密重建）
对应报告：3.5 节 + 表 3-3

前提：已完成 P3 稀疏重建，得到稀疏模型 workspace/sparse/0（相机位姿）。

流程（对应报告 3.5）：
  Undistort → PatchMatch Stereo → Stereo Fusion
  输出 workspace/dense_mvs/fused.ply（实测 4,190,662 点，GPU 约 30.16 min @ RTX 4060）

运行示例：
  python P3_dense_reconstruction.py            # 正式执行
  python P3_dense_reconstruction.py --dry      # 只打印命令，不执行
  python P3_dense_reconstruction.py --check    # 检查环境与前置模型
  python P3_dense_reconstruction.py --gpu-index -2 --max-image-size 1200

环境：COLMAP 3.11.1 (with CUDA)；Windows 默认 D:/COLMAP/bin/colmap.exe，
      可用环境变量 COLMAP_EXE 覆盖；非 Windows 自动在 PATH 中查找 colmap。
"""

import argparse
import os
import shutil
import subprocess
import sys

# ==================== 配置区 ====================
HERE = os.path.dirname(os.path.abspath(__file__))
_COLMAP_DEFAULT = r"D:\COLMAP\bin\colmap.exe" if os.name == "nt" else "colmap"
COLMAP_ENV = os.environ.get("COLMAP_EXE", _COLMAP_DEFAULT)

ROOT_DEFAULT   = os.environ.get("WORKSPACE", os.path.join(HERE, "workspace"))
IMAGES_DEFAULT = os.environ.get("FRAMES_DIR", os.path.join(HERE, "data", "frames_clean"))

# PatchMatch Stereo 参数（报告：GPU 加速，约 30 min）
GPU_INDEX_DEFAULT        = -1          # -1=自动选择 GPU；-2=纯 CPU；0=第一块 GPU
GEOM_CONSISTENCY_DEFAULT = True        # 几何一致性校验（提升精度，耗时更长）
MAX_IMAGE_SIZE_DEFAULT   = 2000        # 图像最大边长限制；-1 表示不限制
# ================================================


def find_colmap(candidate):
    """跨平台解析 COLMAP 可执行文件路径（支持绝对路径或 PATH 中的命令名）。"""
    if candidate and os.path.isfile(candidate):
        return candidate
    if candidate:
        found = shutil.which(candidate)
        if found:
            return found
    return shutil.which("colmap")


def parse_args():
    ap = argparse.ArgumentParser(description="P3 稠密重建（COLMAP MVS）")
    ap.add_argument("--workspace", default=ROOT_DEFAULT, help="COLMAP 工作区根目录（默认 %s）" % ROOT_DEFAULT)
    ap.add_argument("--images", default=IMAGES_DEFAULT, help="干净帧目录（默认 %s）" % IMAGES_DEFAULT)
    ap.add_argument("--colmap", default=COLMAP_ENV, help="COLMAP 可执行文件路径或命令名")
    ap.add_argument("--gpu-index", type=int, default=GPU_INDEX_DEFAULT,
                    help="GPU 编号：-1 自动选择，-2 纯 CPU，0 第一块 GPU")
    ap.add_argument("--max-image-size", type=int, default=MAX_IMAGE_SIZE_DEFAULT,
                    help="图像最大边长限制（默认 %d；-1 不限制）" % MAX_IMAGE_SIZE_DEFAULT)
    ap.add_argument("--no-geom-consistency", action="store_true",
                    help="关闭几何一致性校验（更快但精度略低）")
    ap.add_argument("--dry", action="store_true", help="只打印命令，不执行")
    ap.add_argument("--check", action="store_true", help="检查环境与前置稀疏模型")
    return ap.parse_args()


def run(cmd, desc, dry=False):
    print("\n" + "=" * 70)
    print("【%s】" % desc)
    print(" ".join(cmd))
    print("=" * 70)
    if dry:
        return
    subprocess.run(cmd, check=True)


def check_env(colmap_exe, images_dir, sparse0):
    print("=== 环境检查 ===")
    print("COLMAP 存在:", bool(colmap_exe), "(%s)" % (colmap_exe or "未找到"))
    if colmap_exe:
        out = subprocess.run([colmap_exe, "--help"], capture_output=True, text=True)
        lines = (out.stdout or out.stderr).splitlines()
        if lines:
            print(lines[0])
    print("图像目录存在:", os.path.isdir(images_dir), "(%s)" % images_dir)
    if os.path.isdir(images_dir):
        n = sum(1 for f in os.listdir(images_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        print("图像数量:", n)
    print("稀疏模型存在:", os.path.isdir(sparse0) and os.path.isfile(os.path.join(sparse0, "cameras.bin")),
          "(%s)" % sparse0)
    print("CUDA 可用（nvidia-smi）:")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True)
        print("  " + (out.stdout.strip() or out.stderr.strip()))
    except FileNotFoundError:
        print("  未找到 nvidia-smi（将使用 CPU，速度会大幅下降）")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args()
    colmap_exe = find_colmap(args.colmap)
    sparse0 = os.path.join(args.workspace, "sparse", "0")
    dense = os.path.join(args.workspace, "dense_mvs")
    fused = os.path.join(dense, "fused.ply")
    geom_consistency = (not args.no_geom_consistency) and GEOM_CONSISTENCY_DEFAULT

    if args.check:
        check_env(colmap_exe, args.images, sparse0)
        return 0

    if not args.dry:
        if not colmap_exe:
            print("找不到 COLMAP：%s（可通过环境变量 COLMAP_EXE 或 --colmap 指定）" % args.colmap)
            return 1
        if not os.path.isdir(sparse0):
            print("找不到稀疏模型 %s，请先完成 P3 稀疏重建。" % sparse0)
            return 1
        os.makedirs(dense, exist_ok=True)

    exe = [colmap_exe or args.colmap]

    run(exe + [
        "image_undistorter",
        "--image_path", args.images,
        "--input_path", sparse0,
        "--output_path", dense,
        "--output_type", "COLMAP",
        "--max_image_size", str(args.max_image_size),
    ], "3.5.1 图像去畸变（Undistort）", dry=args.dry)

    run(exe + [
        "patch_match_stereo",
        "--workspace_path", dense,
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.gpu_index", str(args.gpu_index),
        "--PatchMatchStereo.geom_consistency", "1" if geom_consistency else "0",
        "--PatchMatchStereo.max_image_size", str(args.max_image_size),
    ], "3.5.2 PatchMatch Stereo 稠密匹配（GPU，约 30 min）", dry=args.dry)

    run(exe + [
        "stereo_fusion",
        "--workspace_path", dense,
        "--workspace_format", "COLMAP",
        "--input_type", "geometric" if geom_consistency else "photometric",
        "--output_path", fused,
    ], "3.5.3 深度融合（Stereo Fusion -> 稠密点云）", dry=args.dry)

    if not args.dry:
        size_mb = os.path.getsize(fused) / 1024 / 1024 if os.path.isfile(fused) else 0
        print("\n完成！稠密点云：%s（%.1f MB）" % (fused, size_mb))
        print("下一步：运行 python P3_mesh.py 生成网格模型。")
    else:
        print("\n[dry-run] 未实际执行。去掉 --dry 正式运行。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
