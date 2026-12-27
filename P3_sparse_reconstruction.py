# -*- coding: utf-8 -*-
"""
P3 稀疏重建 —— COLMAP 增量式 SfM（Structure-from-Motion）
==================================================
负责人：刘美喆（质检与重建：SfM 稀疏重建）
对应报告：3.4 节 + 表 3-3

前提：已完成 P1 标定（outputs/camera_intrinsics.json）+ 质检（images_247.zip 或 data/frames_clean）。

流程（对应报告 3.4）：
  特征提取（固定内参 + single_camera + FULL_OPENCV）
  → 穷举匹配 → 增量式 SfM（三角化 + BA）
  输出稀疏点云 + 相机轨迹（实测：注册 247 张、151,081 稀疏点）

运行示例：
  python P3_sparse_reconstruction.py             # 正式执行（自动优先读取 outputs/camera_intrinsics.json）
  python P3_sparse_reconstruction.py --dry       # 只打印命令，不执行
  python P3_sparse_reconstruction.py --check     # 检查环境与内参
  python P3_sparse_reconstruction.py --overwrite # 若 database.db 已存在则删除重建

环境：COLMAP 3.11.1 (with CUDA)；Windows 默认 D:/COLMAP/bin/colmap.exe，
      可用环境变量 COLMAP_EXE 覆盖；非 Windows 自动在 PATH 中查找 colmap。
路径：默认读脚本旁的 data/frames_clean 与 workspace/；可用 FRAMES_DIR / WORKSPACE / CALIB_OUT 覆盖。
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

# ==================== 配置区 ====================
HERE = os.path.dirname(os.path.abspath(__file__))
_COLMAP_DEFAULT = r"D:\COLMAP\bin\colmap.exe" if os.name == "nt" else "colmap"
COLMAP_ENV = os.environ.get("COLMAP_EXE", _COLMAP_DEFAULT)

IMAGES_DEFAULT    = os.environ.get("FRAMES_DIR", os.path.join(HERE, "data", "frames_clean"))
WORKSPACE_DEFAULT = os.environ.get("WORKSPACE", os.path.join(HERE, "workspace"))
CALIB_JSON_DEFAULT = os.environ.get("CALIB_OUT", os.path.join(HERE, "outputs", "camera_intrinsics.json"))

# 回退内参 —— 来自 P1 实跑标定（outputs/camera_intrinsics.json，缩放到 1920×1080）
# FULL_OPENCV 12 参数：fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6
CAM_MODEL_DEFAULT  = "FULL_OPENCV"
CAM_PARAMS_DEFAULT = "3215.959993,2350.543010,1151.209315,824.769270,0.212646,-10.590256,-0.033485,0.002805,55.348940,0,0,0"

USE_GPU_DEFAULT         = True
MIN_NUM_MATCHES_DEFAULT = 15
SINGLE_CAMERA_DEFAULT   = True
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


def load_cam_params(calib_json, override_params):
    """优先使用 --cam-params，其次读取 calib_json，最后回退到内置默认值。"""
    if override_params:
        return override_params.strip(), "CLI --cam-params"
    if calib_json and os.path.isfile(calib_json):
        try:
            with open(calib_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            params = str(data.get("colmap_full_opencv_params", "")).strip()
            if params:
                return params, calib_json
        except Exception as e:
            print("[警告] 读取标定 JSON 失败（%s），改用默认参数：%s" % (calib_json, e))
    return CAM_PARAMS_DEFAULT, "脚本内置默认参数"


def parse_args():
    ap = argparse.ArgumentParser(description="P3 稀疏重建（COLMAP 增量式 SfM）")
    ap.add_argument("--images", default=IMAGES_DEFAULT, help="输入图像目录（默认 %s）" % IMAGES_DEFAULT)
    ap.add_argument("--workspace", default=WORKSPACE_DEFAULT, help="COLMAP 工作区（默认 %s）" % WORKSPACE_DEFAULT)
    ap.add_argument("--colmap", default=COLMAP_ENV, help="COLMAP 可执行文件路径或命令名")
    ap.add_argument("--calib-json", default=CALIB_JSON_DEFAULT, help="P1 导出的 camera_intrinsics.json 路径")
    ap.add_argument("--cam-model", default=CAM_MODEL_DEFAULT, help="COLMAP 相机模型（默认 FULL_OPENCV）")
    ap.add_argument("--cam-params", default=None, help="手动指定内参 CSV 字符串（覆盖 JSON）")
    ap.add_argument("--min-num-matches", type=int, default=MIN_NUM_MATCHES_DEFAULT, help="两视图最少匹配点数")
    ap.add_argument("--no-single-camera", action="store_true", help="不强制全部图像共享同一组内参")
    ap.add_argument("--cpu", action="store_true", help="强制使用 CPU 进行特征提取与匹配")
    ap.add_argument("--overwrite", action="store_true", help="若 database.db 已存在则删除后重新创建")
    ap.add_argument("--dry", action="store_true", help="只打印命令，不执行")
    ap.add_argument("--check", action="store_true", help="检查环境与内参")
    return ap.parse_args()


def run(cmd, desc, dry=False):
    print("\n" + "=" * 70)
    print("【%s】" % desc)
    print(" ".join(cmd))
    print("=" * 70)
    if dry:
        return
    subprocess.run(cmd, check=True)


def check_env(colmap_exe, images_dir, cam_model, cam_params, params_src):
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
    print("内参来源:", params_src)
    print("内参模型:", cam_model)
    print("内参参数:", cam_params)
    print("CUDA:")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True)
        print("  " + (out.stdout.strip() or out.stderr.strip()))
    except FileNotFoundError:
        print("  未找到 nvidia-smi（将使用 CPU）")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args()
    colmap_exe = find_colmap(args.colmap)
    cam_params, params_src = load_cam_params(args.calib_json, args.cam_params)
    use_gpu = (not args.cpu) and USE_GPU_DEFAULT
    single_camera = (not args.no_single_camera) and SINGLE_CAMERA_DEFAULT

    db = os.path.join(args.workspace, "database.db")
    sparse = os.path.join(args.workspace, "sparse")
    sparse0 = os.path.join(sparse, "0")

    if args.check:
        check_env(colmap_exe, args.images, args.cam_model, cam_params, params_src)
        return 0

    # 内参自检：FULL_OPENCV 必须恰好 12 个参数
    n_params = len([p for p in cam_params.split(",") if p.strip() != ""])
    if args.cam_model.upper() == "FULL_OPENCV" and n_params != 12:
        print("内参参数个数错误：%s 需要 12 个（fx,fy,cx,cy,k1,k2,p1,p2,k3,k4,k5,k6），当前 %d 个。"
              % (args.cam_model, n_params))
        print("来源：%s。请重新运行 P1_camera_calibration.py 或修正 --cam-params。" % params_src)
        return 1

    if not args.dry:
        if not colmap_exe:
            print("找不到 COLMAP：%s（可通过环境变量 COLMAP_EXE 或 --colmap 指定）" % args.colmap)
            return 1
        if not os.path.isdir(args.images):
            print("找不到图像目录：%s" % args.images)
            return 1
        os.makedirs(args.workspace, exist_ok=True)
        os.makedirs(sparse, exist_ok=True)
        if os.path.exists(db):
            if args.overwrite:
                print("[清理] 删除已有数据库：%s" % db)
                os.remove(db)
            else:
                print("检测到已有数据库 %s。如需从头重跑请加 --overwrite，或更换 --workspace。" % db)
                return 1

    exe = [colmap_exe or args.colmap]
    print("内参来源：%s（%s，共 %d 个参数）" % (params_src, args.cam_model, n_params))

    run(exe + ["database_creator", "--database_path", db],
        "3.4.1 建立特征数据库", dry=args.dry)

    run(exe + [
        "feature_extractor",
        "--database_path", db,
        "--image_path", args.images,
        "--ImageReader.camera_model", args.cam_model,
        "--ImageReader.camera_params", cam_params,
        "--ImageReader.single_camera", "1" if single_camera else "0",
        "--SiftExtraction.use_gpu", "1" if use_gpu else "0",
    ], "3.4.2 特征提取（固定内参 / single_camera / GPU）", dry=args.dry)

    run(exe + [
        "exhaustive_matcher",
        "--database_path", db,
        "--SiftMatching.use_gpu", "1" if use_gpu else "0",
    ], "3.4.3 特征匹配（穷举 / GPU）", dry=args.dry)

    run(exe + [
        "mapper",
        "--database_path", db,
        "--image_path", args.images,
        "--output_path", sparse,
        "--Mapper.min_num_matches", str(args.min_num_matches),
    ], "3.4.4 增量式 SfM 稀疏重建（注册 + BA）", dry=args.dry)

    if not args.dry:
        print("\n完成。稀疏模型在 %s（cameras.bin / images.bin / points3D.bin）" % sparse0)
        print("下一步：运行 P3_dense_reconstruction.py。")
        print("统计命令：colmap model_analyzer --path %s" % sparse0)
    else:
        print("\n[dry-run] 未实际执行。去掉 --dry 正式运行。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
