# -*- coding: utf-8 -*-
"""
全流程一键调度脚本 —— 抽帧 → 质检 → 标定 → 稀疏 SfM → 稠密 MVS → 网格化
========================================================================
用途：
  按顺序调用本仓库的 6 个脚本，支持分阶段起止（--from / --to）、
  命令预览（--dry）、环境检查（--check）以及奇数帧采样（--step 2 --keep-all）。

运行示例：
  python run_all.py --dry                                        # 预览全部 6 个阶段的命令
  python run_all.py --from quality --to mesh --dry               # 跳过抽帧，预览后续阶段
  python run_all.py --from quality --step 2 --copy --keep-all    # 从 493 帧中取全部 247 张奇数帧质检并用于重建
  python run_all.py --from sparse --simplify-faces 50000
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["extract", "quality", "calib", "sparse", "dense", "mesh"]


def build_stage_commands(args):
    """根据命令行参数构建各阶段的 (stage_name, label, cmd) 列表。"""
    py = sys.executable
    cmds = []

    # 1. extract
    c = [py, os.path.join(HERE, "extract_frames.py")]
    if args.video:
        c += ["--video", args.video]
    if args.frames_dir:
        c += ["--out", args.frames_dir]
    if args.fps is not None:
        c += ["--fps", str(args.fps)]
    if args.dry:
        c.append("--dry")
    cmds.append(("extract", "1. 视频抽帧 (extract_frames.py)", c))

    # 2. quality
    c = [py, os.path.join(HERE, "quality_filter.py")]
    if args.frames_dir:
        c += ["--img-dir", args.frames_dir]
    if args.clean_dir:
        c += ["--copy-to", args.clean_dir]
    if args.quality_csv:
        c += ["--out", args.quality_csv]
    if args.step and args.step > 1:
        c += ["--step", str(args.step)]
    if args.threshold is not None:
        c += ["--threshold", str(args.threshold)]
    if args.orb_features is not None:
        c += ["--orb-features", str(args.orb_features)]
    if args.copy:
        c.append("--copy")
    if args.keep_all:
        c.append("--keep-all")
    cmds.append(("quality", "2. 帧质量筛选 (quality_filter.py)", c))

    # 3. calib
    c = [py, os.path.join(HERE, "P1_camera_calibration.py")]
    if args.calib_dir:
        c += ["--img-dir", args.calib_dir]
    if args.calib_out:
        c += ["--out", args.calib_out]
    if args.scale_mode:
        c += ["--scale-mode", args.scale_mode]
    cmds.append(("calib", "3. 相机标定 (P1_camera_calibration.py)", c))

    # 4. sparse
    c = [py, os.path.join(HERE, "P3_sparse_reconstruction.py")]
    if args.clean_dir:
        c += ["--images", args.clean_dir]
    if args.workspace:
        c += ["--workspace", args.workspace]
    if args.calib_out:
        c += ["--calib-json", args.calib_out]
    if args.overwrite_db:
        c.append("--overwrite")
    if args.check:
        c.append("--check")
    elif args.dry:
        c.append("--dry")
    cmds.append(("sparse", "4. 稀疏重建 (P3_sparse_reconstruction.py)", c))

    # 5. dense
    c = [py, os.path.join(HERE, "P3_dense_reconstruction.py")]
    if args.clean_dir:
        c += ["--images", args.clean_dir]
    if args.workspace:
        c += ["--workspace", args.workspace]
    if args.gpu_index is not None:
        c += ["--gpu-index", str(args.gpu_index)]
    if args.max_image_size is not None:
        c += ["--max-image-size", str(args.max_image_size)]
    if args.check:
        c.append("--check")
    elif args.dry:
        c.append("--dry")
    cmds.append(("dense", "5. 稠密重建 (P3_dense_reconstruction.py)", c))

    # 6. mesh
    c = [py, os.path.join(HERE, "P3_mesh.py")]
    if args.workspace:
        c += ["--out-dir", os.path.join(args.workspace, "dense_mvs")]
    if args.simplify_faces is not None:
        c += ["--simplify-faces", str(args.simplify_faces)]
    if args.dry:
        c.append("--dry")
    cmds.append(("mesh", "6. 网格化 (P3_mesh.py)", c))

    return cmds


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="全流程调度：extract -> quality -> calib -> sparse -> dense -> mesh"
    )
    ap.add_argument("--from", dest="start_stage", choices=STAGES, default="extract",
                    help="起始阶段（默认 extract）")
    ap.add_argument("--to", dest="end_stage", choices=STAGES, default="mesh",
                    help="结束阶段（默认 mesh）")
    ap.add_argument("--dry", action="store_true", help="只打印各阶段命令，不实际执行")
    ap.add_argument("--check", action="store_true", help="检查稀疏/稠密阶段的环境依赖")

    # 路径覆盖
    ap.add_argument("--video", default=None, help="传给 extract_frames.py 的单个视频路径")
    ap.add_argument("--frames-dir", default=None, help="抽帧输出 / 质检输入目录")
    ap.add_argument("--clean-dir", default=None, help="质检后干净帧目录（重建输入）")
    ap.add_argument("--quality-csv", default=None, help="质检报告 CSV 输出路径")
    ap.add_argument("--calib-dir", default=None, help="标定图目录")
    ap.add_argument("--calib-out", default=None, help="标定结果 JSON 路径")
    ap.add_argument("--workspace", default=None, help="COLMAP 工作区根目录")

    # 常用算法参数
    ap.add_argument("--fps", type=float, default=None, help="抽帧帧率（默认 10）")
    ap.add_argument("--step", type=int, default=1, help="质检隔帧采样步长（--step 2 即取奇数帧 0001/0003/...）")
    ap.add_argument("--threshold", type=float, default=None, help="质检清晰度阈值")
    ap.add_argument("--orb-features", type=int, default=None, help="ORB 最大特征点数")
    ap.add_argument("--copy", action="store_true", help="质检后自动复制帧到 clean 目录")
    ap.add_argument("--keep-all", action="store_true",
                    help="配合 --copy：复制采样后的全部帧（例如保留全部 247 张奇数帧进入重建）")
    ap.add_argument("--scale-mode", choices=["stretch", "crop"], default=None,
                    help="标定内参跨分辨率缩放模式（stretch=按宽高独立缩放，crop=等比裁切推荐）")
    ap.add_argument("--overwrite-db", action="store_true", help="稀疏重建时覆盖已存在的 database.db")
    ap.add_argument("--gpu-index", type=int, default=None, help="稠密重建 GPU 编号（-1 自动，-2 CPU）")
    ap.add_argument("--max-image-size", type=int, default=None, help="稠密重建最大图像边长")
    ap.add_argument("--simplify-faces", type=int, default=None,
                    help="网格简化目标面片数（如 50000，导出 dense_mesh_simplified.obj）")

    args = ap.parse_args()

    i_start = STAGES.index(args.start_stage)
    i_end = STAGES.index(args.end_stage)
    if i_start > i_end:
        print("参数错误：起始阶段 %s 在结束阶段 %s 之后。" % (args.start_stage, args.end_stage))
        return 1

    selected = build_stage_commands(args)[i_start : i_end + 1]
    print("将按顺序执行以下 %d 个阶段（%s -> %s）：" % (len(selected), args.start_stage, args.end_stage))
    for _, label, _ in selected:
        print("  -", label)

    for name, label, cmd in selected:
        print("\n" + "#" * 72)
        print("# " + label)
        print("# 命令：" + " ".join('"%s"' % x if " " in x else x for x in cmd))
        print("#" * 72)
        if args.dry and name in ("quality", "calib"):
            # 这两个脚本没有 --dry 参数，在预览模式下仅打印命令
            print("[dry-run] 跳过实际执行。")
            continue
        if args.check and name not in ("sparse", "dense"):
            print("[check] 该阶段无需 COLMAP 检查，跳过。")
            continue
        subprocess.run(cmd, check=True)

    print("\n全部所选阶段完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
