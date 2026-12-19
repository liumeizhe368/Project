# -*- coding: utf-8 -*-
"""
抽帧脚本 —— 视频 -> 逐帧图像（ffmpeg，固定帧率 10 fps）
==================================================
负责人：（P1 抽帧 / 全流程数据准备）
对应报告：5.3 节（抽帧命令）

用途：
  把 data/video/ 下的视频按固定帧率抽成逐帧 JPG，供 quality_filter.py 质检。
  报告 5.3 只给了一句 ffmpeg 命令，这里把它落成可复现的脚本：
  - 自动探测系统 ffmpeg（PATH 或环境变量 FFMPEG）；没有 ffmpeg 时给出安装提示
  - 支持 --dry 只打印命令、--fps 自定义帧率、--start / --duration 截取片段
  - 输出文件名自动补齐为 0001.jpg / 0003.jpg ...（与 images_247.zip 一致）
  - 结束后统计输出帧数 / 文件大小，便于核对

运行：
  python extract_frames.py                              # 抽 VIDEO_DIR 下所有 mp4（10 fps）
  python extract_frames.py --fps 10                     # 显式指定 10 fps
  python extract_frames.py --video 录像.mp4             # 只处理单个文件
  python extract_frames.py --dry                        # 只打印 ffmpeg 命令，不执行
  python extract_frames.py --start 00:00:05 --duration 30   # 只抽 5s 起 30s 片段

环境：ffmpeg（任意较新版本；Windows 可用 winget install Gyan.FFmpeg 或把 ffmpeg.exe 放进 PATH）
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

# ==================== 配置区（相对本脚本所在目录，可用命令行覆盖） ====================
HERE       = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR  = os.path.join(HERE, "data", "video")     # 原始视频所在目录（.mp4 / .mov / .avi / .mkv）
FRAMES_DIR = os.path.join(HERE, "data", "frames_490")  # 抽帧输出目录（质检脚本的 IMG_DIR）
VIDEO_EXT  = ("*.mp4", "*.mov", "*.avi", "*.mkv", "*.MP4", "*.MOV")

FPS        = 10        # 抽帧帧率（报告 5.3：10 fps，约 50 s 素材 -> 499 帧）
JPEG_Q     = 2         # JPEG 质量（ffmpeg -q:v，2 接近无损；越大越糊，1~31）
SCALE      = None      # 可选缩放，如 "1920:1080"；None = 保持原分辨率
PREFIX     = "%04d"    # 输出文件名前缀：0001.jpg、0002.jpg ...（ffmpeg image2 的 %04d 写法）
FFMPEG     = None      # 手动指定 ffmpeg 路径；None = 自动探测（环境变量 FFMPEG -> PATH）
# =================================================================================


def find_ffmpeg():
    """返回 ffmpeg 可执行文件路径；找不到返回 None。"""
    if FFMPEG:
        return FFMPEG if os.path.isfile(FFMPEG) else shutil.which(FFMPEG)
    env = os.environ.get("FFMPEG")
    if env and (os.path.isfile(env) or shutil.which(env)):
        return env if os.path.isfile(env) else shutil.which(env)
    return shutil.which("ffmpeg")


def build_cmd(ffmpeg, video, out_pattern, fps, start=None, duration=None, scale=None):
    """拼 ffmpeg 抽帧命令：-vf fps=N -> -q:v JPEG 质量 -> 输出 pattern。"""
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    if start:
        cmd += ["-ss", str(start)]          # 放在 -i 之前：快速定位
    cmd += ["-i", video]
    if duration:
        cmd += ["-t", str(duration)]
    vf = ["fps=%s" % fps]
    if scale:
        vf.append("scale=%s" % scale)
    cmd += ["-vf", ",".join(vf), "-q:v", str(JPEG_Q), out_pattern]
    return cmd


def count_frames(frames_dir):
    """统计输出目录里的 jpg/png 数量。"""
    n = 0
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        n += len(glob.glob(os.path.join(frames_dir, ext)))
    return n


def main():
    # Windows 控制台默认 GBK，打印中文时若遇到非 GBK 字符会抛 UnicodeEncodeError；尽量切 UTF-8
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="视频抽帧：固定帧率抽成逐帧 JPG（默认 10 fps）")
    ap.add_argument("--video", default=None, help="只处理单个视频文件（默认：VIDEO_DIR 下全部）")
    ap.add_argument("--out", default=FRAMES_DIR, help="输出目录（默认 %s）" % FRAMES_DIR)
    ap.add_argument("--fps", type=float, default=FPS, help="抽帧帧率（默认 %s）" % FPS)
    ap.add_argument("--start", default=None, help="起始时间，如 00:00:05 或 5（秒）")
    ap.add_argument("--duration", default=None, help="截取时长，如 30 或 00:00:30")
    ap.add_argument("--scale", default=SCALE, help="可选缩放，如 1920:1080")
    ap.add_argument("--dry", action="store_true", help="只打印命令，不执行")
    ap.add_argument("--list", action="store_true", help="只列出将要处理的视频")
    args = ap.parse_args()

    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        print("找不到 ffmpeg。请先安装：")
        print("  Windows:  winget install Gyan.FFmpeg   （或把 ffmpeg.exe 放进 PATH）")
        print("  Linux:    sudo apt install ffmpeg")
        print("  macOS:    brew install ffmpeg")
        print("也可以设置环境变量 FFMPEG 指向 ffmpeg.exe，或在脚本顶部 FFMPEG 里写死路径。")
        return 1
    print("ffmpeg    :", ffmpeg)

    videos = []
    if args.video:
        if not os.path.isfile(args.video):
            print("找不到视频文件：%s" % args.video)
            return 1
        videos = [os.path.abspath(args.video)]
    else:
        for ext in VIDEO_EXT:
            videos += glob.glob(os.path.join(VIDEO_DIR, ext))
        videos = sorted(set(videos))

    if not videos:
        print("未找到视频（VIDEO_DIR = %s）。用 --video 指定单个文件。" % VIDEO_DIR)
        return 1
    print("视频数    :", len(videos))
    for v in videos:
        print("  -", v)
    if args.list:
        return 0

    os.makedirs(args.out, exist_ok=True)
    for v in videos:
        stem = os.path.splitext(os.path.basename(v))[0]
        # 多视频时每个视频一个子目录，避免文件名相互覆盖
        out_dir = args.out if len(videos) == 1 else os.path.join(args.out, stem)
        os.makedirs(out_dir, exist_ok=True)
        pattern = os.path.join(out_dir, PREFIX + ".jpg")
        cmd = build_cmd(ffmpeg, v, pattern, args.fps, args.start, args.duration, args.scale)
        print("\n" + "=" * 70)
        print("【抽帧 %s -> %s（fps=%s）】" % (os.path.basename(v), out_dir, args.fps))
        print(" ".join('"%s"' % c if " " in c else c for c in cmd))
        print("=" * 70)
        if args.dry:
            continue
        subprocess.run(cmd, check=True)
        print("  输出帧数：%d" % count_frames(out_dir))

    if args.dry:
        print("\n[dry-run] 未实际执行。去掉 --dry 正式运行。")
    else:
        print("\n完成。输出目录：%s（%d 张）" % (args.out, count_frames(args.out)))
        print("下一步：确认文件名/张数（如与报告不一致，用 --start/--duration 截取片段），")
        print("然后运行 quality_filter.py 做四指标质检。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
