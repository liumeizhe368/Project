# -*- coding: utf-8 -*-
"""
帧质量筛选 —— 四指标量化质检 + 人工复核
==================================================
负责人：刘美喆（质检与重建：帧质量筛选）

指标说明：
  清晰度 = 拉普拉斯算子方差（剔除运动模糊/失焦帧，剔除线 < 100）
  亮度   = 灰度均值（可选阈值剔除过曝/欠曝帧）
  对比度 = 灰度标准差（可选阈值识别光照不足）
  特征数 = ORB 特征点数量（默认上限 500；如需区分度可传 --orb-features 5000）

  对全部（或按 --step 隔帧采样的）帧逐帧计算并输出 quality_report.csv；
  自动阈值剔除后，边缘分数区间（默认 105~119）需人工抽检复核，防止误删有效帧。

运行示例：
  python quality_filter.py                              # 筛选 data/frames_490 全部帧
  python quality_filter.py --step 2 --copy --keep-all   # 从 493 帧中取全部 247 张奇数帧复制到 data/frames_clean
  python quality_filter.py --step 2 --copy              # 取奇数编号 247 帧并仅复制未标记剔除的帧
  python quality_filter.py --orb-features 5000          # 提高 ORB 上限以获得特征数区分度
  python quality_filter.py --min-brightness 40 --max-brightness 215 --min-contrast 20
  python quality_filter.py --selftest                   # 生成合成帧自测（含清晰/模糊两类）

路径：默认相对脚本目录；可用环境变量 FRAMES_DIR / CLEAN_DIR / QUALITY_CSV 或命令行参数覆盖。
环境：Python 3.9+ / opencv-python / numpy
"""

import argparse
import csv
import glob
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

# ==================== 配置区 ====================
HERE       = os.path.dirname(os.path.abspath(__file__))
IMG_DIR    = os.environ.get("FRAMES_DIR", os.path.join(HERE, "data", "frames_490"))  # 待筛选帧目录
IMG_EXT    = ("*.png", "*.jpg", "*.jpeg")
REPORT_CSV = os.environ.get("QUALITY_CSV", os.path.join(HERE, "outputs", "quality_report.csv"))
COPY_TO    = os.environ.get("CLEAN_DIR", os.path.join(HERE, "data", "frames_clean"))

SHARP_THRESH = 100.0      # 清晰度剔除线：拉普拉斯方差 < 此值判为模糊
BORDER_LO    = 105.0      # 边缘区间下限（需人工复核）
BORDER_HI    = 119.0      # 边缘区间上限
ORB_DEFAULT  = 500        # 默认 500（高分辨率纹理丰富时易饱和，可用 --orb-features 5000）
# ================================================


def parse_args():
    ap = argparse.ArgumentParser(description="帧质量筛选：四指标量化质检 + 人工复核")
    ap.add_argument("--img-dir", default=IMG_DIR, help="待筛选图像目录（默认 %s）" % IMG_DIR)
    ap.add_argument("--out", default=REPORT_CSV, help="输出 CSV 路径（默认 %s）" % REPORT_CSV)
    ap.add_argument("--copy-to", default=COPY_TO, help="保留帧复制目标目录（配合 --copy）")
    ap.add_argument("--copy", action="store_true", help="把帧复制到 --copy-to 目录（默认仅复制未剔除帧，配合 --keep-all 复制全部采样帧）")
    ap.add_argument("--keep-all", action="store_true",
                    help="配合 --copy 使用：复制采样后的全部帧（如保留全部 247 张奇数帧进入三维重建）")
    ap.add_argument("--threshold", type=float, default=SHARP_THRESH,
                    help="清晰度剔除线（默认 %.1f）" % SHARP_THRESH)
    ap.add_argument("--border-lo", type=float, default=BORDER_LO,
                    help="人工复核区间下限（默认 %.1f）" % BORDER_LO)
    ap.add_argument("--border-hi", type=float, default=BORDER_HI,
                    help="人工复核区间上限（默认 %.1f）" % BORDER_HI)
    ap.add_argument("--step", type=int, default=1,
                    help="隔帧采样步长：1=全部帧，2=奇数帧(0001/0003/...)，可复现 493->247")
    ap.add_argument("--orb-features", type=int, default=ORB_DEFAULT,
                    help="ORB 最大特征点数（默认 %d；建议高分辨率用 5000）" % ORB_DEFAULT)
    ap.add_argument("--min-brightness", type=float, default=None,
                    help="最低亮度阈值（灰度均值，可选；设置后低于则剔除）")
    ap.add_argument("--max-brightness", type=float, default=None,
                    help="最高亮度阈值（灰度均值，可选；设置后高于则剔除）")
    ap.add_argument("--min-contrast", type=float, default=None,
                    help="最低对比度阈值（灰度标准差，可选；设置后低于则剔除）")
    ap.add_argument("--min-orb", type=int, default=None,
                    help="最低 ORB 特征数阈值（可选；设置后低于则剔除）")
    ap.add_argument("--selftest", action="store_true", help="生成合成帧自测")
    return ap.parse_args()


def compute_metrics(path, orb):
    """计算单帧四项指标。返回 dict 或 None。"""
    img = cv2.imread(path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bright = float(gray.mean())
    contrast = float(gray.std())
    kp = orb.detect(gray, None)
    return {
        "sharpness": sharp,
        "brightness": bright,
        "contrast": contrast,
        "orb_features": len(kp),
    }


def classify(m, threshold, border_lo, border_hi,
             min_brightness=None, max_brightness=None,
             min_contrast=None, min_orb=None):
    """返回 (结论, 是否需人工复核)。"""
    reasons = []
    if m["sharpness"] < threshold:
        reasons.append("BLUR")
    if min_brightness is not None and m["brightness"] < min_brightness:
        reasons.append("DARK")
    if max_brightness is not None and m["brightness"] > max_brightness:
        reasons.append("OVEREXP")
    if min_contrast is not None and m["contrast"] < min_contrast:
        reasons.append("LOWCONT")
    if min_orb is not None and m["orb_features"] < min_orb:
        reasons.append("LOWFEAT")

    if reasons:
        return "剔除-" + "/".join(reasons), False
    if border_lo <= m["sharpness"] <= border_hi:
        return "保留-待复核", True
    return "保留", False


def selftest():
    """生成合成帧：清晰纹理帧 + 模糊帧，验证四指标能区分。"""
    tmp = tempfile.mkdtemp(prefix="quality_selftest_")
    print("[自测] 生成合成帧到 %s" % tmp)
    rng = np.random.RandomState(3)
    paths = []
    for i in range(12):
        img = rng.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        if i >= 8:
            img = cv2.GaussianBlur(img, (0, 0), 9)
        p = os.path.join(tmp, "frame_%03d.png" % i)
        cv2.imwrite(p, img)
        paths.append(p)
    return paths, tmp


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args()
    if args.step < 1:
        print("参数错误：--step 必须 >= 1。")
        return 1
    if args.threshold > args.border_lo:
        print("[提示] 清晰度阈值 (%.1f) 高于复核下限 (%.1f)，低于 %.1f 的帧将直接剔除。"
              % (args.threshold, args.border_lo, args.threshold))

    if args.selftest:
        paths, tmp = selftest()
        report = os.path.join(tmp, "quality_report.csv")
        outdir = tmp
    else:
        paths = []
        for ext in IMG_EXT:
            paths += glob.glob(os.path.join(args.img_dir, ext))
        paths = sorted(set(paths))
        report = args.out
        outdir = args.copy_to

    if not paths:
        print("未找到帧，请检查 --img-dir（%s）或使用 --selftest。" % args.img_dir)
        return 1

    if args.step > 1:
        total_before = len(paths)
        paths = paths[::args.step]
        print("[采样] step=%d：%d 帧 -> %d 帧（首帧 %s，末帧 %s）"
              % (args.step, total_before, len(paths),
                 os.path.basename(paths[0]), os.path.basename(paths[-1])))

    orb = cv2.ORB_create(nfeatures=args.orb_features)
    print("[1/3] 逐帧计算四指标（共 %d 帧，清晰度剔除线 %.1f，ORB 上限 %d）..."
          % (len(paths), args.threshold, args.orb_features))
    rows = []
    for p in paths:
        m = compute_metrics(p, orb)
        if m is None:
            print("  [跳过] 无法读取：%s" % os.path.basename(p))
            continue
        verdict, review = classify(
            m, args.threshold, args.border_lo, args.border_hi,
            min_brightness=args.min_brightness,
            max_brightness=args.max_brightness,
            min_contrast=args.min_contrast,
            min_orb=args.min_orb,
        )
        row = {
            "filename": os.path.basename(p),
            "sharpness": round(m["sharpness"], 3),
            "brightness": round(m["brightness"], 3),
            "contrast": round(m["contrast"], 3),
            "orb_features": m["orb_features"],
            "verdict": verdict,
            "need_review": "Y" if review else "",
        }
        rows.append(row)
        flag = "  <-- 需人工复核" if review else ""
        print("  %s  sharp=%8.2f  bright=%6.1f  contrast=%6.1f  ORB=%5d  %s%s" %
              (row["filename"], row["sharpness"], row["brightness"],
               row["contrast"], row["orb_features"], verdict, flag))

    if not rows:
        print("没有成功处理的图像，退出。")
        return 1

    print("\n[2/3] 汇总 ...")
    n_drop = sum(1 for r in rows if r["verdict"].startswith("剔除"))
    n_review = sum(1 for r in rows if r["need_review"] == "Y")
    print("  总帧数 %d，自动剔除 %d，保留 %d，其中待人工复核 %d" %
          (len(rows), n_drop, len(rows) - n_drop, n_review))

    n_saturated = sum(1 for r in rows if r["orb_features"] >= args.orb_features)
    if n_saturated == len(rows):
        print("  [提示] 全部 %d 帧的 ORB 特征数均达到上限 %d（无区分度）。"
              "如需更准确的纹理评估，可重跑时加 --orb-features 5000。" % (len(rows), args.orb_features))

    os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
    print("\n[3/3] 写出报告 %s ..." % report)
    with open(report, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "sharpness", "brightness",
                                          "contrast", "orb_features", "verdict", "need_review"])
        w.writeheader()
        w.writerows(rows)
    print("  已写出。need_review=Y 的帧请人工抽图确认后决定是否保留。")

    if args.copy:
        os.makedirs(outdir, exist_ok=True)
        if args.keep_all:
            keep_names = {r["filename"] for r in rows}
        else:
            keep_names = {r["filename"] for r in rows if not r["verdict"].startswith("剔除")}
        for p in paths:
            if os.path.basename(p) in keep_names:
                dst = os.path.join(outdir, os.path.basename(p))
                if os.path.abspath(p) != os.path.abspath(dst):
                    shutil.copy2(p, dst)
        label = "全部采样帧" if args.keep_all else "筛选后保留帧"
        print("  %s已复制到 %s（%d 张）" % (label, outdir, len(keep_names)))

    print("\n完成。方法论要点：自动阈值须配合人工抽检，防止误删边缘分数的有效帧。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
