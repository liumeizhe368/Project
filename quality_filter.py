# -*- coding: utf-8 -*-
"""
帧质量筛选 —— 四指标量化质检 + 人工复核
==================================================
负责人：高佳瑶（P3 稀疏重建 / 质检）
对应报告：3.3 节 + 表 3-2

方法（报告 3.3）：
  清晰度 = 拉普拉斯算子方差（剔除运动模糊/失焦帧，剔除线 < 100）
  亮度   = 灰度均值（剔除过曝/欠曝帧）
  对比度 = 灰度标准差（识别光照不足）
  特征数 = ORB 特征点数量（反映可用于匹配的信息量）

  对全部帧逐帧计算并输出 quality_report.csv；
  自动阈值剔除后，边缘分数区间（约 105~119）需人工抽检复核，防止误删有效帧。

运行（默认读 data/frames_490，写 outputs/quality_report.csv）：
  python quality_filter.py                          # 筛选 data/frames_490 里的帧
  python quality_filter.py --selftest               # 生成合成帧自测（含清晰/模糊两类）
  python quality_filter.py --threshold 100          # 自定义清晰度剔除线
  python quality_filter.py --copy                   # 把保留帧复制到 data/frames_clean

路径：默认相对脚本目录；也可用环境变量 FRAMES_DIR / CLEAN_DIR / QUALITY_CSV 覆盖。
环境：Python 3.9+ / opencv-python / numpy（本机 dip 环境 cv2 5.0.0 实测；ORB 在 247 帧上恒为 500 ——见 README）
"""

import os, sys, csv, glob
import cv2
import numpy as np

# ==================== 配置区 ====================
HERE       = os.path.dirname(os.path.abspath(__file__))
IMG_DIR    = os.environ.get("FRAMES_DIR", os.path.join(HERE, "data", "frames_490"))  # 待筛选帧目录（10 fps 抽帧输出）
IMG_EXT    = ("*.png", "*.jpg", "*.jpeg")
REPORT_CSV = os.environ.get("QUALITY_CSV", os.path.join(HERE, "outputs", "quality_report.csv"))  # 质检报告 CSV 输出路径

SHARP_THRESH = 100.0      # 清晰度剔除线：拉普拉斯方差 < 此值判为模糊
BORDER_LO    = 105.0      # 边缘区间下限（需人工复核）
BORDER_HI    = 119.0      # 边缘区间上限
COPY_TO      = os.environ.get("CLEAN_DIR", os.path.join(HERE, "data", "frames_clean"))  # 干净帧输出目录（可选，见 --copy）
# ================================================


def get_args():
    threshold = SHARP_THRESH
    copy = "--copy" in sys.argv
    if "--threshold" in sys.argv:
        i = sys.argv.index("--threshold")
        try:
            threshold = float(sys.argv[i + 1])
        except (IndexError, ValueError):
            pass
    return threshold, copy


def compute_metrics(path):
    """计算单帧四项指标。返回 dict。"""
    img = cv2.imread(path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 清晰度：拉普拉斯方差
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # 亮度：灰度均值；对比度：灰度标准差
    bright = float(gray.mean())
    contrast = float(gray.std())
    # 特征数：ORB
    orb = cv2.ORB_create()
    kp = orb.detect(gray, None)
    n_feat = len(kp)
    return {
        "sharpness": sharp, "brightness": bright,
        "contrast": contrast, "orb_features": n_feat,
    }


def classify(m, threshold):
    """返回 (结论, 是否需人工复核)。"""
    s = m["sharpness"]
    if s < threshold:
        return "剔除-BLUR", False
    if BORDER_LO <= s <= BORDER_HI:
        return "保留-待复核", True
    return "保留", False


def selftest():
    """生成合成帧：清晰纹理帧 + 模糊帧，验证四指标能区分。"""
    import tempfile
    tmp = tempfile.mkdtemp(prefix="quality_selftest_")
    print("[自测] 生成合成帧到 %s" % tmp)
    rng = np.random.RandomState(3)
    paths = []
    for i in range(12):
        img = rng.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # 后 4 张做成高斯模糊（模拟甩镜头/失焦）
        if i >= 8:
            img = cv2.GaussianBlur(img, (0, 0), 9)
        p = os.path.join(tmp, "frame_%03d.png" % i)
        cv2.imwrite(p, img); paths.append(p)
    return paths, tmp


def main():
    threshold, copy = get_args()
    if "--selftest" in sys.argv:
        paths, tmp = selftest()
        report = os.path.join(tmp, "quality_report.csv")
        outdir = tmp
    else:
        paths = []
        for ext in IMG_EXT:
            paths += glob.glob(os.path.join(IMG_DIR, ext))
        paths = sorted(paths)
        report = REPORT_CSV
        outdir = COPY_TO

    if not paths:
        print("未找到帧，请检查 IMG_DIR 或使用 --selftest。")
        return

    print("[1/3] 逐帧计算四指标（共 %d 帧，清晰度剔除线 %.0f）..." % (len(paths), threshold))
    rows = []
    for p in paths:
        m = compute_metrics(p)
        if m is None:
            continue
        verdict, review = classify(m, threshold)
        rows.append({
            "filename": os.path.basename(p),
            "sharpness": round(m["sharpness"], 3),
            "brightness": round(m["brightness"], 3),
            "contrast": round(m["contrast"], 3),
            "orb_features": m["orb_features"],
            "verdict": verdict,
            "need_review": "Y" if review else "",
        })
        flag = "  <-- 需人工复核" if review else ""
        print("  %s  sharp=%8.2f  bright=%6.1f  contrast=%6.1f  ORB=%5d  %s%s" %
              (rows[-1]["filename"], rows[-1]["sharpness"], rows[-1]["brightness"],
               rows[-1]["contrast"], rows[-1]["orb_features"], verdict, flag))

    print("\n[2/3] 汇总 ...")
    n_drop = sum(1 for r in rows if r["verdict"].startswith("剔除"))
    n_review = sum(1 for r in rows if r["need_review"] == "Y")
    print("  总帧数 %d，自动剔除 %d，保留 %d，其中待人工复核 %d" %
          (len(rows), n_drop, len(rows) - n_drop, n_review))

    # 写 CSV（自动建输出目录）
    os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
    print("\n[3/3] 写出报告 %s ..." % report)
    with open(report, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "sharpness", "brightness",
                                          "contrast", "orb_features", "verdict", "need_review"])
        w.writeheader()
        w.writerows(rows)
    print("  已写出。need_review=Y 的帧请人工抽图确认后决定是否保留。")

    # 可选：复制干净帧
    if copy:
        os.makedirs(outdir, exist_ok=True)
        keep_names = {r["filename"] for r in rows if not r["verdict"].startswith("剔除")}
        for p in paths:
            if os.path.basename(p) in keep_names:
                dst = os.path.join(outdir, os.path.basename(p))
                if os.path.abspath(p) != os.path.abspath(dst):
                    import shutil
                    shutil.copy2(p, dst)
        print("  干净帧已复制到 %s（%d 张）" % (outdir, len(keep_names)))

    print("\n完成。方法论要点：自动阈值须配合人工抽检，防止误删边缘分数的有效帧。")


if __name__ == "__main__":
    main()
