# -*- coding: utf-8 -*-
"""
P1 相机标定 —— 张正友棋盘格标定法
==================================================
负责人：刘美喆（P1 标定 / P3 稠密重建）
对应报告：3.1 节 + 表 3-1

路径配置：脚本默认读同目录 data/calib（标定图），结果写 outputs/camera_intrinsics.json；
都可用环境变量（CALIB_DIR / CALIB_OUT）或命令行 --img-dir / --out 覆盖。

功能：
  1. 读取多张棋盘格标定图并校验分辨率一致性
  2. OpenCV 检测角点 + 亚像素精化
  3. 迭代剔除重投影误差大的坏样本
  4. 计算内参 / 畸变系数 / 重投影 RMS，并检查异常值（fx/fy 比例、大畸变、高 RMS）
  5. 内参跨分辨率缩放（支持 stretch=兼容报告旧口径 / crop=等比中心裁切推荐）
  6. 导出 JSON + COLMAP FULL_OPENCV 12 参数

运行示例：
  python P1_camera_calibration.py                                      # 默认 stretch 兼容旧口径
  python P1_camera_calibration.py --scale-mode crop                    # 4:3 -> 16:9 推荐等比裁切缩放
  python P1_camera_calibration.py --img-dir data/calib --out outputs/camera_intrinsics.json
  python P1_camera_calibration.py --pattern 8x5 --square-mm 22 --video-size 1920x1080
  python P1_camera_calibration.py --selftest                           # 生成合成棋盘格自测

环境：Python 3.9+ / opencv-python / numpy
"""

import argparse
import glob
import json
import os
import sys
import tempfile

import cv2
import numpy as np

# ==================== 配置区（可用环境变量 / 命令行覆盖） ====================
HERE      = os.path.dirname(os.path.abspath(__file__))
IMG_DIR   = os.environ.get("CALIB_DIR", os.path.join(HERE, "data", "calib"))
IMG_EXT   = ("*.png", "*.jpg", "*.jpeg")

# 标定板规格（报告：9×6 棋盘格，内角点 8×5，格边长 22 mm）
PATTERN   = (8, 5)       # 内角点数量 (列, 行)
SQUARE_MM = 22.0

# 标定图默认尺寸 / 目标视频分辨率（报告表 3-1）
CALIB_W, CALIB_H = 1706, 1280
VIDEO_W, VIDEO_H = 1920, 1080

# 迭代剔除策略（实跑：检出 11 张 → 剔除 4 张 → 保留 7 张）
REJECT_RATIO   = 0.4    # 每轮剔除重投影误差最大的前 40%
MAX_REJECT     = 6      # 最多剔除张数
MIN_KEEP       = 6      # 至少保留张数
OUT_JSON       = os.environ.get("CALIB_OUT", os.path.join(HERE, "outputs", "camera_intrinsics.json"))
# ================================================


def parse_pair(text, sep="x", conv=int):
    parts = text.lower().split(sep)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("格式应为 A%sB，收到 %r" % (sep, text))
    return conv(parts[0]), conv(parts[1])


def parse_args():
    ap = argparse.ArgumentParser(description="P1 相机标定（张正友棋盘格）")
    ap.add_argument("--img-dir", default=IMG_DIR, help="标定图目录（默认 %s）" % IMG_DIR)
    ap.add_argument("--out", default=OUT_JSON, help="输出 JSON 路径（默认 %s）" % OUT_JSON)
    ap.add_argument("--pattern", default="%dx%d" % PATTERN, help="内角点行列数，如 8x5")
    ap.add_argument("--square-mm", type=float, default=SQUARE_MM, help="棋盘格边长 mm（默认 %.1f）" % SQUARE_MM)
    ap.add_argument("--video-size", default="%dx%d" % (VIDEO_W, VIDEO_H), help="目标视频分辨率，如 1920x1080")
    ap.add_argument("--scale-mode", choices=("stretch", "crop"), default="stretch",
                    help="跨分辨率缩放模式：stretch=按 x/y 独立缩放（兼容报告旧口径）；crop=等比缩放并假设中心裁切（4:3->16:9 推荐）")
    ap.add_argument("--min-keep", type=int, default=MIN_KEEP, help="迭代剔除最少保留张数（默认 %d）" % MIN_KEEP)
    ap.add_argument("--max-reject", type=int, default=MAX_REJECT, help="迭代剔除最多剔除张数（默认 %d）" % MAX_REJECT)
    ap.add_argument("--selftest", action="store_true", help="生成合成棋盘格自测")
    return ap.parse_args()


def find_corners(gray, pattern):
    """检测棋盘格角点 + 亚像素精化。返回 (retval, corners) 或 (False, None)。"""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not ok:
        ok, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH)
    if ok:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return ok, corners


def calibrate(objects, image_points, image_size):
    """标定一次，返回 (rms, mtx, dist, rvecs, tvecs, per_image_error)。"""
    rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objects, image_points, image_size, None, None)
    per_err = []
    for i in range(len(objects)):
        proj, _ = cv2.projectPoints(objects[i], rvecs[i], tvecs[i], mtx, dist)
        err = float(np.linalg.norm(image_points[i] - proj.reshape(-1, 2), axis=1).mean())
        per_err.append(err)
    return rms, mtx, dist, rvecs, tvecs, per_err


def iterative_calibrate(objects, image_points, image_size,
                        min_keep=MIN_KEEP, max_reject=MAX_REJECT):
    """迭代剔除坏样本后标定。返回标定结果与保留索引。"""
    obj = list(objects)
    ipts = list(image_points)
    idx = list(range(len(objects)))
    rejected = []
    for _ in range(20):
        rms, mtx, dist, rvecs, tvecs, per_err = calibrate(obj, ipts, image_size)
        if len(obj) <= min_keep or len(rejected) >= max_reject:
            break
        n_drop = min(max(1, int(len(obj) * REJECT_RATIO)), max_reject - len(rejected))
        if n_drop <= 0 or len(obj) - n_drop < min_keep:
            break
        worst = sorted(range(len(obj)), key=lambda k: per_err[k], reverse=True)[:n_drop]
        print("  剔除 %d 张高误差样本：索引 %s（误差 %s）" %
              (n_drop, [idx[k] for k in worst],
               [round(per_err[k], 2) for k in worst]))
        for k in sorted(worst, reverse=True):
            rejected.append(idx.pop(k))
            obj.pop(k)
            ipts.pop(k)
    rms, mtx, dist, rvecs, tvecs, per_err = calibrate(obj, ipts, image_size)
    return rms, mtx, dist, idx, rejected, per_err


def scale_intrinsics(mtx, dist, size=None, video_size=(VIDEO_W, VIDEO_H), mode="stretch"):
    """内参跨分辨率缩放。
    - stretch：x 乘 width 比例，y 乘 height 比例（兼容报告旧口径，但非等比时会导致 fx != fy）。
    - crop：假设视频模式是对标定传感器画幅做等比缩放 + 中心裁切（4:3 -> 16:9 常见），保持像素长宽比。
    """
    cw, ch = size if size else (CALIB_W, CALIB_H)
    vw, vh = video_size
    m = mtx.copy()
    if mode == "crop":
        s = max(vw / cw, vh / ch)
        # 先等比缩放到覆盖目标分辨率，再扣除中心裁切偏移
        crop_x = (cw * s - vw) / 2.0
        crop_y = (ch * s - vh) / 2.0
        m[0, 0] *= s
        m[1, 1] *= s
        m[0, 2] = m[0, 2] * s - crop_x
        m[1, 2] = m[1, 2] * s - crop_y
    else:
        sx = vw / cw
        sy = vh / ch
        m[0, 0] *= sx
        m[1, 1] *= sy
        m[0, 2] *= sx
        m[1, 2] *= sy
    return m, dist.copy()


def to_colmap_params(mtx, dist):
    """导出 COLMAP FULL_OPENCV 的 12 个参数，顺序与 COLMAP 一致：
       fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6
    OpenCV 的 calibrateCamera 返回 k1,k2,p1,p2,k3 共 5 个畸变系数，
    FULL_OPENCV 还多 k4,k5,k6 三个高阶径向系数（无观测时补 0）。
    """
    d = list(np.asarray(dist).ravel()) + [0.0] * 6
    vals = [mtx[0, 0], mtx[1, 1], mtx[0, 2], mtx[1, 2],
            d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]
    assert len(vals) == 12, "FULL_OPENCV 需要 12 个参数，当前 %d" % len(vals)
    return ",".join("%.6f" % v for v in vals)


def load_images(paths, pattern, square_mm):
    """读取图片并检测角点，同时校验所有图片尺寸一致性。"""
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    objects, image_points, size = [], [], None
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print("  [跳过] 无法读取：%s" % os.path.basename(p))
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cur_size = (gray.shape[1], gray.shape[0])
        if size is None:
            size = cur_size
        elif cur_size != size:
            print("  [跳过] 尺寸不一致 %s（期望 %s）：%s"
                  % (cur_size, size, os.path.basename(p)))
            continue
        ok, corners = find_corners(gray, pattern)
        if ok:
            objects.append(objp)
            image_points.append(corners)
            print("  [OK] %s" % os.path.basename(p))
        else:
            print("  [跳过] 未检出角点：%s" % os.path.basename(p))
    return objects, image_points, size


def warn_if_suspicious(rms, mtx_v, dist_v, calib_size, video_size, scale_mode):
    """对标定质量异常项打印提示。"""
    warnings = []
    if rms > 1.0:
        warnings.append("重投影 RMS = %.4f px (>1.0 px)，建议补拍更均匀/清晰的棋盘格图像。" % rms)
    fx, fy = float(mtx_v[0, 0]), float(mtx_v[1, 1])
    if fy > 0 and abs(fx / fy - 1.0) > 0.05:
        if scale_mode == "crop":
            warnings.append(
                "目标分辨率下 fx/fy=%.3f（偏差超过 5%%）。当前已使用 --scale-mode=crop，"
                "偏差来自原始标定内参本身，建议补拍更均匀/多角度的棋盘格图。" % (fx / fy)
            )
        else:
            warnings.append(
                "目标分辨率下 fx/fy=%.3f（偏差超过 5%%）。当前 --scale-mode=%s，"
                "若标定图(%s)与视频(%s)为裁切关系，建议改用 --scale-mode crop。"
                % (fx / fy, scale_mode, calib_size, video_size)
            )
    d = np.asarray(dist_v).ravel()
    if len(d) >= 5 and (abs(d[1]) > 2.0 or abs(d[4]) > 5.0):
        warnings.append(
            "高阶畸变系数偏大 (k2=%.3f, k3=%.3f)，可能过拟合；"
            "COLMAP 稀疏重建时建议允许优化内参或复核标定质量。" % (d[1], d[4])
        )
    if warnings:
        print("\n[标定质量提示]")
        for w in warnings:
            print("  - " + w)


def selftest(pattern):
    """生成带透视变换的合成棋盘格（多姿态），验证检测->标定->缩放全流程。"""
    tmp = tempfile.mkdtemp(prefix="calib_selftest_")
    print("[自测] 生成带透视的合成棋盘格到 %s" % tmp)
    W, H = 640, 480
    cell = 60
    bw, bh = (pattern[0] + 1) * cell, (pattern[1] + 1) * cell
    board = np.ones((bh, bw), np.uint8) * 255
    for r in range(pattern[1] + 1):
        for c in range(pattern[0] + 1):
            if (r + c) % 2 == 0:
                board[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = 0
    src = np.float32([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]])
    rng = np.random.RandomState(7)
    paths = []
    for i in range(15):
        cx, cy = W / 2.0, H / 2.0
        halfw = rng.uniform(200, 280)
        halfh = rng.uniform(150, 210)
        jitter = 24
        dst = np.float32([
            [cx - halfw + rng.uniform(-jitter, jitter), cy - halfh + rng.uniform(-jitter, jitter)],
            [cx + halfw + rng.uniform(-jitter, jitter), cy - halfh + rng.uniform(-jitter, jitter)],
            [cx + halfw + rng.uniform(-jitter, jitter), cy + halfh + rng.uniform(-jitter, jitter)],
            [cx - halfw + rng.uniform(-jitter, jitter), cy + halfh + rng.uniform(-jitter, jitter)],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        warp = cv2.warpPerspective(board, M, (W, H), borderValue=255)
        img = cv2.cvtColor(warp, cv2.COLOR_GRAY2BGR)
        p = os.path.join(tmp, "syn_%02d.png" % i)
        cv2.imwrite(p, img)
        paths.append(p)
    return paths, (W, H)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args()
    pattern = parse_pair(args.pattern, "x", int)
    video_size = parse_pair(args.video_size, "x", int)

    if args.selftest:
        paths, size_hint = selftest(pattern)
    else:
        paths = []
        for ext in IMG_EXT:
            paths += glob.glob(os.path.join(args.img_dir, ext))
        paths = sorted(set(paths))
        size_hint = None

    if not paths:
        print("未找到标定图，请检查 --img-dir（%s）或使用 --selftest。" % args.img_dir)
        return 1

    print("\n[1/4] 检测 %d 张标定图角点（内角点 %s，格长 %.1f mm）..."
          % (len(paths), pattern, args.square_mm))
    objects, image_points, size = load_images(paths, pattern, args.square_mm)
    if not objects:
        print("没有任何图成功检出角点，退出。")
        return 1
    if size is None:
        size = size_hint or (CALIB_W, CALIB_H)
    print("  成功检出 %d 张，图像尺寸 %s" % (len(objects), size))

    print("\n[2/4] 迭代剔除坏样本并标定 ...")
    rms, mtx, dist, keep, rejected, _ = iterative_calibrate(
        objects, image_points, size,
        min_keep=args.min_keep, max_reject=args.max_reject,
    )
    print("  保留 %d 张，剔除 %d 张；重投影 RMS = %.4f px" %
          (len(keep), len(rejected), rms))

    print("\n[3/4] 内参跨分辨率缩放 %s -> %s（mode=%s）..."
          % (size, video_size, args.scale_mode))
    mtx_v, dist_v = scale_intrinsics(mtx, dist, size, video_size=video_size, mode=args.scale_mode)
    print("  标定分辨率内参：fx=%.2f fy=%.2f cx=%.2f cy=%.2f" %
          (mtx[0, 0], mtx[1, 1], mtx[0, 2], mtx[1, 2]))
    print("  视频分辨率内参：fx=%.2f fy=%.2f cx=%.2f cy=%.2f" %
          (mtx_v[0, 0], mtx_v[1, 1], mtx_v[0, 2], mtx_v[1, 2]))
    print("  主点校验：cx≈%.0f, cy≈%.0f（应接近几何中心 %.0f, %.0f）" %
          (mtx_v[0, 2], mtx_v[1, 2], video_size[0] / 2, video_size[1] / 2))

    warn_if_suspicious(rms, mtx_v, dist_v, size, video_size, args.scale_mode)

    print("\n[4/4] 导出结果 ...")
    result = {
        "pattern": list(pattern),
        "square_mm": args.square_mm,
        "calib_size": list(size),
        "video_size": list(video_size),
        "scale_mode": args.scale_mode,
        "rms_px": round(rms, 6),
        "kept_images": len(keep),
        "rejected_images": len(rejected),
        "calib_intrinsics": mtx.tolist(),
        "calib_distortion": dist.ravel().tolist(),
        "video_intrinsics": mtx_v.tolist(),
        "video_distortion": dist_v.ravel().tolist(),
        "colmap_full_opencv_params": to_colmap_params(mtx_v, dist_v),
    }
    out = args.out if not args.selftest else os.path.join(
        os.path.dirname(paths[0]), "camera_intrinsics.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("  已导出：%s" % out)
    print("  COLMAP FULL_OPENCV 参数：%s" % result["colmap_full_opencv_params"])
    print("\n完成。P3_sparse_reconstruction.py 会自动优先读取 outputs/camera_intrinsics.json。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
