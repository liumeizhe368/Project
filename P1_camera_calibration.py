# -*- coding: utf-8 -*-
"""
P1 相机标定 —— 张正友棋盘格标定法
==================================================
负责人：刘美喆（P1 标定 / P3 稠密重建）
对应报告：3.1 节 + 表 3-1

路径配置：脚本默认读同目录 data/calib（标定图），结果写 outputs/camera_intrinsics.json；
都可用环境变量（CALIB_DIR / CALIB_OUT）或命令行 --img-dir / --out 覆盖，不用改源码。

功能：
  1. 读取多张棋盘格标定图
  2. OpenCV 检测角点 + 亚像素精化
  3. 迭代剔除重投影误差大的坏样本
  4. 计算内参 / 畸变系数 / 重投影 RMS
  5. 内参跨分辨率缩放（标定分辨率 -> 视频分辨率）
  6. 导出 JSON + COLMAP FULL_OPENCV 参数

运行（默认读 data/calib，写 outputs/camera_intrinsics.json）：
  python P1_camera_calibration.py                    # 用 data/calib 里的真实标定图
  python P1_camera_calibration.py --img-dir data/calib --out outputs/camera_intrinsics.json
  python P1_camera_calibration.py --selftest         # 生成合成棋盘格自测（无需真实图）

环境：Python 3.9+ / opencv-python / numpy（本机 dip 环境 cv2 5.0.0 与系统 3.9.6 cv2 4.12 实测均可）
注意：结合仓库内 14 张真实标定图实跑时，能检出角点的只有 11 张（3 张被跳过），
      迭代剔除后保留 7 张、剔除 4 张，重投影 RMS 2.4304 px —— 报告表 3-1 与 outputs/camera_intrinsics.json 均按此实跑口径。
"""

import os, sys, json, math
import cv2
import numpy as np

# ==================== 配置区（可用环境变量 / 命令行覆盖） ====================
HERE      = os.path.dirname(os.path.abspath(__file__))
IMG_DIR   = os.environ.get("CALIB_DIR", os.path.join(HERE, "data", "calib"))  # 标定图目录（默认：脚本旁 data/calib）
IMG_EXT   = ("*.png", "*.jpg", "*.jpeg")

# 标定板规格（报告：9×6 棋盘格，内角点 8×5，格边长 22 mm）
PATTERN   = (8, 5)       # 内角点数量 (列, 行)
SQUARE_MM = 22.0

# 标定图分辨率 / 目标视频分辨率（报告表 3-1）
CALIB_W, CALIB_H = 1706, 1280
VIDEO_W, VIDEO_H = 1920, 1080

# 迭代剔除策略（实跑：检出 11 张 → 剔除 4 张 → 保留 7 张）
REJECT_RATIO   = 0.4    # 每轮剔除重投影误差最大的前 40%
MAX_REJECT     = 6      # 最多剔除张数
MIN_KEEP       = 6      # 至少保留张数
OUT_JSON       = os.environ.get("CALIB_OUT", os.path.join(HERE, "outputs", "camera_intrinsics.json"))  # 结果 JSON 输出路径
# ================================================


def find_corners(gray, pattern):
    """检测棋盘格角点 + 亚像素精化。返回 (retval, corners) 或 (False, None)。"""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not ok:
        # 兜底：仅用自适应阈值再试一次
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


def iterative_calibrate(objects, image_points, image_size):
    """迭代剔除坏样本后标定。返回标定结果与保留索引。"""
    obj = list(objects); ipts = list(image_points)
    idx = list(range(len(objects)))
    rejected = []
    for _ in range(20):
        rms, mtx, dist, rvecs, tvecs, per_err = calibrate(obj, ipts, image_size)
        if len(obj) <= MIN_KEEP or len(rejected) >= MAX_REJECT:
            break
        # 本轮要剔除的数量
        n_drop = min(max(1, int(len(obj) * REJECT_RATIO)), MAX_REJECT - len(rejected))
        if n_drop <= 0 or len(obj) - n_drop < MIN_KEEP:
            break
        worst = sorted(range(len(obj)), key=lambda k: per_err[k], reverse=True)[:n_drop]
        print("  剔除 %d 张高误差样本：索引 %s（误差 %s）" %
              (n_drop, [idx[k] for k in worst],
               [round(per_err[k], 2) for k in worst]))
        for k in sorted(worst, reverse=True):
            rejected.append(idx.pop(k)); obj.pop(k); ipts.pop(k)
    rms, mtx, dist, rvecs, tvecs, per_err = calibrate(obj, ipts, image_size)
    return rms, mtx, dist, idx, rejected, per_err


def scale_intrinsics(mtx, dist, size=None):
    """内参跨分辨率缩放：x 乘 width 比例，y 乘 height 比例；畸变系数不变。"""
    cw, ch = size if size else (CALIB_W, CALIB_H)
    sx = VIDEO_W / cw
    sy = VIDEO_H / ch
    m = mtx.copy()
    m[0, 0] *= sx   # fx
    m[1, 1] *= sy   # fy
    m[0, 2] *= sx   # cx
    m[1, 2] *= sy   # cy
    return m, dist.copy()


def to_colmap_params(mtx, dist):
    """导出 COLMAP FULL_OPENCV 的 12 个参数，顺序与 COLMAP 一致：
       fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6
    OpenCV 的 calibrateCamera 返回 k1,k2,p1,p2,k3 共 5 个畸变系数，
    FULL_OPENCV 还多 k4,k5,k6 三个高阶径向系数（无观测时补 0）。
    ⚠ 之前错写成 17 个参数，COLMAP 3.11 会报
      Check failed: CameraModelVerifyParams(model_id, params) —— 已修正为 12 个。
    """
    d = list(np.asarray(dist).ravel()) + [0.0] * 6
    vals = [mtx[0, 0], mtx[1, 1], mtx[0, 2], mtx[1, 2],
            d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]
    assert len(vals) == 12, "FULL_OPENCV 需要 12 个参数，当前 %d" % len(vals)
    return ",".join("%.6f" % v for v in vals)


def load_images(paths):
    """读取图片并检测角点，返回 objects / image_points / 实际尺寸。"""
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_MM
    objects, image_points, size = [], [], None
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        ok, corners = find_corners(gray, PATTERN)
        if ok:
            objects.append(objp); image_points.append(corners)
            print("  [OK] %s" % os.path.basename(p))
        else:
            print("  [跳过] 未检出角点：%s" % os.path.basename(p))
    return objects, image_points, size


def selftest():
    """生成带真实透视变换的合成棋盘格（多姿态），验证检测->标定->缩放全流程。

    用虚拟相机把 3D 棋盘格投影到 2D 生成图像，带随机旋转/平移，
    这样标定才有足够姿态变化，能解出合理内参。
    """
    import tempfile
    tmp = tempfile.mkdtemp(prefix="calib_selftest_")
    print("[自测] 生成带透视的合成棋盘格到 %s" % tmp)
    W, H = 640, 480
    cell = 60  # 正视图每格像素
    bw, bh = (PATTERN[0] + 1) * cell, (PATTERN[1] + 1) * cell  # 9×6 方格
    board = np.ones((bh, bw), np.uint8) * 255
    for r in range(PATTERN[1] + 1):
        for c in range(PATTERN[0] + 1):
            if (r + c) % 2 == 0:
                board[r*cell:(r+1)*cell, c*cell:(c+1)*cell] = 0
    # 正视图四角（源）
    src = np.float32([[0, 0], [bw-1, 0], [bw-1, bh-1], [0, bh-1]])
    rng = np.random.RandomState(7)
    paths = []
    for i in range(15):
        # 目标四角：在画面内随机取一个带透视/旋转的四边形
        cx, cy = W/2.0, H/2.0
        halfw = rng.uniform(200, 280); halfh = rng.uniform(150, 210)
        jitter = 24
        dst = np.float32([
            [cx-halfw+rng.uniform(-jitter,jitter), cy-halfh+rng.uniform(-jitter,jitter)],
            [cx+halfw+rng.uniform(-jitter,jitter), cy-halfh+rng.uniform(-jitter,jitter)],
            [cx+halfw+rng.uniform(-jitter,jitter), cy+halfh+rng.uniform(-jitter,jitter)],
            [cx-halfw+rng.uniform(-jitter,jitter), cy+halfh+rng.uniform(-jitter,jitter)],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        warp = cv2.warpPerspective(board, M, (W, H), borderValue=255)
        img = cv2.cvtColor(warp, cv2.COLOR_GRAY2BGR)
        p = os.path.join(tmp, "syn_%02d.png" % i)
        cv2.imwrite(p, img); paths.append(p)
    return paths, (W, H)


def parse_args(argv):
    """--img-dir / --out 覆盖顶部配置；其余参数忽略（兼容 --selftest）。"""
    global IMG_DIR, OUT_JSON
    i = 1
    while i < len(argv):
        if argv[i] == "--img-dir" and i + 1 < len(argv):
            IMG_DIR = argv[i + 1]; i += 2
        elif argv[i] == "--out" and i + 1 < len(argv):
            OUT_JSON = argv[i + 1]; i += 2
        else:
            i += 1


def main():
    parse_args(sys.argv)
    selftest_mode = "--selftest" in sys.argv
    if selftest_mode:
        paths, size_hint = selftest()
    else:
        import glob
        paths = []
        for ext in IMG_EXT:
            paths += glob.glob(os.path.join(IMG_DIR, ext))
        paths = sorted(paths)
        size_hint = None

    if not paths:
        print("未找到标定图，请检查 IMG_DIR 或使用 --selftest。")
        return

    print("\n[1/4] 检测 %d 张标定图角点 ..." % len(paths))
    objects, image_points, size = load_images(paths)
    if not objects:
        print("没有任何图成功检出角点，退出。")
        return
    if size is None:
        size = size_hint or (CALIB_W, CALIB_H)
    print("  成功检出 %d 张，图像尺寸 %s" % (len(objects), size))

    print("\n[2/4] 迭代剔除坏样本并标定 ...")
    rms, mtx, dist, keep, rejected, per_err = iterative_calibrate(
        objects, image_points, size)
    print("  保留 %d 张，剔除 %d 张；重投影 RMS = %.4f px" %
          (len(keep), len(rejected), rms))

    print("\n[3/4] 内参跨分辨率缩放 %s -> %s ..." % (size, (VIDEO_W, VIDEO_H)))
    mtx_v, dist_v = scale_intrinsics(mtx, dist, size)
    print("  标定分辨率内参：fx=%.2f fy=%.2f cx=%.2f cy=%.2f" %
          (mtx[0,0], mtx[1,1], mtx[0,2], mtx[1,2]))
    print("  视频分辨率内参：fx=%.2f fy=%.2f cx=%.2f cy=%.2f" %
          (mtx_v[0,0], mtx_v[1,1], mtx_v[0,2], mtx_v[1,2]))
    print("  主点校验：cx≈%.0f, cy≈%.0f（应接近几何中心 %.0f, %.0f）" %
          (mtx_v[0,2], mtx_v[1,2], VIDEO_W/2, VIDEO_H/2))

    print("\n[4/4] 导出结果 ...")
    result = {
        "pattern": list(PATTERN), "square_mm": SQUARE_MM,
        "calib_size": list(size), "video_size": [VIDEO_W, VIDEO_H],
        "rms_px": round(rms, 6),
        "kept_images": len(keep), "rejected_images": len(rejected),
        "calib_intrinsics": mtx.tolist(),
        "calib_distortion": dist.ravel().tolist(),
        "video_intrinsics": mtx_v.tolist(),
        "video_distortion": dist_v.ravel().tolist(),
        "colmap_full_opencv_params": to_colmap_params(mtx_v, dist_v),
    }
    out = OUT_JSON if "--selftest" not in sys.argv else os.path.join(
        os.path.dirname(paths[0]), "camera_intrinsics.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("  已导出：%s" % out)
    print("  COLMAP FULL_OPENCV 参数：%s" % result["colmap_full_opencv_params"])
    print("\n完成。把上面的 COLMAP 参数填进 P3_sparse_reconstruction.py 的 CAM_PARAMS 即可。")


if __name__ == "__main__":
    main()
