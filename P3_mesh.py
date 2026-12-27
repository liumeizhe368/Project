# -*- coding: utf-8 -*-
"""
P3 网格化 —— 稠密点云 -> 网格模型（对应报告 3.6 节 / 图 3-3）
==================================================
负责人：刘美喆（承接 P3 稠密重建）
对应报告：3.6 节 + 图 3-3（390,205 顶点 / 750,108 面片）

前提：已运行 P3_dense_reconstruction.py 得到 fused.ply（稠密点云）。

流程（报告 3.6）：
  1) Compute normals for point sets，K = 50 邻域
  2) Surface Reconstruction: Screened Poisson，Octree Depth = 10
  3) Delete All Small Connected Components（清除游离碎片）
  4) 导出 dense_mesh.obj（+ 可选 .ply）
  5) （可选）Quadric Edge Collapse Decimation 导出简化版 dense_mesh_simplified.obj

运行示例：
  python P3_mesh.py                         # 正式执行
  python P3_mesh.py --dry                   # 打印步骤，不执行（无需安装 pymeshlab）
  python P3_mesh.py --simplify-faces 50000  # 额外导出约 5 万面片的简化版 OBJ
  python P3_mesh.py --list-filters          # 列出环境支持的滤波器名（调试用）

环境：pymeshlab >= 2023
"""

import argparse
import os
import sys

# ==================== 配置区 ====================
HERE            = os.path.dirname(os.path.abspath(__file__))
OUT_DIR_DEFAULT = os.environ.get("MESH_DIR", os.path.join(HERE, "workspace", "dense_mvs"))
FUSED_DEFAULT   = os.environ.get("FUSED_PLY", os.path.join(OUT_DIR_DEFAULT, "fused.ply"))

NORMAL_K            = 50     # 法线估计邻域（报告 3.6）
OCTREE_DEPTH        = 10     # Screened Poisson 八叉树深度（报告 3.6）
SAMPLES_PER_NODE    = 1.5    # Poisson samplespernode
MIN_COMPONENT_FACES = 25     # 小连通域剔除阈值（面片数）
SIMPLIFY_FACES      = None   # 可选简化目标面片数，如 50000
# ================================================


def parse_args():
    ap = argparse.ArgumentParser(description="P3 网格化：稠密点云 -> Screened Poisson 网格")
    ap.add_argument("--in", dest="fused_in", default=FUSED_DEFAULT, help="输入稠密点云 fused.ply")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT, help="网格输出目录")
    ap.add_argument("--normal-k", type=int, default=NORMAL_K, help="法线估计邻域 K（默认 %d）" % NORMAL_K)
    ap.add_argument("--depth", type=int, default=OCTREE_DEPTH, help="Poisson 八叉树深度（默认 %d）" % OCTREE_DEPTH)
    ap.add_argument("--samples-per-node", type=float, default=SAMPLES_PER_NODE,
                    help="Poisson samplespernode（默认 %.1f）" % SAMPLES_PER_NODE)
    ap.add_argument("--min-component", type=int, default=MIN_COMPONENT_FACES,
                    help="删除小连通域的面片数阈值（默认 %d）" % MIN_COMPONENT_FACES)
    ap.add_argument("--simplify-faces", type=int, default=SIMPLIFY_FACES,
                    help="可选：使用 QEM 简化网格并额外导出 dense_mesh_simplified.obj（如 50000）")
    ap.add_argument("--dry", action="store_true", help="只打印步骤，不执行")
    ap.add_argument("--list-filters", action="store_true", help="列出 pymeshlab 相关滤波器名称")
    return ap.parse_args()


def load_pymeshlab():
    try:
        import pymeshlab
        return pymeshlab
    except ImportError:
        print("未安装 pymeshlab。请先运行：pip install pymeshlab")
        return None


def list_filters(pymeshlab):
    names = pymeshlab.filter_list()
    keys = [n for n in names if any(k in n.lower() for k in
            ("normal", "poisson", "connected", "isolated", "decimation", "quadric"))]
    for n in keys:
        print("  ", n)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args()
    out_obj = os.path.join(args.out_dir, "dense_mesh.obj")
    out_ply = os.path.join(args.out_dir, "dense_mesh.ply")
    out_simp = os.path.join(args.out_dir, "dense_mesh_simplified.obj")

    ms = None
    if args.list_filters:
        pymeshlab = load_pymeshlab()
        if pymeshlab is None:
            return 1
        print("相关滤波器：")
        list_filters(pymeshlab)
        return 0

    if not args.dry:
        pymeshlab = load_pymeshlab()
        if pymeshlab is None:
            return 1
        if not os.path.isfile(args.fused_in):
            print("找不到稠密点云：%s" % args.fused_in)
            return 1
        os.makedirs(args.out_dir, exist_ok=True)
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(args.fused_in)
        print("已载入点云：%s" % args.fused_in)

    steps = [
        ("1. 法线估计 K=%d" % args.normal_k,
         lambda: ms.apply_filter("compute_normal_for_point_clouds", k=args.normal_k)),
        ("2. Screened Poisson 曲面重建 Octree=%d" % args.depth,
         lambda: ms.apply_filter("generate_surface_reconstruction_screened_poisson",
                                 depth=args.depth, preclean=True,
                                 samplespernode=args.samples_per_node)),
        ("3. 删除小连通域（<%d 面片）" % args.min_component,
         lambda: ms.apply_filter("meshing_remove_connected_component_by_face_number",
                                 mincomponentsize=args.min_component)),
    ]
    for desc, fn in steps:
        print("\n【%s】" % desc)
        if args.dry:
            print("   [dry] 跳过")
        else:
            fn()

    if not args.dry:
        print("\n导出：%s" % out_obj)
        ms.save_current_mesh(out_obj)
        try:
            ms.save_current_mesh(out_ply)
            print("导出：%s" % out_ply)
        except Exception as e:
            print(" PLY 导出跳过：%s" % e)
        m = ms.current_mesh()
        print("\n主网格完成：%d 顶点 / %d 面片" % (m.vertex_number(), m.face_number()))

        if args.simplify_faces and args.simplify_faces > 0:
            print("\n【4. 网格简化 target=%d 面片】" % args.simplify_faces)
            ms.apply_filter("meshing_decimation_quadric_edge_collapse",
                            targetfacenum=args.simplify_faces,
                            preservenormal=True,
                            preserveboundary=True)
            ms.save_current_mesh(out_simp)
            ms_s = ms.current_mesh()
            print("简化网格已导出：%s（%d 顶点 / %d 面片）"
                  % (out_simp, ms_s.vertex_number(), ms_s.face_number()))

        print("用 MeshLab 打开 %s 即可查看结果。" % out_obj)
    else:
        if args.simplify_faces and args.simplify_faces > 0:
            print("\n【4. 网格简化 target=%d 面片 -> %s】" % (args.simplify_faces, out_simp))
            print("   [dry] 跳过")
        print("\n[dry-run] 未实际执行。去掉 --dry 正式运行。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
