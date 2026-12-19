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

运行：
  python P3_mesh.py                 # 正式执行
  python P3_mesh.py --dry           # 打印步骤，不执行
  python P3_mesh.py --list-filters  # 列出环境支持的滤波器名（调试用）

环境：pymeshlab（D:/Anaconda/envs/dip 环境）
"""

import os, sys
import pymeshlab

# ==================== 配置区 ====================
HERE     = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.environ.get("MESH_DIR", os.path.join(HERE, "workspace", "dense_mvs"))
FUSED_IN = os.environ.get("FUSED_PLY", os.path.join(OUT_DIR, "fused.ply"))  # P3 稠密重建输出
OUT_OBJ  = os.path.join(OUT_DIR, "dense_mesh.obj")
OUT_PLY  = os.path.join(OUT_DIR, "dense_mesh.ply")

NORMAL_K   = 50    # 法线估计邻域（报告 3.6）
OCTREE_DEPTH = 10  # Screened Poisson 八叉树深度（报告 3.6；越大越精细越慢）
# ================================================

DRY = "--dry" in sys.argv


def list_filters(ms):
    names = pymeshlab.filter_list()
    keys = [n for n in names if any(k in n.lower() for k in
            ("normal", "poisson", "connected", "isolated"))]
    for n in keys:
        print("  ", n)


def main():
    ms = pymeshlab.MeshSet()

    if "--list-filters" in sys.argv:
        print("相关滤波器：")
        list_filters(ms); return

    if not DRY:
        if not os.path.isfile(FUSED_IN):
            print("找不到稠密点云：%s" % FUSED_IN); return
        os.makedirs(OUT_DIR, exist_ok=True)
        ms.load_new_mesh(FUSED_IN)
        print("已载入点云：%s" % FUSED_IN)

    steps = [
        ("1. 法线估计 K=%d" % NORMAL_K,
         lambda: ms.apply_filter("compute_normal_for_point_clouds",
                                 k=NORMAL_K)),
        ("2. Screened Poisson 曲面重建 Octree=%d" % OCTREE_DEPTH,
         lambda: ms.apply_filter("generate_surface_reconstruction_screened_poisson",
                                 depth=OCTREE_DEPTH,
                                 preclean=True, samplespernode=1.5)),
        ("3. 删除小连通域（<25 面片）",
         lambda: ms.apply_filter("meshing_remove_connected_component_by_face_number",
                                 mincomponentsize=25)),
    ]
    for desc, fn in steps:
        print("\n【%s】" % desc)
        if DRY:
            print("   [dry] 跳过")
        else:
            fn()

    if not DRY:
        print("\n导出：%s" % OUT_OBJ)
        ms.save_current_mesh(OUT_OBJ)
        try:
            ms.save_current_mesh(OUT_PLY)
            print("导出：%s" % OUT_PLY)
        except Exception as e:
            print(" PLY 导出跳过：%s" % e)
        m = ms.current_mesh()
        print("\n完成！网格：%d 顶点 / %d 面片" %
              (m.vertex_number(), m.face_number()))
        print("用 MeshLab 打开 %s 即可看到图 3-3 那样的模型。" % OUT_OBJ)
    else:
        print("\n[dry] 未实际执行。去掉 --dry 正式运行。")


if __name__ == "__main__":
    main()
