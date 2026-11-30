import os
import sys
import math
import numpy as np
import pygame

# 允许无显示器环境下运行 Pygame 测试
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# 将项目根目录加入模块搜索路径
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import worms_garden_3d as game


def test_homogeneous_transforms():
    """验证 4x4 齐次变换矩阵（先旋转后平移，以及方向向量不受平移影响）"""
    p = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    M = game.mat_translate(2.0, 0.0, 3.0) @ game.mat_rotate_y(math.pi / 2.0)
    res = (M @ p)[:3]
    # 绕 Y 轴逆时针旋转 90° 后 (1,0,0) -> (0,0,-1)，再平移 (2,0,3) -> (2,0,2)
    assert np.allclose(res, [2.0, 0.0, 2.0], atol=1e-5), f"Unexpected transform result: {res}"

    # 方向向量 w=0 不应受平移矩阵影响
    d = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    d_res = (game.mat_translate(10.0, 20.0, 30.0) @ d)[:3]
    assert np.allclose(d_res, [1.0, 0.0, 0.0], atol=1e-5), "Direction vector was affected by translation"


def test_world_cell_center():
    """验证迷宫网格索引到世界平面 (X, Z) 坐标的转换"""
    center = game.cell_center((2, 1))
    expected = np.array([2.5 * game.CELL, 1.5 * game.CELL], dtype=float)
    assert np.allclose(center, expected, atol=1e-5), f"Expected {expected}, got {center}"


def test_perspective_vs_orthographic():
    """验证透视投影近大远小，而正交投影保持物体屏幕尺寸不变"""
    eye = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    target = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    V = game.mat_look_at(eye, target)

    P_persp = game.mat_perspective(60.0, 1.0, 5.0, 500.0)
    P_ortho = game.mat_orthographic(-50.0, 50.0, -50.0, 50.0, 5.0, 500.0)

    p_near = np.array([10.0, 0.0, -20.0, 1.0], dtype=np.float32)
    p_far = np.array([10.0, 0.0, -100.0, 1.0], dtype=np.float32)

    # 透视投影：近处 NDC X 坐标应显著大于远处
    c_near_p = P_persp @ (V @ p_near)
    c_far_p = P_persp @ (V @ p_far)
    ndc_near_p = c_near_p[0] / c_near_p[3]
    ndc_far_p = c_far_p[0] / c_far_p[3]
    assert ndc_near_p > ndc_far_p * 4.0, "Perspective projection failed to shrink distant point"

    # 正交投影：不同深度下相同 X 偏移应产生相同的 NDC X 坐标
    c_near_o = P_ortho @ (V @ p_near)
    c_far_o = P_ortho @ (V @ p_far)
    ndc_near_o = c_near_o[0] / c_near_o[3]
    ndc_far_o = c_far_o[0] / c_far_o[3]
    assert np.isclose(ndc_near_o, ndc_far_o, atol=1e-5), "Orthographic projection changed size with depth"


def test_near_plane_clipping():
    """验证 Sutherland-Hodgman 近平面裁剪（相机朝向 -Z，近平面为 z = -NEAR_PLANE）"""
    near_z = -game.NEAR_PLANE  # -5.0
    uv0 = np.array([0.0, 0.0], dtype=np.float32)
    uv1 = np.array([1.0, 0.0], dtype=np.float32)
    uv2 = np.array([0.5, 1.0], dtype=np.float32)

    # 情况 1：1 个顶点在近平面前（z = -2.0 > -5.0），2 个在视锥内（z = -20.0 <= -5.0） -> 应裁剪出 2 个三角形
    v0_out = np.array([0.0, 0.0, -2.0], dtype=np.float32)
    v1_in = np.array([-10.0, 0.0, -20.0], dtype=np.float32)
    v2_in = np.array([10.0, 0.0, -20.0], dtype=np.float32)
    tris = game.clip_triangle_near(v0_out, v1_in, v2_in, uv0, uv1, uv2, near_z=near_z)
    assert len(tris) == 2, f"Expected 2 clipped triangles, got {len(tris)}"

    # 情况 2：全部顶点在近平面前 -> 应被完全剔除（0 个三角形）
    tris_culled = game.clip_triangle_near(
        np.array([0.0, 0.0, -1.0], dtype=np.float32),
        np.array([1.0, 0.0, -2.0], dtype=np.float32),
        np.array([0.0, 1.0, -3.0], dtype=np.float32),
        uv0, uv1, uv2, near_z=near_z
    )
    assert len(tris_culled) == 0, "Triangle entirely in front of near plane should be discarded"


def test_circle_wall_collision():
    """验证角色圆形包围盒与迷宫墙体矩形的水平碰撞检测"""
    game.wall_rectangles = [pygame.Rect(0, 0, 8, 50)]
    assert game.circle_hits_wall(np.array([12.0, 25.0]), radius=11.0) is True
    assert game.circle_hits_wall(np.array([30.0, 25.0]), radius=11.0) is False


if __name__ == "__main__":
    test_homogeneous_transforms()
    test_world_cell_center()
    test_perspective_vs_orthographic()
    test_near_plane_clipping()
    test_circle_wall_collision()
    print("All 5 graphics & physics unit tests passed successfully!")