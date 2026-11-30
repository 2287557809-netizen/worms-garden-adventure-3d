import pygame
import numpy as np
from PIL import Image, ImageDraw
import random
import math
import time

# =========================================================
# 1. 初始化与动态分辨率显示设置
# Initialization & Dynamic Resolution Display Settings
# =========================================================
pygame.init()
WIDTH, HEIGHT = 1250, 900
screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE | pygame.DOUBLEBUF)
pygame.display.set_caption("Worm's Garden Adventure 3D")
clock = pygame.time.Clock()
FPS = 60

# --- 内部分辨率质量预设 (Part A: 14.5 节) ---
QUALITY_PRESETS = [
    ("FAST", 420),
    ("BALANCED", 650),
    ("HIGH", 850),
    ("NATIVE", None),
]
quality_index = 1  # 默认 BALANCED

RENDER_W, RENDER_H = 903, 650
render_surface = pygame.Surface((RENDER_W, RENDER_H))
XS_GRID = np.arange(RENDER_W, dtype=np.float32) + 0.5
YS_GRID = np.arange(RENDER_H, dtype=np.float32) + 0.5
FRAME_COLOR_BUF = np.empty((RENDER_H, RENDER_W, 3), dtype=np.uint8)
FRAME_Z_BUF = np.empty((RENDER_H, RENDER_W), dtype=np.float32)


def rebuild_framebuffer(win_w, win_h, preset_idx):
    """窗口缩放或切换分辨率预设时，同步重建颜色/深度缓冲区并保持宽高比"""
    global WIDTH, HEIGHT, RENDER_W, RENDER_H, render_surface
    global XS_GRID, YS_GRID, FRAME_COLOR_BUF, FRAME_Z_BUF

    WIDTH = max(480, int(win_w))
    HEIGHT = max(360, int(win_h))
    _, target_h = QUALITY_PRESETS[preset_idx]
    if target_h is None:
        RENDER_H = HEIGHT
        RENDER_W = WIDTH
    else:
        RENDER_H = max(180, int(target_h))
        RENDER_W = max(240, round(WIDTH * RENDER_H / HEIGHT))

    render_surface = pygame.Surface((RENDER_W, RENDER_H))
    XS_GRID = np.arange(RENDER_W, dtype=np.float32) + 0.5
    YS_GRID = np.arange(RENDER_H, dtype=np.float32) + 0.5
    FRAME_COLOR_BUF = np.empty((RENDER_H, RENDER_W, 3), dtype=np.uint8)
    FRAME_Z_BUF = np.empty((RENDER_H, RENDER_W), dtype=np.float32)


rebuild_framebuffer(WIDTH, HEIGHT, quality_index)

# --- 右上角小地图设置 ---
MINI_W, MINI_H = 138, 90
MINI_DISPLAY_W, MINI_DISPLAY_H = 230, 150
mini_surface = pygame.Surface((MINI_W, MINI_H))
MINI_XS_GRID = np.arange(MINI_W, dtype=np.float32) + 0.5
MINI_YS_GRID = np.arange(MINI_H, dtype=np.float32) + 0.5

# --- 裁剪、纹理与光照常量 ---
NEAR_PLANE = 5.0
FAR_PLANE_PERSP = 450.0
FAR_PLANE_OVERHEAD = 560.0
FAR_PLANE_ORTHO = 1200.0
SHADE_LEVELS = 16
TEX_SIZE = 32
TEX_MASK = TEX_SIZE - 1

LIGHT_DIR = np.array([0.42, 0.82, 0.38], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

WHITE = (255, 255, 255)
GOLD = (255, 195, 30)
SKY_COLOR = np.array([128, 192, 235], dtype=np.uint8)
FIREWORK_COLORS = [(40, 140, 255), (255, 80, 150), (170, 70, 255), (255, 215, 50)]

# =========================================================
# 2. 游戏玩法常量与全局状态
# =========================================================
BALL_RADIUS = 11.0
BALL_DIAMETER = BALL_RADIUS * 2.0
BALL_SPEED = 230.0

JUMP_DURATION = 0.55
JUMP_COOLDOWN = 0.65
JUMP_HEIGHT = 32.0
jump_timer = 0.0
jump_cooldown = 0.0

WATER_HOLE_COUNT = 3
WATER_HOLE_RADIUS = 13.0
water_holes = []
water_hole_cells = set()

ENEMY_RADIUS = 10.0
ENEMY_SPEED = 75.0
ENEMY_FLIGHT_Y = 23.0

COLS = 23
ROWS = 15
CELL = 50.0
WALL_THICKNESS = 8.0
WALL_HEIGHT = 36.0

MAZE_WIDTH = COLS * CELL
MAZE_HEIGHT = ROWS * CELL
START_CELL = (0, ROWS // 2)
FINISH_CELL = (COLS - 1, ROWS // 2)

START_POSITION = np.array([CELL / 2.0, START_CELL[1] * CELL + CELL / 2.0], dtype=float)
position = START_POSITION.copy()
hero_yaw = 0.0
hero_moving = False

HERO_NAMES = ["WORMY", "ROBOT", "BUNNY", "DUCK"]
hero_index = 2

SILVER_VALUE = 50
GOLD_VALUE = 100
TOTAL_MEDALS = 4

MAX_PARTICLES = 180
SPARK_INTERVAL = 0.025
spark_timer = 0.0
particles = []

score = 0
collected_medals = 0
level = 1
start_time = time.time()

# --- 相机、调试视图与 Part B 扩展开关 ---
camera_mode = 0
camera_yaw = 0.0
camera_zoom = 1.0
ortho_projection = False
wireframe_mode = False
depth_debug_mode = False

# Part B 扩展 1：双线性纹理滤波开关 (T 键切换)
bilinear_filtering = True

# Part B 扩展 2：大气深度雾效模式 (G 键切换: OFF / LIGHT / DENSE)
FOG_MODES = [
    ("OFF", 0.0),
    ("LIGHT", 0.0042),
    ("DENSE", 0.0088),
]
fog_index = 1  # 默认开启 LIGHT 雾效

frame_triangle_count = 0
last_render_ms = 0.0

try:
    font_path = pygame.font.match_font("Arial", bold=True) or pygame.font.match_font("Arial")
except Exception:
    font_path = None
if not font_path:
    font_path = pygame.font.get_default_font()
font = pygame.font.Font(font_path, 20)
font.set_bold(True)
small_font = pygame.font.Font(font_path, 15)


# =========================================================
# 3. 3D 线性代数与变换矩阵 (NumPy)
# =========================================================
def mat_identity():
    return np.eye(4, dtype=np.float32)


def mat_translate(tx, ty, tz):
    M = np.eye(4, dtype=np.float32)
    M[0, 3], M[1, 3], M[2, 3] = tx, ty, tz
    return M


def mat_scale(sx, sy, sz):
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[1, 1], M[2, 2] = sx, sy, sz
    return M


def mat_rotate_x(rad):
    c, s = math.cos(rad), math.sin(rad)
    M = np.eye(4, dtype=np.float32)
    M[1, 1], M[1, 2] = c, -s
    M[2, 1], M[2, 2] = s, c
    return M


def mat_rotate_y(rad):
    c, s = math.cos(rad), math.sin(rad)
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[0, 2] = c, s
    M[2, 0], M[2, 2] = -s, c
    return M


def mat_rotate_z(rad):
    c, s = math.cos(rad), math.sin(rad)
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[0, 1] = c, -s
    M[1, 0], M[1, 1] = s, c
    return M


def mat_look_at(eye, target, up=np.array([0.0, 1.0, 0.0], dtype=np.float32)):
    f = target - eye
    f_norm = np.linalg.norm(f)
    f = f / (f_norm if f_norm > 1e-8 else 1.0)
    r = np.cross(f, up)
    r_norm = np.linalg.norm(r)
    if r_norm < 1e-6:
        r = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        r /= r_norm
    u = np.cross(r, f)
    V = np.eye(4, dtype=np.float32)
    V[0, :3] = r
    V[1, :3] = u
    V[2, :3] = -f
    V[0, 3] = -np.dot(r, eye)
    V[1, 3] = -np.dot(u, eye)
    V[2, 3] = np.dot(f, eye)
    return V


def mat_perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = f / aspect
    P[1, 1] = f
    P[2, 2] = (far + near) / (near - far)
    P[2, 3] = (2.0 * far * near) / (near - far)
    P[3, 2] = -1.0
    return P


def mat_orthographic(left, right, bottom, top, near, far):
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 2.0 / (right - left)
    P[1, 1] = 2.0 / (top - bottom)
    P[2, 2] = -2.0 / (far - near)
    P[0, 3] = -(right + left) / (right - left)
    P[1, 3] = -(top + bottom) / (top - bottom)
    P[2, 3] = -(far + near) / (far - near)
    P[3, 3] = 1.0
    return P


# =========================================================
# 4. 程序化纹理与光照预烘焙 (Pillow)
# =========================================================
def build_lit_texture_lut(pil_img, levels=SHADE_LEVELS):
    base = np.asarray(pil_img, dtype=np.float32)
    lut = np.empty((levels, base.shape[0], base.shape[1], 3), dtype=np.uint8)
    for idx in range(levels):
        shade = 0.28 + 0.72 * (idx / max(1, levels - 1))
        lut[idx] = np.clip(base * shade, 0, 255).astype(np.uint8)
    return lut


def generate_smooth_stone_texture(size=TEX_SIZE):
    img = Image.new("RGB", (size, size), (124, 128, 132))
    draw = ImageDraw.Draw(img)
    half = size // 2
    draw.rectangle([0, 0, size - 1, half - 1], fill=(130, 134, 138))
    draw.rectangle([0, half, size - 1, size - 1], fill=(120, 124, 128))
    draw.line([(0, 0), (size, 0)], fill=(156, 160, 164), width=1)
    draw.line([(0, half - 1), (size, half - 1)], fill=(78, 82, 86), width=1)
    draw.line([(0, half), (size, half)], fill=(152, 156, 160), width=1)
    draw.line([(0, size - 1), (size, size - 1)], fill=(78, 82, 86), width=1)
    draw.line([(half, 0), (half, half - 1)], fill=(84, 88, 92), width=1)
    draw.line([(0, half), (0, size - 1)], fill=(84, 88, 92), width=1)
    return build_lit_texture_lut(img)


def generate_smooth_grass_texture(size=TEX_SIZE):
    img = Image.new("RGB", (size, size), (112, 78, 46))
    draw = ImageDraw.Draw(img)
    half = size // 2
    draw.rectangle([0, 0, half - 1, half - 1], fill=(124, 88, 52))
    draw.rectangle([half, half, size - 1, size - 1], fill=(124, 88, 52))
    return build_lit_texture_lut(img)


def generate_water_texture(size=TEX_SIZE):
    img = Image.new("RGB", (size, size), (14, 98, 166))
    draw = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2
    for r, col in [(15, (8, 52, 102)), (11, (16, 106, 178)), (7, (54, 174, 224)), (3, (130, 220, 252))]:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=2)
    return build_lit_texture_lut(img)


def generate_checker_texture(size=TEX_SIZE):
    img = Image.new("RGB", (size, size), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    step = size // 4
    for r in range(4):
        for c in range(4):
            if (r + c) % 2 == 1:
                draw.rectangle([c * step, r * step, (c + 1) * step - 1, (r + 1) * step - 1], fill=(18, 18, 22))
    return build_lit_texture_lut(img)


TEX_STONE_LUT = generate_smooth_stone_texture(TEX_SIZE)
TEX_GRASS_LUT = generate_smooth_grass_texture(TEX_SIZE)
TEX_WATER_LUT = generate_water_texture(TEX_SIZE)
TEX_CHECKER_LUT = generate_checker_texture(TEX_SIZE)


# =========================================================
# 5. 3D 几何与网格构建 (Mesh)
# =========================================================
class Mesh:
    def __init__(self, vertices, faces, uvs=None, tex_lut=None, base_color=(200, 200, 200), unlit=False, is_static=False, bounding_pad=0.0):
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.vertices_hom = np.hstack([self.vertices, np.ones((len(self.vertices), 1), dtype=np.float32)])
        self.faces = np.asarray(faces, dtype=np.int32)
        if uvs is None:
            self.uvs = np.zeros((len(self.vertices), 2), dtype=np.float32)
        else:
            self.uvs = np.asarray(uvs, dtype=np.float32)
        self.tex_lut = tex_lut
        self.base_color = tuple(base_color)
        self.unlit = unlit
        self.is_static = is_static
        self.bounding_pad = bounding_pad

        if len(self.faces) > 0:
            e0 = self.faces[:, [0, 1]]
            e1 = self.faces[:, [1, 2]]
            e2 = self.faces[:, [2, 0]]
            all_edges = np.sort(np.vstack([e0, e1, e2]), axis=1)
            self.edges = np.unique(all_edges, axis=0)
        else:
            self.edges = np.empty((0, 2), dtype=np.int32)

        if is_static and len(self.faces) > 0:
            w0 = self.vertices[self.faces[:, 0]]
            w1 = self.vertices[self.faces[:, 1]]
            w2 = self.vertices[self.faces[:, 2]]
            self.face_centers = (w0 + w1 + w2) / 3.0
            normals = np.cross(w1 - w0, w2 - w0)
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            self.valid_normals = norms[:, 0] > 1e-6
            normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 1e-6)
            if unlit:
                intensities = np.ones(len(self.faces), dtype=np.float32)
            else:
                intensities = np.clip(0.36 + 0.64 * np.maximum(0.0, normals @ LIGHT_DIR), 0.28, 1.00).astype(np.float32)
            self.face_intensities = intensities
            self.face_shade_idx = np.clip(((intensities - 0.28) / 0.72 * (SHADE_LEVELS - 1)).astype(np.int32), 0, SHADE_LEVELS - 1)


def create_box_data(cx, cy, cz, sx, sy, sz, uv_x=1.0, uv_y=1.0):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = np.array([
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
        [cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz],
        [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz],
        [cx - hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz - hz],
        [cx + hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz + hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
    ], dtype=np.float32)
    uvs = np.array([
        [0, uv_y], [uv_x, uv_y], [uv_x, 0], [0, 0],
        [0, uv_y], [uv_x, uv_y], [uv_x, 0], [0, 0],
        [0, uv_y], [uv_x, uv_y], [uv_x, 0], [0, 0],
        [0, uv_y], [uv_x, uv_y], [uv_x, 0], [0, 0],
        [0, uv_x], [uv_x, uv_x], [uv_x, 0], [0, 0],
    ], dtype=np.float32)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [8, 9, 10], [8, 10, 11],
        [12, 13, 14], [12, 14, 15],
        [16, 17, 18], [16, 18, 19],
    ], dtype=np.int32)
    return verts, uvs, faces


def create_box_mesh(sx, sy, sz, tex_lut=None, base_color=(200, 200, 200), uv_x=1.0, uv_y=1.0, unlit=False):
    v, uv, f = create_box_data(0.0, 0.0, 0.0, sx, sy, sz, uv_x, uv_y)
    return Mesh(v, f, uv, tex_lut=tex_lut, base_color=base_color, unlit=unlit)


def create_sphere_mesh(radius=1.0, stacks=4, slices=7, base_color=(200, 200, 200), tex_lut=None, unlit=False):
    verts, uvs, faces = [], [], []
    for i in range(stacks + 1):
        phi = math.pi * i / stacks
        y = math.cos(phi) * radius
        r_ring = math.sin(phi) * radius
        v_coord = i / stacks
        for j in range(slices + 1):
            theta = 2.0 * math.pi * j / slices
            x = math.cos(theta) * r_ring
            z = math.sin(theta) * r_ring
            u_coord = j / slices
            verts.append([x, y, z])
            uvs.append([u_coord, v_coord])
    stride = slices + 1
    for i in range(stacks):
        for j in range(slices):
            p0 = i * stride + j
            p1 = p0 + 1
            p2 = (i + 1) * stride + j
            p3 = p2 + 1
            if i != 0:
                faces.append([p0, p2, p1])
            if i != stacks - 1:
                faces.append([p1, p2, p3])
    return Mesh(verts, faces, uvs, tex_lut=tex_lut, base_color=base_color, unlit=unlit)


def create_cone_mesh(radius_bottom=1.0, radius_top=0.0, height=1.0, stacks=3, slices=8, base_color=(200, 200, 200), unlit=False):
    verts, uvs, faces = [], [], []
    for i in range(stacks + 1):
        t = i / stacks
        r = radius_bottom * (1 - t) + radius_top * t
        y = height * (0.5 - t)
        v_coord = t
        for j in range(slices + 1):
            theta = 2.0 * math.pi * j / slices
            x = math.cos(theta) * r
            z = math.sin(theta) * r
            u_coord = j / slices
            verts.append([x, y, z])
            uvs.append([u_coord, v_coord])
    stride = slices + 1
    for i in range(stacks):
        for j in range(slices):
            p0 = i * stride + j
            p1 = p0 + 1
            p2 = (i + 1) * stride + j
            p3 = p2 + 1
            faces.append([p0, p2, p1])
            faces.append([p1, p2, p3])
    base_idx = len(verts)
    verts.append([0.0, height * 0.5, 0.0])
    uvs.append([0.5, 0.5])
    for j in range(slices):
        faces.append([base_idx, j + 1, j])
    if radius_top > 1e-4:
        top_idx = len(verts)
        verts.append([0.0, -height * 0.5, 0.0])
        uvs.append([0.5, 0.5])
        top_ring_start = stacks * stride
        for j in range(slices):
            faces.append([top_idx, top_ring_start + j, top_ring_start + j + 1])
    return Mesh(verts, faces, uvs, base_color=base_color, unlit=unlit)


def create_disc_mesh(radius=1.0, segments=10, tex_lut=None, base_color=(30, 120, 200), unlit=False):
    verts = [[0.0, 0.0, 0.0]]
    uvs = [[0.5, 0.5]]
    faces = []
    for i in range(segments + 1):
        ang = 2.0 * math.pi * i / segments
        cx, cz = math.cos(ang), math.sin(ang)
        verts.append([cx * radius, 0.0, cz * radius])
        uvs.append([0.5 + 0.5 * cx, 0.5 + 0.5 * cz])
    for i in range(1, segments + 1):
        faces.append([0, i + 1, i])
    return Mesh(verts, faces, uvs, tex_lut=tex_lut, base_color=base_color, unlit=unlit)


def create_double_sided_flag_mesh(width=24.0, height=16.0, cols=4, tex_lut=None):
    verts, uvs, faces = [], [], []
    for r in range(2):
        y = (1 - r) * height
        v_coord = float(r)
        for c in range(cols + 1):
            u_coord = c / cols
            x = u_coord * width
            verts.append([x, y, 0.0])
            uvs.append([u_coord, v_coord])
    stride = cols + 1
    for c in range(cols):
        p0, p1 = c, c + 1
        p2, p3 = stride + c, stride + c + 1
        faces.append([p0, p2, p1])
        faces.append([p1, p2, p3])
        faces.append([p0, p1, p2])
        faces.append([p1, p3, p2])
    return Mesh(verts, faces, uvs, tex_lut=tex_lut, unlit=True)


def create_flat_meadow_meshes(width, height, tile_size=250.0):
    cols = int(math.ceil(width / tile_size))
    rows = int(math.ceil(height / tile_size))
    va, fa, vb, fb = [], [], [], []
    ia = ib = 0
    for r in range(rows):
        z0, z1 = r * tile_size, min(height, (r + 1) * tile_size)
        for c in range(cols):
            x0, x1 = c * tile_size, min(width, (c + 1) * tile_size)
            quad = [[x0, 0.0, z1], [x1, 0.0, z1], [x1, 0.0, z0], [x0, 0.0, z0]]
            if (r + c) % 2 == 0:
                va.extend(quad)
                fa.extend([[ia, ia + 1, ia + 2], [ia, ia + 2, ia + 3]])
                ia += 4
            else:
                vb.extend(quad)
                fb.extend([[ib, ib + 1, ib + 2], [ib, ib + 2, ib + 3]])
                ib += 4
    mesh_a = Mesh(va, fa, base_color=(112, 78, 46), unlit=True, is_static=True, bounding_pad=tile_size)
    mesh_b = Mesh(vb, fb, base_color=(124, 88, 52), unlit=True, is_static=True, bounding_pad=tile_size)
    return mesh_a, mesh_b


def create_textured_minimap_ground(width, height, tex_lut):
    verts = [[0.0, 0.0, height], [width, 0.0, height], [width, 0.0, 0.0], [0.0, 0.0, 0.0]]
    uvs = [[0.0, 22.0], [22.0, 22.0], [22.0, 0.0], [0.0, 0.0]]
    faces = [[0, 1, 2], [0, 2, 3]]
    return Mesh(verts, faces, uvs, tex_lut=tex_lut, is_static=True)


# =========================================================
# 6. 实例化所有网格模型
# =========================================================
GROUND_MESH_A, GROUND_MESH_B = create_flat_meadow_meshes(MAZE_WIDTH, MAZE_HEIGHT, tile_size=250.0)
MINIMAP_GROUND_MESH = create_textured_minimap_ground(MAZE_WIDTH, MAZE_HEIGHT, tex_lut=TEX_GRASS_LUT)
WATER_DISC_MESH = create_disc_mesh(WATER_HOLE_RADIUS + 2.0, segments=10, tex_lut=TEX_WATER_LUT, unlit=True)
SHADOW_DISC_MESH = create_disc_mesh(11.0, segments=8, base_color=(56, 38, 22), unlit=True)

WORM_BODY_MESHES = [
    create_sphere_mesh(6.5, stacks=4, slices=6, base_color=(35, 130, 35)),
    create_sphere_mesh(7.5, stacks=4, slices=6, base_color=(48, 160, 48)),
    create_sphere_mesh(8.5, stacks=4, slices=6, base_color=(60, 180, 52)),
    create_sphere_mesh(10.0, stacks=4, slices=7, base_color=(75, 195, 65)),
]
HERO_EYE_WHITE = create_sphere_mesh(2.5, stacks=3, slices=5, base_color=(255, 255, 255), unlit=True)
HERO_EYE_PUPIL = create_sphere_mesh(1.25, stacks=3, slices=4, base_color=(12, 12, 18), unlit=True)

BOT_TORSO_MESH = create_box_mesh(14.0, 13.0, 12.0, base_color=(65, 185, 225))
BOT_HEAD_MESH = create_box_mesh(12.5, 10.5, 11.5, base_color=(215, 225, 235))
BOT_VISOR_MESH = create_box_mesh(9.5, 3.2, 1.5, base_color=(255, 165, 25), unlit=True)
BOT_ARM_MESH = create_box_mesh(3.6, 11.0, 4.0, base_color=(95, 130, 155))
BOT_THRUSTER_MESH = create_box_mesh(9.0, 3.5, 9.0, base_color=(255, 120, 30), unlit=True)
BOT_ANTENNA_MESH = create_box_mesh(1.8, 5.5, 1.8, base_color=(255, 70, 70), unlit=True)

BUNNY_BODY_MESH = create_sphere_mesh(10.5, stacks=5, slices=8, base_color=(248, 248, 252))
BUNNY_HEAD_MESH = create_sphere_mesh(8.2, stacks=5, slices=8, base_color=(252, 252, 255))
BUNNY_EAR_OUTER = create_box_mesh(2.8, 12.0, 2.4, base_color=(248, 248, 252))
BUNNY_EAR_INNER = create_box_mesh(1.5, 8.5, 0.9, base_color=(255, 150, 175), unlit=True)
BUNNY_NOSE_MESH = create_sphere_mesh(1.9, stacks=3, slices=5, base_color=(255, 115, 145), unlit=True)
BUNNY_TAIL_MESH = create_sphere_mesh(4.2, stacks=4, slices=6, base_color=(255, 255, 255), unlit=True)

DUCK_BODY_MESH = create_sphere_mesh(9.8, stacks=4, slices=7, base_color=(255, 212, 38))
DUCK_HEAD_MESH = create_sphere_mesh(7.2, stacks=4, slices=7, base_color=(255, 222, 55))
DUCK_BILL_MESH = create_box_mesh(6.5, 2.2, 6.2, base_color=(255, 122, 20))
DUCK_WING_MESH = create_box_mesh(2.4, 6.5, 8.5, base_color=(245, 190, 25))
DUCK_FOOT_MESH = create_box_mesh(4.2, 1.8, 6.0, base_color=(255, 115, 20))

CARROT_BODY_SILVER = create_cone_mesh(radius_bottom=5.5, radius_top=0.8, height=18.0, stacks=3, slices=8, base_color=(255, 145, 55))
CARROT_BODY_GOLD = create_cone_mesh(radius_bottom=6.2, radius_top=1.0, height=20.0, stacks=3, slices=8, base_color=(255, 105, 20))
CARROT_LEAF_MAIN = create_box_mesh(2.2, 7.0, 1.4, base_color=(50, 170, 55))
CARROT_LEAF_SIDE_L = create_box_mesh(1.6, 5.0, 1.2, base_color=(40, 150, 45))
CARROT_LEAF_SIDE_R = create_box_mesh(1.6, 5.0, 1.2, base_color=(40, 150, 45))

BIRD_BODY_MESH = create_sphere_mesh(8.5, stacks=4, slices=6, base_color=(20, 20, 28))
BIRD_HEAD_MESH = create_sphere_mesh(5.5, stacks=3, slices=5, base_color=(25, 25, 34))
BIRD_BEAK_MESH = create_box_mesh(3.5, 2.5, 7.0, base_color=(255, 175, 30))
BIRD_WING_MESH = create_box_mesh(11.0, 1.6, 6.0, base_color=(45, 45, 62))

POLE_MESH = create_box_mesh(3.2, 46.0, 3.2, base_color=(95, 68, 36))
POLE_TOP_MESH = create_sphere_mesh(3.5, stacks=3, slices=5, base_color=GOLD)
FINISH_FLAG_MESH = create_double_sided_flag_mesh(24.0, 16.0, cols=4, tex_lut=TEX_CHECKER_LUT)
PARTICLE_MESH = create_box_mesh(3.2, 3.2, 3.2, base_color=(255, 200, 60), unlit=True)


# =========================================================
# 7. 核心引擎：3D 光栅化渲染器（含透视矫正 UV 与双线性滤波扩展）
# =========================================================
def clip_triangle_near(v0, v1, v2, uv0, uv1, uv2, near_z=-NEAR_PLANE):
    """Sutherland-Hodgman 近平面三角形裁剪"""
    pts = [(v0, uv0), (v1, uv1), (v2, uv2)]
    out = []
    for i in range(3):
        curr_v, curr_uv = pts[i]
        prev_v, prev_uv = pts[i - 1]
        curr_in = curr_v[2] <= near_z
        prev_in = prev_v[2] <= near_z
        if curr_in != prev_in:
            denom = curr_v[2] - prev_v[2]
            t = (near_z - prev_v[2]) / (denom if abs(denom) > 1e-8 else 1e-8)
            out.append((prev_v + t * (curr_v - prev_v), prev_uv + t * (curr_uv - prev_uv)))
        if curr_in:
            out.append((curr_v, curr_uv))
    if len(out) < 3:
        return []
    if len(out) == 3:
        return [(out[0][0], out[1][0], out[2][0], out[0][1], out[1][1], out[2][1])]
    return [
        (out[0][0], out[1][0], out[2][0], out[0][1], out[1][1], out[2][1]),
        (out[0][0], out[2][0], out[3][0], out[0][1], out[2][1], out[3][1]),
    ]


def render_mesh(mesh, model_mat, view_mat, proj_mat, color_buf, z_buf, xs_grid, ys_grid,
                far_dist=FAR_PLANE_PERSP, cull_info=None, wire_edges=None, override_color=None,
                count_tris=False, use_bilinear=False):
    """渲染单个 Mesh，支持透视矫正 UV 及双线性/最近邻纹素采样切换"""
    global frame_triangle_count
    H, W = color_buf.shape[:2]
    faces = mesh.faces
    if len(faces) == 0:
        return

    if mesh.is_static and cull_info is not None:
        eye_x, eye_z, fwd_x, fwd_z, max_r, cos_cone = cull_info
        pad = mesh.bounding_pad
        r_limit = max_r + pad
        dx = mesh.face_centers[:, 0] - eye_x
        dz = mesh.face_centers[:, 2] - eye_z
        dist_sq = dx * dx + dz * dz
        dot_fwd = dx * fwd_x + dz * fwd_z
        spatial_mask = mesh.valid_normals & (dist_sq <= r_limit * r_limit) & (dot_fwd >= -20.0)
        if cos_cone > 0.0:
            spatial_mask &= (dot_fwd >= cos_cone * np.sqrt(dist_sq) - pad)
        if not np.any(spatial_mask):
            return
        faces = faces[spatial_mask]
        intensities = mesh.face_intensities[spatial_mask]
        shade_indices = mesh.face_shade_idx[spatial_mask]
        ones = mesh.vertices_hom
        v_view = (ones @ view_mat.T)[:, :3]
    else:
        ones = mesh.vertices_hom
        v_world = (ones @ model_mat.T)[:, :3]
        v_hom_w = np.hstack([v_world, ones[:, 3:4]])
        v_view = (v_hom_w @ view_mat.T)[:, :3]
        if mesh.is_static:
            intensities = mesh.face_intensities
            shade_indices = mesh.face_shade_idx
        elif mesh.unlit:
            intensities = np.ones(len(faces), dtype=np.float32)
            shade_indices = np.full(len(faces), SHADE_LEVELS - 1, dtype=np.int32)
        else:
            w0 = v_world[faces[:, 0]]
            w1 = v_world[faces[:, 1]]
            w2 = v_world[faces[:, 2]]
            normals = np.cross(w1 - w0, w2 - w0)
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            valid_n = norms[:, 0] > 1e-6
            normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 1e-6)
            intensities = np.clip(0.36 + 0.64 * np.maximum(0.0, normals @ LIGHT_DIR), 0.28, 1.00).astype(np.float32)
            faces = faces[valid_n]
            intensities = intensities[valid_n]
            shade_indices = np.clip(((intensities - 0.28) / 0.72 * (SHADE_LEVELS - 1)).astype(np.int32), 0, SHADE_LEVELS - 1)
            if len(faces) == 0:
                return

    fv0 = v_view[faces[:, 0]]
    fv1 = v_view[faces[:, 1]]
    fv2 = v_view[faces[:, 2]]
    z_max = np.maximum(np.maximum(fv0[:, 2], fv1[:, 2]), fv2[:, 2])
    z_min = np.minimum(np.minimum(fv0[:, 2], fv1[:, 2]), fv2[:, 2])
    in_z = (z_min < -NEAR_PLANE) & (z_max > -far_dist)
    if not np.any(in_z):
        return

    fully_in = in_z & (z_max <= -NEAR_PLANE)
    crossing = in_z & (z_max > -NEAR_PLANE)

    v_clip = np.hstack([v_view, ones[:, 3:4]]) @ proj_mat.T
    inv_w = 1.0 / np.where(np.abs(v_clip[:, 3]) < 1e-5, 1e-5, v_clip[:, 3])
    sx = (v_clip[:, 0] * inv_w + 1.0) * (0.5 * W)
    sy = (1.0 - v_clip[:, 1] * inv_w) * (0.5 * H)
    ndc_z = v_clip[:, 2] * inv_w

    idx_full = np.nonzero(fully_in)[0]
    if len(idx_full) > 0:
        f_sub = faces[idx_full]
        sx0, sy0 = sx[f_sub[:, 0]], sy[f_sub[:, 0]]
        sx1, sy1 = sx[f_sub[:, 1]], sy[f_sub[:, 1]]
        sx2, sy2 = sx[f_sub[:, 2]], sy[f_sub[:, 2]]

        area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
        vis = (
            (area2 < -1.0)
            & (np.maximum(np.maximum(sx0, sx1), sx2) >= 0)
            & (np.minimum(np.minimum(sx0, sx1), sx2) < W)
            & (np.maximum(np.maximum(sy0, sy1), sy2) >= 0)
            & (np.minimum(np.minimum(sy0, sy1), sy2) < H)
        )
        vis_indices = idx_full[vis]

        if len(vis_indices) > 1:
            z_avg = fv0[vis_indices, 2] + fv1[vis_indices, 2] + fv2[vis_indices, 2]
            vis_indices = vis_indices[np.argsort(-z_avg)]
    else:
        vis_indices = np.array([], dtype=np.int32)

    if count_tris:
        frame_triangle_count += len(vis_indices)

    tex_lut = mesh.tex_lut
    col_rgb = override_color if override_color is not None else mesh.base_color
    base_col_arr = np.array(col_rgb, dtype=np.float32)
    is_unlit = mesh.unlit
    uvs = mesh.uvs

    def rasterize_triangle(x0, y0, z0, iw0, x1, y1, z1, iw1, x2, y2, z2, iw2, uv0, uv1, uv2, shade, s_idx):
        a2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if a2 >= -1.0:
            return
        bx0 = max(0, int(min(x0, x1, x2)))
        bx1 = min(W - 1, int(max(x0, x1, x2)))
        by0 = max(0, int(min(y0, y1, y2)))
        by1 = min(H - 1, int(max(y0, y1, y2)))
        if bx1 < bx0 or by1 < by0:
            return

        xs = xs_grid[bx0:bx1 + 1]
        ys = ys_grid[by0:by1 + 1]
        inv_a2 = 1.0 / a2

        w0_x = ((y1 - y2) * inv_a2) * xs
        w0_y = ((x2 - x1) * inv_a2) * ys + ((x1 * y2 - y1 * x2) * inv_a2)
        w0_b = w0_x[None, :] + w0_y[:, None]

        w1_x = ((y2 - y0) * inv_a2) * xs
        w1_y = ((x0 - x2) * inv_a2) * ys + ((x2 * y0 - y2 * x0) * inv_a2)
        w1_b = w1_x[None, :] + w1_y[:, None]

        inside = (w0_b >= -1e-4) & (w1_b >= -1e-4) & ((w0_b + w1_b) <= 1.0001)
        if not np.any(inside):
            return

        dz0 = z0 - z2
        dz1 = z1 - z2
        z_x = w0_x * dz0 + w1_x * dz1
        z_y = w0_y * dz0 + w1_y * dz1 + z2
        z_interp = z_x[None, :] + z_y[:, None]

        z_slice = z_buf[by0:by1 + 1, bx0:bx1 + 1]
        depth_pass = inside & (z_interp < z_slice)
        if not np.any(depth_pass):
            return

        z_slice[depth_pass] = z_interp[depth_pass]
        c_slice = color_buf[by0:by1 + 1, bx0:bx1 + 1]

        if tex_lut is not None:
            # 1. 透视矫正纹理坐标插值 (Part A: Section 10.2)
            w0_m = w0_b[depth_pass]
            w1_m = w1_b[depth_pass]
            w2_m = 1.0 - w0_m - w1_m
            inv_z_m = w0_m * iw0 + w1_m * iw1 + w2_m * iw2
            inv_z_safe = np.where(np.abs(inv_z_m) < 1e-8, 1e-8, inv_z_m)
            u_corr = (w0_m * uv0[0] * iw0 + w1_m * uv1[0] * iw1 + w2_m * uv2[0] * iw2) / inv_z_safe
            v_corr = (w0_m * uv0[1] * iw0 + w1_m * uv1[1] * iw1 + w2_m * uv2[1] * iw2) / inv_z_safe

            if use_bilinear:
                # 2. Part B 扩展 1：双线性纹理滤波 (Bilinear Texture Filtering)
                # 在连续纹素中心坐标系下混合 4 个相邻纹素：
                # C(u,v) = (1-wx)(1-wy)T[y0,x0] + wx(1-wy)T[y0,x1] + (1-wx)wy T[y1,x0] + wx*wy T[y1,x1]
                fx = u_corr * TEX_SIZE - 0.5
                fy = v_corr * TEX_SIZE - 0.5
                x0_i = np.floor(fx).astype(np.int32)
                y0_i = np.floor(fy).astype(np.int32)
                wx = (fx - x0_i)[:, None]
                wy = (fy - y0_i)[:, None]
                tx0 = x0_i & TEX_MASK
                ty0 = y0_i & TEX_MASK
                tx1 = (x0_i + 1) & TEX_MASK
                ty1 = (y0_i + 1) & TEX_MASK

                tex_slice = tex_lut[s_idx]
                c00 = tex_slice[ty0, tx0].astype(np.float32)
                c10 = tex_slice[ty0, tx1].astype(np.float32)
                c01 = tex_slice[ty1, tx0].astype(np.float32)
                c11 = tex_slice[ty1, tx1].astype(np.float32)

                blended = (
                    c00 * ((1.0 - wx) * (1.0 - wy))
                    + c10 * (wx * (1.0 - wy))
                    + c01 * ((1.0 - wx) * wy)
                    + c11 * (wx * wy)
                )
                c_slice[depth_pass] = blended.astype(np.uint8)
            else:
                # 最近邻采样 (Nearest-Neighbor Sampling)
                tx = (u_corr * TEX_SIZE).astype(np.int32) & TEX_MASK
                ty = (v_corr * TEX_SIZE).astype(np.int32) & TEX_MASK
                c_slice[depth_pass] = tex_lut[s_idx, ty, tx]
        elif is_unlit:
            c_slice[depth_pass] = col_rgb
        else:
            c_slice[depth_pass] = (base_col_arr * shade).astype(np.uint8)

        if wire_edges is not None:
            wire_edges.append(((x0, y0), (x1, y1), (x2, y2)))

    for fi in vis_indices:
        i0, i1, i2 = faces[fi]
        rasterize_triangle(
            sx[i0], sy[i0], ndc_z[i0], inv_w[i0],
            sx[i1], sy[i1], ndc_z[i1], inv_w[i1],
            sx[i2], sy[i2], ndc_z[i2], inv_w[i2],
            uvs[i0], uvs[i1], uvs[i2],
            intensities[fi], shade_indices[fi]
        )

    for fi in np.nonzero(crossing)[0]:
        i0, i1, i2 = faces[fi]
        clipped = clip_triangle_near(
            v_view[i0], v_view[i1], v_view[i2],
            uvs[i0], uvs[i1], uvs[i2]
        )
        if count_tris:
            frame_triangle_count += len(clipped)
        for cv0, cv1, cv2, cuv0, cuv1, cuv2 in clipped:
            pts_v = np.array([
                [cv0[0], cv0[1], cv0[2], 1.0],
                [cv1[0], cv1[1], cv1[2], 1.0],
                [cv2[0], cv2[1], cv2[2], 1.0],
            ], dtype=np.float32)
            pts_c = pts_v @ proj_mat.T
            ws = np.where(np.abs(pts_c[:, 3]) < 1e-5, 1e-5, pts_c[:, 3])
            c_inv_w = 1.0 / ws
            nx = pts_c[:, 0] * c_inv_w
            ny = pts_c[:, 1] * c_inv_w
            nz = pts_c[:, 2] * c_inv_w
            csx = (nx + 1.0) * 0.5 * W
            csy = (1.0 - ny) * 0.5 * H
            rasterize_triangle(
                csx[0], csy[0], nz[0], c_inv_w[0],
                csx[1], csy[1], nz[1], c_inv_w[1],
                csx[2], csy[2], nz[2], c_inv_w[2],
                cuv0, cuv1, cuv2,
                intensities[fi], shade_indices[fi]
            )


# =========================================================
# 8. 迷宫生成与合并墙体
# =========================================================
DIRECTIONS = {"N": (0, -1, "S"), "E": (1, 0, "W"), "S": (0, 1, "N"), "W": (-1, 0, "E")}
maze = []
wall_rectangles = []
static_maze_mesh = None
cached_mini_color = None
cached_mini_z = None


def generate_maze():
    global maze
    maze = [[{"walls": {"N": True, "E": True, "S": True, "W": True}, "visited": False} for _ in range(COLS)] for _ in range(ROWS)]
    stack = [START_CELL]
    sx, sy = START_CELL
    maze[sy][sx]["visited"] = True
    while stack:
        x, y = stack[-1]
        neighbors = []
        for direction, (dx, dy, opposite) in DIRECTIONS.items():
            nx, ny = x + dx, y + dy
            if 0 <= nx < COLS and 0 <= ny < ROWS and not maze[ny][nx]["visited"]:
                neighbors.append((nx, ny, direction, opposite))
        if neighbors:
            nx, ny, direction, opposite = random.choice(neighbors)
            maze[y][x]["walls"][direction] = False
            maze[ny][nx]["walls"][opposite] = False
            maze[ny][nx]["visited"] = True
            stack.append((nx, ny))
        else:
            stack.pop()
    maze[START_CELL[1]][START_CELL[0]]["walls"]["W"] = False
    maze[FINISH_CELL[1]][FINISH_CELL[0]]["walls"]["E"] = False


def build_merged_maze_mesh():
    all_v, all_uv, all_f = [], [], []
    offset = 0
    cy = WALL_HEIGHT * 0.5
    max_span_len = 0.0

    for r in range(ROWS):
        c = 0
        while c < COLS:
            if maze[r][c]["walls"]["N"]:
                c0 = c
                while c < COLS and maze[r][c]["walls"]["N"]:
                    c += 1
                span = c - c0
                length = span * CELL + WALL_THICKNESS
                max_span_len = max(max_span_len, length)
                v, uv, f = create_box_data((c0 + c) * CELL * 0.5, cy, r * CELL, length, WALL_HEIGHT, WALL_THICKNESS, uv_x=span * 2.0, uv_y=1.0)
                all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
            else:
                c += 1

    c = 0
    while c < COLS:
        if maze[ROWS - 1][c]["walls"]["S"]:
            c0 = c
            while c < COLS and maze[ROWS - 1][c]["walls"]["S"]:
                c += 1
            span = c - c0
            length = span * CELL + WALL_THICKNESS
            max_span_len = max(max_span_len, length)
            v, uv, f = create_box_data((c0 + c) * CELL * 0.5, cy, ROWS * CELL, length, WALL_HEIGHT, WALL_THICKNESS, uv_x=span * 2.0, uv_y=1.0)
            all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
        else:
            c += 1

    for c in range(COLS):
        r = 0
        while r < ROWS:
            if maze[r][c]["walls"]["W"]:
                r0 = r
                while r < ROWS and maze[r][c]["walls"]["W"]:
                    r += 1
                span = r - r0
                length = span * CELL + WALL_THICKNESS
                max_span_len = max(max_span_len, length)
                v, uv, f = create_box_data(c * CELL, cy, (r0 + r) * CELL * 0.5, WALL_THICKNESS, WALL_HEIGHT, length, uv_x=span * 2.0, uv_y=1.0)
                all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
            else:
                r += 1

    r = 0
    while r < ROWS:
        if maze[r][COLS - 1]["walls"]["E"]:
            r0 = r
            while r < ROWS and maze[r][COLS - 1]["walls"]["E"]:
                r += 1
            span = r - r0
            length = span * CELL + WALL_THICKNESS
            max_span_len = max(max_span_len, length)
            v, uv, f = create_box_data(COLS * CELL, cy, (r0 + r) * CELL * 0.5, WALL_THICKNESS, WALL_HEIGHT, length, uv_x=span * 2.0, uv_y=1.0)
            all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
        else:
            r += 1

    return Mesh(np.vstack(all_v), np.vstack(all_f), np.vstack(all_uv), tex_lut=TEX_STONE_LUT, is_static=True, bounding_pad=max_span_len * 0.5 + 30.0)


def build_minimap_static_cache():
    global cached_mini_color, cached_mini_z
    cx, cz = MAZE_WIDTH * 0.5, MAZE_HEIGHT * 0.5
    V_mini = mat_look_at(np.array([cx, 380.0, cz + 0.5], dtype=np.float32), np.array([cx, 0.0, cz], dtype=np.float32))
    P_mini = mat_orthographic(-cx, cx, -cz, cz, 10.0, 900.0)
    cached_mini_color = np.empty((MINI_H, MINI_W, 3), dtype=np.uint8)
    cached_mini_color[:] = SKY_COLOR
    cached_mini_z = np.full((MINI_H, MINI_W), np.inf, dtype=np.float32)
    I = mat_identity()
    render_mesh(static_maze_mesh, I, V_mini, P_mini, cached_mini_color, cached_mini_z, MINI_XS_GRID, MINI_YS_GRID, far_dist=900.0)
    render_mesh(MINIMAP_GROUND_MESH, I, V_mini, P_mini, cached_mini_color, cached_mini_z, MINI_XS_GRID, MINI_YS_GRID, far_dist=900.0)


def cell_center(cell):
    x, y = cell
    return np.array([x * CELL + CELL / 2.0, y * CELL + CELL / 2.0], dtype=float)


def get_wall_rectangles():
    walls = []
    half = WALL_THICKNESS // 2
    thickness = WALL_THICKNESS
    for y in range(ROWS):
        for x in range(COLS):
            px, py = x * CELL, y * CELL
            cell = maze[y][x]["walls"]
            if cell["N"]: walls.append(pygame.Rect(px - half, py - half, CELL + thickness, thickness))
            if cell["W"]: walls.append(pygame.Rect(px - half, py - half, thickness, CELL + thickness))
            if cell["E"] and x == COLS - 1: walls.append(pygame.Rect(px + CELL - half, py - half, thickness, CELL + thickness))
            if cell["S"] and y == ROWS - 1: walls.append(pygame.Rect(px - half, py + CELL - half, CELL + thickness, thickness))
    return walls


def circle_hits_wall(pos, radius):
    for wall in wall_rectangles:
        closest_x = max(wall.left, min(pos[0], wall.right))
        closest_y = max(wall.top, min(pos[1], wall.bottom))
        dx = pos[0] - closest_x
        dy = pos[1] - closest_y
        if dx * dx + dy * dy < radius * radius:
            return True
    return False


def move_player(direction, dt):
    global position
    movement = direction * BALL_SPEED * dt
    max_step = max(2.0, WALL_THICKNESS / 2.0)
    steps = max(1, math.ceil(max(abs(movement[0]), abs(movement[1])) / max_step))
    step_x = movement[0] / steps
    step_y = movement[1] / steps
    for _ in range(steps):
        new_x = position.copy()
        new_x[0] += step_x
        if not circle_hits_wall(new_x, BALL_RADIUS): position[0] = new_x[0]
        new_y = position.copy()
        new_y[1] += step_y
        if not circle_hits_wall(new_y, BALL_RADIUS): position[1] = new_y[1]


# =========================================================
# 9. 游戏实体更新、粒子系统与碰撞逻辑
# =========================================================
def add_particle(particle):
    particles.append(particle)
    if len(particles) > MAX_PARTICLES:
        del particles[:len(particles) - MAX_PARTICLES]


def create_spark(pos_2d, y_height=6.0):
    angle = random.uniform(0, 2 * math.pi)
    speed = random.uniform(25, 110)
    vel = np.array([math.cos(angle) * speed, random.uniform(25, 85), math.sin(angle) * speed], dtype=np.float32)
    life = random.uniform(0.35, 0.75)
    add_particle({
        "pos": np.array([pos_2d[0], y_height, pos_2d[1]], dtype=np.float32),
        "vel": vel, "life": life, "max_life": life,
        "scale": random.uniform(0.6, 1.1), "color": (255, 185, 35), "gravity": 140.0
    })


def create_firework_3d(pos_3d):
    for _ in range(random.randint(40, 60)):
        theta = random.uniform(0, 2 * math.pi)
        phi = random.uniform(0.15, math.pi * 0.85)
        speed = random.uniform(70, 220)
        vel = np.array([math.sin(phi) * math.cos(theta) * speed, abs(math.cos(phi)) * speed * 0.9 + 50.0, math.sin(phi) * math.sin(theta) * speed], dtype=np.float32)
        life = random.uniform(0.7, 1.35)
        add_particle({
            "pos": np.array(pos_3d, dtype=np.float32), "vel": vel,
            "life": life, "max_life": life,
            "scale": random.uniform(0.9, 1.6), "color": random.choice(FIREWORK_COLORS), "gravity": 190.0
        })


def update_particles(dt):
    alive = []
    for p in particles:
        p["vel"][1] -= p["gravity"] * dt
        p["pos"] += p["vel"] * dt
        p["vel"] *= 0.97 ** (dt * FPS)
        p["life"] -= dt
        if p["life"] > 0 and p["pos"][1] >= 0.0:
            alive.append(p)
    particles[:] = alive


def generate_water_holes():
    global water_holes, water_hole_cells
    water_holes = []
    water_hole_cells = set()
    available = [(x, y) for y in range(ROWS) for x in range(COLS) if (x, y) != START_CELL and (x, y) != FINISH_CELL]
    random.shuffle(available)
    for cell in available[:WATER_HOLE_COUNT]:
        water_hole_cells.add(cell)
        water_holes.append({"pos": cell_center(cell), "phase": random.uniform(0, 2 * math.pi)})


def check_water_collision():
    if jump_timer > 0: return False
    for hole in water_holes:
        if np.linalg.norm(position - hole["pos"]) < BALL_RADIUS + WATER_HOLE_RADIUS:
            reset_ball()
            return True
    return False


enemies = []
def get_available_neighbors(cell):
    x, y = cell
    neighbors = []
    for direction, (dx, dy, _) in DIRECTIONS.items():
        if not maze[y][x]["walls"][direction]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < COLS and 0 <= ny < ROWS:
                neighbors.append((nx, ny))
    return neighbors


def generate_enemies():
    global enemies
    enemies = []
    enemy_count = min(2 + level, 8)
    available = [(x, y) for y in range(ROWS) for x in range(COLS) if (x, y) != START_CELL and (x, y) != FINISH_CELL and (x, y) not in water_hole_cells]
    random.shuffle(available)
    for cell in available[:enemy_count]:
        neighbors = get_available_neighbors(cell)
        if not neighbors: continue
        enemies.append({
            "cell": cell, "target": random.choice(neighbors), "previous": cell,
            "pos": cell_center(cell), "speed": ENEMY_SPEED + random.uniform(-10, 20), "yaw": 0.0
        })


def update_enemies(dt):
    for enemy in enemies:
        current = enemy["pos"]
        target = cell_center(enemy["target"])
        direction = target - current
        distance = np.linalg.norm(direction)
        if distance <= 2.0:
            enemy["pos"] = target.copy()
            enemy["previous"] = enemy["cell"]
            enemy["cell"] = enemy["target"]
            neighbors = get_available_neighbors(enemy["cell"])
            if neighbors:
                alternatives = [n for n in neighbors if n != enemy["previous"]]
                enemy["target"] = random.choice(alternatives if alternatives else neighbors)
        else:
            direction /= distance
            enemy["yaw"] = math.atan2(direction[0], direction[1])
            movement = enemy["speed"] * dt
            if movement >= distance: enemy["pos"] = target.copy()
            else: enemy["pos"] += direction * movement


def get_jump_height():
    if jump_timer > 0:
        progress = 1.0 - (jump_timer / JUMP_DURATION)
        return math.sin(progress * math.pi) * JUMP_HEIGHT
    return 0.0


def check_enemy_collision():
    hero_3d = np.array([position[0], 10.0 + get_jump_height(), position[1]], dtype=np.float32)
    for enemy in enemies:
        bird_3d = np.array([enemy["pos"][0], ENEMY_FLIGHT_Y, enemy["pos"][1]], dtype=np.float32)
        if np.linalg.norm(hero_3d - bird_3d) < BALL_RADIUS + ENEMY_RADIUS:
            reset_ball()
            return True
    return False


medals = []
def generate_medals():
    global medals
    medals = []
    available = [(x, y) for y in range(ROWS) for x in range(COLS) if (x, y) not in [START_CELL, FINISH_CELL] and (x, y) not in water_hole_cells]
    random.shuffle(available)
    rewards = [("silver", SILVER_VALUE), ("silver", SILVER_VALUE), ("silver", SILVER_VALUE), ("gold", GOLD_VALUE)]
    for cell, (medal_type, value) in zip(available, rewards):
        medals.append({"pos": cell_center(cell), "type": medal_type, "value": value, "collected": False})


def update_medals():
    global score, collected_medals
    for medal in medals:
        if medal["collected"]: continue
        if np.linalg.norm(position - medal["pos"]) < BALL_RADIUS + 13.0:
            medal["collected"] = True
            score += medal["value"]
            collected_medals += 1


def reset_ball():
    global spark_timer, jump_timer, jump_cooldown
    position[:] = START_POSITION
    spark_timer = 0.0
    jump_timer = 0.0
    jump_cooldown = 0.0


def start_jump():
    global jump_timer, jump_cooldown
    if jump_timer <= 0 and jump_cooldown <= 0:
        jump_timer = JUMP_DURATION
        jump_cooldown = JUMP_COOLDOWN


def generate_level():
    global collected_medals, spark_timer, wall_rectangles, static_maze_mesh, start_time
    reset_ball()
    collected_medals = 0
    spark_timer = 0.0
    particles.clear()
    generate_maze()
    wall_rectangles = get_wall_rectangles()
    static_maze_mesh = build_merged_maze_mesh()
    build_minimap_static_cache()
    generate_water_holes()
    generate_medals()
    generate_enemies()
    start_time = time.time()


def check_finish():
    global level
    if np.linalg.norm(position - cell_center(FINISH_CELL)) < 18.0:
        if collected_medals == TOTAL_MEDALS:
            level += 1
            generate_level()
        else:
            reset_ball()


# =========================================================
# 10. 相机设置、角色渲染与 Part B 大气雾效后处理
# =========================================================
def get_camera_matrices(mode, aspect):
    wx, wz = float(position[0]), float(position[1])
    jh = get_jump_height()

    if mode == 0:
        dist = 168.0 * camera_zoom
        cam_h = 148.0 * camera_zoom
        eye = np.array([wx + math.sin(camera_yaw) * dist, cam_h + jh * 0.35, wz + math.cos(camera_yaw) * dist], dtype=np.float32)
        target = np.array([wx, 12.0 + jh * 0.45, wz], dtype=np.float32)
        fov = 60.0
        far_d = FAR_PLANE_PERSP
        fwd_x, fwd_z = -math.sin(camera_yaw), -math.cos(camera_yaw)
        cull = (float(eye[0]), float(eye[2]), fwd_x, fwd_z, 450.0, 0.45)

    elif mode == 1:
        dist = 88.0 * camera_zoom
        cam_h = 285.0 * camera_zoom
        eye = np.array([wx + math.sin(camera_yaw) * dist, cam_h, wz + math.cos(camera_yaw) * dist], dtype=np.float32)
        target = np.array([wx - math.sin(camera_yaw) * 14.0, 10.0, wz - math.cos(camera_yaw) * 14.0], dtype=np.float32)
        fov = 58.0
        far_d = FAR_PLANE_OVERHEAD
        fwd_x, fwd_z = -math.sin(camera_yaw), -math.cos(camera_yaw)
        cull = (float(eye[0]), float(eye[2]), fwd_x, fwd_z, 480.0, 0.0)

    elif mode == 2:
        fwd_x = math.sin(hero_yaw)
        fwd_z = math.cos(hero_yaw)
        eye = np.array([wx + fwd_x * 4.0, 15.0 + jh, wz + fwd_z * 4.0], dtype=np.float32)
        target = np.array([wx + fwd_x * 60.0, 13.0 + jh * 0.85, wz + fwd_z * 60.0], dtype=np.float32)
        fov = 68.0
        far_d = FAR_PLANE_PERSP
        cull = (float(eye[0]), float(eye[2]), fwd_x, fwd_z, 420.0, 0.50)

    else:
        cx, cz = MAZE_WIDTH * 0.5, MAZE_HEIGHT * 0.5
        eye = np.array([cx, 460.0 * camera_zoom, cz + 0.5], dtype=np.float32)
        target = np.array([cx, 0.0, cz], dtype=np.float32)
        fov = 72.0
        far_d = FAR_PLANE_ORTHO
        cull = None

    V = mat_look_at(eye, target)

    if ortho_projection:
        aim_dist = max(40.0, float(np.linalg.norm(target - eye)))
        if mode == 3:
            half_h = MAZE_HEIGHT * 0.55 * camera_zoom
        else:
            half_h = aim_dist * math.tan(math.radians(fov) * 0.5)
        half_w = half_h * aspect
        P = mat_orthographic(-half_w, half_w, -half_h, half_h, NEAR_PLANE, FAR_PLANE_ORTHO)
        return V, P, FAR_PLANE_ORTHO, None
    else:
        P = mat_perspective(fov, aspect, NEAR_PLANE, far_d)
        return V, P, far_d, cull


def raycast_ground(mx, my, V, P, plane_y=12.0):
    ndc_x = (mx / WIDTH) * 2.0 - 1.0
    ndc_y = 1.0 - (my / HEIGHT) * 2.0
    try:
        inv_vp = np.linalg.inv(P @ V)
    except np.linalg.LinAlgError:
        return None
    p_near = inv_vp @ np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float32)
    p_far = inv_vp @ np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float32)
    if abs(p_near[3]) < 1e-6 or abs(p_far[3]) < 1e-6:
        return None
    origin = p_near[:3] / p_near[3]
    direction = (p_far[:3] / p_far[3]) - origin
    if abs(direction[1]) < 1e-5:
        return None
    t = (plane_y - origin[1]) / direction[1]
    if t <= 0:
        return None
    hit = origin + t * direction
    return np.clip(hit, [-50.0, 8.0, -50.0], [MAZE_WIDTH + 50.0, 120.0, MAZE_HEIGHT + 50.0])


def render_protagonist(wx, wz, jh, t_now, V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid, is_minimap, wire_edges, count_tris=False, use_bilinear=False):
    sh_scale = max(0.35, 1.0 - jh * 0.015)
    M_shadow = mat_translate(wx, 0.25, wz) @ mat_scale(sh_scale, 1.0, sh_scale)
    render_mesh(SHADOW_DISC_MESH, M_shadow, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)

    if hero_index == 0:
        M_root = mat_translate(wx, 8.5 + jh, wz) @ mat_rotate_y(hero_yaw)
        wiggle = math.sin(t_now * (13.0 if hero_moving else 6.0)) * (1.7 if hero_moving else 0.7)
        offsets = [(wiggle * 0.9, -1.5, -16.0), (-wiggle * 0.6, -0.8, -10.5), (wiggle * 0.4, -0.3, -5.0), (0.0, 0.5, 1.5)]
        for seg_mesh, (ox, oy, oz) in zip(WORM_BODY_MESHES, offsets):
            render_mesh(seg_mesh, M_root @ mat_translate(ox, oy, oz), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris, use_bilinear=use_bilinear)
        if not is_minimap:
            for side in (-1.0, 1.0):
                render_mesh(HERO_EYE_WHITE, M_root @ mat_translate(side * 3.8, 4.8, 9.2), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
                render_mesh(HERO_EYE_PUPIL, M_root @ mat_translate(side * 4.0, 5.0, 11.2), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)

    elif hero_index == 1:
        hover = math.sin(t_now * 8.0) * 1.4
        M_root = mat_translate(wx, 10.5 + jh + hover, wz) @ mat_rotate_y(hero_yaw)
        render_mesh(BOT_TORSO_MESH, M_root, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)
        render_mesh(BOT_THRUSTER_MESH, M_root @ mat_translate(0.0, -7.8, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
        M_head = M_root @ mat_translate(0.0, 11.8, 0.0)
        render_mesh(BOT_HEAD_MESH, M_head, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)
        if not is_minimap:
            render_mesh(BOT_VISOR_MESH, M_head @ mat_translate(0.0, 0.8, 5.6), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            render_mesh(BOT_ANTENNA_MESH, M_head @ mat_translate(0.0, 7.8, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            swing = math.sin(t_now * 12.0) * (0.65 if hero_moving else 0.12)
            render_mesh(BOT_ARM_MESH, M_root @ mat_translate(-9.2, 1.5, 0.0) @ mat_rotate_x(swing) @ mat_translate(0.0, -3.5, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            render_mesh(BOT_ARM_MESH, M_root @ mat_translate(9.2, 1.5, 0.0) @ mat_rotate_x(-swing) @ mat_translate(0.0, -3.5, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)

    elif hero_index == 2:
        step_hop = abs(math.sin(t_now * 11.0)) * (3.8 if hero_moving else 1.0)
        M_root = mat_translate(wx, 9.0 + jh + step_hop, wz) @ mat_rotate_y(hero_yaw)
        render_mesh(BUNNY_BODY_MESH, M_root, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)
        M_head = M_root @ mat_translate(0.0, 9.5, 3.2)
        render_mesh(BUNNY_HEAD_MESH, M_head, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)
        ear_tilt = math.sin(t_now * 9.0) * 0.14
        for side in (-1.0, 1.0):
            M_ear = M_head @ mat_translate(side * 3.0, 9.5, -0.5) @ mat_rotate_z(side * (-0.12 + ear_tilt))
            render_mesh(BUNNY_EAR_OUTER, M_ear, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            if not is_minimap:
                render_mesh(BUNNY_EAR_INNER, M_ear @ mat_translate(0.0, -0.4, 0.9), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
        if not is_minimap:
            render_mesh(BUNNY_TAIL_MESH, M_root @ mat_translate(0.0, -1.2, -9.5), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            render_mesh(BUNNY_NOSE_MESH, M_head @ mat_translate(0.0, -0.5, 7.4), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            for side in (-1.0, 1.0):
                render_mesh(HERO_EYE_PUPIL, M_head @ mat_translate(side * 3.2, 1.6, 6.6), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)

    else:
        waddle = math.sin(t_now * 12.0) * (0.16 if hero_moving else 0.04)
        M_root = mat_translate(wx, 9.5 + jh, wz) @ mat_rotate_y(hero_yaw) @ mat_rotate_z(waddle)
        render_mesh(DUCK_BODY_MESH, M_root, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)
        M_head = M_root @ mat_translate(0.0, 10.2, 3.8)
        render_mesh(DUCK_HEAD_MESH, M_head, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)
        render_mesh(DUCK_BILL_MESH, M_head @ mat_translate(0.0, -1.2, 7.6), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
        if not is_minimap:
            flap = math.sin(t_now * 13.0) * (0.45 if hero_moving else 0.12)
            render_mesh(DUCK_WING_MESH, M_root @ mat_translate(-9.5, 0.8, 0.0) @ mat_rotate_z(flap), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            render_mesh(DUCK_WING_MESH, M_root @ mat_translate(9.5, 0.8, 0.0) @ mat_rotate_z(-flap), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            stride = math.sin(t_now * 14.0) * (0.55 if hero_moving else 0.0)
            render_mesh(DUCK_FOOT_MESH, M_root @ mat_translate(-4.2, -8.2, 1.0) @ mat_rotate_x(stride), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            render_mesh(DUCK_FOOT_MESH, M_root @ mat_translate(4.2, -8.2, 1.0) @ mat_rotate_x(-stride), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            for side in (-1.0, 1.0):
                render_mesh(HERO_EYE_PUPIL, M_head @ mat_translate(side * 3.4, 2.0, 6.0), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)


def render_carrot(x, y, z, t_now, medal_type, V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid, wire_edges, count_tris=False):
    spin = t_now * 2.4 + z * 0.03
    M_base = mat_translate(x, y, z) @ mat_rotate_y(spin)
    body_mesh = CARROT_BODY_GOLD if medal_type == "gold" else CARROT_BODY_SILVER
    M_body = M_base @ mat_rotate_x(math.pi)
    render_mesh(body_mesh, M_body, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)
    leaf_top_y = 11.0
    render_mesh(CARROT_LEAF_MAIN, M_base @ mat_translate(0.0, leaf_top_y, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
    render_mesh(CARROT_LEAF_SIDE_L, M_base @ mat_translate(-1.6, leaf_top_y - 0.8, 0.0) @ mat_rotate_z(0.5), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
    render_mesh(CARROT_LEAF_SIDE_R, M_base @ mat_translate(1.6, leaf_top_y - 0.8, 0.0) @ mat_rotate_z(-0.5), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)


def render_dynamic_entities(V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid,
                            cull_info=None, is_minimap=False, wire_edges=None, count_tris=False, use_bilinear=False):
    t_now = pygame.time.get_ticks() / 1000.0

    def in_range(x, z):
        if cull_info is None: return True
        eye_x, eye_z, fwd_x, fwd_z, max_r, _ = cull_info
        dx, dz = x - eye_x, z - eye_z
        return (dx * dx + dz * dz) <= max_r * max_r and (dx * fwd_x + dz * fwd_z) >= -20.0

    # 1. 水坑
    for hole in water_holes:
        hx, hz = float(hole["pos"][0]), float(hole["pos"][1])
        if not in_range(hx, hz): continue
        ripple = 1.0 + math.sin(t_now * 3.2 + hole["phase"]) * 0.08
        M_water = mat_translate(hx, 0.35, hz) @ mat_scale(ripple, 1.0, ripple)
        render_mesh(WATER_DISC_MESH, M_water, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris, use_bilinear=use_bilinear)

    # 2. 终点旗杆
    finish_x = COLS * CELL - 6.0
    finish_z = FINISH_CELL[1] * CELL + CELL * 0.5
    if in_range(finish_x, finish_z):
        render_mesh(POLE_MESH, mat_translate(finish_x, 23.0, finish_z), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
        render_mesh(POLE_TOP_MESH, mat_translate(finish_x, 47.0, finish_z), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
        wave_verts = FINISH_FLAG_MESH.vertices.copy()
        wave_verts[:, 2] = np.sin(t_now * 5.5 + wave_verts[:, 0] * 0.25) * (wave_verts[:, 0] * 0.14)
        animated_flag = Mesh(wave_verts, FINISH_FLAG_MESH.faces, FINISH_FLAG_MESH.uvs, tex_lut=FINISH_FLAG_MESH.tex_lut, unlit=True)
        render_mesh(animated_flag, mat_translate(finish_x + 1.5, 30.0, finish_z), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris, use_bilinear=use_bilinear)

    # 3. 胡萝卜
    for medal in medals:
        if medal["collected"]: continue
        mx, mz = float(medal["pos"][0]), float(medal["pos"][1])
        if not in_range(mx, mz): continue
        bob = math.sin(t_now * 3.2 + mx * 0.05) * 2.5
        render_carrot(mx, 13.0 + bob, mz, t_now, medal["type"], V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid, wire_edges, count_tris=count_tris)

    # 4. 飞鸟
    for enemy in enemies:
        bx, bz = float(enemy["pos"][0]), float(enemy["pos"][1])
        if not in_range(bx, bz): continue
        M_bird = mat_translate(bx, ENEMY_FLIGHT_Y, bz) @ mat_rotate_y(enemy["yaw"])
        render_mesh(BIRD_BODY_MESH, M_bird, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)
        if not is_minimap:
            render_mesh(BIRD_HEAD_MESH, M_bird @ mat_translate(0.0, 3.0, 8.5), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            render_mesh(BIRD_BEAK_MESH, M_bird @ mat_translate(0.0, 2.2, 14.5), V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, count_tris=count_tris)
            flap = math.sin(t_now * 11.0 + bx * 0.1) * 0.55
            M_left_wing = M_bird @ mat_translate(-6.0, 1.5, 0.0) @ mat_rotate_z(flap) @ mat_translate(-5.0, 0.0, 0.0)
            M_right_wing = M_bird @ mat_translate(6.0, 1.5, 0.0) @ mat_rotate_z(-flap) @ mat_translate(5.0, 0.0, 0.0)
            render_mesh(BIRD_WING_MESH, M_left_wing, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)
            render_mesh(BIRD_WING_MESH, M_right_wing, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, wire_edges=wire_edges, count_tris=count_tris)

    # 5. 主角
    if is_minimap or camera_mode != 2:
        render_protagonist(float(position[0]), float(position[1]), get_jump_height(), t_now, V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid, is_minimap, wire_edges, count_tris=count_tris, use_bilinear=use_bilinear)

    # 6. 粒子
    if not is_minimap:
        for p in particles:
            px, pz = float(p["pos"][0]), float(p["pos"][2])
            if not in_range(px, pz): continue
            alpha = max(0.15, p["life"] / p["max_life"])
            sc = p["scale"] * alpha
            M_p = mat_translate(px, float(p["pos"][1]), pz) @ mat_scale(sc, sc, sc)
            col = tuple(int(c * alpha) for c in p["color"])
            render_mesh(PARTICLE_MESH, M_p, V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, override_color=col, count_tris=count_tris)


def visualize_depth_buffer(z_buf, far_dist, is_ortho):
    """F3 调试视图：将 Z-Buffer 还原为线性距离并映射为灰度图"""
    valid = np.isfinite(z_buf)
    vis_rgb = np.full((z_buf.shape[0], z_buf.shape[1], 3), (14, 18, 28), dtype=np.uint8)
    if not np.any(valid):
        return vis_rgb

    ndc = z_buf[valid]
    if is_ortho:
        linear_d = 0.5 * (ndc * (far_dist - NEAR_PLANE) + (far_dist + NEAR_PLANE))
    else:
        denom = np.maximum(1e-5, (far_dist + NEAR_PLANE) - ndc * (far_dist - NEAR_PLANE))
        linear_d = (2.0 * NEAR_PLANE * far_dist) / denom

    norm_d = np.clip((linear_d - NEAR_PLANE) / max(1.0, far_dist * 0.75 - NEAR_PLANE), 0.0, 1.0)
    shade = (np.power(1.0 - norm_d, 1.35) * 245.0).astype(np.uint8)
    vis_rgb[valid, 0] = shade
    vis_rgb[valid, 1] = shade
    vis_rgb[valid, 2] = np.clip(shade.astype(np.int32) + 10, 0, 255).astype(np.uint8)
    return vis_rgb


def apply_atmospheric_fog(color_buf, z_buf, far_dist, is_ortho, density):
    """
    Part B 扩展 2：指数平方大气深度雾效 (Exponential-Squared Atmospheric Fog)
    公式：
      1) 从 NDC 深度 z_ndc 还原相机空间线性深度 d
      2) f = exp( - (density * max(0, d - d_start))^2 )
      3) C_out = f * C_scene + (1 - f) * C_fog
    """
    valid = np.isfinite(z_buf)
    if not np.any(valid):
        return color_buf

    ndc = z_buf[valid]
    if is_ortho:
        linear_d = 0.5 * (ndc * (far_dist - NEAR_PLANE) + (far_dist + NEAR_PLANE))
    else:
        denom = np.maximum(1e-5, (far_dist + NEAR_PLANE) - ndc * (far_dist - NEAR_PLANE))
        linear_d = (2.0 * NEAR_PLANE * far_dist) / denom

    # 近处 65 单位内保持清晰，超出后按指数平方平滑融入雾色
    fog_dist = np.maximum(0.0, linear_d - 65.0)
    fog_factor = np.exp(-((density * fog_dist) ** 2)).astype(np.float32)[:, None]

    fog_color = SKY_COLOR.astype(np.float32)
    scene_rgb = color_buf[valid].astype(np.float32)
    blended = scene_rgb * fog_factor + fog_color * (1.0 - fog_factor)
    color_buf[valid] = np.clip(blended, 0, 255).astype(np.uint8)
    return color_buf


def render_main_scene(V, P, far_dist, cull_info, collect_wire=False):
    """渲染主场景并应用 Part B 扩展效果"""
    global frame_triangle_count
    frame_triangle_count = 0

    FRAME_COLOR_BUF[:] = SKY_COLOR
    FRAME_Z_BUF.fill(np.inf)
    wire_edges = [] if collect_wire else None

    I = mat_identity()
    render_mesh(static_maze_mesh, I, V, P, FRAME_COLOR_BUF, FRAME_Z_BUF, XS_GRID, YS_GRID,
                far_dist=far_dist, cull_info=cull_info, wire_edges=wire_edges,
                count_tris=True, use_bilinear=bilinear_filtering)
    render_dynamic_entities(V, P, far_dist, FRAME_COLOR_BUF, FRAME_Z_BUF, XS_GRID, YS_GRID,
                            cull_info=cull_info, is_minimap=False, wire_edges=wire_edges,
                            count_tris=True, use_bilinear=bilinear_filtering)
    render_mesh(GROUND_MESH_A, I, V, P, FRAME_COLOR_BUF, FRAME_Z_BUF, XS_GRID, YS_GRID,
                far_dist=far_dist, cull_info=cull_info, wire_edges=wire_edges, count_tris=True)
    render_mesh(GROUND_MESH_B, I, V, P, FRAME_COLOR_BUF, FRAME_Z_BUF, XS_GRID, YS_GRID,
                far_dist=far_dist, cull_info=cull_info, wire_edges=wire_edges, count_tris=True)

    if depth_debug_mode:
        return visualize_depth_buffer(FRAME_Z_BUF, far_dist, ortho_projection), wire_edges

    fog_density = FOG_MODES[fog_index][1]
    if fog_density > 0.0:
        apply_atmospheric_fog(FRAME_COLOR_BUF, FRAME_Z_BUF, far_dist, ortho_projection, fog_density)

    return FRAME_COLOR_BUF, wire_edges


# =========================================================
# 11. 2D HUD 界面与右上角小地图
# =========================================================
def draw_ui(current_fps):
    compact = WIDTH < 1220
    top_bar_h = 84 if compact else 56

    pygame.draw.rect(screen, (20, 65, 32), (0, 0, WIDTH, top_bar_h))
    pygame.draw.line(screen, (80, 150, 75), (0, top_bar_h), (WIDTH, top_bar_h), 2)

    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    game_stats = [
        (f"LVL:{level}", WHITE),
        (f"SCORE:{score}", GOLD),
        (f"CARROTS:{collected_medals}/{TOTAL_MEDALS}", (255, 160, 70)),
        (f"TIME:{minutes:02}:{seconds:02}", WHITE),
    ]
    x_cursor = 14
    for text_str, col in game_stats:
        surf = font.render(text_str, True, col)
        screen.blit(surf, (x_cursor, 14))
        x_cursor += surf.get_width() + 18

    mode_names = ["3RD", "OVERHEAD", "1ST", "TOP"]
    proj_name = "ORTHO" if ortho_projection else "PERSP"
    preset_name = QUALITY_PRESETS[quality_index][0]
    filt_name = "BILINEAR" if bilinear_filtering else "NEAREST"
    fog_name = FOG_MODES[fog_index][0]
    dbg_tag = "DEPTH" if depth_debug_mode else ("WIRE" if wireframe_mode else "SHADED")

    tech_str = (
        f"HERO[C]:{HERO_NAMES[hero_index]} | VIEW[V]:{mode_names[camera_mode]} | PROJ[P]:{proj_name} | "
        f"FILT[T]:{filt_name} | FOG[G]:{fog_name} | {preset_name}[F5]:{RENDER_W}x{RENDER_H} | "
        f"TRIS:{frame_triangle_count} | {last_render_ms:.1f}ms ({int(current_fps)}FPS) | {dbg_tag}"
    )
    tech_surf = small_font.render(tech_str, True, (175, 245, 195))
    if compact:
        screen.blit(tech_surf, (14, 50))
    else:
        screen.blit(tech_surf, (max(x_cursor + 8, WIDTH - tech_surf.get_width() - 14), 18))

    pygame.draw.rect(screen, (15, 45, 24), (0, HEIGHT - 32, WIDTH, 32))
    if WIDTH >= 1060:
        inst_str = "WASD:MOVE  SPACE:JUMP  Q/E:ORBIT  P:PERSP/ORTHO  V:VIEW  C:HERO  T:FILTER  G:FOG  F1:WIRE  F3:DEPTH  F5:RES  CLICK:FIREWORKS  R:RESET"
    else:
        inst_str = "WASD:MOVE  SPACE:JUMP  P:PROJ  V:VIEW  T:FILTER  G:FOG  F1:WIRE  F3:DEPTH  F5:RES  R:RESET"
    instructions = small_font.render(inst_str, True, WHITE)
    screen.blit(instructions, (max(8, WIDTH // 2 - instructions.get_width() // 2), HEIGHT - 24))

    if collected_medals < TOTAL_MEDALS:
        message = small_font.render("Collect all 4 carrots to unlock the checkered exit flag!", True, (255, 160, 70))
    else:
        message = small_font.render("EXIT UNLOCKED! Reach the checkered flag to advance!", True, (100, 255, 130))
    screen.blit(message, (max(8, WIDTH // 2 - message.get_width() // 2), top_bar_h + 8))

    # 右上角小地图
    cx, cz = MAZE_WIDTH * 0.5, MAZE_HEIGHT * 0.5
    V_mini = mat_look_at(np.array([cx, 380.0, cz + 0.5], dtype=np.float32), np.array([cx, 0.0, cz], dtype=np.float32))
    P_mini = mat_orthographic(-cx, cx, -cz, cz, 10.0, 900.0)
    mini_buf = cached_mini_color.copy()
    mini_z = cached_mini_z.copy()
    render_dynamic_entities(V_mini, P_mini, 900.0, mini_buf, mini_z, MINI_XS_GRID, MINI_YS_GRID, is_minimap=True)

    pygame.surfarray.blit_array(mini_surface, mini_buf.swapaxes(0, 1))
    disp_w = min(MINI_DISPLAY_W, max(120, int(WIDTH * 0.20)))
    disp_h = int(disp_w * MINI_H / MINI_W)
    scaled_mini = pygame.transform.smoothscale(mini_surface, (disp_w, disp_h))
    mini_x, mini_y = WIDTH - disp_w - 14, top_bar_h + 30
    screen.blit(scaled_mini, (mini_x, mini_y))
    pygame.draw.rect(screen, WHITE, (mini_x - 2, mini_y - 2, disp_w + 4, disp_h + 4), 2)
    mini_label = small_font.render("ORTHO MAP", True, WHITE)
    screen.blit(mini_label, (mini_x + disp_w // 2 - mini_label.get_width() // 2, mini_y + disp_h + 4))


# =========================================================
# 12. 游戏主循环
# =========================================================
if __name__ == "__main__":
    generate_level()

    running = True
    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.05)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE | pygame.DOUBLEBUF)
                rebuild_framebuffer(event.w, event.h, quality_index)
            elif event.type == pygame.MOUSEWHEEL:
                camera_zoom = float(np.clip(camera_zoom - event.y * 0.08, 0.50, 2.20))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                V_click, P_click, _, _ = get_camera_matrices(camera_mode, WIDTH / HEIGHT)
                hit_3d = raycast_ground(event.pos[0], event.pos[1], V_click, P_click, plane_y=14.0)
                if hit_3d is None:
                    hit_3d = np.array([position[0], 28.0, position[1]], dtype=np.float32)
                create_firework_3d(hit_3d)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    start_jump()
                elif event.key == pygame.K_p:
                    ortho_projection = not ortho_projection
                elif event.key == pygame.K_v:
                    camera_mode = (camera_mode + 1) % 4
                elif event.key == pygame.K_c:
                    hero_index = (hero_index + 1) % len(HERO_NAMES)
                elif event.key == pygame.K_t:
                    bilinear_filtering = not bilinear_filtering
                elif event.key == pygame.K_g:
                    fog_index = (fog_index + 1) % len(FOG_MODES)
                elif event.key in (pygame.K_f, pygame.K_F1):
                    wireframe_mode = not wireframe_mode
                elif event.key == pygame.K_F3:
                    depth_debug_mode = not depth_debug_mode
                elif event.key == pygame.K_F5:
                    quality_index = (quality_index + 1) % len(QUALITY_PRESETS)
                    rebuild_framebuffer(WIDTH, HEIGHT, quality_index)
                elif event.key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
                    camera_zoom = max(0.50, camera_zoom - 0.12)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    camera_zoom = min(2.20, camera_zoom + 0.12)
                elif event.key == pygame.K_r:
                    score = 0
                    level = 1
                    generate_level()

        if jump_timer > 0: jump_timer = max(0.0, jump_timer - dt)
        if jump_cooldown > 0: jump_cooldown = max(0.0, jump_cooldown - dt)

        keys = pygame.key.get_pressed()
        if keys[pygame.K_q]: camera_yaw -= 1.8 * dt
        if keys[pygame.K_e]: camera_yaw += 1.8 * dt

        input_forward = 0.0
        input_right = 0.0
        if keys[pygame.K_w] or keys[pygame.K_UP]: input_forward += 1.0
        if keys[pygame.K_s] or keys[pygame.K_DOWN]: input_forward -= 1.0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]: input_right -= 1.0
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]: input_right += 1.0

        if input_forward != 0.0 or input_right != 0.0:
            hero_moving = True
            active_yaw = 0.0 if camera_mode == 3 else camera_yaw
            fwd_vec = np.array([-math.sin(active_yaw), -math.cos(active_yaw)], dtype=float)
            right_vec = np.array([math.cos(active_yaw), -math.sin(active_yaw)], dtype=float)
            direction = fwd_vec * input_forward + right_vec * input_right
            norm = np.linalg.norm(direction)
            if norm > 0:
                direction /= norm
                move_player(direction, dt)
                hero_yaw = math.atan2(direction[0], direction[1])
                spark_timer += dt
                while spark_timer >= SPARK_INTERVAL:
                    create_spark(position, y_height=4.0 + get_jump_height())
                    spark_timer -= SPARK_INTERVAL
        else:
            hero_moving = False
            spark_timer = 0.0

        check_water_collision()
        update_enemies(dt)
        check_enemy_collision()
        update_medals()
        check_finish()
        update_particles(dt)

        t_r0 = time.perf_counter()
        V_main, P_main, far_main, cull_info = get_camera_matrices(camera_mode, RENDER_W / RENDER_H)
        frame_buf, wire_edges = render_main_scene(V_main, P_main, far_main, cull_info, collect_wire=wireframe_mode)
        last_render_ms = (time.perf_counter() - t_r0) * 1000.0

        pygame.surfarray.blit_array(render_surface, frame_buf.swapaxes(0, 1))
        if (RENDER_W, RENDER_H) == (WIDTH, HEIGHT):
            screen.blit(render_surface, (0, 0))
        else:
            pygame.transform.smoothscale(render_surface, (WIDTH, HEIGHT), screen)

        if wireframe_mode and wire_edges:
            sx_scale = WIDTH / RENDER_W
            sy_scale = HEIGHT / RENDER_H
            for p0, p1, p2 in wire_edges:
                pts = [
                    (int(p0[0] * sx_scale), int(p0[1] * sy_scale)),
                    (int(p1[0] * sx_scale), int(p1[1] * sy_scale)),
                    (int(p2[0] * sx_scale), int(p2[1] * sy_scale)),
                ]
                pygame.draw.polygon(screen, (0, 255, 140), pts, 1)

        draw_ui(clock.get_fps())
        pygame.display.flip()

    pygame.quit()