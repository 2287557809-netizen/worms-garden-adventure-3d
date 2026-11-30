# Worm's Garden Adventure 3D

**Author:** <Pei Shenghui> (GDLCLX)  
**Course:** Computer Graphics Programming (`GEIAL31L-B2a`)  
**Instructor:** Dr. Jawad Alshboul — Institute of Informatics, University of Miskolc  

A 2D-to-3D software-rendered maze adventure game built from scratch in Python using **NumPy** (4×4 homogeneous transforms, camera matrices, perspective/orthographic projections, Sutherland-Hodgman near-plane clipping, barycentric rasterization, Z-buffer), **Pillow** (procedural textures & pre-baked lighting LUTs), and **Pygame** (window management, input handling, framebuffer blitting, 2D HUD).

---

## 1. Environment & Installation

### Tested Versions
- **Python:** 3.11.9
- **NumPy:** 1.26+ / 2.0+
- **Pillow:** 10.0+
- **Pygame:** 2.6.1

### Install Dependencies
```bash
python -m pip install numpy pillow pygame
```

---

## 2. How to Run

### Launch the 3D Game
```bash
python worms_garden_3d.py
```

### Run Automated Unit Tests
```bash
python tests/test_graphics.py
```

---

## 3. Controls

| Key / Input | Action |
| :--- | :--- |
| **`W A S D` / Arrow Keys** | Move character along the world $X/Z$ ground plane |
| **`SPACE`** | Physics-based vertical $Y$ jump (clears ground water puddles) |
| **`Q` / `E`** | Orbit camera yaw left / right |
| **Mouse Wheel / `-` `=`** | Zoom camera distance (`0.50x` – `2.20x`) |
| **`P`** | Toggle **Perspective (`PERSP`)** vs. **Orthographic (`ORTHO`)** projection in place |
| **`V`** | Cycle camera presets (`3RD`, `OVERHEAD`, `1ST`, `TOP`) |
| **`C`** | Switch playable 3D character (`WORMY`, `ROBOT`, `BUNNY`, `DUCK`) |
| **`T`** | **[Part B Extension 1]** Toggle **Bilinear** vs. **Nearest-Neighbor** texture filtering |
| **`G`** | **[Part B Extension 2]** Cycle **Exponential-Squared Atmospheric Depth Fog** (`OFF`, `LIGHT`, `DENSE`) |
| **`F1` / `F`** | Toggle triangle wireframe overlay (`WIRE`) |
| **`F3`** | Toggle linearized Z-Buffer depth visualization (`DEPTH`) |
| **`F5`** | Cycle internal render resolution presets (`FAST`, `BALANCED`, `HIGH`, `NATIVE`) |
| **Left Mouse Click** | **[Part B Extension 3]** Cast 3D camera ray onto ground plane to launch 3D fireworks |
| **`R` / `ESC`** | Reset score & level / Quit game |

---

## 4. Implemented Features Summary

### Part A: Core 3D Pipeline
- **World Space & Maze Conversion:** Reuses the DFS recursive-backtracking maze topology (`COLS=23, ROWS=15`) and merges collinear walls into low-polygon 3D prism meshes.
- **Custom Software Rasterizer:** Implements 4×4 matrix pipelines, camera `LookAt` basis, perspective & orthographic projections, perspective-correct UV interpolation, near-plane triangle clipping, back-face culling, and per-pixel Z-buffer hidden-surface removal.
- **Shading & Procedural Textures:** Ambient + Lambertian diffuse lighting combined with Pillow-generated stone, water ripple, dirt, and checkerboard textures.
- **3D Gameplay:** Vertical jump physics, height-aware collision rules for water holes and patrolling 3D birds, 4 collectible carrots unlocking the animated finish flag, and 3D particle effects.

### Part B: Original Extensions
1. **Bilinear Texture Filtering (`T` key):** Custom vectorized 4-texel bilinear interpolation in continuous texel space to eliminate magnification aliasing on walls and checkerboard flags.
2. **Exponential-Squared Atmospheric Fog (`G` key):** Reconstructs linear camera depth from the Z-buffer and blends scene fragments into sky color via $f = \exp(-(\rho \cdot \max(0, d - d_{\text{start}}))^2)$.
3. **Mouse-to-World 3D Raycasting Fireworks (Left Click):** Unprojects 2D cursor coordinates through $(PV)^{-1}$ and intersects the view ray with the horizontal ground plane to spawn 3D particles.

---

## 5. External Code & Assets Statement
- Gameplay rules and maze generation logic were adapted from the course starter file `Start2Dto3D.py` provided for `GEIAL31L-B2a`.
- All 3D linear algebra, rasterization, clipping, lighting, procedural textures (generated via Pillow), and character/environment meshes were written originally for this project without external 3D engines or third-party assets.

## 6. Demo Video
- **Gameplay & Feature Walkthrough (2–4 min):** [Watch / Download Demo Video (GitHub Release v1.0.0)](https://github.com/2287557809-netizen/worms-garden-adventure-3d/releases/tag/v1.0.0)