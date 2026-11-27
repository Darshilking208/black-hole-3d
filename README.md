# 3D Relativistic Black Hole Raytracer

A real-time interactive 3D Schwarzschild black hole simulation written in Python with **Numba** (parallel CPU JIT), **NumPy**, and **Pygame**. Instead of pre-baked meshes or fake 2D distortions, every pixel traces a general-relativistic null geodesic through curved spacetime around the black hole.

## Features

- **Exact Schwarzschild Geodesics**: Integrates 3D null geodesics ($\ddot{\vec{x}} = -\frac{3}{2} r_s \frac{|\vec{x} \times \vec{v}|^2}{r^5}\vec{x}$) initialized from a static-observer orthonormal tetrad, reproducing the event horizon shadow ($r_s = 2M$), photon sphere ($1.5\,r_s$), and Einstein star arcs.
- **Gravitationally Lensed Accretion Disk**: Multi-crossing translucent plasma disk with an innermost stable circular orbit (ISCO) at $3\,r_s$, inner plunging wisps, differential Keplerian rotation, gravitational redshift, and **relativistic Doppler beaming**.
- **3D Scene Layers & Diagnostics**:
  - Cube-mapped procedural starfield and tilted Milky Way dust band
  - Optional relativistic polar jets (`J`)
  - Orbiting 3D companion star showing gravitational lensing mirages (`B`)
  - Toggleable celestial spacetime coordinate grid (`G`)
  - Live gravitational time-dilation readout $\sqrt{1 - r_s/r_0}$ at the camera
- **HDR Post-Processing**: Thresholded multi-radius bloom (OpenCV Gaussian blur with a pure-NumPy fallback) and ACES filmic tone mapping.
- **CPU-Only Execution**: Runs on multi-core CPUs via Numba (`@njit(parallel=True, cache=True)`)—no NVIDIA GPU or CUDA required.

## Installation

Python 3.10+ (tested on Python 3.13) is recommended:

```bash
pip install -r requirements.txt
```

> Note: `opencv-python` accelerates HDR bloom blurring; if omitted, the renderer automatically falls back to a pure-NumPy separable blur.

## Usage

Launch the interactive 3D simulation:

```bash
python black_hole_3D.py
```

*(The very first launch compiles and caches the Numba raytracing kernel, which takes a few seconds; subsequent runs start from cache.)*

### CLI Options

```bash
python black_hole_3D.py --help
```

| Flag | Default | Description |
|---|---|---|
| `--mass` | `1.0` | Black hole mass $M$ ($r_s = 2M$) |
| `--quality` | `2` | Live render preset: `1` (Fast), `2` (Balanced), `3` (Sharp) |
| `--render PATH` | `None` | Headless mode: render one PNG frame to `PATH` and exit |
| `--width` | `1280` | Output width when using `--render` |
| `--height` | `720` | Output height when using `--render` |
| `--jets` | `False` | Enable relativistic polar jets at startup |
| `--grid` | `False` | Enable celestial spacetime lensing grid at startup |

Example headless render:

```bash
python black_hole_3D.py --render black_hole.png --width 1600 --height 900 --jets --grid
```

## Interactive Controls

| Input | Action |
|---|---|
| `Left-Drag` / `WASD` / `Arrow Keys` | Orbit 3D camera around the black hole |
| `Mouse Wheel` / `Q` / `E` | Zoom in / out (down to $1.28\,r_s$) |
| `SPACE` | Pause / resume time evolution (auto-sharpens when paused) |
| `O` | Toggle smooth auto-orbit camera |
| `V` | Toggle relativistic Doppler beaming |
| `J` | Toggle relativistic polar jets |
| `B` | Toggle orbiting 3D companion star |
| `G` | Toggle celestial spacetime lensing grid |
| `L` | Toggle accretion disk |
| `K` | Toggle photon-sphere halo glow |
| `+` / `-` | Increase / decrease black hole mass $M$ |
| `1` / `2` / `3` | Live quality presets (`Fast` / `Balanced` / `Sharp`) |
| `P` / `F12` | Save a `1600×900` HD PNG screenshot |
| `H` | Toggle telemetry HUD |
| `R` | Reset camera and mass |
| `ESC` | Quit |
