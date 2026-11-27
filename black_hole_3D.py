"""
3D Relativistic Black Hole Simulation (Schwarzschild Raytracer)
=================================================================

Real-time general-relativistic ray-traced 3D Black Hole visualization built
with Numba (parallel CPU JIT) + NumPy + Pygame.

Physics & Rendering Highlights
------------------------------
• Exact Schwarzschild null-geodesic integration in 3D Cartesian coordinates
  (d²x/dλ² = -3/2 · r_s · |x × v|² / r⁵ · x) with static-tetrad ray launch
• Event horizon shadow (r = r_s) and photon sphere (r = 1.5 r_s)
• Multi-image gravitationally lensed accretion disk (ISCO at 3 r_s)
  with seamless spiral plasma turbulence & differential Keplerian shear
• Relativistic Doppler beaming & gravitational redshift (blue-white
  approaching limb, deep amber-crimson receding limb)
• Optional relativistic polar jets, orbiting companion star (showing
  live Einstein mirages), and celestial spacetime coordinate grid
• HDR multi-pass bloom + ACES filmic tone mapping
• Interactive 3D orbit camera, dynamic mass scaling, and 1600×900 PNG export

Controls
--------
  Left-Drag / Arrows / WASD : Orbit 3D camera around the black hole
  Scroll Wheel / Q / E      : Zoom in / out (down to 1.28 r_s!)
  SPACE                     : Pause / Resume time evolution
  O                         : Toggle smooth auto-orbit camera
  V                         : Toggle Relativistic Doppler beaming
  J                         : Toggle Relativistic polar jets
  B                         : Toggle orbiting 3D companion star
  G                         : Toggle celestial spacetime lensing grid
  L                         : Toggle accretion disk
  K                         : Toggle photon-sphere halo glow
  + / -                     : Increase / Decrease black hole mass
  1 / 2 / 3                 : Live quality preset (Fast / Balanced / Sharp)
  P / F12                   : Save 1600×900 HD ray-traced PNG screenshot
  H                         : Toggle telemetry HUD
  R                         : Reset camera & physics parameters
  ESC                       : Quit
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings

# Suppress pygame's startup banner and pkg_resources deprecation warning
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

try:
    import numpy as np
    from numba import njit, prange
    import pygame
except ImportError as exc:
    print(f"\n[Error] Missing required dependency: {exc}")
    print(f"Active Python interpreter: {sys.executable}")
    print("Install dependencies with:\n    python -m pip install numpy numba pygame opencv-python\n")
    sys.exit(1)

try:
    import cv2  # Optional: speeds up HDR bloom Gaussian blur
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


# ══════════════════════════════════════════════════════════════════════════════
#  NUMBA-ACCELERATED RELATIVISTIC PHYSICS & SHADING KERNELS
# ══════════════════════════════════════════════════════════════════════════════

@njit(inline="always", fastmath=True)
def _clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@njit(inline="always", fastmath=True)
def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@njit(inline="always", fastmath=True)
def _hash3(ix: int, iy: int, iz: int) -> float:
    """Deterministic 32-bit integer hash mapped to [0, 1)."""
    n = (ix * 374761393 + iy * 668265263 + iz * 2147483647) & 0x7FFFFFFF
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0x7FFFFFFF) / 2147483648.0


@njit(inline="always", fastmath=True)
def _value_noise_3d(x: float, y: float, z: float) -> float:
    """Smooth trilinear 3D value noise in [0, 1]."""
    ix = int(math.floor(x))
    iy = int(math.floor(y))
    iz = int(math.floor(z))
    fx = x - ix
    fy = y - iy
    fz = z - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    c000 = _hash3(ix, iy, iz)
    c100 = _hash3(ix + 1, iy, iz)
    c010 = _hash3(ix, iy + 1, iz)
    c110 = _hash3(ix + 1, iy + 1, iz)
    c001 = _hash3(ix, iy, iz + 1)
    c101 = _hash3(ix + 1, iy, iz + 1)
    c011 = _hash3(ix, iy + 1, iz + 1)
    c111 = _hash3(ix + 1, iy + 1, iz + 1)

    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux

    y0 = x00 + (x10 - x00) * uy
    y1 = x01 + (x11 - x01) * uy
    return y0 + (y1 - y0) * uz


@njit(inline="always", fastmath=True)
def _fbm_3d(x: float, y: float, z: float) -> float:
    """3-octave fractal Brownian motion for swirling plasma and nebulae."""
    val = 0.0
    amp = 0.55
    freq = 1.0
    for _ in range(3):
        val += amp * _value_noise_3d(x * freq, y * freq, z * freq)
        freq *= 2.07
        amp *= 0.48
    return val


@njit(inline="always", fastmath=True)
def _blackbody_rgb(temp_norm: float) -> tuple:
    """
    Map normalized plasma temperature [0, ~1.8] to physical accretion RGB.
    Handles both redshifted infrared/crimson (<0.3) and blueshifted hot
    cyan-white (>1.1) smoothly.
    """
    t = _clamp(temp_norm, 0.0, 1.8)
    if t < 0.35:
        u = t / 0.35
        r = 0.25 + 0.75 * u
        g = 0.03 + 0.14 * u * u
        b = 0.01 * u
    elif t < 0.75:
        u = (t - 0.35) / 0.40
        r = 1.0
        g = 0.17 + 0.55 * u
        b = 0.01 + 0.18 * u * u
    elif t < 1.15:
        u = (t - 0.75) / 0.40
        r = 1.0
        g = 0.72 + 0.26 * u
        b = 0.19 + 0.68 * u
    else:
        u = (t - 1.15) / 0.65
        r = 1.0 - 0.22 * u
        g = 0.98 - 0.04 * u
        b = 0.87 + 0.13 * u
    return r, g, b


@njit(inline="always", fastmath=True)
def _sample_skybox(
    dx: float, dy: float, dz: float, show_grid: bool
) -> tuple:
    """
    Evaluate background cosmic nebula, crisp procedural stars, and optional
    celestial coordinate grid from an escaped photon's asymptotic direction.
    """
    # Normalize direction
    inv = 1.0 / max(1e-12, math.sqrt(dx * dx + dy * dy + dz * dz))
    dx *= inv
    dy *= inv
    dz *= inv

    # ── 1. Tilted Milky Way / Cosmic Dust Band ─────────────────────────────
    # Tilt galactic plane ~28 deg relative to accretion disk so lensing is dramatic
    gal_y = dy * 0.88 - dz * 0.47 + dx * 0.10
    band = math.exp(-gal_y * gal_y * 14.0)
    neb = _fbm_3d(dx * 2.8 + 1.7, dy * 2.8 - 0.9, dz * 2.8 + 3.1)
    dust = _fbm_3d(dx * 6.2 - 2.4, dy * 6.2 + 1.5, dz * 6.2 - 1.1)
    mw_density = band * max(0.0, neb - 0.22) * (1.15 - 0.65 * dust)

    # Subtle deep-space background + galactic glow
    r = 0.008 + mw_density * (0.16 + 0.14 * neb)
    g = 0.011 + mw_density * (0.19 + 0.09 * (1.0 - dust))
    b = 0.024 + mw_density * (0.36 + 0.18 * neb)

    # Warm galactic core bulge toward (+x, +z)
    core_dot = max(0.0, dx * 0.68 + dz * 0.66 + dy * 0.31)
    core = (core_dot ** 6) * band * (0.65 + 0.35 * neb)
    r += core * 0.28
    g += core * 0.18
    b += core * 0.10

    # ── 2. Crisp Anti-Aliased Procedural Stars (Cube-Mapped Grid) ──────────
    # Project onto dominant cube face so stars are uniform and never stretch
    ax = abs(dx)
    ay = abs(dy)
    az = abs(dz)
    if ax >= ay and ax >= az:
        face = 0 if dx > 0.0 else 1
        su = dz / ax
        sv = dy / ax
    elif ay >= ax and ay >= az:
        face = 2 if dy > 0.0 else 3
        su = dx / ay
        sv = dz / ay
    else:
        face = 4 if dz > 0.0 else 5
        su = dx / az
        sv = dy / az

    # Two density layers of stars
    for layer in range(2):
        grid_n = 42.0 if layer == 0 else 78.0
        gx = (su + 1.0) * 0.5 * grid_n
        gy = (sv + 1.0) * 0.5 * grid_n
        ix = int(math.floor(gx))
        iy = int(math.floor(gy))
        fx = gx - ix
        fy = gy - iy

        h_exist = _hash3(ix + face * 131, iy + layer * 97, face * 17 + layer)
        thresh = 0.905 if layer == 0 else 0.935
        if h_exist > thresh:
            jx = 0.22 + 0.56 * _hash3(ix * 3 + 7, iy * 5 + 11, face + layer * 41)
            jy = 0.22 + 0.56 * _hash3(ix * 7 + 13, iy * 3 + 19, face + layer * 73)
            du = fx - jx
            dv = fy - jy
            dist2 = du * du + dv * dv
            star_rad = 0.022 if layer == 0 else 0.015
            if dist2 < star_rad:
                intensity = math.exp(-dist2 / (star_rad * 0.18))
                lum = (0.7 + 1.6 * ((h_exist - thresh) / (1.0 - thresh))) * intensity
                tint = _hash3(ix * 11, iy * 17, face * 29 + layer)
                if tint < 0.30:        # Hot blue-white star
                    sr, sg, sb = 0.72, 0.85, 1.0
                elif tint < 0.72:      # White / yellow-white star
                    sr, sg, sb = 1.0, 0.96, 0.90
                else:                  # Warm orange K/M star
                    sr, sg, sb = 1.0, 0.74, 0.48
                r += sr * lum
                g += sg * lum
                b += sb * lum

    # ── 3. Optional Spacetime Lensing Celestial Grid ───────────────────────
    if show_grid:
        theta = math.acos(_clamp(dy, -1.0, 1.0))
        phi = math.atan2(dz, dx)
        # 18 deg latitude / longitude spacing
        step_ang = math.pi / 10.0
        d_lat = abs(((theta + 0.5 * step_ang) % step_ang) - 0.5 * step_ang)
        d_lon = abs(((phi + math.pi + 0.5 * step_ang) % step_ang) - 0.5 * step_ang)
        d_lon *= max(0.25, math.sin(theta))
        line = max(
            math.exp(-(d_lat * d_lat) / 0.000035),
            math.exp(-(d_lon * d_lon) / 0.000035),
        )
        # Highlight celestial equator faintly in gold, other lines in cyan
        eq = math.exp(-((theta - 0.5 * math.pi) ** 2) / 0.000075)
        r += line * 0.12 + eq * 0.32
        g += line * 0.36 + eq * 0.22
        b += line * 0.58 + eq * 0.06

    return r, g, b


@njit(inline="always", fastmath=True)
def _sample_disk(
    xh: float,
    zh: float,
    vx: float,
    vy: float,
    vz: float,
    rs: float,
    sim_time: float,
    use_doppler: bool,
) -> tuple:
    """
    Evaluate accretion disk emission (r, g, b, alpha) at equatorial crossing
    (xh, 0, zh) with ray velocity (vx, vy, vz).
    """
    r = math.sqrt(xh * xh + zh * zh)
    r_isco = 3.0 * rs
    r_inner_plunge = 1.75 * rs
    r_outer = 11.5 * rs

    if r < r_inner_plunge or r > r_outer:
        return 0.0, 0.0, 0.0, 0.0

    # Smooth radial envelope: faint plunging wisps inside ISCO, bright core at
    # 3.1-5.5 rs, smooth exponential falloff out to 11.5 rs
    if r < r_isco:
        radial_env = 0.28 * _smoothstep(r_inner_plunge, r_isco, r) ** 1.6
    else:
        inner_rise = _smoothstep(r_isco * 0.96, r_isco * 1.18, r)
        outer_fall = 1.0 - _smoothstep(r_outer * 0.55, r_outer, r)
        radial_env = (0.30 + 0.70 * inner_rise) * (outer_fall ** 1.35)

    if radial_env <= 0.002:
        return 0.0, 0.0, 0.0, 0.0

    # Differential Keplerian rotation: inner rings orbit much faster than outer
    r_norm = r / rs
    omega = 2.6 * (3.0 / max(1.6, r_norm)) ** 1.5
    phi = math.atan2(zh, xh) - omega * sim_time

    # Seamless 3D periodic coordinates (zero seam across phi = +-pi)
    cphi = math.cos(phi)
    sphi = math.sin(phi)
    log_r = math.log(max(1.0, r_norm))

    # Spiral arms + concentric plasma rings + fine turbulent clumps
    spiral = 0.5 + 0.5 * math.sin(2.0 * phi + 7.5 * log_r)
    rings = 0.5 + 0.5 * math.sin(r_norm * 5.2 + 1.8 * math.sin(phi * 3.0 + 4.0 * log_r))
    turb = _fbm_3d(cphi * 2.2 + log_r * 2.8, sphi * 2.2 - log_r * 1.7, log_r * 3.6)
    fine = _value_noise_3d(cphi * 5.5 + 1.3, sphi * 5.5 - 2.1, r_norm * 2.6)

    clump = (0.38 + 0.62 * turb) * (0.58 + 0.42 * rings) * (0.72 + 0.28 * spiral) * (0.75 + 0.25 * fine)

    # Temperature profile: T(r) ~ r^(-3/4) normalized so ISCO is ~1.05
    temp_base = (3.1 / max(2.2, r_norm)) ** 0.72
    temp_base *= 0.80 + 0.42 * clump

    # ── Relativistic Doppler Beaming + Gravitational Redshift ──────────────
    g_shift = 1.0
    if use_doppler:
        # Local static-frame Keplerian orbital velocity in Schwarzschild metric
        v_orb = math.sqrt(0.5 / max(0.55, r_norm - 1.0))
        if v_orb > 0.78:
            v_orb = 0.78
        gamma = 1.0 / math.sqrt(1.0 - v_orb * v_orb)

        # Tangent velocity vector (CCW around +y axis)
        inv_r = 1.0 / r
        tx = -zh * inv_r * v_orb
        tz = xh * inv_r * v_orb

        # Photon moves from disk toward camera, i.e., opposite to backward ray v
        inv_v = 1.0 / max(1e-12, math.sqrt(vx * vx + vy * vy + vz * vz))
        beta_los = -(vx * tx + vz * tz) * inv_v

        doppler = 1.0 / (gamma * max(0.22, 1.0 - beta_los))
        grav_red = math.sqrt(max(0.08, 1.0 - 1.0 / r_norm))
        g_shift = doppler * grav_red

    # Bolometric intensity scales strongly with g (~ g^3), clamped for clean HDR
    flux_boost = _clamp(g_shift ** 2.85, 0.16, 3.6)
    temp_obs = temp_base * _clamp(g_shift ** 0.90, 0.35, 1.55)

    cr, cg, cb = _blackbody_rgb(temp_obs)
    brightness = (0.45 + 1.85 * temp_base) * radial_env * clump * flux_boost

    # Optical opacity: denser in main disk, semi-translucent at edges & plunges
    alpha = _clamp(radial_env * (0.48 + 0.52 * clump), 0.0, 0.93)
    return cr * brightness, cg * brightness, cb * brightness, alpha


@njit(parallel=True, fastmath=True, cache=True)
def render_black_hole_kernel(
    width: int,
    height: int,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    fwd_x: float,
    fwd_y: float,
    fwd_z: float,
    right_x: float,
    right_y: float,
    right_z: float,
    up_x: float,
    up_y: float,
    up_z: float,
    fov_scale: float,
    rs: float,
    sim_time: float,
    show_disk: bool,
    use_doppler: bool,
    show_jets: bool,
    show_grid: bool,
    show_photon_glow: bool,
    show_companion: bool,
    star_x: float,
    star_y: float,
    star_z: float,
    star_rad: float,
    max_steps: int,
) -> np.ndarray:
    """
    Raytrace Schwarzschild null geodesics across every pixel in parallel.
    Returns a linear-HDR float32 array of shape (height, width, 3).
    """
    hdr = np.empty((height, width, 3), dtype=np.float32)

    r0 = math.sqrt(cam_x * cam_x + cam_y * cam_y + cam_z * cam_z)
    inv_r0 = 1.0 / max(1e-9, r0)
    r0x = cam_x * inv_r0
    r0y = cam_y * inv_r0
    r0z = cam_z * inv_r0

    # Static observer local tetrad radial scaling factor
    lapse_inv = 1.0 / math.sqrt(max(0.05, 1.0 - rs * inv_r0))

    aspect = width / float(height)
    r_capture = rs * 1.008
    r_escape = max(32.0 * rs, r0 * 1.65)
    r_escape2 = r_escape * r_escape
    r_photon = 1.5 * rs
    jet_max_y = 14.0 * rs

    for py in prange(height):
        ndc_y = (1.0 - 2.0 * (py + 0.5) / height) * fov_scale
        for px in range(width):
            ndc_x = (2.0 * (px + 0.5) / width - 1.0) * aspect * fov_scale

            # Local sky direction (unit vector)
            dx = fwd_x + ndc_x * right_x + ndc_y * up_x
            dy = fwd_y + ndc_x * right_y + ndc_y * up_y
            dz = fwd_z + ndc_x * right_z + ndc_y * up_z
            inv_d = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
            dx *= inv_d
            dy *= inv_d
            dz *= inv_d

            # Transform ray direction into exact Schwarzschild coordinate velocity
            dr = dx * r0x + dy * r0y + dz * r0z
            dpx = dx - dr * r0x
            dpy = dy - dr * r0y
            dpz = dz - dr * r0z

            rx = cam_x
            ry = cam_y
            rz = cam_z
            vx = dr * r0x + lapse_inv * dpx
            vy = dr * r0y + lapse_inv * dpy
            vz = dr * r0z + lapse_inv * dpz

            # Conserved angular momentum h = x x v -> exact impact parameter b
            hx = ry * vz - rz * vy
            hy = rz * vx - rx * vz
            hz = rx * vy - ry * vx
            h2 = hx * hx + hy * hy + hz * hz
            k_const = -1.5 * rs * h2

            r2 = r0 * r0
            r = r0
            inv_r5 = 1.0 / (r2 * r2 * r)
            ax = k_const * rx * inv_r5
            ay = k_const * ry * inv_r5
            az = k_const * rz * inv_r5

            accum_r = 0.0
            accum_g = 0.0
            accum_b = 0.0
            trans = 1.0
            min_r = r0
            captured = False
            hit_star = False
            b_ray = math.sqrt(h2)
            fast_exit_r2 = (16.0 * rs) ** 2
            fast_exit_b = 13.5 * rs

            for _ in range(max_steps):
                # Adaptive step size: tight near photon sphere, large in far field
                if r < 3.6 * rs:
                    dt = max(0.032 * rs, 0.068 * r)
                elif r < 6.0 * rs:
                    dt = 0.145 * r
                else:
                    dt = min(3.0 * rs, 0.21 * r)

                # Velocity-Verlet position update
                half_dt2 = 0.5 * dt * dt
                nx = rx + vx * dt + ax * half_dt2
                ny = ry + vy * dt + ay * half_dt2
                nz = rz + vz * dt + az * half_dt2

                nr2 = nx * nx + ny * ny + nz * nz
                nr = math.sqrt(nr2)
                if nr < min_r:
                    min_r = nr

                # Check event horizon capture
                if nr <= r_capture:
                    captured = True
                    break

                # ── Equatorial Accretion Disk Crossing (y = 0) ─────────────
                if show_disk and trans > 0.015:
                    if (ry > 0.0 and ny <= 0.0) or (ry < 0.0 and ny >= 0.0):
                        denom = ry - ny
                        frac = ry / denom if abs(denom) > 1e-12 else 0.5
                        xh = rx + (nx - rx) * frac
                        zh = rz + (nz - rz) * frac
                        # Midpoint velocity for Doppler shift
                        dr_r, dr_g, dr_b, d_alpha = _sample_disk(
                            xh, zh, vx, vy, vz, rs, sim_time, use_doppler
                        )
                        if d_alpha > 0.0:
                            accum_r += trans * dr_r * d_alpha
                            accum_g += trans * dr_g * d_alpha
                            accum_b += trans * dr_b * d_alpha
                            trans *= 1.0 - d_alpha

                # ── Relativistic Polar Jets (Volumetric along +-y cone) ────
                if show_jets and trans > 0.02:
                    mid_y = 0.5 * (ry + ny)
                    abs_y = abs(mid_y)
                    if 1.15 * rs < abs_y < jet_max_y:
                        mid_x = 0.5 * (rx + nx)
                        mid_z = 0.5 * (rz + nz)
                        rho = math.sqrt(mid_x * mid_x + mid_z * mid_z)
                        cone_r = rs * (0.22 + 0.14 * ((abs_y / rs) ** 0.85))
                        if rho < cone_r * 1.4:
                            rad_prof = math.exp(-(rho * rho) / (0.38 * cone_r * cone_r))
                            ax_prof = (1.0 - abs_y / jet_max_y) * _smoothstep(1.15 * rs, 2.8 * rs, abs_y)
                            helix = 0.65 + 0.35 * math.sin(
                                3.0 * math.atan2(mid_z, mid_x)
                                + (abs_y / rs) * 1.8
                                - sim_time * 4.5
                            )
                            jet_e = rad_prof * ax_prof * helix * (dt / rs) * 0.42
                            if jet_e > 0.001:
                                accum_r += trans * jet_e * 0.48
                                accum_g += trans * jet_e * 0.72
                                accum_b += trans * jet_e * 1.55
                                trans *= max(0.0, 1.0 - jet_e * 0.25)

                # ── Orbiting 3D Companion Star Intersection ────────────────
                if show_companion and trans > 0.02:
                    # Closest distance from segment (r -> n) to companion star center
                    seg_x = nx - rx
                    seg_y = ny - ry
                    seg_z = nz - rz
                    seg_len2 = seg_x * seg_x + seg_y * seg_y + seg_z * seg_z
                    to_sx = star_x - rx
                    to_sy = star_y - ry
                    to_sz = star_z - rz
                    proj = _clamp(
                        (to_sx * seg_x + to_sy * seg_y + to_sz * seg_z)
                        / max(1e-12, seg_len2),
                        0.0,
                        1.0,
                    )
                    cx = rx + seg_x * proj - star_x
                    cy = ry + seg_y * proj - star_y
                    cz = rz + seg_z * proj - star_z
                    d_star = math.sqrt(cx * cx + cy * cy + cz * cz)

                    if d_star <= star_rad:
                        limb = math.sqrt(max(0.0, 1.0 - (d_star / star_rad) ** 2))
                        core_b = 1.6 + 2.4 * limb
                        accum_r += trans * (0.75 * core_b)
                        accum_g += trans * (0.94 * core_b)
                        accum_b += trans * (1.35 * core_b)
                        trans = 0.0
                        hit_star = True
                        break
                    elif d_star < star_rad * 2.8:
                        corona = math.exp(-((d_star - star_rad) / (star_rad * 0.75)) ** 2)
                        c_emit = corona * (dt / rs) * 0.45
                        accum_r += trans * c_emit * 0.45
                        accum_g += trans * c_emit * 0.75
                        accum_b += trans * c_emit * 1.35

                # Velocity-Verlet acceleration & velocity update
                inv_nr5 = 1.0 / (nr2 * nr2 * nr)
                nax = k_const * nx * inv_nr5
                nay = k_const * ny * inv_nr5
                naz = k_const * nz * inv_nr5

                half_dt = 0.5 * dt
                vx += (ax + nax) * half_dt
                vy += (ay + nay) * half_dt
                vz += (az + naz) * half_dt

                rx, ry, rz = nx, ny, nz
                ax, ay, az = nax, nay, naz
                r2, r = nr2, nr

                # Early escape when far out and heading away from origin
                outward = (rx * vx + ry * vy + rz * vz) > 0.0
                if outward and (r2 > r_escape2 or (b_ray > fast_exit_b and r2 > fast_exit_r2)):
                    break
            else:
                # Ray exhausted all steps while still orbiting photon sphere -> absorbed
                if r < 2.85 * rs:
                    captured = True

            # Subtle photon-sphere gravitational glow around shadow edge
            if show_photon_glow and trans > 0.01:
                b_crit = 2.598076211353316 * rs
                if not captured and min_r < 2.4 * rs and b_ray >= b_crit * 0.98:
                    prox = (b_ray - b_crit) / (0.28 * rs)
                    halo = math.exp(-prox * prox) * 0.36
                    accum_r += trans * halo * 1.15
                    accum_g += trans * halo * 0.62
                    accum_b += trans * halo * 0.24

            # Sample celestial skybox for escaped rays
            if not captured and not hit_star and trans > 0.005:
                sr, sg, sb = _sample_skybox(vx, vy, vz, show_grid)
                accum_r += trans * sr
                accum_g += trans * sg
                accum_b += trans * sb

            hdr[py, px, 0] = accum_r
            hdr[py, px, 1] = accum_g
            hdr[py, px, 2] = accum_b

    return hdr


# ══════════════════════════════════════════════════════════════════════════════
#  POST-PROCESSING: HDR BLOOM + ACES FILMIC TONE MAPPING
# ══════════════════════════════════════════════════════════════════════════════

def _box_blur_separable(img: np.ndarray, radius: int) -> np.ndarray:
    """Pure-NumPy fast separable box blur fallback when OpenCV is absent."""
    if radius <= 0:
        return img
    k = 2 * radius + 1
    # Horizontal pass
    pad_x = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    csum_x = np.cumsum(pad_x, axis=1, dtype=np.float32)
    csum_x = np.concatenate(
        [np.zeros((img.shape[0], 1, 3), dtype=np.float32), csum_x], axis=1
    )
    blur_x = (csum_x[:, k:, :] - csum_x[:, :-k, :]) / float(k)

    # Vertical pass
    pad_y = np.pad(blur_x, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    csum_y = np.cumsum(pad_y, axis=0, dtype=np.float32)
    csum_y = np.concatenate(
        [np.zeros((1, img.shape[1], 3), dtype=np.float32), csum_y], axis=0
    )
    return (csum_y[k:, :, :] - csum_y[:-k, :, :]) / float(k)


def postprocess_hdr_to_rgb8(hdr: np.ndarray, bloom_strength: float = 0.55) -> np.ndarray:
    """
    Apply thresholded multi-radius bloom + ACES filmic tone mapping + sRGB gamma.
    Returns uint8 RGB array of shape (H, W, 3).
    """
    # Keep intermediate buffers strictly float32 for speed
    bright = np.maximum(hdr - np.float32(0.65), np.float32(0.0))

    if _HAS_CV2:
        blur_tight = cv2.GaussianBlur(bright, (0, 0), sigmaX=2.4, sigmaY=2.4)
        blur_wide = cv2.GaussianBlur(bright, (0, 0), sigmaX=8.5, sigmaY=8.5)
    else:
        blur_tight = _box_blur_separable(bright, 2)
        blur_wide = _box_blur_separable(_box_blur_separable(bright, 5), 5)

    combined = hdr + np.float32(bloom_strength) * (
        np.float32(0.60) * blur_tight + np.float32(0.45) * blur_wide
    )

    # Exposure & ACES filmic tone-mapping curve
    x = combined * np.float32(1.12)
    a = np.float32(2.51)
    b = np.float32(0.03)
    c = np.float32(2.43)
    d = np.float32(0.59)
    e = np.float32(0.14)
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), np.float32(0.0), np.float32(1.0))

    # sRGB gamma encoding
    srgb = np.power(mapped, np.float32(1.0 / 2.2))
    return (srgb * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
#  CAMERA & SIMULATION STATE
# ══════════════════════════════════════════════════════════════════════════════

QUALITY_PRESETS = {
    1: ("Fast", 288, 162, 85),
    2: ("Balanced", 384, 216, 105),
    3: ("Sharp", 544, 306, 125),
}


class BlackHoleApp:
    """Interactive Pygame + Numba 3D relativistic black hole explorer."""

    def __init__(
        self,
        mass: float = 1.0,
        quality: int = 2,
        win_width: int = 1120,
        win_height: int = 680,
    ):
        self.mass = float(np.clip(mass, 0.35, 3.0))
        self.quality = quality if quality in QUALITY_PRESETS else 2
        self.win_width = win_width
        self.win_height = win_height

        # Spherical camera coordinates (world space around origin)
        self.yaw = 0.35
        self.pitch = 0.22          # ~12.6 deg above equatorial disk plane
        self.cam_dist = 24.5       # world units (12.25 r_s at mass=1.0)
        self.fov_deg = 52.0

        # Smoothed target camera for silky drag/zoom feel
        self.target_yaw = self.yaw
        self.target_pitch = self.pitch
        self.target_dist = self.cam_dist

        # Simulation state & toggles
        self.sim_time = 0.0
        self.paused = False
        self.auto_orbit = True
        self.use_doppler = True
        self.show_jets = False
        self.show_companion = True
        self.show_grid = False
        self.show_disk = True
        self.show_photon_glow = True
        self.show_hud = True

        # Mouse drag tracking & status banner
        self.dragging = False
        self.last_mouse = (0, 0)
        self.status_msg = ""
        self.status_timer = 0.0
        self.fps_smooth = 0.0
        self.last_render_ms = 0.0

    @property
    def rs(self) -> float:
        """Schwarzschild radius r_s = 2 M in natural units (G = c = 1)."""
        return 2.0 * self.mass

    def companion_position(self) -> tuple[float, float, float]:
        """Compute 3D orbiting companion star coordinates (inclined ellipse)."""
        r_orbit = 7.4 * self.rs
        ang = self.sim_time * 0.42 + 2.35
        inc = 0.30  # ~17 deg orbital inclination
        cx = r_orbit * math.cos(ang)
        z_orb = r_orbit * math.sin(ang)
        cy = z_orb * math.sin(inc)
        cz = z_orb * math.cos(inc)
        return cx, cy, cz

    def camera_basis(self) -> tuple:
        """Return (cam_pos, fwd, right, up) orthonormal basis."""
        # Clamp distance safely outside event horizon
        min_dist = 1.28 * self.rs
        self.cam_dist = max(min_dist, self.cam_dist)
        self.target_dist = max(min_dist, self.target_dist)

        cp = math.cos(self.pitch)
        sp = math.sin(self.pitch)
        cy = math.cos(self.yaw)
        sy = math.sin(self.yaw)

        cam_x = self.cam_dist * cp * sy
        cam_y = self.cam_dist * sp
        cam_z = self.cam_dist * cp * cy

        # Look toward origin (0, 0, 0)
        fwd = np.array([-cam_x, -cam_y, -cam_z], dtype=np.float64)
        fwd /= np.linalg.norm(fwd)

        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        r_norm = np.linalg.norm(right)
        if r_norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right /= r_norm
        up = np.cross(right, fwd)
        return (cam_x, cam_y, cam_z), tuple(fwd), tuple(right), tuple(up)

    def render_frame(self, width: int, height: int, max_steps: int) -> np.ndarray:
        """Trace rays and tone-map to an RGB uint8 image of shape (H, W, 3)."""
        cam_pos, fwd, right, up = self.camera_basis()
        fov_scale = math.tan(math.radians(self.fov_deg) * 0.5)
        sx, sy, sz = self.companion_position()

        hdr = render_black_hole_kernel(
            width,
            height,
            cam_pos[0],
            cam_pos[1],
            cam_pos[2],
            fwd[0],
            fwd[1],
            fwd[2],
            right[0],
            right[1],
            right[2],
            up[0],
            up[1],
            up[2],
            fov_scale,
            self.rs,
            self.sim_time,
            self.show_disk,
            self.use_doppler,
            self.show_jets,
            self.show_grid,
            self.show_photon_glow,
            self.show_companion,
            sx,
            sy,
            sz,
            0.22 * self.rs,
            max_steps,
        )
        return postprocess_hdr_to_rgb8(hdr)

    def set_status(self, msg: str, duration: float = 2.6):
        self.status_msg = msg
        self.status_timer = duration

    def reset_view(self):
        self.mass = 1.0
        self.target_yaw = 0.35
        self.target_pitch = 0.22
        self.target_dist = 24.5
        self.set_status("View & mass reset")

    def save_hd_screenshot(self, screen: pygame.Surface | None = None):
        """Render a crisp 1600x900 HD frame and save to disk."""
        out_dir = os.path.dirname(os.path.abspath(__file__))
        fname = f"black_hole_render_{int(time.time())}.png"
        out_path = os.path.join(out_dir, fname)
        if screen is not None:
            self._draw_center_banner(screen, "Rendering 1600x900 HD PNG...")
            pygame.display.flip()
            pygame.event.pump()

        t0 = time.perf_counter()
        rgb = self.render_frame(1600, 900, 160)
        if screen is not None:
            pygame.event.pump()
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        pygame.image.save(surf, out_path)
        elapsed = time.perf_counter() - t0
        self.set_status(f"Saved {fname} ({elapsed:.2f}s)", duration=4.0)
        print(f"[Saved HD Render] {out_path} ({elapsed:.2f}s)")

    def _draw_center_banner(self, screen: pygame.Surface, text: str):
        font = pygame.font.SysFont("consolas", 22, bold=True)
        label = font.render(text, True, (235, 240, 255))
        pad_x, pad_y = 26, 14
        box = pygame.Surface(
            (label.get_width() + 2 * pad_x, label.get_height() + 2 * pad_y),
            pygame.SRCALPHA,
        )
        box.fill((8, 12, 24, 215))
        pygame.draw.rect(box, (110, 180, 255, 180), box.get_rect(), 1, border_radius=8)
        box.blit(label, (pad_x, pad_y))
        sw, sh = screen.get_size()
        screen.blit(box, ((sw - box.get_width()) // 2, (sh - box.get_height()) // 2))

    def _draw_hud(self, screen: pygame.Surface, preset_name: str, rw: int, rh: int):
        sw, sh = screen.get_size()
        font_title = pygame.font.SysFont("consolas", 16, bold=True)
        font_mono = pygame.font.SysFont("consolas", 13)
        font_hint = pygame.font.SysFont("consolas", 12)

        rs = self.rs
        r_ratio = self.cam_dist / rs
        time_dilation = math.sqrt(max(0.0, 1.0 - 1.0 / r_ratio))
        incl_deg = math.degrees(self.pitch)

        def on_off(flag: bool) -> str:
            return "ON " if flag else "OFF"

        lines = [
            f"SCHWARZSCHILD 3D RAYTRACER   [{preset_name} {rw}x{rh}]",
            f"FPS: {self.fps_smooth:4.1f} ({self.last_render_ms:5.1f} ms)   {'PAUSED' if self.paused else 'LIVE'}",
            f"Mass M: {self.mass:4.2f}   r_s: {rs:4.2f}   r_ph: {1.5*rs:4.2f}   ISCO: {3.0*rs:4.2f}",
            f"Camera: {r_ratio:5.2f} r_s   Inclination: {incl_deg:+5.1f} deg",
            f"Clock rate d_tau/dt at camera: {time_dilation:6.4f}x",
            f"[V] Doppler: {on_off(self.use_doppler)}  [J] Jets: {on_off(self.show_jets)}  [B] Star: {on_off(self.show_companion)}",
            f"[G] Grid: {on_off(self.show_grid)}     [L] Disk: {on_off(self.show_disk)}  [O] Orbit: {on_off(self.auto_orbit)}",
        ]

        panel_w = 485
        panel_h = 24 + len(lines) * 19 + 10
        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel.fill((6, 10, 20, 165))
        pygame.draw.rect(panel, (80, 150, 225, 110), panel.get_rect(), 1, border_radius=8)

        y = 10
        for idx, text in enumerate(lines):
            if idx == 0:
                surf = font_title.render(text, True, (255, 205, 115))
            elif idx == 4:
                surf = font_mono.render(text, True, (115, 235, 255))
            elif idx >= 5:
                surf = font_mono.render(text, True, (185, 210, 235))
            else:
                surf = font_mono.render(text, True, (220, 230, 245))
            panel.blit(surf, (12, y))
            y += 19
        screen.blit(panel, (14, 14))

        # Bottom controls bar
        controls = (
            "Drag/WASD: Orbit | Scroll/Q/E: Zoom | +/-: Mass | 1/2/3: Quality | "
            "SPACE: Pause | P: Save HD PNG | H: Hide HUD | R: Reset"
        )
        ctrl_surf = font_hint.render(controls, True, (185, 200, 225))
        bar_w = min(sw - 20, ctrl_surf.get_width() + 24)
        bar = pygame.Surface((bar_w, 26), pygame.SRCALPHA)
        bar.fill((6, 10, 20, 165))
        bar.blit(ctrl_surf, ((bar_w - ctrl_surf.get_width()) // 2, 6))
        screen.blit(bar, ((sw - bar_w) // 2, sh - 36))

        # Status toast (top-right)
        if self.status_timer > 0.0 and self.status_msg:
            toast_surf = font_mono.render(self.status_msg, True, (255, 225, 130))
            toast = pygame.Surface((toast_surf.get_width() + 24, 30), pygame.SRCALPHA)
            toast.fill((12, 18, 34, 210))
            pygame.draw.rect(toast, (255, 190, 90, 170), toast.get_rect(), 1, border_radius=6)
            toast.blit(toast_surf, (12, 7))
            screen.blit(toast, (sw - toast.get_width() - 14, 14))

    def run(self):
        """Launch interactive Pygame window and render loop."""
        pygame.init()
        pygame.display.set_caption("3D Relativistic Black Hole Raytracer (Schwarzschild)")
        screen = pygame.display.set_mode(
            (self.win_width, self.win_height), pygame.RESIZABLE
        )

        # Warm up Numba JIT kernel while keeping window responsive
        screen.fill((4, 6, 14))
        self._draw_center_banner(
            screen, "Compiling Numba General-Relativity Raytracer..."
        )
        pygame.display.flip()
        pygame.event.pump()
        _ = self.render_frame(32, 18, 24)

        clock = pygame.time.Clock()
        running = True
        idle_frames = 0
        self._cached_frame = None
        last_label = ""
        last_rw, last_rh = 0, 0

        while running:
            dt_real = min(0.1, clock.tick(60) / 1000.0)
            if self.status_timer > 0.0:
                self.status_timer = max(0.0, self.status_timer - dt_real)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.VIDEORESIZE:
                    if event.w >= 160 and event.h >= 120:
                        self.win_width = event.w
                        self.win_height = event.h
                        screen = pygame.display.get_surface() or screen
                        idle_frames = 0

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        self.dragging = True
                        self.last_mouse = event.pos

                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1:
                        self.dragging = False

                elif event.type == pygame.MOUSEMOTION and self.dragging:
                    mx, my = event.pos
                    dx = mx - self.last_mouse[0]
                    dy = my - self.last_mouse[1]
                    self.last_mouse = (mx, my)
                    self.target_yaw -= dx * 0.0065
                    self.target_pitch = float(
                        np.clip(self.target_pitch + dy * 0.0055, -1.48, 1.48)
                    )
                    idle_frames = 0

                elif event.type == pygame.MOUSEWHEEL:
                    factor = 0.88 if event.y > 0 else 1.13
                    self.target_dist *= factor
                    idle_frames = 0

                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key == pygame.K_ESCAPE:
                        running = False
                    elif key == pygame.K_SPACE:
                        self.paused = not self.paused
                        self.set_status("Paused" if self.paused else "Running")
                    elif key == pygame.K_o:
                        self.auto_orbit = not self.auto_orbit
                        self.set_status(f"Auto-orbit: {'ON' if self.auto_orbit else 'OFF'}")
                    elif key == pygame.K_v:
                        self.use_doppler = not self.use_doppler
                        self.set_status(f"Doppler beaming: {'ON' if self.use_doppler else 'OFF'}")
                    elif key == pygame.K_j:
                        self.show_jets = not self.show_jets
                        self.set_status(f"Polar jets: {'ON' if self.show_jets else 'OFF'}")
                    elif key == pygame.K_b:
                        self.show_companion = not self.show_companion
                        self.set_status(f"Companion star: {'ON' if self.show_companion else 'OFF'}")
                    elif key == pygame.K_g:
                        self.show_grid = not self.show_grid
                        self.set_status(f"Spacetime grid: {'ON' if self.show_grid else 'OFF'}")
                    elif key == pygame.K_l:
                        self.show_disk = not self.show_disk
                        self.set_status(f"Accretion disk: {'ON' if self.show_disk else 'OFF'}")
                    elif key == pygame.K_k:
                        self.show_photon_glow = not self.show_photon_glow
                        self.set_status(f"Photon glow: {'ON' if self.show_photon_glow else 'OFF'}")
                    elif key == pygame.K_h:
                        self.show_hud = not self.show_hud
                    elif key == pygame.K_r:
                        self.reset_view()
                    elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                        self.mass = float(np.clip(self.mass * 1.15, 0.35, 3.0))
                        self.set_status(f"Mass M = {self.mass:.2f} (r_s = {self.rs:.2f})")
                    elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        self.mass = float(np.clip(self.mass / 1.15, 0.35, 3.0))
                        self.set_status(f"Mass M = {self.mass:.2f} (r_s = {self.rs:.2f})")
                    elif key == pygame.K_1:
                        self.quality = 1
                        self.set_status("Quality: Fast (288x162)")
                    elif key == pygame.K_2:
                        self.quality = 2
                        self.set_status("Quality: Balanced (384x216)")
                    elif key == pygame.K_3:
                        self.quality = 3
                        self.set_status("Quality: Sharp (544x306)")
                    elif key in (pygame.K_p, pygame.K_F12):
                        self.save_hd_screenshot(screen)
                    idle_frames = 0

            # Continuous keyboard camera controls
            keys = pygame.key.get_pressed()
            moved = False
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                self.target_yaw -= 1.35 * dt_real
                moved = True
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                self.target_yaw += 1.35 * dt_real
                moved = True
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                self.target_pitch = min(1.48, self.target_pitch + 1.05 * dt_real)
                moved = True
            if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                self.target_pitch = max(-1.48, self.target_pitch - 1.05 * dt_real)
                moved = True
            if keys[pygame.K_q]:
                self.target_dist *= 1.0 - 1.2 * dt_real
                moved = True
            if keys[pygame.K_e]:
                self.target_dist *= 1.0 + 1.2 * dt_real
                moved = True

            # Advance simulation clock & gentle auto-orbit
            if not self.paused:
                self.sim_time += dt_real
                if self.auto_orbit and not self.dragging and not moved:
                    self.target_yaw += 0.14 * dt_real
                idle_frames = 0
            elif not self.dragging and not moved:
                idle_frames += 1

            # Clamp target distance safely
            self.target_dist = float(np.clip(self.target_dist, 1.28 * self.rs, 42.0 * self.rs))

            # Exponential camera smoothing
            lerp = min(1.0, dt_real * 12.0)
            self.yaw += (self.target_yaw - self.yaw) * lerp
            self.pitch += (self.target_pitch - self.pitch) * lerp
            self.cam_dist += (self.target_dist - self.cam_dist) * lerp

            preset_name, _rw, rh, max_steps = QUALITY_PRESETS[self.quality]
            aspect = self.win_width / max(1, self.win_height)

            # Progressive high-res sharpen pass once paused & camera settles,
            # and responsive resolution scaling while dragging/moving
            if self.paused and idle_frames == 4:
                rh_eff = 432
                rw_eff = max(64, int(round(rh_eff * aspect)))
                steps_eff = 145
                preset_label = "Paused Hi-Res"
                need_render = True
            elif self.paused and idle_frames > 4 and self._cached_frame is not None:
                need_render = False
                rw_eff, rh_eff = last_rw, last_rh
                preset_label = last_label
            elif (self.dragging or moved) and self.quality > 1:
                rh_eff = 144
                rw_eff = max(64, int(round(rh_eff * aspect)))
                steps_eff = 75
                preset_label = f"{preset_name} (Moving)"
                need_render = True
            else:
                rh_eff = rh
                rw_eff = max(64, int(round(rh_eff * aspect)))
                steps_eff = max_steps
                preset_label = preset_name
                need_render = True

            if need_render:
                t0 = time.perf_counter()
                rgb = self.render_frame(rw_eff, rh_eff, steps_eff)
                self.last_render_ms = (time.perf_counter() - t0) * 1000.0
                inst_fps = 1000.0 / max(1.0, self.last_render_ms)
                self.fps_smooth = (
                    inst_fps
                    if self.fps_smooth == 0.0
                    else 0.82 * self.fps_smooth + 0.18 * inst_fps
                )

                # pygame surfarray expects (W, H, 3)
                raw_surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
                self._cached_frame = pygame.transform.smoothscale(
                    raw_surf, (self.win_width, self.win_height)
                )
                last_rw, last_rh = rw_eff, rh_eff
                last_label = preset_label

            screen.blit(self._cached_frame, (0, 0))
            if self.show_hud:
                self._draw_hud(screen, preset_label, rw_eff, rh_eff)
            pygame.display.flip()

        pygame.quit()


def main():
    parser = argparse.ArgumentParser(
        description="3D Relativistic Schwarzschild Black Hole Raytracer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mass", type=float, default=1.0, help="Black hole mass M (r_s = 2M)")
    parser.add_argument(
        "--quality",
        type=int,
        choices=[1, 2, 3],
        default=2,
        help="Live render quality preset (1=Fast, 2=Balanced, 3=Sharp)",
    )
    parser.add_argument(
        "--render",
        type=str,
        default=None,
        help="Headless mode: render one frame to PNG path and exit",
    )
    parser.add_argument("--width", type=int, default=1280, help="Output PNG width with --render")
    parser.add_argument("--height", type=int, default=720, help="Output PNG height with --render")
    parser.add_argument("--jets", action="store_true", help="Enable relativistic polar jets")
    parser.add_argument("--grid", action="store_true", help="Enable celestial lensing grid")
    args = parser.parse_args()

    app = BlackHoleApp(mass=args.mass, quality=args.quality)
    app.show_jets = args.jets
    app.show_grid = args.grid

    if args.render:
        out_path = os.path.abspath(args.render)
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        pygame.init()
        t0 = time.perf_counter()
        rgb = app.render_frame(args.width, args.height, 160)
        elapsed = time.perf_counter() - t0
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        pygame.image.save(surf, out_path)
        pygame.quit()
        print(f"Rendered {args.width}x{args.height} frame to {out_path} in {elapsed:.2f}s")
    else:
        app.run()


if __name__ == "__main__":
    main()
