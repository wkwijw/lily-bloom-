#!/usr/bin/env python3
"""
3D blooming lily: seed -> roots & sprout -> stem and leaves -> bud -> full bloom.

Requires:  pip install numpy matplotlib pillow   (matplotlib >= 3.5)

Run:
    python lily_bloom.py                 # play in a window
    python lily_bloom.py --save lily.gif # also / only save a GIF
    python lily_bloom.py --save lily.gif --no-show
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_rgb

N_FRAMES = 240
STEM_H = 3.0
BG = "#0a0a1f"
BG_RGB = np.array(to_rgb(BG))


# ----------------------------------------------------------------- helpers
def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def stem_x(z):
    """Gentle lean of the stem."""
    return 0.04 * z ** 2


def blade(base, az, L, W, theta, cup, prof, nv=13):
    """
    A curved, cupped, pointed sheet (petal or leaf).
    theta[u] = angle from vertical along the length, prof[u] = width profile.
    """
    nu = len(theta)
    v = np.linspace(-1, 1, nv)
    dr, dz = np.sin(theta), np.cos(theta)
    r = L * np.concatenate([[0], np.cumsum((dr[1:] + dr[:-1]) / 2)]) / (nu - 1)
    z = L * np.concatenate([[0], np.cumsum((dz[1:] + dz[:-1]) / 2)]) / (nu - 1)
    nr, nz = -np.cos(theta), np.sin(theta)  # inward/upward normal
    w = W * prof[:, None] * v[None, :]
    c = cup * W * prof[:, None] * v[None, :] ** 2
    R = r[:, None] + c * nr[:, None]
    Z = z[:, None] + c * nz[:, None]
    X = base[0] + R * np.cos(az) - w * np.sin(az)
    Y = base[1] + R * np.sin(az) + w * np.cos(az)
    return X, Y, base[2] + Z


def petal_prof(u):
    return 0.15 * (1 - u) + np.sin(np.pi * u ** 0.85) ** 0.8


def leaf_prof(u):
    return np.sin(np.pi * u ** 0.55) ** 0.9


def petal_colors(nu, nv, b, outer, off):
    u = np.linspace(0, 1, nu)
    v = np.linspace(-1, 1, nv)
    U, V = np.meshgrid(u, v, indexing="ij")
    center = np.array([1.00, 0.90, 0.94])
    pink = np.array([0.96, 0.30, 0.58])
    deep = np.array([0.78, 0.08, 0.40])
    throat = np.array([0.97, 0.88, 0.30])
    green = np.array([0.52, 0.72, 0.30])
    spot_c = np.array([0.50, 0.05, 0.22])

    edge = (np.abs(V) ** 1.6)[..., None]
    col = center * (1 - edge) + pink * edge
    tip = (0.55 * smooth(U, 0.55, 1.0))[..., None]
    col = col * (1 - tip) + deep * tip
    stripe = (np.exp(-(V / 0.14) ** 2) * smooth(U, 0.05, 0.45))[..., None]
    col = col + stripe * (np.array([1.0, 0.95, 0.75]) - col) * 0.5
    tf = (1 - smooth(U, 0.0, 0.30))[..., None]
    col = col * (1 - tf) + throat * tf
    spots = (np.sin(U * 38 + off) * np.sin(V * 11 + off * 2) > 0.86)
    spots &= (U > 0.18) & (U < 0.68) & (np.abs(V) < 0.75)
    col[spots] = spot_c
    g = ((1 - b) ** 0.8 * (0.85 if outer else 0.45) * (1 - 0.4 * U))[..., None]
    col = col * (1 - g) + green * g
    return np.dstack([np.clip(col, 0, 1), np.ones((nu, nv))])


# ---------------------------------------------------------- static scenery
_th = np.linspace(0, 2 * np.pi, 48)
_rr = np.linspace(0, 2.7, 24)
_TH, _RR = np.meshgrid(_th, _rr)
GX, GY, GZ = _RR * np.cos(_TH), _RR * np.sin(_TH), np.zeros_like(_RR)
_f = _RR / 2.7
_soil = np.array([0.30, 0.18, 0.11])
_rgb = _soil * (1 - _f ** 1.5)[..., None] + BG_RGB * (_f ** 1.5)[..., None]
GROUND_COL = np.dstack([_rgb, 0.75 * (1 - _f ** 2)])

_rng = np.random.RandomState(7)
ROOT_AZ = np.arange(7) * 2 * np.pi / 7 + _rng.uniform(-0.25, 0.25, 7)
ROOT_LEN = _rng.uniform(0.75, 1.0, 7)
NP = 45
P_X, P_Y = _rng.uniform(-2.3, 2.3, NP), _rng.uniform(-2.3, 2.3, NP)
P_Z, P_SP = _rng.uniform(0, 1, NP), _rng.uniform(0.4, 1.0, NP)
P_PH = _rng.uniform(0, 6.28, NP)

LEAF_N = 9
LEAF_FR = 0.06 + 0.70 * np.arange(LEAF_N) / (LEAF_N - 1)
LEAF_AZ = np.arange(LEAF_N) * 2.399963  # golden angle


# ------------------------------------------------------------------ pieces
def draw_roots(ax, p):
    if p <= 0:
        return
    s = np.linspace(0, 1, 26) * p
    for i in range(7):
        r = 0.95 * ROOT_LEN[i] * s
        x = r * np.cos(ROOT_AZ[i]) + 0.10 * np.sin(9 * s + i)
        y = r * np.sin(ROOT_AZ[i]) + 0.10 * np.cos(8 * s + i)
        z = -0.85 * ROOT_LEN[i] * s ** 0.9
        ax.plot(x, y, z, color=(0.88, 0.74, 0.52), lw=1.8 * (1.1 - 0.5 * p) + 0.4,
                solid_capstyle="round", zorder=1)


def draw_seed(ax, scale):
    if scale <= 0.01:
        return
    ph, th = np.meshgrid(np.linspace(0, np.pi, 18), np.linspace(0, 2 * np.pi, 28),
                         indexing="ij")
    x = 0.26 * scale * np.sin(ph) * np.cos(th)
    y = 0.20 * scale * np.sin(ph) * np.sin(th)
    z = 0.16 * scale + 0.24 * scale * np.cos(ph) * (1 + 0.25 * np.cos(ph))
    base = np.array([0.50, 0.30, 0.13])
    shade = (1 + 0.12 * np.sin(7 * th))[..., None]
    cols = np.dstack([np.clip(base * shade, 0, 1), np.ones_like(x)])
    ax.plot_surface(x, y, z, facecolors=cols, shade=True, linewidth=0, zorder=3)


def draw_stem_and_leaves(ax, t, g):
    if g <= 0.001:
        return None
    zt = g * STEM_H
    z = np.linspace(0, zt, 45)
    x = stem_x(z)
    pale = np.array([0.65, 0.88, 0.45])
    dark = np.array([0.13, 0.45, 0.17])
    c = tuple(lerp(pale, dark, smooth(g, 0.0, 0.5)))
    ax.plot(x, 0 * z, z, color=c, lw=7, solid_capstyle="round", zorder=4)
    ax.plot(x + 0.012, 0 * z, z, color=tuple(np.clip(np.array(c) * 1.35, 0, 1)),
            lw=2.2, solid_capstyle="round", zorder=4)

    for i in range(LEAF_N):
        fr = LEAF_FR[i]
        lf = smooth(g, fr, fr + 0.12) * (0.4 + 0.6 * smooth(t, 0.2 + 0.3 * fr, 0.65))
        if lf <= 0.01:
            continue
        zb = fr * STEM_H
        base = (stem_x(zb), 0.0, zb)
        nu = 20
        u = np.linspace(0, 1, nu)
        theta = 0.3 + 0.5 * lf + 1.0 * u ** 1.6 * lf
        theta = theta + 0.04 * np.sin(2 * np.pi * (t * 4) + i) * u
        L = 1.5 * (1 - 0.45 * fr) * lf
        X, Y, Z = blade(base, LEAF_AZ[i], L, 0.13 * L / 1.5 * 1.5, theta, 0.35,
                        leaf_prof(u), nv=7)
        U = np.repeat(u[:, None], 7, axis=1)
        lo, hi = np.array([0.10, 0.40, 0.15]), np.array([0.42, 0.78, 0.30])
        cols = np.dstack([lo * (1 - U[..., None]) + hi * U[..., None], np.ones((nu, 7))])
        ax.plot_surface(X, Y, Z, facecolors=cols, shade=True, linewidth=0, zorder=5)
    return (stem_x(zt), 0.0, zt)


def draw_flower(ax, base, t, s):
    L = 2.0 * s
    p = np.clip((t - 0.60) / 0.35, 0, 1)
    b_out = smooth(p, 0.0, 0.8)
    b_in = smooth(p, 0.2, 1.0)
    nu, nv = 30, 13
    u = np.linspace(0, 1, nu)

    petals = []
    for k in range(3):
        petals.append((True, k * 2 * np.pi / 3, k))
    for k in range(3):
        petals.append((False, np.pi / 3 + k * 2 * np.pi / 3, 3 + k))

    for outer, az, idx in petals:
        b = b_out if outer else b_in
        if outer:
            a0 = lerp(0.75, 0.45, b)
            a1 = lerp(-1.50, 1.00, b)
            a2 = lerp(0.0, 0.70, b)
            Lp, Wp = L, 0.21 * L
        else:
            a0 = lerp(0.62, 0.35, b)
            a1 = lerp(-1.24, 0.85, b)
            a2 = lerp(0.0, 0.75, b)
            Lp, Wp = 0.95 * L, 0.29 * L
        theta = a0 + a1 * u + a2 * u ** 2
        theta = theta + 0.035 * b * np.sin(2 * np.pi * t * 6 + idx) * u
        cup = lerp(0.55, 0.45, b)
        X, Y, Z = blade(base, az, Lp, Wp, theta, cup, petal_prof(u), nv=nv)
        cols = petal_colors(nu, nv, b, outer, idx * 1.7)
        ax.plot_surface(X, Y, Z, facecolors=cols, shade=True, linewidth=0,
                        antialiased=False, zorder=6)

    # stamens and pistil appear as the flower opens
    if b_out > 0.45:
        k = smooth(b_out, 0.45, 1.0)
        Ls = 0.95 * L * (0.15 + 0.85 * k)
        sv = np.linspace(0, 1, 20)
        for i in range(6):
            az = i * np.pi / 3 + 0.3
            r = Ls * (0.08 + 0.45 * k) * sv ** 1.4
            z = Ls * 0.8 * sv * (1 - 0.3 * k * sv)
            xs, ys, zs = base[0] + r * np.cos(az), base[1] + r * np.sin(az), base[2] + z
            ax.plot(xs, ys, zs, color=(0.96, 0.96, 0.82), lw=1.6, zorder=7)
            ax.scatter(xs[-1:], ys[-1:], zs[-1:], s=38, color=(0.78, 0.36, 0.08),
                       depthshade=False, zorder=8)
        r = Ls * 0.14 * k * sv ** 2
        z = Ls * 0.95 * sv
        xs, ys, zs = base[0] + r * np.cos(0.6), base[1] + r * np.sin(0.6), base[2] + z
        ax.plot(xs, ys, zs, color=(0.80, 0.93, 0.55), lw=2.4, zorder=7)
        ax.scatter(xs[-1:], ys[-1:], zs[-1:], s=60, color=(0.65, 0.88, 0.35),
                   depthshade=False, zorder=8)


def draw_particles(ax, t):
    zr = 5.5
    pz = -0.6 + (P_Z * zr + t * P_SP * 3.0) % zr
    px = P_X + 0.2 * np.sin(2 * np.pi * (t * P_SP * 2 + P_PH))
    py = P_Y + 0.2 * np.cos(2 * np.pi * (t * P_SP * 2 + P_PH))
    sizes = 4 + 8 * (0.5 + 0.5 * np.sin(2 * np.pi * t * 5 * P_SP + P_PH))
    ax.scatter(px, py, pz, s=sizes, color=(1.0, 0.86, 0.55, 0.55),
               depthshade=False, linewidths=0, zorder=20)


def stage_label(t):
    if t < 0.10:
        return "The seed"
    if t < 0.30:
        return "Sprouting"
    if t < 0.50:
        return "Growing"
    if t < 0.62:
        return "Budding"
    if t < 0.92:
        return "Blooming"
    return "Full bloom"


# -------------------------------------------------------------------- main
def build(figsize=(7, 7), dpi=90):
    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor=BG)
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    fig.subplots_adjust(0, 0, 1, 1)

    def draw(frame):
        t = frame / (N_FRAMES - 1)
        ax.cla()
        ax.set_facecolor(BG)
        ax.set_axis_off()

        # timeline
        root_p = smooth(t, 0.02, 0.35)
        seed_s = 1 - smooth(t, 0.10, 0.24)
        g = smooth(t, 0.10, 0.55)
        bud_s = smooth(t, 0.30, 0.62)

        draw_roots(ax, root_p)
        ax.plot_surface(GX, GY, GZ, facecolors=GROUND_COL, shade=False,
                        linewidth=0, antialiased=False, zorder=2)
        draw_seed(ax, max(seed_s, 0.0) if t < 0.3 else 0)
        top = draw_stem_and_leaves(ax, t, g)
        if top is not None:
            if bud_s > 0.02:
                draw_flower(ax, top, t, bud_s)
            else:
                ax.scatter([top[0]], [top[1]], [top[2]], s=45, color=(0.72, 0.92, 0.5),
                           depthshade=False, zorder=9)
        draw_particles(ax, t)

        # camera follows the growth
        k = smooth(t, 0.08, 0.64)
        half = lerp(1.2, 2.4, k)
        zlo, zhi = -0.9, lerp(1.4, 4.9, k)
        cx = 0.2
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(-half, half)
        ax.set_zlim(zlo, zhi)
        ax.set_box_aspect((1, 1, (zhi - zlo) / (2 * half)), zoom=1.35)
        ax.view_init(elev=lerp(18, 28, smooth(t, 0.2, 0.8)), azim=-70 + 150 * t)

        ax.text2D(0.5, 0.045, stage_label(t), transform=ax.transAxes, ha="center",
                  color=(1, 1, 1, 0.85), fontsize=15, family="serif", style="italic")
        return []

    return fig, draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="save animation to this .gif path")
    ap.add_argument("--no-show", action="store_true", help="don't open a window")
    ap.add_argument("--fps", type=int, default=24)
    args = ap.parse_args()

    if args.no_show:
        plt.switch_backend("Agg")

    fig, draw = build()
    anim = FuncAnimation(fig, draw, frames=N_FRAMES, interval=1000 / args.fps,
                         blit=False, repeat=True)
    if args.save:
        print("Rendering GIF (this takes a minute)...")
        anim.save(args.save, writer=PillowWriter(fps=args.fps))
        print("Saved", args.save)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()