
"""
LILY BLOOM
Procedural 3D-style lily growth animation.

Install:
pip install numpy matplotlib pillow

Run:
python lily_bloom.py

Output:
assets/lily-bloom.gif
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter


# ==========================================
# CONFIGURATION
# ==========================================

OUTPUT_DIR = Path("assets")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "lily-bloom.gif"

BACKGROUND = "#080711"
STEM_COLOR = "#477d48"
LEAF_COLOR = "#286b42"

PETAL_A = "#fff5f1"
PETAL_B = "#e9cbd5"

GOLD = "#d9a04b"

TOTAL_FRAMES = 120
FPS = 16


# ==========================================
# ANIMATION UTILITIES
# ==========================================

def smooth(value):

    value = np.clip(value, 0.0, 1.0)

    return value * value * (3.0 - 2.0 * value)


# ==========================================
# CREATE FIGURE
# ==========================================

fig = plt.figure(
    figsize=(6, 6),
    facecolor=BACKGROUND
)

ax = fig.add_subplot(
    111,
    projection="3d"
)

fig.subplots_adjust(
    left=0,
    right=1,
    bottom=0,
    top=1
)


# Ground surface

theta = np.linspace(
    0,
    2 * np.pi,
    64
)

radius = np.linspace(
    0,
    1.12,
    9
)

TT, RR = np.meshgrid(
    theta,
    radius
)

GROUND_X = RR * np.cos(TT)
GROUND_Y = RR * np.sin(TT)

GROUND_Z = np.zeros_like(GROUND_X) + 0.015


# ==========================================
# PETAL GEOMETRY
# ==========================================

def create_petal(angle, opening, phase, scale, top):

    local_open = smooth(
        (opening - phase) / (1.0 - phase + 1e-6)
    )

    u = np.linspace(
        0.025,
        1.0,
        30
    )

    v = np.linspace(
        -1.0,
        1.0,
        15
    )

    U, V = np.meshgrid(u, v)

    length = 1.08 * scale

    width = (
        0.35
        * scale
        * np.sin(np.pi * U) ** 0.72
        * (0.72 + 0.28 * U)
    )

    spread = 0.10 + 1.02 * local_open

    radial = length * U * np.sin(spread * U)

    vertical = length * U * np.cos(spread * U)

    vertical += 0.17 * local_open * U ** 4

    vertical += (
        0.045
        * V ** 2
        * np.sin(np.pi * U)
    )

    side = V * width

    X = (
        radial * np.cos(angle)
        - side * np.sin(angle)
    )

    Y = (
        radial * np.sin(angle)
        + side * np.cos(angle)
    )

    Z = (
        top
        + vertical
        - 0.025 * np.cos(2 * np.pi * U) * local_open
    )

    return X, Y, Z


# ==========================================
# DRAW ANIMATION FRAME
# ==========================================

def draw_frame(frame):

    ax.cla()

    ax.set_facecolor(BACKGROUND)

    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.55, 1.55)
    ax.set_zlim(-0.48, 5.0)

    ax.view_init(
        elev=17,
        azim=-58
    )

    ax.set_box_aspect(
        (1, 1, 1.65)
    )

    ax.set_axis_off()


    # Ground

    ax.plot_surface(
        GROUND_X,
        GROUND_Y,
        GROUND_Z,
        color="#171522",
        alpha=0.88,
        linewidth=0,
        shade=True
    )


    # Overall growth timeline

    t = frame / (TOTAL_FRAMES - 1)

    growth = smooth(
        min(1.0, t / 0.70)
    )

    stem_height = 3.05 * growth

    sway = 0.075 * np.sin(
        t * 4 * np.pi
    )


    # ======================================
    # STEM
    # ======================================

    stem_t = np.linspace(
        0,
        1,
        75
    )

    sx = (
        sway
        * np.sin(stem_t * np.pi * 0.8)
        * stem_t
    )

    sy = (
        0.055
        * np.sin(stem_t * np.pi)
        * stem_t
    )

    sz = (
        0.08
        + stem_height * stem_t
    )

    ax.plot(
        sx,
        sy,
        sz,
        color=STEM_COLOR,
        linewidth=5,
        solid_capstyle="round"
    )


    # ======================================
    # ROOT SYSTEM
    # ======================================

    root_growth = smooth(
        (growth - 0.08) / 0.55
    )

    for i in range(9):

        angle = i * 2 * np.pi / 9

        length = (
            0.30
            + 0.12 * np.sin(i * 4.1)
        ) * root_growth

        r = np.linspace(
            0.02,
            length,
            22
        )

        rz = (
            -0.015
            - 0.36
            * root_growth
            * (r / (length + 1e-5)) ** 1.15
        )

        rx = (
            r * np.cos(angle)
            + 0.025 * np.sin(r * 8 + i)
        )

        ry = (
            r * np.sin(angle)
            + 0.025 * np.cos(r * 8 + i)
        )

        ax.plot(
            rx,
            ry,
            rz,
            color="#795b49",
            linewidth=1.3,
            alpha=0.8
        )


    # ======================================
    # LEAVES
    # ======================================

    leaf_specs = [

        (0.24, -0.50, 0.92),
        (0.42, 2.55, 0.82),
        (0.61, 0.18, 0.70),
        (0.74, 3.55, 0.60)

    ]

    leaf_growth = smooth(
        (growth - 0.10) / 0.58
    )

    if leaf_growth > 0.001:

        for level, angle, length in leaf_specs:

            index = int(
                level * (len(sz) - 1)
            )

            bx = sx[index]
            by = sy[index]
            bz = sz[index]

            u = np.linspace(
                0,
                1,
                24
            )

            v = np.linspace(
                -1,
                1,
                12
            )

            U, V = np.meshgrid(u, v)

            L = length * leaf_growth

            width = (
                0.20
                * leaf_growth
                * np.sin(np.pi * U) ** 0.85
            )

            side = V * width

            radial = L * U

            X = (
                bx
                + radial * np.cos(angle)
                - side * np.sin(angle)
            )

            Y = (
                by
                + radial * np.sin(angle)
                + side * np.cos(angle)
            )

            Z = (
                bz
                + 0.16 * leaf_growth * np.sin(np.pi * U)
                + 0.12 * U
                - 0.055 * np.abs(V)
            )

            ax.plot_surface(
                X,
                Y,
                Z,
                color=LEAF_COLOR,
                edgecolor="none",
                alpha=0.98,
                shade=True
            )

            # Leaf central vein

            ax.plot(
                bx + radial[0] * np.cos(angle),
                by + radial[0] * np.sin(angle),
                bz + 0.16 * leaf_growth
                * np.sin(np.pi * u) + 0.12 * u,
                color="#70a66b",
                linewidth=0.9,
                alpha=0.85
            )


    # ======================================
    # FLOWER
    # ======================================

    flower_growth = smooth(
        (growth - 0.46) / 0.45
    )

    if flower_growth > 0.001:

        top = sz[-1] + 0.04

        if t < 0.57:

            opening = 0.0

        else:

            opening = smooth(
                (t - 0.57) / 0.31
            )


        # Six petals open progressively.

        phases = [
            0.00,
            0.08,
            0.15,
            0.22,
            0.29,
            0.36
        ]

        for i in range(6):

            angle = (
                i * np.pi / 3
                + 0.15
            )

            X, Y, Z = create_petal(
                angle,
                opening,
                phases[i],
                flower_growth,
                top
            )

            ax.plot_surface(
                X + sx[-1],
                Y + sy[-1],
                Z,

                color=(
                    PETAL_A
                    if i % 2 == 0
                    else PETAL_B
                ),

                edgecolor="#f1dce1",
                linewidth=0.18,
                alpha=0.98,
                shade=True,
                antialiased=True
            )


        # ==================================
        # STAMENS
        # ==================================

        show_stamens = smooth(
            (opening - 0.42) / 0.35
        )

        if show_stamens > 0.001:

            for i in range(6):

                angle = (
                    i * 2 * np.pi / 6
                    + 0.25
                )

                x0 = sx[-1]
                y0 = sy[-1]

                x1 = (
                    x0
                    + 0.34
                    * opening
                    * np.cos(angle)
                )

                y1 = (
                    y0
                    + 0.34
                    * opening
                    * np.sin(angle)
                )

                z0 = top + 0.03
                z1 = top + 0.49 * flower_growth

                ax.plot(
                    [x0, x1],
                    [y0, y1],
                    [z0, z1],
                    color="#e7bd72",
                    linewidth=1.8,
                    alpha=show_stamens
                )

                ax.scatter(
                    [x1],
                    [y1],
                    [z1],
                    color=GOLD,
                    s=17,
                    alpha=show_stamens
                )


    # ======================================
    # AMBIENT PARTICLES
    # ======================================

    sparkle = smooth(
        (t - 0.72) / 0.15
    )

    if sparkle > 0:

        points = [

            (-1.05, 0.45, 3.4),
            (0.95, -0.65, 3.9),
            (-0.8, -0.55, 2.8),
            (0.85, 0.7, 2.7),
            (0.1, 1.0, 4.4)

        ]

        for j, (x, y, z) in enumerate(points):

            pulse = (
                0.45
                + 0.55 * np.sin(frame * 0.22 + j) ** 2
            )

            ax.scatter(
                [x],
                [y],
                [z],
                color="#f6d9ef",
                s=8 + 10 * pulse,
                alpha=0.65 * sparkle
            )


    # ======================================
    # TEXT
    # ======================================

    ax.text2D(
        0.5,
        0.94,
        "L I L Y   B L O O M",

        transform=ax.transAxes,
        ha="center",

        color="#f7eaf0",
        fontsize=14,
        alpha=0.96
    )

    ax.text2D(
        0.5,
        0.055,
        "GROW  •  UNFOLD  •  BLOOM",

        transform=ax.transAxes,
        ha="center",

        color="#bba9bd",
        fontsize=8,
        alpha=0.78
    )


# ==========================================
# GENERATE GIF
# ==========================================

def update(frame):

    draw_frame(frame)

    return []


animation = FuncAnimation(
    fig,
    update,
    frames=TOTAL_FRAMES,
    interval=55,
    blit=False
)


animation.save(
    OUTPUT_FILE,
    writer=PillowWriter(fps=FPS),
    dpi=76
)

plt.close(fig)

print("--------------------------------")
print("LILY BLOOM ANIMATION COMPLETED")
print("--------------------------------")
print(f"Saved to: {OUTPUT_FILE}")
