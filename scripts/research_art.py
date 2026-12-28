"""Original illustrations for the homepage: particle physics + generative AI + combinatorial search.

Usage: python research_art.py OUT_DIR
Draws three compositions at 1536x1024 (3:2, the Hall C photo's shape) and saves them as JPEG.
Every element is synthetic; nothing comes from a paper.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

W, H = 15.36, 10.24  # data units = pixels / 100
DPI = 100

# Palette taken from the BNL proton banner: teal-navy ground, gold gluons, red/green/blue quarks.
BG_DARK = np.array([0x05, 0x16, 0x1e]) / 255
BG_MID = np.array([0x0b, 0x2a, 0x36]) / 255
BG_LIGHT = np.array([0x1b, 0x4c, 0x5d]) / 255
GOLD = "#f0b429"
CYAN = "#4fd1e8"
RED = "#ff4d4d"
GREEN = "#9be15d"
BLUE = "#3d8bff"
WHITE = "#f4f8fb"
QUARKS = [RED, GREEN, BLUE]


def new_canvas(center):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    # radial gradient background, lighter around `center`
    yy, xx = np.mgrid[0:H:256j, 0:W:384j]
    r = np.hypot((xx - center[0]) / W, (yy - center[1]) / H)
    t = np.clip(r / 0.75, 0, 1)[..., None]
    img = np.where(t < 0.5, BG_LIGHT + (BG_MID - BG_LIGHT) * (t / 0.5), BG_MID + (BG_DARK - BG_MID) * ((t - 0.5) / 0.5))
    ax.imshow(img, extent=[0, W, 0, H], origin="lower", interpolation="bicubic", zorder=0)
    return fig, ax


def glow_line(ax, x, y, color, lw=1.6, glow=7, alpha=1.0, z=3, core=True):
    for k in range(glow, 0, -1):
        ax.plot(x, y, color=color, lw=lw + 1.7 * k, alpha=alpha * 0.03, solid_capstyle="round", zorder=z)
    ax.plot(x, y, color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=z + 0.1)
    if core:
        ax.plot(x, y, color="white", lw=lw * 0.35, alpha=alpha * 0.55, solid_capstyle="round", zorder=z + 0.2)


def glow_points(ax, x, y, color, s=6, alpha=0.9, z=4, halo=3):
    for k in range(halo, 0, -1):
        ax.scatter(x, y, s=s * (1 + 2.2 * k) ** 2 / 4, color=color, alpha=alpha * 0.05, lw=0, zorder=z)
    ax.scatter(x, y, s=s, color=color, alpha=alpha, lw=0, zorder=z + 0.1)


def blob_layer(ax, blobs, z=2, res=(512, 342)):
    """Soft additive-looking glows. blobs: list of (cx, cy, sigma, rgb_hex, strength)."""
    yy, xx = np.mgrid[0:H:res[1] * 1j, 0:W:res[0] * 1j]
    for cx, cy, sig, col, strength in blobs:
        d = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2)) * strength
        rgba = np.zeros(xx.shape + (4,))
        rgba[..., :3] = matplotlib.colors.to_rgb(col)
        rgba[..., 3] = np.clip(d, 0, 1)
        ax.imshow(rgba, extent=[0, W, 0, H], origin="lower", interpolation="bicubic", zorder=z)


def track(v, phi, r0, sign, length, shrink=0.0, step=0.02):
    """Charged-particle track in a solenoid: an arc that can spiral inward (energy loss)."""
    pts = [np.array(v, float)]
    p, a, s = np.array(v, float), phi, 0.0
    while s < length:
        r = r0 * np.exp(-shrink * s)
        a += sign * step / r
        p = p + step * np.array([np.cos(a), np.sin(a)])
        pts.append(p.copy())
        s += step
    pts = np.array(pts)
    return pts[:, 0], pts[:, 1]


def draw_tracks(ax, rng, vertex, n, ang_range, colors, len_range=(2.5, 5.5), z=5, alpha=0.95):
    lo, hi = ang_range
    for i in range(n):
        phi = lo + (i + rng.uniform(0.15, 0.85)) * (hi - lo) / n  # evenly spread, jittered
        r0 = rng.uniform(1.5, 9.0)
        sign = rng.choice([-1, 1])
        shrink = 0.0 if rng.random() < 0.75 else rng.uniform(0.25, 0.6)
        x, y = track(vertex, phi, r0, sign, rng.uniform(*len_range), shrink)
        c = colors[i % len(colors)]
        glow_line(ax, x, y, c, lw=rng.uniform(1.1, 2.0), alpha=alpha, z=z)
        hits = np.arange(15, len(x), rng.integers(18, 30))
        glow_points(ax, x[hits], y[hits], c, s=7, alpha=0.9, z=z + 0.3, halo=2)
    # the vertex flash
    blob_layer(ax, [(vertex[0], vertex[1], 0.25, WHITE, 0.9), (vertex[0], vertex[1], 0.7, GOLD, 0.35)], z=z + 0.5)


def nucleon_samples(rng, n, c, radius):
    """Points from a soft, three-lobed nucleon-like density (a toy shape)."""
    lobe = rng.integers(0, 4, n)
    ang = np.array([np.pi / 2, np.pi / 2 + 2 * np.pi / 3, np.pi / 2 + 4 * np.pi / 3])
    pts = rng.normal(0, radius * 0.42, (n, 2))
    m = lobe < 3
    pts[m] = rng.normal(0, radius * 0.2, (m.sum(), 2)) + radius * 0.45 * np.c_[np.cos(ang[lobe[m]]), np.sin(ang[lobe[m]])]
    return pts + np.array(c), lobe


def draw_nucleon(ax, c, radius, z=6, rim=True):
    ang = [np.pi / 2, np.pi / 2 + 2 * np.pi / 3, np.pi / 2 + 4 * np.pi / 3]
    blobs = [(c[0], c[1], radius * 0.9, CYAN, 0.18), (c[0], c[1], radius * 0.5, GOLD, 0.28)]
    for a, col in zip(ang, QUARKS):
        qx, qy = c[0] + radius * 0.45 * np.cos(a), c[1] + radius * 0.45 * np.sin(a)
        blobs += [(qx, qy, radius * 0.2, col, 0.85), (qx, qy, radius * 0.07, WHITE, 0.8)]
    blob_layer(ax, blobs, z=z)
    # gluon springs between the quarks and the centre
    for a in ang:
        t = np.linspace(0, 1, 400)
        ex, ey = c[0] + radius * 0.45 * np.cos(a), c[1] + radius * 0.45 * np.sin(a)
        nx, ny = -np.sin(a), np.cos(a)
        wob = 0.05 * radius * np.sin(t * 2 * np.pi * 9)
        glow_line(ax, c[0] + (ex - c[0]) * t + nx * wob, c[1] + (ey - c[1]) * t + ny * wob, GOLD, lw=1.4, glow=4, alpha=0.9, z=z + 0.2, core=False)
    if rim:
        th = np.linspace(0, 2 * np.pi, 600)
        glow_line(ax, c[0] + radius * 1.12 * np.cos(th), c[1] + radius * 1.12 * np.sin(th), WHITE, lw=1.2, glow=6, alpha=0.55, z=z + 0.3, core=False)


def diffusion_cloud(ax, rng, n, target_c, radius, noise_c_fn, noise_sigma, z=4.5):
    """Points at a continuum of noise levels: u=0 is pure noise, u=1 sits on the nucleon density."""
    u = rng.random(n)
    x0, lobe = nucleon_samples(rng, n, target_c, radius)
    centers = np.array([noise_c_fn(ui) for ui in u])
    eps = rng.normal(0, 1, (n, 2)) * noise_sigma[None, :]
    noisy = centers + eps * (1 - u)[:, None]
    a = u ** 1.6
    p = a[:, None] * x0 + (1 - a)[:, None] * noisy
    clean = u > 0.8
    cols = np.array([matplotlib.colors.to_rgb(QUARKS[l]) if l < 3 else matplotlib.colors.to_rgb(GOLD) for l in lobe])
    white = np.array(matplotlib.colors.to_rgb(WHITE))
    mix = np.clip((u - 0.35) / 0.6, 0, 1)[:, None]
    rgb = white * (1 - mix) + cols * mix
    sizes = 4 + 9 * u
    alphas = 0.25 + 0.6 * u
    rgba = np.c_[rgb, alphas]
    ax.scatter(p[:, 0], p[:, 1], s=sizes * 5, c=np.c_[rgb, alphas * 0.12], lw=0, zorder=z)
    ax.scatter(p[:, 0], p[:, 1], s=sizes, c=rgba, lw=0, zorder=z + 0.1)
    return p, clean


def bezier(p0, p1, n=60):
    t = np.linspace(0, 1, n)[:, None]
    c0 = np.array([p0[0] + (p1[0] - p0[0]) * 0.5, p0[1]])
    c1 = np.array([p0[0] + (p1[0] - p0[0]) * 0.5, p1[1]])
    b = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1 + t ** 3 * p1
    return b[:, 0], b[:, 1]


def search_tree(ax, rng, root, depth, dx, ymin, ymax, goal_leaf_y, z=1.5, horizontal=True, prune_p=0.35):
    """Backtracking search tree: pruned branches end in a dim cross, one path is highlighted."""
    # choose the highlighted path: at each level pick the child closer to goal_leaf_y
    def rec(p, d, lo, hi, on_path):
        if d == depth:
            return
        mid = (lo + hi) / 2
        kids = [((lo + mid) / 2, lo, mid), ((mid + hi) / 2, mid, hi)]
        best = min(range(2), key=lambda i: abs(kids[i][0] - goal_leaf_y)) if on_path else -1
        for i, (cy, a, b) in enumerate(kids):
            q = (p[0] + dx, cy) if horizontal else (cy, p[1] + dx)
            x, y = bezier(np.array(p), np.array(q)) if horizontal else bezier(np.array(p)[::-1], np.array(q)[::-1])[::-1]
            if not horizontal:
                y, x = bezier(np.array([p[1], p[0]]), np.array([q[1], q[0]]))
            path = on_path and i == best
            pruned = (not path) and (rng.random() < prune_p + 0.08 * d)
            if path:
                glow_line(ax, x, y, GOLD, lw=2.2, glow=6, alpha=0.95, z=z + 1)
                glow_points(ax, [q[0]], [q[1]], GOLD, s=40, alpha=1, z=z + 1.3)
            else:
                ax.plot(x, y, color=CYAN, lw=1.0, alpha=0.22 if not pruned else 0.12, zorder=z)
                if pruned:
                    ax.scatter([q[0]], [q[1]], marker="x", s=36, color=CYAN, alpha=0.35, lw=1.2, zorder=z)
                else:
                    ax.scatter([q[0]], [q[1]], s=22, facecolor="none", edgecolor=CYAN, alpha=0.4, lw=1.0, zorder=z)
            if not pruned:
                rec(q, d + 1, a, b, path)

    glow_points(ax, [root[0]], [root[1]], GOLD, s=60, alpha=1, z=z + 1.3)
    rec(root, 0, ymin, ymax, True)


def ternary_tree(ax, rng, root, xs, offs, z=1.5, end_x=None):
    """Backtracking search over 3 values per variable. The middle branch is the solution path (straight),
    side branches fan out and are pruned (cross) or explored a little further (circle)."""
    def edge(p, q, on_path, pruned):
        x, y = bezier(np.array(p), np.array(q))
        if on_path:
            glow_line(ax, x, y, GOLD, lw=2.6, glow=7, alpha=1.0, z=z + 1)
        else:
            ax.plot(x, y, color=CYAN, lw=1.6, alpha=0.38 if not pruned else 0.26, zorder=z)

    def node(q, on_path, pruned):
        if on_path:
            glow_points(ax, [q[0]], [q[1]], GOLD, s=70, alpha=1, z=z + 1.3)
        elif pruned:
            ax.scatter([q[0]], [q[1]], marker="x", s=70, color=CYAN, alpha=0.5, lw=1.8, zorder=z + 0.2)
        else:
            ax.scatter([q[0]], [q[1]], s=55, facecolor=BG_MID, edgecolor=CYAN, alpha=0.7, lw=1.6, zorder=z + 0.2)

    def rec(p, d, on_path):
        if d >= len(xs):
            return
        for k in (-1, 0, 1):
            q = (xs[d], p[1] + k * offs[d])
            path = on_path and k == 0
            pruned = (not path) and (rng.random() < 0.45 + 0.12 * d)
            edge(p, q, path, pruned)
            node(q, path, pruned)
            if not pruned:
                rec(q, d + 1, path)

    glow_points(ax, [root[0]], [root[1]], GOLD, s=90, alpha=1, z=z + 1.3)
    rec(root, 0, True)
    if end_x is not None:
        x = np.linspace(xs[-1], end_x, 40)
        glow_line(ax, x, np.full_like(x, root[1]), GOLD, lw=2.6, glow=7, alpha=1.0, z=z + 1)


def constraint_graph(ax, rng, n, exclude_c, exclude_r, z=1.5, excluded=None, max_edge=2.4, alpha=1.0):
    """A sparse graph with a valid 3-colouring (a solved CSP), coloured like quark colour charge."""
    pts = []
    tries = 0
    while len(pts) < n and tries < 20000:
        tries += 1
        p = np.array([rng.uniform(0.5, W - 0.5), rng.uniform(0.5, H - 0.5)])
        if exclude_c is not None and np.hypot(*(p - exclude_c)) < exclude_r:
            continue
        if excluded is not None and excluded(p):
            continue
        if all(np.hypot(*(p - q)) > 1.05 for q in pts):
            pts.append(p)
    pts = np.array(pts)
    d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    np.fill_diagonal(d, np.inf)
    edges = set()
    for i in range(len(pts)):
        for j in np.argsort(d[i])[:3]:
            if d[i, j] < max_edge:
                edges.add((min(i, j), int(max(i, j))))
    edges = sorted(edges)
    adj = {i: set() for i in range(len(pts))}
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    # Greedy 3-colouring, highest degree first. When a node has no free colour, take the least-conflicting
    # one and drop the clashing edges, so the drawn graph is always properly coloured. Runs in polynomial time.
    colour = {}
    for v in sorted(adj, key=lambda v: -len(adj[v])):
        clashes = [sum(colour.get(u) == c for u in adj[v]) for c in range(3)]
        c = int(np.argmin(clashes))
        colour[v] = c
        for u in [u for u in adj[v] if colour.get(u) == c]:
            adj[v].discard(u)
            adj[u].discard(v)
    edges = sorted({(min(i, j), max(i, j)) for i in adj for j in adj[i]})
    assert all(colour[i] != colour[j] for i, j in edges)
    for i, j in edges:
        ax.plot(pts[[i, j], 0], pts[[i, j], 1], color=CYAN, lw=1.5, alpha=0.33 * alpha, zorder=z)
    for i, p in enumerate(pts):
        glow_points(ax, [p[0]], [p[1]], QUARKS[colour[i]], s=70, alpha=0.85 * alpha, z=z + 0.2, halo=2)


def save(fig, path):
    png = path.replace(".jpg", ".png")
    fig.savefig(png, dpi=DPI)
    plt.close(fig)
    Image.open(png).convert("RGB").save(path, quality=90, optimize=True, progressive=True)
    os.remove(png)
    print(path, os.path.getsize(path) // 1024, "KB", Image.open(path).size)


def v1_flow(out):
    """Left to right on one axis: a search tree whose solution branch is the beam line, a collision,
    tracks, noise condensing into a nucleon."""
    rng = np.random.default_rng(7)
    y0 = 5.12
    nuc = (12.1, y0)
    fig, ax = new_canvas(center=nuc)
    ternary_tree(ax, rng, root=(0.45, y0), xs=[3.4, 6.3, 9.2], offs=[3.1, 1.15, 0.42], end_x=nuc[0])
    draw_tracks(ax, rng, vertex=(3.4, y0), n=10, ang_range=(-1.05, 1.05), colors=[GOLD, CYAN, RED, GREEN, BLUE, WHITE], len_range=(2.0, 3.8))
    diffusion_cloud(ax, rng, 2600, nuc, 1.6, lambda u: np.array([5.8 + (nuc[0] - 5.8) * u, y0]), np.array([1.9, 2.2]))
    draw_nucleon(ax, nuc, 1.6)
    save(fig, os.path.join(out, "v1-flow.jpg"))


def v2_radial(out):
    """Centre out: a nucleon, a halo of noise condensing onto it, tracks escaping, a solved 3-colour constraint graph around."""
    rng = np.random.default_rng(11)
    c = (W / 2, H / 2)
    fig, ax = new_canvas(center=c)
    constraint_graph(ax, rng, 44, np.array(c), 3.9)
    diffusion_cloud(ax, rng, 3000, c, 1.5, lambda u: np.array(c), np.array([3.2, 2.9]))
    draw_tracks(ax, rng, vertex=c, n=9, ang_range=(0, 2 * np.pi), colors=[GOLD, CYAN, WHITE], len_range=(3.2, 5.4), z=4.8, alpha=0.9)
    draw_nucleon(ax, c, 1.5, z=6.5)
    save(fig, os.path.join(out, "v2-radial.jpg"))


def v3_stages(out):
    """Three stages of denoising, noise to nucleon. Between stages a search node keeps one branch and prunes two;
    tracks leave the final nucleon."""
    rng = np.random.default_rng(5)
    y0 = 5.12
    fig, ax = new_canvas(center=(W / 2, y0))
    cs = [(2.55, y0), (7.68, y0), (12.81, y0)]
    R = 1.95
    constraint_graph(ax, rng, 40, None, 0, excluded=lambda q: abs(q[1] - y0) < R + 0.45, max_edge=2.6, alpha=0.8)
    th = np.linspace(0, 2 * np.pi, 600)
    draw_tracks(ax, rng, vertex=cs[2], n=6, ang_range=(-0.9, 0.9), colors=[GOLD, CYAN, WHITE], len_range=(2.4, 3.2), z=3, alpha=0.85)
    for k, (cx, cy) in enumerate(cs):
        u_fixed = [0.02, 0.6, 1.0][k]
        n = 1000
        x0, lobe = nucleon_samples(rng, n, (cx, cy), R * 0.8)
        noise = np.array([cx, cy]) + rng.normal(0, R * 0.55, (n, 2))
        a = u_fixed ** 1.6
        p = a * x0 + (1 - a) * noise
        keep = np.hypot(p[:, 0] - cx, p[:, 1] - cy) < R * 0.97
        cols = [QUARKS[l] if (l < 3 and k > 0) else (GOLD if k > 0 else WHITE) for l in lobe]
        cols = np.array([matplotlib.colors.to_rgb(cc) for cc in cols])[keep]
        al = [0.55, 0.75, 0.9][k]
        sz = [9, 11, 12][k]
        ax.scatter(p[keep, 0], p[keep, 1], s=sz * 5, c=np.c_[cols, np.full(len(cols), al * 0.12)], lw=0, zorder=4)
        ax.scatter(p[keep, 0], p[keep, 1], s=sz, c=np.c_[cols, np.full(len(cols), al)], lw=0, zorder=4.1)
        blob_layer(ax, [(cx, cy, R * 0.75, BG_LIGHT, 0.0)], z=3.9)
        if k == 2:
            draw_nucleon(ax, (cx, cy), R * 0.8, z=5, rim=False)
        glow_line(ax, cx + R * np.cos(th), cy + R * np.sin(th), WHITE, lw=1.6, glow=7, alpha=0.7, z=5.5, core=False)
    # search nodes between stages: one branch kept (gold, to the next stage), two pruned (cyan, crossed)
    for (x0_, _), (x1_, _) in zip(cs[:-1], cs[1:]):
        a, b = x0_ + R + 0.12, x1_ - R - 0.12
        m = (a + b) / 2
        glow_line(ax, np.linspace(a, m, 10), np.full(10, y0), GOLD, lw=2.4, glow=5, alpha=1, z=6)
        glow_points(ax, [m], [y0], GOLD, s=60, alpha=1, z=6.3)
        for k in (-1, 1):
            x, y = bezier(np.array([m, y0]), np.array([b - 0.05, y0 + k * 0.85]), n=30)
            ax.plot(x, y, color=CYAN, lw=1.8, alpha=0.5, zorder=6)
            ax.scatter([b - 0.05], [y0 + k * 0.85], marker="x", s=70, color=CYAN, alpha=0.75, lw=1.9, zorder=6.2)
        ax.annotate("", xy=(b + 0.06, y0), xytext=(m, y0),
                    arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.4, mutation_scale=24), zorder=6.2)
    save(fig, os.path.join(out, "v3-stages.jpg"))


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    v1_flow(out)
    v2_radial(out)
    v3_stages(out)
