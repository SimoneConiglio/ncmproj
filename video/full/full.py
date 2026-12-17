"""Full narrated video (about 20 minutes) on ncmproj: one scene per chapter.

Render (after ``python tts_full.py MODEL_DIR``), then join the chapters with ``build.sh``:
    manim -qh --fps 30 full.py C01_Intro C02_Tie ...
"""
import csv
import json
import logging
import pathlib

import numpy as np
from manim import *

import ncmproj as ncm

logging.getLogger("ncmproj").setLevel(logging.ERROR)
HERE = pathlib.Path(__file__).parent
AUDIO = HERE / "audio"
IMG = HERE / "img"
DUR = json.load(open(AUDIO / "durations.json"))
PAUSE = 0.6
CUES = {}
(HERE / "cues").mkdir(exist_ok=True)

BG = "#14213D"
INK = "#F7F6F2"
MUTED = "#9AA3B5"
MASTER = "#6FA8DC"
SLAVE = "#F2C14E"
ACC = "#E07A2E"
GOOD = "#7BC47F"
BAD = "#E0605A"
PANEL = "#1F2E52"
config.background_color = BG

CHAPTER_TITLES = ["The problem", "The tie operator", "Strategies", "The lost moment", "The correction",
                  "A family of corrections", "The 3D test case", "Measuring the error", "Convergence",
                  "Nastran and OptiStruct"]


def T(s, size=30, color=INK, **kw):
    return Text(s, font_size=size, color=color, **kw)


def fit(m, w=12.8):
    """Shrink a mobject to fit the frame width."""
    if m.width > w:
        m.set_width(w)
    return m


def pct(e):
    """A relative error in percent; below 1e-12 % it is round-off: shown as such, not as 0.0e+00."""
    return "< 1e-12 % (round-off)" if e < 1e-12 else f"{e:.2g} %"


def M(s, size=40, color=INK):
    return MathTex(s, font_size=size, color=color)


class Narrated:
    """Mixin: ``say`` starts a narration clip, ``hold`` waits until it has ended."""
    CH = ""

    def tear_down(self):
        CUES.setdefault(type(self).__name__, []).append(("END", round(self.renderer.time, 4)))
        json.dump(CUES, open(HERE / "cues" / f"{type(self).__name__}.json", "w"), indent=1)

    def say(self, key):
        name = f"{self.CH}_{key}"
        # The voice track is mixed by build.sh from these cues, not by manim (its own mixing drops clips).
        CUES.setdefault(type(self).__name__, []).append((name, round(self.renderer.time, 4)))
        json.dump(CUES, open(HERE / "cues" / f"{type(self).__name__}.json", "w"), indent=1)
        self._end = self.renderer.time + DUR[name] + PAUSE

    def hold(self):
        rem = self._end - self.renderer.time
        if rem > 0.01:
            self.wait(rem)

    def chapter_card(self, num):
        n = T(f"Chapter {num}", 28, MUTED)
        t = T(CHAPTER_TITLES[num - 1], 54, INK, weight=BOLD)
        g = VGroup(n, t).arrange(DOWN, buff=0.3)
        self.play(FadeIn(g, shift=UP * 0.2), run_time=0.8)
        self.wait(1.4)
        self.play(FadeOut(g), run_time=0.6)

    def clear(self, rt=0.7):
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=rt)

    def header(self, s):
        h = T(s, 34, INK, weight=BOLD)
        h.set_width(min(h.width, 12.6)).to_edge(UP, buff=0.4)
        self.play(FadeIn(h), run_time=0.5)
        return h


class Chapter(Narrated, Scene):
    pass


# --------------------------------------------------------------------------- helpers
def cap(x, k=0.06):
    return -k * x ** 2


def layered_block(x0, x1, y0, h, nx, ny, color):
    g = VGroup()
    for j in range(ny + 1):
        y = y0 + h * j / ny
        g.add(FunctionGraph(lambda x, y=y: y + cap(x), x_range=[x0, x1], color=color, stroke_width=2))
    for i in range(nx + 1):
        x = x0 + (x1 - x0) * i / nx
        g.add(Line([x, y0 + cap(x), 0], [x, y0 + h + cap(x), 0], color=color, stroke_width=2))
    return g


def iface_dots(x0, x1, n, y0, color, r=0.08):
    return VGroup(*[Dot([x, y0 + cap(x), 0], radius=r, color=color) for x in np.linspace(x0, x1, n)])


def matrix_grid(nr=6, nc=9, c=0.5):
    return VGroup(*[Square(c, stroke_color=INK, stroke_width=1.5, fill_color=PANEL, fill_opacity=1)
                    .move_to([(j - nc / 2 + 0.5) * c, -(i - nr / 2 + 0.5) * c, 0])
                    for i in range(nr) for j in range(nc)])


R_ARC = 6.0


def arc(n, off=0.0, a=1.0):
    t = np.linspace(-a, a, n)
    return np.c_[(R_ARC + off) * np.sin(t), np.zeros(n), (R_ARC + off) * np.cos(t) - R_ARC]


def transfer_case():
    """A real WACA operator on an arc, without and with the rigid correction (computed by ncmproj)."""
    m, s = ncm.line(arc(5)), ncm.line(arc(13, 0.15, 0.95))
    w = np.linspace(0, 1, s.n) ** 2
    fs = np.zeros((s.n, 3)); fs[:, 2] = -w; fs[:, 0] = 0.6 * w
    out = {}
    for corr in (None, "rigid"):
        op = ncm.connect(m, s, method="waca", correction=corr, diagnose=False)
        fm = op.transfer(fs)
        ms, mm = np.cross(s.x, fs).sum(0)[1], np.cross(m.x, fm).sum(0)[1]
        out[corr] = (fm, abs(mm - ms) / abs(ms) * 100, fm.sum(0), fs.sum(0))
    return m.x, s.x, fs, out


class ArcPicture:
    def __init__(self, shift=ORIGIN):
        self.xm, self.xs, self.fs, self.out = transfer_case()
        self.to2 = lambda p: np.array([p[0] * 0.9, p[2] * 1.25 + 1.6, 0]) + shift
        to2 = self.to2
        self.master = VMobject(color=MASTER, stroke_width=5).set_points_as_corners([to2(p) for p in self.xm])
        self.slave = VMobject(color=SLAVE, stroke_width=3).set_points_as_corners([to2(p) for p in self.xs])
        self.mdots = VGroup(*[Dot(to2(p), color=MASTER, radius=0.09) for p in self.xm])
        self.sdots = VGroup(*[Dot(to2(p), color=SLAVE, radius=0.06) for p in self.xs])
        self.geom = VGroup(self.master, self.slave, self.mdots, self.sdots)
        k = 1.3
        self.sarrows = VGroup(*[Arrow(to2(p), to2(p) + k * np.array([f[0], f[2], 0]), buff=0, color=SLAVE,
                                      stroke_width=4, max_tip_length_to_length_ratio=0.25)
                                for p, f in zip(self.xs, self.fs) if np.linalg.norm(f) > 1e-3])

    def marrows(self, corr, col):
        fm = self.out[corr][0]
        return VGroup(*[Arrow(self.to2(p), self.to2(p) + 1.3 * np.array([f[0], f[2], 0]), buff=0, color=col,
                              stroke_width=7, max_tip_length_to_length_ratio=0.2) for p, f in zip(self.xm, fm)])


# =========================================================================== 1
class C01_Intro(Chapter):
    CH = "C01_Intro"

    def construct(self):
        title = T("Gluing meshes that do not match", 52, weight=BOLD)
        sub = T("Operators, moment correction, error and convergence, solver interface", 26, MUTED)
        VGroup(title, sub).arrange(DOWN, buff=0.35)
        lib = T("ncmproj", 30, ACC).next_to(sub, DOWN, buff=0.5)
        self.play(Write(title), run_time=1.6)
        self.play(FadeIn(sub), FadeIn(lib))
        self.wait(2)
        self.play(FadeOut(VGroup(title, sub, lib)))

        self.say("a")
        parts = VGroup(*[RoundedRectangle(corner_radius=0.15, width=w, height=h, color=c, fill_opacity=0.25)
                         for w, h, c in [(5.5, 1.2, MASTER), (1.6, 3.2, SLAVE), (1.4, 1.4, GOOD)]])
        parts[0].move_to([0, 0.3, 0]); parts[1].move_to([1.0, -1.2, 0]); parts[2].move_to([-3.4, 1.7, 0])
        labs = VGroup(T("fuselage", 24, MASTER).move_to(parts[0]), T("wing", 24, SLAVE).move_to(parts[1]),
                      T("gear", 22, GOOD).move_to(parts[2]))
        self.play(LaggedStart(*[FadeIn(p, shift=0.3 * UP) for p in parts], lag_ratio=0.3), FadeIn(labs), run_time=2.5)
        teams = VGroup(T("team A, 2019", 20, MUTED).next_to(parts[0], UP, buff=0.15).shift(RIGHT * 1.5),
                       T("team B, 2023", 20, MUTED).next_to(parts[1], RIGHT),
                       T("supplier", 20, MUTED).next_to(parts[2], UP, buff=0.15))
        self.play(FadeIn(teams))
        self.hold()
        self.clear()

        self.say("b")
        top = layered_block(-3, 3, 0.25, 2.0, 4, 3, MASTER).shift(UP * 0.4)
        bot = layered_block(-3, 3, -2.0, 2.25, 7, 3, SLAVE).shift(DOWN * 0.4)
        self.play(Create(top), Create(bot), run_time=2)
        dm = iface_dots(-3, 3, 5, 0.25, MASTER).shift(UP * 0.4)
        ds = iface_dots(-3, 3, 8, 0.25, SLAVE, 0.06).shift(DOWN * 0.4)
        self.play(FadeIn(dm), FadeIn(ds))
        self.play(top.animate.shift(DOWN * 0.4), dm.animate.shift(DOWN * 0.4),
                  bot.animate.shift(UP * 0.4), ds.animate.shift(UP * 0.4), run_time=1.5)
        q = VGroup(*[T("?", 30, ACC).next_to(d, DOWN, buff=0.1) for d in ds[1:-1]])
        self.play(FadeIn(q, lag_ratio=0.1))
        self.hold()

        self.say("c")
        self.play(FadeOut(q))
        cont = M(r"u_{\text{slave}} = u_{\text{master}}\ \text{on}\ \Gamma", 38).to_edge(UP, buff=0.4)
        bal = M(r"\textstyle\sum f_{\text{slave}} + \sum f_{\text{master}} = 0", 38).to_edge(DOWN, buff=0.4)
        self.play(Write(cont))
        self.play(Write(bal))
        self.hold()
        self.clear()

        self.say("d")
        items = VGroup(T("1. how ncmproj glues non-matching meshes", 30),
                       T("2. why common methods lose the moment", 30, ACC),
                       T("3. a small correction that restores it exactly", 30, GOOD)).arrange(DOWN, aligned_edge=LEFT,
                                                                                            buff=0.4)
        self.play(LaggedStart(*[FadeIn(i, shift=RIGHT * 0.3) for i in items], lag_ratio=0.6), run_time=4)
        self.hold()

        self.say("e")
        more = VGroup(T("4. measured on a 3D test case", 30, MASTER),
                      T("5. followed under mesh refinement", 30, MASTER),
                      T("6. written as MPC cards for Nastran / OptiStruct", 30, SLAVE)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.4)
        self.play(items.animate.shift(UP * 1.6).set_opacity(0.6))
        more.next_to(items, DOWN, buff=0.4, aligned_edge=LEFT)
        self.play(LaggedStart(*[FadeIn(i, shift=RIGHT * 0.3) for i in more], lag_ratio=0.6), run_time=4)
        self.hold()
        self.clear()

        self.say("f")
        chap = VGroup(*[T(f"{i + 1:2d}  {t}", 28, INK if i % 2 == 0 else MUTED) for i, t in enumerate(CHAPTER_TITLES)])
        chap.arrange_in_grid(rows=5, cols=2, col_alignments="ll", buff=(1.2, 0.45), flow_order="dr")
        self.play(LaggedStart(*[FadeIn(c) for c in chap], lag_ratio=0.25), run_time=6)
        self.hold()
        self.clear()


# =========================================================================== 2
class C02_Tie(Chapter):
    CH = "C02_Tie"

    def construct(self):
        self.chapter_card(2)
        self.say("a")
        h = self.header("Master, slave, and one linear map")
        top = layered_block(-3, 3, 0.0, 1.6, 4, 2, MASTER).shift(DOWN * 2.2)
        bot = layered_block(-3, 3, 0.0, 1.6, 7, 2, SLAVE).shift(DOWN * 0.6)
        dm = iface_dots(-3, 3, 5, 0.0, MASTER).shift(DOWN * 0.6)
        ds = iface_dots(-3, 3, 8, 0.0, SLAVE, 0.06).shift(DOWN * 0.6)
        lm = T("master", 24, MASTER).next_to(top, LEFT); ls = T("slave", 24, SLAVE).next_to(bot, LEFT)
        self.play(Create(top), Create(bot), FadeIn(dm), FadeIn(ds), FadeIn(lm), FadeIn(ls), run_time=2)
        j = 3
        lines = VGroup(*[DashedLine(ds[j].get_center(), dm[i].get_center(), color=INK, stroke_width=2)
                         for i in (1, 2)])
        comb = M(r"u_{s,j} = \textstyle\sum_i \Pi_{ji}\, u_{m,i}", 40).to_edge(RIGHT, buff=0.6).shift(UP * 1.6)
        self.play(ds[j].animate.scale(1.8).set_color(ACC), Create(lines), Write(comb))
        self.hold()

        self.say("b")
        eq = M(r"u_s = \Pi\, u_m", 64).move_to([0, 1.8, 0])
        self.play(FadeOut(VGroup(top, bot, dm, ds, lm, ls, lines)), ReplacementTransform(comb, eq))
        grid = matrix_grid().shift(DOWN * 1.1 + LEFT * 3.6)
        row = VGroup(*[grid[2 * 9 + k] for k in range(9)])
        mpc = fit(T("MPC*  1002 1  1.0  |  12 1 -0.80  |  13 1 -0.20", 22, INK, font="Courier New"), 6.0)
        mpc.next_to(grid, RIGHT, buff=0.5).shift(UP * 0.5)
        self.play(FadeIn(grid))
        self.play(row.animate.set_fill(SLAVE, 0.8))
        arr = Arrow(row.get_right(), mpc.get_left(), color=SLAVE, buff=0.15)
        self.play(GrowArrow(arr), FadeIn(mpc))
        self.hold()
        self.clear()

        self.say("c")
        h = self.header("Forces: the interface does no work")
        w = M(r"f_s \cdot u_s \;=\; f_m \cdot u_m", 56)
        self.play(Write(w))
        self.hold()

        self.say("d")
        w2 = M(r"f_s \cdot \Pi u_m = (\Pi^T f_s)\cdot u_m \quad \forall u_m", 46).shift(DOWN * 1.0)
        res = M(r"f_m = \Pi^T f_s", 64, GOOD).shift(DOWN * 2.5)
        self.play(w.animate.shift(UP * 0.8))
        self.play(Write(w2))
        self.play(Write(res))
        self.hold()
        self.clear()

        self.say("e")
        grid = matrix_grid(6, 9, 0.5).shift(LEFT * 3.4)
        pi = M(r"\Pi", 72).next_to(grid, LEFT, buff=0.4)
        tm = T("master DOFs →", 22, MASTER).next_to(grid, UP, buff=0.2)
        ts = T("slave DOFs ↓", 22, SLAVE).next_to(grid, DOWN, buff=0.2).align_to(grid, LEFT)
        self.play(FadeIn(grid), Write(pi), FadeIn(tm), FadeIn(ts))
        row = VGroup(*[grid[2 * 9 + k] for k in range(9)])
        rt = VGroup(T("a row: kinematics", 32, SLAVE, weight=BOLD),
                    T("how one slave DOF follows the master", 24)).arrange(DOWN, aligned_edge=LEFT)
        rt.next_to(grid, RIGHT, buff=0.6).shift(UP * 1.0)
        self.play(row.animate.set_fill(SLAVE, 0.85), FadeIn(rt, shift=LEFT * 0.3))
        self.wait(2.5)
        col = VGroup(*[grid[i * 9 + 5] for i in range(6)])
        ct = VGroup(T("a column: statics", 32, ACC, weight=BOLD),
                    T("where slave forces land on one master DOF", 24)).arrange(DOWN, aligned_edge=LEFT)
        ct.next_to(grid, RIGHT, buff=0.6).shift(DOWN * 1.0)
        self.play(row.animate.set_fill(SLAVE, 0.35), col.animate.set_fill(ACC, 0.85), FadeIn(ct, shift=LEFT * 0.3))
        self.hold()

        self.say("f")
        opts = VGroup(T("fix rows → motions pass exactly", 26, SLAVE),
                      T("fix columns → stress states pass exactly", 26, ACC),
                      T("or both", 26, GOOD)).arrange(DOWN, aligned_edge=LEFT, buff=0.3).to_edge(DOWN, buff=0.35)
        self.play(VGroup(grid, pi, tm, ts, rt, ct).animate.shift(UP * 0.7).scale(0.85))
        self.play(LaggedStart(*[FadeIn(o) for o in opts], lag_ratio=0.7), run_time=3)
        self.hold()
        self.clear()

        self.say("g")
        h = self.header("First requirement: rigid translations")
        e1 = M(r"u_m = t\ \ \Rightarrow\ \ u_s = t \quad\Longleftrightarrow\quad \textstyle\sum_i \Pi_{ji} = 1", 46)
        e2 = M(r"\textstyle\sum f_m = \sum \Pi^T f_s = \sum f_s", 46, GOOD).shift(DOWN * 1.4)
        self.play(Write(e1))
        top = VGroup(*[Dot([x, 2.0 - 0.0, 0], color=MASTER) for x in np.linspace(-3, 3, 5)]).shift(DOWN * 0.3)
        self.wait(1)
        self.play(Write(e2))
        self.hold()
        self.clear()


# --------------------------------------------------------------------------- an interface surface (mortar)
def quad_mesh(n, size, angle=0.0):
    """Nodes and counter-clockwise faces of a square grid of n x n quads, centred at 0 and turned by angle."""
    t = np.linspace(-size / 2, size / 2, n + 1)
    x, y = np.meshgrid(t, t, indexing="xy")
    c, s = np.cos(angle), np.sin(angle)
    nodes = np.column_stack([c * x.ravel() - s * y.ravel(), s * x.ravel() + c * y.ravel()])
    faces = [[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i]
             for j in range(n) for i in range(n)]
    return nodes, np.array(faces)


def clip_poly(subject, window):
    """Sutherland-Hodgman: a convex polygon clipped by a convex counter-clockwise window."""
    def side(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

    def cut(p, q, a, b):
        d1, d2 = q - p, b - a
        t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / (d1[0] * d2[1] - d1[1] * d2[0])
        return p + t * d1
    out = [np.asarray(p, float) for p in subject]
    for k in range(len(window)):
        a, b = np.asarray(window[k]), np.asarray(window[(k + 1) % len(window)])
        src, out = out, []
        for i in range(len(src)):
            p, q = src[i], src[(i + 1) % len(src)]
            if side(q, a, b):
                if not side(p, a, b):
                    out.append(cut(p, q, a, b))
                out.append(q)
            elif side(p, a, b):
                out.append(cut(p, q, a, b))
        if not out:
            return []
    return out


def poly_area(p):
    x, y = np.asarray(p).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def overlap_polys(mn, mf, sn, sf, slave_faces):
    """(slave face, master face, polygon) for every non-empty intersection."""
    res = []
    for s in slave_faces:
        for m in range(len(mf)):
            p = clip_poly(mn[mf[m]], sn[sf[s]])
            if len(p) >= 3 and poly_area(p) > 1e-9:
                res.append((s, m, np.array(p)))
    return res


# =========================================================================== 3
def wendland(r):
    r = np.clip(r, 0, 1)
    return (1 - r) ** 4 * (4 * r + 1)


def rbf_weights(xm, xq, support=3.0):
    """1D RBF interpolation with a linear polynomial: rows of the cardinal matrix at xq."""
    n = len(xm)
    A = np.zeros((n + 2, n + 2))
    A[:n, :n] = wendland(np.abs(xm[:, None] - xm[None, :]) / support)
    P = np.c_[np.ones(n), xm]
    A[:n, n:] = P; A[n:, :n] = P.T
    B = np.c_[wendland(np.abs(np.asarray(xq)[:, None] - xm[None, :]) / support), np.ones(len(xq)), xq]
    return B @ np.linalg.inv(A)[:, :n]


class C03_Strategies(Chapter):
    CH = "C03_Strategies"

    def title(self, s, color=INK):
        h = fit(T(s, 36, color, weight=BOLD)).to_edge(UP, buff=0.4)
        self.play(FadeIn(h), run_time=0.6)
        return h

    def bullets(self, items, y=-2.2, size=26):
        g = VGroup(*[T(t, size, c) for t, c in items]).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        fit(g).move_to([0, y, 0])
        self.play(LaggedStart(*[FadeIn(x, shift=RIGHT * 0.2) for x in g], lag_ratio=0.7), run_time=0.9 * len(g))
        return g

    def construct(self):
        self.chapter_card(3)
        self.projection()
        self.rbf()
        self.mortar()
        self.waca()
        self.internodes()
        self.summary()

    # ------------------------------------------------------------------ projection
    def projection(self):
        self.say("p1")
        self.title("1 · Projection (element shape functions)", MASTER)
        A, B = np.array([-4.0, -0.2, 0]), np.array([4.0, 0.4, 0])
        seg = Line(A, B, color=MASTER, stroke_width=6)
        dA, dB = Dot(A, color=MASTER, radius=0.13), Dot(B, color=MASTER, radius=0.13)
        lA = M("x_1", 34, MASTER).next_to(dA, DOWN); lB = M("x_2", 34, MASTER).next_to(dB, DOWN)
        t = 0.25
        foot = A + t * (B - A)
        d = (B - A) / np.linalg.norm(B - A)
        nrm = np.array([-d[1], d[0], 0])
        y = foot + 1.9 * nrm
        dy = Dot(y, color=SLAVE, radius=0.13); ly = M("y_j", 34, SLAVE).next_to(dy, UP)
        self.play(Create(seg), FadeIn(dA, dB, lA, lB))
        self.play(FadeIn(dy, ly))
        drop = DashedLine(y, foot, color=INK)
        fd = Dot(foot, color=ACC, radius=0.11)
        lf = M("p(y_j)", 32, ACC).next_to(fd, DOWN + RIGHT, buff=0.1)
        ra = RightAngle(Line(foot, y), Line(foot, B), length=0.25, color=INK)
        self.play(Create(drop), FadeIn(fd, lf), Create(ra), run_time=1.5)
        self.hold()

        self.say("p2")
        base = Line([-4, -2.9, 0], [4, -2.9, 0], color=MUTED)
        N1 = Line([-4, -1.4, 0], [4, -2.9, 0], color=MASTER, stroke_width=4)
        N2 = Line([-4, -2.9, 0], [4, -1.4, 0], color=GOOD, stroke_width=4)
        l1 = M("N_1", 30, MASTER).next_to(N1.get_start(), LEFT); l2 = M("N_2", 30, GOOD).next_to(N2.get_end(), RIGHT)
        xf = foot[0]
        v = DashedLine([xf, foot[1], 0], [xf, -2.9, 0], color=ACC)
        p1 = Dot([xf, -2.9 + 1.5 * (1 - t), 0], color=MASTER); p2 = Dot([xf, -2.9 + 1.5 * t, 0], color=GOOD)
        t1 = M("N_1 = 0.75", 30, MASTER).next_to(p1, RIGHT, buff=0.2)
        t2 = M("N_2 = 0.25", 30, GOOD).next_to(p2, RIGHT, buff=0.2).shift(DOWN * 0.15)
        self.play(Create(base), Create(N1), Create(N2), FadeIn(l1, l2))
        self.play(Create(v), FadeIn(p1, p2, t1, t2))
        row = M(r"\pi_j = [\ \cdots\ 0\ \ \mathbf{0.75}\ \ \mathbf{0.25}\ \ 0\ \cdots\ ]", 40, SLAVE).to_edge(UP, 1.3)
        self.play(Write(row))
        self.hold()
        self.clear()

        self.say("p3")
        self.title("1 · Projection: every slave node, one row each", MASTER)
        sh = UP * 1.0
        xs_m = np.linspace(-5, 1, 5)
        mpts = [np.array([x, 0.35 * cap(x + 2, 0.12) * 3, 0]) + sh for x in xs_m]
        mline = VMobject(color=MASTER, stroke_width=4).set_points_as_corners(mpts)
        mdots = VGroup(*[Dot(p, color=MASTER, radius=0.08) for p in mpts])
        sx = np.linspace(-4.7, 0.7, 8)
        spts = [np.array([x, 0.35 * cap(x + 2, 0.12) * 3 + 0.3, 0]) + sh for x in sx]
        sdots = VGroup(*[Dot(p, color=SLAVE, radius=0.07) for p in spts])
        W = np.zeros((8, 5)); feet = []
        for j, p in enumerate(spts):
            best = None
            for k in range(4):
                a, b = mpts[k], mpts[k + 1]
                tt = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
                q = a + tt * (b - a)
                if best is None or np.linalg.norm(p - q) < best[0]:
                    best = (np.linalg.norm(p - q), k, tt, q)
            _, k, tt, q = best
            W[j, k] += 1 - tt; W[j, k + 1] += tt; feet.append(q)
        drops = VGroup(*[DashedLine(p, q, color=SLAVE, stroke_width=2) for p, q in zip(spts, feet)])
        self.play(Create(mline), FadeIn(mdots), FadeIn(sdots))
        self.play(Create(drops), run_time=2)
        c = 0.42
        cells = VGroup(*[Square(c, stroke_color=INK, stroke_width=1, fill_color=SLAVE, fill_opacity=W[i, j])
                         .move_to([3.4 + j * c, 1.6 - i * c, 0]) for i in range(8) for j in range(5)])
        pl = M(r"\Pi", 48).next_to(cells, LEFT, buff=0.3)
        self.play(FadeIn(cells), FadeIn(pl))
        self._b = self.bullets([("at most 2 non-zeros per row (4 on a quad face): very sparse", INK),
                      ("shape functions sum to one → rows sum to one", GOOD)], y=-2.4)
        self.hold()

        self.say("p4")
        tags = VGroup(T("MSC Nastran: BCONECT glued contact", 24, MUTED), T("OptiStruct: TIE", 24, MUTED)
                      ).arrange(DOWN, aligned_edge=LEFT).move_to([0, -2.4, 0])
        self.play(FadeOut(self._b), FadeIn(tags))
        sline = VMobject(color=SLAVE, stroke_width=3).set_points_as_corners(spts)
        gap = VGroup(*[Polygon(spts[j], spts[j + 1], feet[j + 1], feet[j], stroke_width=0, fill_color=BAD,
                               fill_opacity=0.45) for j in range(7)])
        self.play(Create(sline), FadeIn(gap))
        nt = T("between slave nodes: gaps and overlaps", 26, BAD).move_to([-2, -0.9, 0])
        self.play(FadeIn(nt))
        self.hold()
        self.clear()

    # ------------------------------------------------------------------ RBF
    def rbf(self):
        self.say("r1")
        self.title("2 · Radial basis functions (RL-RBF)", GOOD)
        xm = np.linspace(-4.5, 4.5, 5)
        ax = NumberLine(x_range=[-5.5, 5.5, 1], length=11, include_ticks=False, color=MUTED).shift(DOWN * 2.2)
        to = lambda x, y: ax.n2p(x) + UP * y
        mdots = VGroup(*[Dot(to(x, 0), color=MASTER, radius=0.1) for x in xm])
        self.play(Create(ax), FadeIn(mdots))
        sup = 3.0
        bumps = VGroup(*[ax_plot(lambda x, c=c: 1.3 * wendland(abs(x - c) / sup), c - sup, c + sup, to, MASTER, 0.6)
                         for c in xm])
        self.play(LaggedStart(*[Create(b) for b in bumps], lag_ratio=0.3), run_time=2.5)
        lab = M(r"\phi(r) = (1-r)^4(4r+1)\ \ \text{(Wendland } C^2)\quad +\ a + b\,x", 34).to_edge(UP, 1.3)
        self.play(Write(lab))
        self.hold()

        self.say("r2")
        vals = np.array([0.6, 1.5, 1.0, 1.9, 1.2])
        stems = VGroup(*[Line(to(x, 0), to(x, v), color=MASTER, stroke_width=4) for x, v in zip(xm, vals)])
        tips = VGroup(*[Dot(to(x, v), color=MASTER, radius=0.09) for x, v in zip(xm, vals)])
        self.play(FadeOut(bumps), Create(stems), FadeIn(tips))
        xx = np.linspace(-5.2, 5.2, 120)
        fit_y = rbf_weights(xm, xx, sup) @ vals
        curve = VMobject(color=GOOD, stroke_width=4).set_points_smoothly([to(x, y) for x, y in zip(xx, fit_y)])
        self.play(Create(curve), run_time=2)
        xs = np.linspace(-4.0, 4.0, 8)
        ys = rbf_weights(xm, xs, sup) @ vals
        vl = VGroup(*[DashedLine(to(x, 0), to(x, y), color=SLAVE, stroke_width=2) for x, y in zip(xs, ys)])
        sd = VGroup(*[Dot(to(x, y), color=SLAVE, radius=0.08) for x, y in zip(xs, ys)])
        self.play(Create(vl), FadeIn(sd))
        self.wait(1.5)
        card = rbf_weights(xm, xx, sup)[:, 1]
        cc = VMobject(color=ACC, stroke_width=4).set_points_smoothly([to(x, 1.6 * y) for x, y in zip(xx, card)])
        cl = T("cardinal function of node 2: 1 at its node, 0 at the others", 24, ACC).to_edge(UP, 1.3)
        self.play(FadeOut(lab), FadeOut(stems), FadeOut(tips), FadeOut(curve), FadeOut(vl), FadeOut(sd),
                  Create(cc), FadeIn(cl))
        self.hold()

        self.say("r3")
        self.play(FadeOut(cc), FadeOut(cl), FadeOut(ax), FadeOut(mdots))
        f = M(r"\Pi_{ji} = \frac{\psi_i(y_j)}{\sum_k \psi_k(y_j)}\qquad \textstyle\sum_i \Pi_{ji} = 1", 44).shift(UP * 0.8)
        self.play(Write(f))
        self.bullets([("linear part + row normalisation → constants reproduced", GOOD),
                      ("no element search, smooth result", INK),
                      ("many master nodes per row · nothing integrated over the surface", ACC)], y=-1.6)
        self.hold()
        self.clear()

    # ------------------------------------------------------------------ mortar
    def mortar(self):
        self.say("m1")
        self.title("3 · Mortar", SLAVE)
        ax = NumberLine(x_range=[-5.5, 5.5, 1], length=11, include_ticks=False, color=MUTED).shift(DOWN * 0.2)
        to = lambda x, y: ax.n2p(x) + UP * y
        xm = np.linspace(-5, 5, 5); xs = np.linspace(-5, 5, 8)
        um = 0.9 + 0.3 * np.sin(xm); us = 1.1 + 0.3 * np.sin(xs + 0.4)
        ml = VMobject(color=MASTER, stroke_width=4).set_points_as_corners([to(x, y) for x, y in zip(xm, um)])
        sl = VMobject(color=SLAVE, stroke_width=4).set_points_as_corners([to(x, y) for x, y in zip(xs, us)])
        lm = T("u_m", 26, MASTER).next_to(ml, RIGHT).shift(DOWN * 0.2); ls = T("u_s", 26, SLAVE).next_to(sl, RIGHT).shift(UP * 0.2)
        self.play(Create(ax), Create(ml), Create(sl), FadeIn(lm, ls))
        xx = np.linspace(-5, 5, 200)
        gap = VGroup(*[Line(to(x, np.interp(x, xm, um)), to(x, np.interp(x, xs, us)), color=BAD, stroke_width=2,
                            stroke_opacity=0.6) for x in xx[::6]])
        self.play(FadeIn(gap))
        j = 3
        hat = VMobject(color=SLAVE, stroke_width=3).set_points_as_corners(
            [to(xs[j - 1], -1.8), to(xs[j], -0.6), to(xs[j + 1], -1.8)])
        hl = M(r"\psi_j", 34, SLAVE).next_to(hat, RIGHT)
        self.play(Create(hat), FadeIn(hl))
        f = M(r"\int_\Gamma (u_s - u_m)\,\psi_j\,d\Gamma = 0\qquad \forall j", 44).to_edge(UP, 1.3)
        self.play(Write(f))
        self.hold()

        self.say("m2")
        self.play(FadeOut(gap), FadeOut(hat), FadeOut(hl))
        f2 = M(r"\underbrace{\int_\Gamma u_s\,\psi_j}_{(M_2\,u_s)_j} \;=\; \underbrace{\int_\Gamma u_m\,\psi_j}_{(M_{21}\,u_m)_j}",
               44).shift(DOWN * 2.2)
        self.play(Write(f2), run_time=2.5)
        self.hold()

        self.say("m3")
        f3 = M(r"\Pi = M_2^{-1} M_{21}", 54, GOOD).to_edge(UP, 1.3)
        self.play(ReplacementTransform(f, f3), FadeOut(f2), FadeOut(ml), FadeOut(sl), FadeOut(lm), FadeOut(ls))
        tm = VGroup(*[Line(to(x, -0.35), to(x, 0.35), color=MASTER, stroke_width=5) for x in xm])
        ts = VGroup(*[Line(to(x, -0.25), to(x, 0.25), color=SLAVE, stroke_width=4) for x in xs])
        self.play(FadeIn(tm), FadeIn(ts))
        cuts = np.unique(np.r_[xm, xs])
        pieces = VGroup(*[Line(to(a, 0), to(b, 0), color=[ACC, GOOD][k % 2], stroke_width=10)
                          for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))])
        self.play(Create(pieces), run_time=2)
        lab = T("common refinement: each slave element cut by the master elements", 26, ACC).shift(DOWN * 1.4)
        lab2 = T("in 3D: polygon clipping of every overlapping pair of faces", 24, MUTED).shift(DOWN * 2.0)
        self.play(FadeIn(lab), FadeIn(lab2))
        self.hold()

        self.play(FadeOut(VGroup(tm, ts, pieces, lab, lab2, ax)), FadeOut(f3))
        self.mortar_surface()

        self.say("m4")
        self.bullets([("the reference method, optimal in theory", GOOD),
                      ("Πᵀ integrates the tractions → local stresses converge", GOOD),
                      ("cost: the intersection of the two meshes", ACC),
                      ("lumped mortar avoids M₂⁻¹ but loses the accuracy", MUTED)], y=-0.6, size=28)
        self.hold()
        self.clear()

    def mortar_surface(self):
        """The mixed mass on an interface surface: one row needs the intersection of the two meshes."""
        self.say("m3b")
        mn, mf = quad_mesh(4, 4.0)
        sn, sf = quad_mesh(5, 3.6, np.radians(9))
        sc, org = 1.35, LEFT * 3.3 + DOWN * 0.45
        P = lambda q: org + sc * np.array([q[0], q[1], 0.0])
        mgrid = VGroup(*[Polygon(*[P(mn[i]) for i in f], color=MASTER, stroke_width=3) for f in mf])
        sgrid = VGroup(*[DashedVMobject(Polygon(*[P(sn[i]) for i in f], color=SLAVE, stroke_width=2), num_dashes=16)
                         for f in sf])
        self.play(Create(mgrid), run_time=1.2)
        self.play(Create(sgrid), run_time=1.2)
        j = 3 * 6 + 2
        sup = [k for k in range(len(sf)) if j in sf[k]]
        dot = Dot(P(sn[j]), radius=0.11, color=SLAVE).set_z_index(5)
        jl = T("j", 28, INK, weight=BOLD).next_to(dot, UR, buff=0.05).set_z_index(5)
        supp = VGroup(*[Polygon(*[P(sn[i]) for i in sf[k]], color=SLAVE, stroke_width=4, fill_opacity=0.25)
                        for k in sup])
        self.play(FadeIn(dot, jl), FadeIn(supp))
        t1 = T("support of ψ_j: 4 slave faces", 26, SLAVE).move_to(RIGHT * 3.4 + UP * 1.9)
        self.play(FadeIn(t1))
        polys = overlap_polys(mn, mf, sn, sf, sup)
        cols = [ACC, GOOD, MASTER, BAD, "#B48EDB", "#5FC9C9", "#E8A0C8", SLAVE]
        pg = VGroup(*[Polygon(*[P(q) for q in p], color=INK, stroke_width=1.5, fill_color=cols[k % len(cols)],
                              fill_opacity=0.7) for k, (_, _, p) in enumerate(polys)])
        self.play(mgrid.animate.set_stroke(opacity=0.5), sgrid.animate.set_stroke(opacity=0.4), FadeOut(supp))
        self.play(LaggedStart(*[FadeIn(p, scale=0.8) for p in pg], lag_ratio=0.25), run_time=4)
        t2 = T(f"cut by the master faces:\n{len(polys)} polygons", 26, ACC).next_to(t1, DOWN, buff=0.45)
        self.play(FadeIn(t2))
        tris, pts = VGroup(), VGroup()
        for _, _, p in polys:
            for i in range(1, len(p) - 1):
                a, b, c = p[0], p[i], p[i + 1]
                tris.add(Polygon(P(a), P(b), P(c), color=INK, stroke_width=0.8, stroke_opacity=0.8))
                # 3-point Gauss rule of a triangle, exact for the product of two bilinear functions on a flat face
                for w in ((2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3)):
                    pts.add(Dot(P(w[0] * a + w[1] * b + w[2] * c), radius=0.03, color=INK))
        self.play(Create(tris), run_time=2)
        self.play(FadeIn(pts, lag_ratio=0.02), run_time=2)
        t3 = T(f"{len(tris)} triangles, {len(pts)} quadrature points", 26, INK).next_to(t2, DOWN, buff=0.45)
        t4 = T("for one single row", 26, MUTED).next_to(t3, DOWN, buff=0.45)
        self.play(FadeIn(t3), FadeIn(t4))
        self.hold()

        self.say("m3c")
        self.play(FadeOut(VGroup(mgrid, sgrid, dot, jl, pg, tris, pts, t1, t2, t3, t4)))
        m12 = np.zeros((len(sn), len(mn)), bool)
        for s_, m_, _ in overlap_polys(mn, mf, sn, sf, range(len(sf))):
            m12[np.ix_(sf[s_], mf[m_])] = True
        proj = np.zeros_like(m12)
        for i, x in enumerate(sn):
            k = int(np.argmin([np.linalg.norm(mn[f].mean(0) - x, ord=np.inf) for f in mf]))
            proj[i, mf[k]] = True

        def spy(mat, color, centre):
            c = 0.11
            frame = Rectangle(width=mat.shape[1] * c + 0.1, height=mat.shape[0] * c + 0.1, color=MUTED,
                              stroke_width=1.5).move_to(centre)
            tl = frame.get_corner(UL) + np.array([0.05 + c / 2, -0.05 - c / 2, 0])
            sq = VGroup(*[Square(c * 0.8, stroke_width=0, fill_color=color, fill_opacity=1)
                          .move_to(tl + np.array([cc * c, -r * c, 0])) for r, cc in zip(*np.nonzero(mat))])
            return frame, sq
        f1, s1 = spy(proj, GOOD, LEFT * 3.2 + DOWN * 0.5)
        f2, s2 = spy(m12, "#B48EDB", RIGHT * 3.2 + DOWN * 0.5)
        l1 = T(f"projection Π\n{proj.sum()} terms, 4 per row", 26, GOOD).next_to(f1, UP, buff=0.25)
        l2 = T(f"mortar M₂₁\n{m12.sum()} terms, {m12.sum(1).mean():.1f} per row", 26, "#B48EDB").next_to(f2, UP, buff=0.25)
        ax1 = T("master nodes →", 20, MUTED).next_to(f1, DOWN, buff=0.15)
        ax2 = T("master nodes →", 20, MUTED).next_to(f2, DOWN, buff=0.15)
        self.play(Create(f1), Create(f2), FadeIn(l1, l2, ax1, ax2))
        self.play(FadeIn(s1, lag_ratio=0.01), run_time=1.5)
        self.play(FadeIn(s2, lag_ratio=0.01), run_time=2)
        self.hold()
        self.play(FadeOut(VGroup(f1, f2, s1, s2, l1, l2, ax1, ax2)))

    # ------------------------------------------------------------------ WACA
    def waca(self):
        self.say("w1")
        self.title("4 · WACA: weighted average continuity", ACC)
        b1 = VGroup(RoundedRectangle(corner_radius=0.15, width=4.4, height=1.2, color=MASTER, fill_opacity=0.15),
                    T("cheap base operator\n(projection, RBF)", 24))
        b2 = VGroup(RoundedRectangle(corner_radius=0.15, width=4.4, height=1.2, color=ACC, fill_opacity=0.15),
                    T("continuity of averages,\nnot of point values", 24))
        for b in (b1, b2):
            b[1].move_to(b[0])
        VGroup(b1, b2).arrange(RIGHT, buff=1.5)
        ar = Arrow(b1.get_right(), b2.get_left(), color=INK)
        self.play(FadeIn(b1))
        self.play(GrowArrow(ar), FadeIn(b2))
        self.hold()
        self.clear()

        self.say("w2")
        self.title("4 · WACA: a weighted average around one node", ACC)
        ax = NumberLine(x_range=[-5.5, 5.5, 1], length=11, include_ticks=False, color=MUTED).shift(DOWN * 1.6)
        to = lambda x, y: ax.n2p(x) + UP * y
        u = lambda x: 1.2 + 0.6 * np.sin(0.9 * x) + 0.15 * x
        xx = np.linspace(-5.3, 5.3, 150)
        uc = VMobject(color=INK, stroke_width=4).set_points_smoothly([to(x, u(x)) for x in xx])
        ul = M("u(x)", 32).next_to(uc, RIGHT)
        nodes = np.linspace(-5, 5, 6); i = 3; h = nodes[1] - nodes[0]
        hat = VMobject(color=ACC, stroke_width=3).set_points_as_corners(
            [to(nodes[i - 1], 0), to(nodes[i], 1.0), to(nodes[i + 1], 0)])
        hl = M("N_i", 32, ACC).next_to(to(nodes[i], 1.0), UP)
        nd = VGroup(*[Dot(to(x, 0), color=MASTER, radius=0.08) for x in nodes])
        self.play(Create(ax), FadeIn(nd), Create(uc), FadeIn(ul))
        self.play(Create(hat), FadeIn(hl))
        xs = np.linspace(nodes[i - 1], nodes[i + 1], 60)
        Ni = lambda x: np.maximum(0, 1 - abs(x - nodes[i]) / h)
        area = Polygon(*[to(x, 0) for x in xs], *[to(x, Ni(x) * u(x) * 0.8) for x in xs[::-1]], stroke_width=0,
                       fill_color=ACC, fill_opacity=0.4)
        self.play(FadeIn(area))
        avg = np.trapezoid(Ni(xs) * u(xs), xs) / np.trapezoid(Ni(xs), xs)
        bar = Line(to(nodes[i - 1], avg), to(nodes[i + 1], avg), color=GOOD, stroke_width=5)
        f = M(r"\bar u_i = \frac{\int N_i\,u\,d\Gamma}{\int N_i\,d\Gamma} = \frac{(M u)_i}{(S\mathbf 1)_i}", 42,
              ).to_edge(UP, 1.3)
        self.play(Write(f), Create(bar), run_time=2)
        self.hold()
        self.clear()

        self.say("w3")
        self.title("4 · WACA: interpolate the averages", ACC)
        f = M(r"\Pi^* = \underbrace{M_2^{-1} S_2}_{\text{averages}\to\text{values}}\;"
              r"\underbrace{\Pi_{\text{base}}}_{\text{interpolate averages}}\;"
              r"\underbrace{S_1^{-1} M_1}_{\text{values}\to\text{averages}}", 46)
        self.play(Write(f), run_time=3)
        sub = T("only the mass matrix of each side · no intersection", 28, GOOD).shift(DOWN * 2.0)
        self.play(FadeIn(sub))
        self.hold()
        self.clear()

        self.say("w4")
        self.title("4 · WACA: the lumped limit", ACC)
        f = M(r"M_k = S_k\ (\text{lumped})\quad\Rightarrow\quad \Pi^* = S_2^{-1}S_2\,\Pi_{\text{base}}\,S_1^{-1}S_1"
              r" = \Pi_{\text{base}}", 42).shift(UP * 0.6)
        self.play(Write(f), run_time=2.5)
        self.bullets([("pointed out by Deparis and Gervasio (2022)", MUTED),
                      ("keeps the symmetry and the force balance of its base", GOOD)], y=-1.4)
        self.hold()
        self.clear()

    # ------------------------------------------------------------------ INTERNODES
    def internodes(self):
        self.say("i1")
        self.title("5 · INTERNODES (Deparis, Forti, Quarteroni)", BAD)
        ym, ys = -1.6, 1.2
        xm = np.linspace(-5.0, 2.6, 5); xs = np.linspace(-5.0, 2.6, 8)
        lm = Line([-5.6, ym, 0], [3.2, ym, 0], color=MASTER, stroke_width=4)
        ls = Line([-5.6, ys, 0], [3.2, ys, 0], color=SLAVE, stroke_width=4)
        dm = VGroup(*[Dot([x, ym, 0], color=MASTER, radius=0.1) for x in xm])
        ds = VGroup(*[Dot([x, ys, 0], color=SLAVE, radius=0.08) for x in xs])
        tm = T("master", 24, MASTER).next_to(lm, LEFT); ts = T("slave", 24, SLAVE).next_to(ls, LEFT)
        fit(VGroup(lm, ls, tm, ts))
        self.play(Create(lm), Create(ls), FadeIn(dm, ds, tm, ts))
        arrows = VGroup(*[Arrow([x, ym + 0.15, 0], [x, ys - 0.15, 0], buff=0, color=MASTER, stroke_width=3,
                                max_tip_length_to_length_ratio=0.08) for x in xs])
        lab = M(r"u_2 = \Pi_{21}\,u_1\quad(\text{Lagrange or RBF interpolation})", 36, MASTER).to_edge(UP, 1.3)
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.1), Write(lab), run_time=2)
        self.hold()

        self.say("i2")
        self.play(FadeOut(arrows), FadeOut(lab))
        fs = 0.4 + 0.5 * np.sin(xs / 2 + 1) ** 2
        fa = VGroup(*[Arrow([x, ys + 0.1 + f * 1.2, 0], [x, ys + 0.1, 0], buff=0, color=SLAVE, stroke_width=4,
                            max_tip_length_to_length_ratio=0.25) for x, f in zip(xs, fs)])
        s1 = T("1. nodal forces f₂", 24, SLAVE).move_to([5.4, 1.6, 0])
        self.play(LaggedStart(*[GrowArrow(a) for a in fa], lag_ratio=0.1), FadeIn(s1))
        xx = np.linspace(-5.0, 2.6, 80)
        dens = np.interp(xx, xs, fs)
        dpoly = Polygon(*[[x, ys, 0] for x in xx], *[[x, ys + 0.9 * d, 0] for x, d in zip(xx[::-1], dens[::-1])],
                        stroke_width=0, fill_color=SLAVE, fill_opacity=0.45)
        s2 = M(r"2.\ \lambda_2 = M_2^{-1} f_2", 30, SLAVE).next_to(s1, DOWN, aligned_edge=LEFT)
        self.play(ReplacementTransform(fa, dpoly), FadeIn(s2))
        dpm = dpoly.copy().shift(DOWN * (ys - ym)).set_fill(GOOD, 0.45)
        s3 = M(r"3.\ \lambda_1 = \Pi_{12}\,\lambda_2", 30, GOOD).next_to(s2, DOWN, aligned_edge=LEFT)
        self.play(TransformFromCopy(dpoly, dpm), FadeIn(s3), run_time=2)
        fm = VGroup(*[Arrow([x, ym - 0.1 - 1.0, 0], [x, ym - 0.1, 0], buff=0, color=GOOD, stroke_width=6,
                            max_tip_length_to_length_ratio=0.25) for x in xm])
        s4 = M(r"4.\ f_1 = M_1\,\lambda_1", 30, GOOD).next_to(s3, DOWN, aligned_edge=LEFT)
        self.play(ReplacementTransform(dpm, fm), FadeIn(s4))
        self.hold()
        self.clear()

        self.say("i3")
        self.title("5 · INTERNODES: two different paths", BAD)
        f = M(r"Q = M_1\,\Pi_{12}\,M_2^{-1}\;\neq\;\Pi_{21}^T", 54).shift(UP * 0.6)
        self.play(Write(f), run_time=2)
        self.bullets([("not symmetric", INK), ("force and moment balance: up to the interpolation error", ACC)],
                     y=-1.4)
        self.hold()

        self.say("i4")
        mpc = M(r"\text{MPC:}\quad u_s = \Pi u_m\ \Rightarrow\ f_m = \Pi^T f_s\ \text{always}", 40, BAD).shift(DOWN * 2.8)
        self.play(Write(mpc))
        self.hold()
        self.clear()

    # ------------------------------------------------------------------ summary
    def summary(self):
        self.say("s1")
        l = VGroup(T("nodal", 40, ACC, weight=BOLD), T("act on point values", 24, MUTED),
                   T("projection", 30), T("radial basis functions", 30)).arrange(DOWN, buff=0.35)
        r = VGroup(T("integral", 40, GOOD, weight=BOLD), T("involve mass matrices", 24, MUTED),
                   T("mortar", 30), T("WACA", 30), T("INTERNODES", 30)).arrange(DOWN, buff=0.35)
        VGroup(l, r).arrange(RIGHT, buff=3.0, aligned_edge=UP)
        self.play(FadeIn(l, lag_ratio=0.3), run_time=2)
        self.play(FadeIn(r, lag_ratio=0.3), run_time=2)
        k = T("this will decide which methods converge", 28, SLAVE).to_edge(DOWN, buff=0.6)
        self.play(FadeIn(k))
        self.hold()
        self.clear()


def ax_plot(f, x0, x1, to, color, op=1.0):
    xs = np.linspace(x0, x1, 60)
    return VMobject(color=color, stroke_width=3, stroke_opacity=op).set_points_smoothly([to(x, f(x)) for x in xs])


# =========================================================================== 4
class C04_Moment(Chapter):
    CH = "C04_Moment"

    def construct(self):
        self.chapter_card(4)
        self.say("a")
        bar = Line(LEFT * 3, RIGHT * 3, color=INK, stroke_width=6)
        f1 = Arrow(LEFT * 2.5, LEFT * 2.5 + UP * 1.5, buff=0, color=SLAVE, stroke_width=6)
        f2 = Arrow(RIGHT * 2.5, RIGHT * 2.5 + DOWN * 1.5, buff=0, color=SLAVE, stroke_width=6)
        self.play(Create(bar), GrowArrow(f1), GrowArrow(f2))
        s = M(r"\textstyle\sum F = 0", 44, GOOD).shift(UP * 2.4 + LEFT * 2.5)
        m = M(r"\textstyle\sum M = 5\,F \neq 0", 44, BAD).shift(UP * 2.4 + RIGHT * 2.5)
        self.play(Write(s))
        self.play(Write(m), Rotate(VGroup(bar, f1, f2), angle=-0.25), run_time=2)
        self.hold()
        self.clear()

        self.say("b")
        A = ArcPicture()
        h = T("Slave forces → master forces, by Πᵀ (WACA, computed by ncmproj)", 28).to_edge(UP, buff=0.35)
        lab = VGroup(T("master", 24, MASTER), T("slave", 24, SLAVE)).arrange(RIGHT, buff=0.5).to_corner(UL).shift(
            DOWN * 0.9)
        self.play(FadeIn(h), Create(A.geom), FadeIn(lab), run_time=2)
        self.play(LaggedStart(*[GrowArrow(a) for a in A.sarrows], lag_ratio=0.08), run_time=2)
        a0 = A.marrows(None, ACC)
        self.play(A.sarrows.animate.set_opacity(0.35), LaggedStart(*[GrowArrow(a) for a in a0], lag_ratio=0.1))
        self.hold()

        self.say("c")
        fm, e0, Fm, Fs = A.out[None]
        t = VGroup(T(f"resultant error {np.linalg.norm(Fm - Fs) / np.linalg.norm(Fs) * 100:.0e} %", 28, GOOD),
                   T(f"moment error {e0:.1f} %", 40, ACC, weight=BOLD)).arrange(DOWN, aligned_edge=RIGHT)
        t.to_corner(UR).shift(DOWN * 0.9)
        self.play(FadeIn(t[0]))
        self.wait(1.5)
        self.play(FadeIn(t[1], scale=1.2))
        self.hold()

        self.say("d")
        self.play(FadeOut(VGroup(a0, A.sarrows, t)))
        g2 = A.geom.copy()
        self.play(Rotate(g2[0], 0.12, about_point=A.to2(np.zeros(3))), g2[2].animate.set_opacity(0.3), run_time=1.5)
        nt = VGroup(T("a rigid rotation of the master", 26, MASTER),
                    T("is not reproduced on the slave:", 26),
                    T("rows sum to one → constants only, no lever arms", 26, ACC)).arrange(DOWN).to_edge(DOWN, 0.3)
        self.play(FadeIn(nt, lag_ratio=0.3), run_time=2)
        self.hold()
        self.clear()

        self.say("e")
        mem = VGroup(T("membrane", 30, GOOD, weight=BOLD), T("error hardly visible", 24)).arrange(DOWN)
        ben = VGroup(T("bending", 30, BAD, weight=BOLD), T("the moment is the load:", 24),
                     T("error in the stresses at the joint", 24, BAD)).arrange(DOWN)
        VGroup(mem, ben).arrange(RIGHT, buff=2.0).shift(UP * 0.6)
        self.play(FadeIn(mem))
        self.play(FadeIn(ben))
        sz = T("…the stresses used to size the structure", 30, SLAVE).shift(DOWN * 2)
        self.play(FadeIn(sz))
        self.hold()
        self.clear()


# =========================================================================== 5
class C05_Correction(Chapter):
    CH = "C05_Correction"

    def construct(self):
        self.chapter_card(5)
        self.say("a")
        h = self.header("Six conditions per slave node")
        node = Dot(ORIGIN, color=SLAVE, radius=0.14)
        ms = [np.array([np.cos(a), np.sin(a), 0]) * 2.2 for a in np.linspace(0.3, 2 * np.pi, 6, endpoint=False)]
        md = VGroup(*[Dot(p, color=MASTER, radius=0.1) for p in ms])
        lev = VGroup(*[DashedLine(ORIGIN, p, color=MUTED) for p in ms])
        self.play(FadeIn(node), FadeIn(md), Create(lev))
        c1 = M(r"\textstyle\sum_i w_i = e_d \qquad (3)", 38, GOOD).to_edge(DOWN, buff=1.2)
        c2 = M(r"\textstyle\sum_i (x_i - y_j)\times w_i = 0 \qquad (3)", 38, ACC).to_edge(DOWN, buff=0.4)
        self.play(Write(c1))
        self.play(Write(c2))
        self.hold()
        self.clear()

        self.say("b")
        f = ImageMobject(str(IMG / "eq_rigidA.png")) if (IMG / "eq_rigidA.png").exists() else None
        eq = M(r"A_j = \begin{bmatrix} \mathbf 1^T_{\Gamma_1} \\ L^{-1} R_j^T \end{bmatrix}\in\mathbb R^{6\times 3n_m},"
               r"\qquad A_j\,\pi_{(j,d)} = b_d = \begin{bmatrix} e_d \\ 0\end{bmatrix}", 42)
        self.play(Write(eq), run_time=3)
        hint = VGroup(T("identity blocks → resultant", 24, GOOD), T("lever arms / L → moment", 24, ACC)).arrange(
            DOWN).next_to(eq, DOWN, buff=0.6)
        self.play(FadeIn(hint))
        self.hold()
        self.clear()

        self.say("c")
        h = self.header("Closest row: an orthogonal projection")
        plane = Line([-5, -2.2, 0], [4, 1.4, 0], color=GOOD, stroke_width=5)
        pl = M(r"\{\pi : A_j\pi = b\}", 36, GOOD).next_to(plane.get_end(), UP)
        p0 = np.array([-1.0, 1.8, 0])
        d = plane.get_unit_vector()
        a = plane.get_start()
        foot = a + np.dot(p0 - a, d) * d
        dp0 = Dot(p0, color=SLAVE, radius=0.12)
        l0 = M(r"\pi^0", 40, SLAVE).next_to(dp0, UP)
        self.play(Create(plane), FadeIn(pl), FadeIn(dp0), FadeIn(l0))
        perp = DashedLine(p0, foot, color=INK)
        dpc = Dot(foot, color=GOOD, radius=0.12)
        lc = M(r"\pi^c", 40, GOOD).next_to(dpc, DOWN + RIGHT, buff=0.1)
        ra = RightAngle(Line(foot, p0), Line(foot, foot + d), length=0.25, color=INK)
        self.play(Create(perp), FadeIn(dpc), FadeIn(lc), Create(ra), run_time=2)
        self.hold()

        self.say("d")
        self.play(VGroup(plane, pl, dp0, l0, perp, dpc, lc, ra).animate.scale(0.6).to_edge(UP, buff=1.2))
        eq = M(r"\pi^c = \pi^0 + A_j^T\,(A_jA_j^T)^{+}\,(b - A_j\pi^0)", 50, GOOD).shift(DOWN * 1.2)
        self.play(Write(eq), run_time=2.5)
        cost = T("one 6×6 solve per slave node — cost linear in the number of nodes", 26).shift(DOWN * 2.6)
        self.play(FadeIn(cost))
        self.hold()
        self.clear()

        self.say("e")
        h = self.header("A theorem, not an approximation")
        th = M(r"\Pi B_1 = B_2 \;\Rightarrow\; B_1^T f_m = (\Pi B_1)^T f_s = B_2^T f_s", 46)
        sub = fit(T("rigid modes reproduced  ⇒  resultant and moment exact, for every load", 28, GOOD), 12).shift(DOWN * 1.3)
        self.play(Write(th), run_time=2.5)
        self.play(FadeIn(sub))
        self.hold()
        self.clear()

        self.say("f")
        base = VGroup(*[T(s, 26, c) for s, c in [("projection", MASTER), ("RBF", MASTER), ("WACA", MASTER),
                                                   ("mortar", MASTER)]]).arrange(RIGHT, buff=0.8).to_edge(UP, 0.4)
        plus = T("+ rigid correction", 26, GOOD).next_to(base, DOWN, buff=0.2)
        self.play(FadeIn(base, lag_ratio=0.2), FadeIn(plus))
        A = ArcPicture(shift=DOWN * 0.9)
        self.play(Create(A.geom), FadeIn(A.sarrows))
        a0 = A.marrows(None, ACC)
        e0, e1 = A.out[None][1], A.out["rigid"][1]
        t0 = T(f"moment error {e0:.1f} %", 36, ACC, weight=BOLD).to_corner(UR).shift(DOWN * 1.5)
        self.play(FadeIn(a0), FadeIn(t0))
        self.wait(1.5)
        a1 = A.marrows("rigid", GOOD)
        t1 = T(f"moment error {pct(e1)}", 36, GOOD, weight=BOLD).to_corner(UR).shift(DOWN * 1.5)
        self.play(Transform(a0, a1), Transform(t0, t1), run_time=2)
        self.hold()
        self.clear()

        self.say("g")
        h = self.header("When the conditions conflict")
        line = Line(LEFT * 4, RIGHT * 4, color=MASTER, stroke_width=6)
        ax = DashedLine(LEFT * 5, RIGHT * 5, color=MUTED)
        rot = Arc(radius=0.5, start_angle=0, angle=TAU * 0.8, color=BAD).rotate(PI / 2, axis=RIGHT).shift(RIGHT * 4.6)
        self.play(Create(ax), Create(line), Create(rot))
        s = VGroup(M(r"\text{1. forces: } \pi' = \pi + A_f^T(A_fA_f^T)^+(b_f - A_f\pi)", 36),
                   M(r"\text{2. moments in the null space of } A_f", 36)).arrange(DOWN, aligned_edge=LEFT).shift(DOWN * 2)
        self.play(Write(s), run_time=2.5)
        self.hold()
        self.clear()


# =========================================================================== 6
class C06_Family(Chapter):
    CH = "C06_Family"

    def construct(self):
        self.chapter_card(6)
        self.say("a")
        rows = [("rigid rows", "rigid motions pass", "exact force and moment", GOOD),
                ("affine rows", "constant strains pass", "kinematic patch test", MASTER),
                ("rigid + static columns", "6 constant stresses", "right force distribution", ACC),
                ("affine + static", "both patch tests", "constant stress exact", SLAVE),
                ("rigid + bending columns", "21 linear states", "bending and torsion", BAD)]
        tbl = VGroup(*[VGroup(T(a, 26, c, weight=BOLD), T(b, 24), T(d, 24, MUTED)).arrange(RIGHT, buff=0.5)
                       for a, b, d, c in rows])
        for i, r in enumerate(tbl):
            y = 2.0 - i * 0.9
            r[0].move_to([-6.4, y, 0], aligned_edge=LEFT)
            r[1].move_to([-1.6, y, 0], aligned_edge=LEFT)
            r[2].move_to([2.6, y, 0], aligned_edge=LEFT)
        self.play(FadeIn(tbl[0]))
        self.hold()

        self.say("b")
        self.play(FadeIn(tbl[1]))
        self.hold()
        self.say("c")
        self.play(FadeIn(tbl[2]))
        self.wait(1.5)
        self.play(FadeIn(tbl[4]))
        self.hold()
        self.say("d")
        self.play(FadeIn(tbl[3]), tbl.animate.scale(0.8).to_edge(UP, buff=0.3))
        eq = VGroup(M(r"\min_\Pi \tfrac12\|\Pi-\Pi_0\|_F^2\quad\text{s.t.}\quad A_j\pi_{(j,d)} = b_d,\quad \Pi^TF_2 = F_1",
                      36),
                    T("column multipliers eliminated → Schur complement on the row multipliers", 24, MUTED)
                    ).arrange(DOWN, buff=0.35).to_edge(DOWN, buff=0.6)
        self.play(Write(eq[0]), run_time=2.5)
        self.play(FadeIn(eq[1]))
        self.hold()
        self.clear()

        self.say("e")
        h = self.header("Flat face: constant-stress patch test")
        img = ImageMobject(str(IMG / "const_flat.png")).scale_to_fit_width(12).shift(DOWN * 0.3)
        self.play(FadeIn(img))
        box = SurroundingRectangle(img, buff=0).stretch(1 / 3.2, 0).align_to(img, RIGHT).shift(LEFT * 0.75)
        box.set_color(GOOD)
        lab = T("affine + static: 2e-10 %", 30, GOOD).to_edge(DOWN, buff=0.3)
        self.play(Create(box), FadeIn(lab))
        self.hold()
        self.clear()

        self.say("f")
        h = self.header("Curved face: two facetings, one volume")
        r = 5.0
        c = np.array([0, -4.0, 0])
        pt = lambda t: c + r * np.array([np.sin(t), np.cos(t), 0])
        exact = ParametricFunction(pt, t_range=[-0.9, 0.9], color=GREY_B, stroke_width=2)
        t1, t2 = np.linspace(-0.9, 0.9, 4), np.linspace(-0.9, 0.9, 9)
        f1 = VMobject(color=MASTER, stroke_width=5).set_points_as_corners([pt(t) for t in t1])
        f2 = VMobject(color=SLAVE, stroke_width=4).set_points_as_corners([pt(t) for t in t2])
        self.play(Create(exact))
        self.play(Create(f1), Create(f2))
        region = Polygon(*[pt(t) for t in t2], *[pt(t) for t in t1[::-1]], stroke_width=0,
                         fill_color=ACC, fill_opacity=0.55)
        self.play(FadeIn(region))
        eq = M(r"W_1 - W_2 = \sigma : G\;\mathrm{vol}(\Gamma_1^h,\Gamma_2^h)", 44).to_edge(DOWN, buff=1.3)
        self.play(Write(eq))
        ok = T("rotation: σ : G = 0", 26, GOOD); ko = T("constant strain: σ : G ≠ 0", 26, ACC)
        VGroup(ok, ko).arrange(RIGHT, buff=1.5).to_edge(DOWN, buff=0.4)
        self.play(FadeIn(ok))
        self.play(FadeIn(ko))
        self.hold()

        self.say("g")
        self.play(FadeOut(VGroup(exact, f1, f2, region, eq, ok, ko)))
        img = ImageMobject(str(IMG / "const_curved.png")).scale_to_fit_width(12).shift(DOWN * 0.3)
        self.play(FadeIn(img))
        lab = VGroup(T("rigid rows: always hold", 26, GOOD),
                     T("affine + static (own): 29 %   →   on the common refinement: 0.38 %", 26, ACC)
                     ).arrange(DOWN).to_edge(DOWN, buff=0.2)
        self.play(FadeIn(lab, lag_ratio=0.5))
        self.hold()
        self.clear()

        self.say("h")
        h = self.header("Local patterns keep the MPC set sparse")
        hh = 0.5
        nodes = ([np.array([-1.0, 2.4 - k * hh, 0]) for k in range(9)] +
                 [np.array([-1.0 + k * hh, -1.6, 0]) for k in range(1, 5)] +
                 [np.array([1.0, -1.6 + k * hh, 0]) for k in range(1, 9)])
        prof = VMobject(color=MASTER, stroke_width=5).set_points_as_corners(nodes)
        dots = VGroup(*[Dot(p, color=MASTER, radius=0.07) for p in nodes])
        y = np.array([-0.78, 0.9, 0])
        sd = Dot(y, color=SLAVE, radius=0.12)
        self.play(Create(prof), FadeIn(dots), FadeIn(sd))
        circ = Circle(1.85, color=INK, stroke_width=2).move_to(y)
        inside = [i for i, p in enumerate(nodes) if np.linalg.norm(p - y) <= 1.85]
        self.play(Create(circ), *[dots[i].animate.set_color(SLAVE) for i in inside])
        bad = [i for i in inside if nodes[i][0] > 0.5]
        cr = VGroup(*[Cross(dots[i], stroke_color=ACC, stroke_width=5, scale_factor=2.2) for i in bad])
        lab = T("detour test: along the surface > 1.5 × straight distance → dropped", 24, ACC).to_edge(DOWN, 0.35)
        self.play(FadeIn(cr), FadeIn(lab))
        self.hold()
        self.clear()


# =========================================================================== 7 (3D)
S3 = 0.2           # scene units per mm
R_CAP = 25.0       # interface radius [mm]
EXAG = 2.5         # vertical exaggeration of the cap, for display
GAP = 0.08         # spacing between layers in the exploded view


def z_iface(x, y):
    """Spherical cap of the benchmark (R = 25 mm), in scene units, exaggerated. Every node layer follows it."""
    xm, ym = x / S3, y / S3
    return -EXAG * S3 * (R_CAP - np.sqrt(R_CAP ** 2 - xm ** 2 - ym ** 2))


def node_surface_lines(n, z0, color, width=1.2):
    """Element edges of one node layer (the cap translated to z0): one VMobject with 2(n+1) polylines."""
    xs = np.linspace(-1, 1, n + 1)
    v = VMobject(color=color, stroke_width=width)
    for a in xs:
        v.start_new_path(np.array([a, -1, z0 + z_iface(a, -1)]))
        v.add_points_as_corners(np.array([[a, b, z0 + z_iface(a, b)] for b in xs[1:]]))
        v.start_new_path(np.array([-1, a, z0 + z_iface(-1, a)]))
        v.add_points_as_corners(np.array([[b, a, z0 + z_iface(b, a)] for b in xs[1:]]))
    return v


def node_surface_fill(n, z0, color, op):
    xs = np.linspace(-1, 1, 4 * n + 1)
    per = ([[x, -1] for x in xs] + [[1, y] for y in xs[1:]] + [[x, 1] for x in xs[::-1][1:]] +
           [[-1, y] for y in xs[::-1][1:-1]])
    poly = Polygon(*[[x, y, z0 + z_iface(x, y)] for x, y in per], stroke_width=0, fill_color=color, fill_opacity=op)
    poly.base_op = op
    return poly


def brick_layer(n, zb, h, color, op=0.55):
    """One layer of n x n hexahedra between the node layers zb and zb + h: bottom surface, front and right sides."""
    xs = np.linspace(-1, 1, n + 1)
    g = VGroup(node_surface_fill(n, zb, color, op), node_surface_lines(n, zb, INK, 0.8))
    for side in ("front", "right"):
        if side == "front":
            bot = [[x, -1, zb + z_iface(x, -1)] for x in xs]
        else:
            bot = [[1, y, zb + z_iface(1, y)] for y in xs]
        bot = np.array(bot, dtype=float)
        top = bot + np.array([0, 0, h])
        side_poly = Polygon(*bot, *top[::-1], stroke_width=0, fill_color=color, fill_opacity=min(1, op + 0.3))
        side_poly.base_op = min(1, op + 0.3)
        g.add(side_poly)
        v = VMobject(color=INK, stroke_width=0.8)
        for p, q in zip(bot, top):
            v.start_new_path(p); v.add_line_to(q)
        v.start_new_path(top[0]); v.add_points_as_corners(top[1:])
        g.add(v)
    return g


def hex_edges(x0, x1, y0, y1, zb, h, color):
    c = [[x, y, zb + z_iface(x, y) + dz] for dz in (0, h) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return VGroup(*[Line(c[a], c[b], color=color, stroke_width=5) for a, b in e]), \
        VGroup(*[Dot3D(p, radius=0.03, color=color) for p in c])


def ghost(blk, f, shift=ORIGIN):
    """Animate a block of brick layers to a fraction f of its normal opacity."""
    blk.generate_target()
    for m in blk.target.family_members_with_points():
        if isinstance(m, Polygon):
            m.set_fill(opacity=getattr(m, "base_op", 0.55) * f)
        else:
            m.set_stroke(opacity=f)
    blk.target.shift(shift)
    return MoveToTarget(blk)


def iface_grid(n, color, width):
    return node_surface_lines(n, 0.0, color, width)


class C07_UseCase(Narrated, ThreeDScene):
    CH = "C07_UseCase"

    def flat(self, *mobs):
        self.add_fixed_in_frame_mobjects(*mobs)
        return mobs

    def construct(self):
        card = VGroup(T("Chapter 7", 28, MUTED), T(CHAPTER_TITLES[6], 54, INK, weight=BOLD)).arrange(DOWN, buff=0.3)
        self.add_fixed_in_frame_mobjects(card)
        self.play(FadeIn(card), run_time=0.8); self.wait(1.4); self.play(FadeOut(card), run_time=0.6)
        self.remove(card)

        self.set_camera_orientation(phi=70 * DEGREES, theta=-55 * DEGREES, zoom=0.62, frame_center=[0, 0, 0.0])
        hm, hs = 0.2, 0.2                                   # 1 mm layers: master 20 mm, slave 10 mm
        master = [brick_layer(5, -4.0 + k * hm, hm, MASTER) for k in range(20)]
        slave = [brick_layer(10, k * hs, hs, SLAVE) for k in range(10)]
        top_m = node_surface_lines(5, 0.0, INK, 0.8)
        top_s = VGroup(node_surface_fill(10, 2.0, SLAVE, 0.55), node_surface_lines(10, 2.0, INK, 0.8))
        # exploded positions
        for k, L in enumerate(master):
            L.shift(OUT * GAP * k)
        top_m.shift(OUT * GAP * 20)
        for k, L in enumerate(slave):
            L.shift(OUT * (GAP * (21 + k) + 0.3))
        top_s.shift(OUT * (GAP * 31 + 0.3))
        self.say("a")
        h = fit(T("Benchmark of the 2018 paper: two blocks of hex8 bricks glued on one face", 28))
        self.flat(h); h.to_edge(UP, buff=0.3)
        self.play(FadeIn(h))
        self.play(LaggedStart(*[FadeIn(L, shift=IN * 0.4) for L in master], lag_ratio=0.35), run_time=5)
        self.add(top_m)
        self.play(LaggedStart(*[FadeIn(L, shift=IN * 0.4) for L in slave], lag_ratio=0.35), FadeIn(top_s),
                  run_time=4)
        k = 10
        edges, nodes = hex_edges(0.6, 1.0, -1.0, -0.6, -4.0 + k * hm, hm, ACC)
        VGroup(edges, nodes).shift(OUT * GAP * k)
        bl = T("one hex8 brick: 8 nodes", 26, ACC)
        self.flat(bl); bl.to_corner(DR, buff=0.5)
        self.play(Create(edges), FadeIn(nodes), FadeIn(bl))
        c = np.array([0.8, -0.8, -4.0 + k * hm + GAP * k])
        self.move_camera(zoom=2.2, frame_center=c, run_time=2)
        self.wait(1.5)
        self.move_camera(zoom=0.62, frame_center=[0, 0, 0.0], run_time=2)
        self.hold()

        self.say("b")
        info = VGroup(T("master (lower): 5 × 5 × 20 bricks", 26, MASTER), T("slave (upper): 10 × 10 × 10 bricks", 26, SLAVE),
                      T("section 10 × 10 mm, steel, E = 210 GPa, ν = 0.3", 24, INK)).arrange(DOWN, aligned_edge=LEFT)
        info.to_corner(DL, buff=0.4)
        self.flat(info)
        self.play(FadeIn(info, lag_ratio=0.4), FadeOut(bl), run_time=2)
        self.wait(2)
        anims = [L.animate.shift(IN * GAP * k) for k, L in enumerate(master)]
        anims += [top_m.animate.shift(IN * GAP * 20), edges.animate.shift(IN * GAP * 10),
                  nodes.animate.shift(IN * GAP * 10)]
        anims += [L.animate.shift(IN * (GAP * (21 + k) + 0.3)) for k, L in enumerate(slave)]
        anims += [top_s.animate.shift(IN * (GAP * 31 + 0.3))]
        self.play(*anims, run_time=4)
        self.play(FadeOut(edges), FadeOut(nodes))
        self.move_camera(zoom=0.75, frame_center=[0, 0, -0.9], run_time=1.5)
        self.hold()

        self.say("c")
        self.play(FadeOut(info))
        sblk = VGroup(*slave, top_s); mblk = VGroup(*master, top_m)
        self.play(sblk.animate.shift(OUT * 1.6), run_time=2)
        gs = iface_grid(10, SLAVE, 3).shift(OUT * 0.25)
        gm = iface_grid(5, MASTER, 5)
        self.move_camera(phi=50 * DEGREES, theta=-35 * DEGREES, zoom=1.6, frame_center=[0, 0, 0.3], run_time=2,
                         added_anims=[ghost(sblk, 0.06), ghost(mblk, 0.06)])
        self.play(Create(gm), Create(gs), run_time=2)
        lab = VGroup(T("spherical cap, R = 25 or 100 mm, or flat (curvature shown ×2.5)", 26),
                     T("two facetings of one surface: gaps and overlaps", 26, ACC)).arrange(DOWN)
        self.flat(lab); fit(lab).to_edge(DOWN, 0.35)
        self.play(FadeIn(lab))
        self.play(gs.animate.shift(IN * 0.25), run_time=2)
        self.hold()

        self.say("d")
        self.play(FadeOut(lab), FadeOut(gs), FadeOut(gm))
        self.move_camera(phi=72 * DEGREES, theta=-60 * DEGREES, zoom=0.75, frame_center=[0, 0, -0.9], run_time=2.5,
                         added_anims=[ghost(sblk, 1.0, IN * 1.6), ghost(mblk, 1.0)])
        zb = -4.0 + z_iface(1, 1) - 0.05
        plate = Polygon([-1.5, -1.5, zb], [1.5, -1.5, zb], [1.5, 1.5, zb], [-1.5, 1.5, zb], stroke_color=GOOD,
                        stroke_width=3, fill_color=GOOD, fill_opacity=0.35)
        hatch = VGroup(*[Line([a, -1.5, zb], [a - 0.4, -1.5, zb - 0.4], color=GOOD, stroke_width=3)
                         for a in np.linspace(-1.3, 1.5, 8)])
        cl = T("bottom face clamped: u = 0", 28, GOOD)
        self.flat(cl); cl.to_corner(DL, buff=0.5)
        self.play(FadeIn(plate), Create(hatch), FadeIn(cl))
        self.wait(1.5)
        pts = [[x, y, 2.0 + z_iface(x, y) + 0.02] for x in np.linspace(-0.7, 0.7, 3) for y in np.linspace(-0.7, 0.7, 3)]
        axial = VGroup(*[Arrow3D(p, np.array(p) + OUT * 0.7, color=ACC, thickness=0.012) for p in pts])
        bend = VGroup(*[Arrow3D(p, np.array(p) + (OUT + RIGHT) * 0.5, color=ACC, thickness=0.012) for p in pts])
        tl = T("top face: uniform traction 30.25 MPa along z (pure traction)", 26, ACC)
        tl2 = T("…or along z and x (bending-traction)", 26, ACC)
        self.flat(tl, tl2); VGroup(tl, tl2).arrange(DOWN, aligned_edge=RIGHT).to_corner(UR, buff=0.4).shift(DOWN * 0.6)
        self.play(FadeIn(axial), FadeIn(tl))
        self.wait(2)
        self.play(ReplacementTransform(axial, bend), FadeIn(tl2))
        self.hold()

        self.say("e")
        self.play(FadeOut(tl), FadeOut(tl2), FadeOut(cl))
        bot = -4.25

        def bendf(p):
            s = max(p[2] - bot, 0) / 6.25
            return np.array([p[0] + 0.9 * s * s * (3 - s) / 2, p[1], p[2]])

        dl = T("deformed shape, illustrative (bending-traction)", 24, MUTED)
        self.flat(dl); dl.to_corner(DL, buff=0.4)
        self.play(ApplyPointwiseFunction(bendf, VGroup(sblk, mblk, bend)), FadeIn(dl), run_time=3)
        ref = VGroup(T("reference: conforming mesh of the same size (tie exact)", 26, GOOD),
                     T("patch tests: statically determinate supports, exact solution known", 24, MUTED)
                     ).arrange(DOWN)
        self.flat(ref); fit(ref).to_edge(DOWN, buff=0.3)
        self.play(FadeOut(h), FadeOut(dl), FadeIn(ref))
        self.begin_ambient_camera_rotation(rate=0.05)
        self.hold()
        self.stop_ambient_camera_rotation()


class C07b_UseCaseFields(Chapter):
    CH = "C07_UseCase"

    def show(self, file, key, notes):
        self.say(key)
        img = ImageMobject(str(IMG / file)).scale_to_fit_height(6.6).to_edge(LEFT, buff=0.3).shift(DOWN * 0.2)
        self.play(FadeIn(img))
        return img

    def construct(self):
        self.say("f")
        h = fit(T("Von Mises stress · R = 25 mm · bending · coarse master · deformation ×20", 26)).to_edge(UP, 0.2)
        img = ImageMobject(str(IMG / "stress_3d.png")).scale_to_fit_width(12.6).shift(DOWN * 0.35)
        self.play(FadeIn(h), FadeIn(img))
        W, Hh = img.width, img.height
        top = Rectangle(width=W * 0.98, height=Hh * 0.46, color=BAD).move_to(img.get_top() + DOWN * Hh * 0.25)
        bot = Rectangle(width=W * 0.75, height=Hh * 0.46, color=GOOD).move_to(
            img.get_bottom() + UP * Hh * 0.25 + RIGHT * W * 0.12)
        self.play(Create(top))
        self.wait(2)
        self.play(ReplacementTransform(top, bot))
        self.hold()

        self.say("g")
        self.play(FadeOut(bot))
        self.play(img.animate.scale(1.9).shift(DOWN * 1.9 + LEFT * 1.0), run_time=2.5)
        self.wait(3)
        self.play(img.animate.shift(UP * 4.4), run_time=2.5)
        self.hold()
        self.clear()

        self.say("h")
        h = T("|σvm − σvm,ref| [MPa], upper block seen from the interface", 26).to_edge(UP, 0.2)
        img = ImageMobject(str(IMG / "stress_error_3d.png")).scale_to_fit_width(12.6).shift(DOWN * 0.35)
        self.play(FadeIn(h), FadeIn(img))
        n = VGroup(T("uncorrected: up to 70 MPa", 28, BAD), T("corrected: below 10 MPa", 28, GOOD),
                   T("(peak stress ≈ 450 MPa)", 24, MUTED)).arrange(RIGHT, buff=0.6)
        fit(n).to_edge(DOWN, 0.15)
        self.play(FadeIn(n, lag_ratio=0.5), run_time=2)
        self.hold()
        self.clear()

        self.say("i")
        h = T("Displacement magnitude, same case", 26).to_edge(UP, 0.2)
        img = ImageMobject(str(IMG / "displacement_3d.png")).scale_to_fit_width(12.6).shift(DOWN * 0.35)
        self.play(FadeIn(h), FadeIn(img))
        n = fit(T("max displacement error: WACA 4.7 → 0.35 %, RL-RBF 0.57 → 0.35 %, mortar 0.62 → 0.35 %", 24)
                ).to_edge(DOWN, 0.15)
        self.play(FadeIn(n))
        self.wait(3)
        m = fit(T("displacements hide the tie error — stresses at the joint reveal it", 30, SLAVE)).move_to(n)
        self.play(ReplacementTransform(n, m))
        self.hold()
        self.clear()


# =========================================================================== 8
def bars(data, unit_w=0.06, maxv=100):
    """Horizontal bars: list of (label, value, color); returns a VGroup."""
    g = VGroup()
    for lab, v, c in data:
        w = max(min(v, maxv) * unit_w, 0.04)
        r = Rectangle(width=w, height=0.38, fill_color=c, fill_opacity=0.9, stroke_width=0)
        l = T(lab, 22).next_to(r, LEFT, buff=0.25)
        val = T(f"{v:g} %", 22, c).next_to(r, RIGHT, buff=0.15)
        g.add(VGroup(l, r, val))
    for row in g:
        row[1].align_to(np.array([-2.0, 0, 0]), LEFT)
        row[0].next_to(row[1], LEFT, buff=0.25)
        row[2].next_to(row[1], RIGHT, buff=0.15)
    g.arrange(DOWN, buff=0.18)
    for row in g:
        row[1].align_to(np.array([-2.0, 0, 0]), LEFT); row[0].next_to(row[1], LEFT, buff=0.25)
        row[2].next_to(row[1], RIGHT, buff=0.15)
    return g


class C08_Errors(Chapter):
    CH = "C08_Errors"

    def construct(self):
        self.chapter_card(8)
        self.say("a")
        h = self.header("Three error measures, against a conforming mesh")
        ref = T("reference: the same mesh size, conforming interface (tie exact)", 26, MUTED)
        self.play(FadeIn(ref))
        self.hold()
        self.play(FadeOut(ref))

        self.say("b")
        e1 = VGroup(T("compliance", 30, MASTER, weight=BOLD),
                    M(r"e_C = \frac{|f\cdot u - f\cdot u_{\text{ref}}|}{f\cdot u_{\text{ref}}}", 44),
                    T("global stiffness, one number", 24, MUTED)).arrange(DOWN, buff=0.25)
        fit(e1, 4.1).move_to([-4.5, 0, 0])
        self.play(FadeIn(e1, lag_ratio=0.3), run_time=2)
        self.hold()

        self.say("c")
        e2 = VGroup(T("energy norm", 30, GOOD, weight=BOLD),
                    M(r"e_E = \sqrt{\frac{(u-u_{\text{ref}})^T K (u-u_{\text{ref}})}{u_{\text{ref}}^T K\, u_{\text{ref}}}}",
                      40),
                    T("natural norm of elasticity (≈ H¹)", 24, MUTED)).arrange(DOWN, buff=0.25)
        fit(e2, 4.1).move_to([0, 0, 0])
        self.play(FadeIn(e2, lag_ratio=0.3), run_time=2)
        self.hold()

        self.say("d")
        e3 = VGroup(T("local stress", 30, ACC, weight=BOLD),
                    M(r"e_S = \frac{\max |\sigma_{vm} - \sigma_{vm,\text{ref}}|}{\max \sigma_{vm,\text{ref}}}", 40),
                    T("first element layer above Γ", 24, MUTED)).arrange(DOWN, buff=0.25)
        fit(e3, 4.1).move_to([4.5, 0, 0])
        self.play(FadeIn(e3, lag_ratio=0.3), run_time=2)
        self.hold()
        self.clear()

        self.say("e")
        ax = Axes(x_range=[0, 4, 1], y_range=[0, 1.2, 0.5], x_length=9, y_length=4.2,
                  axis_config={"color": MUTED, "include_ticks": False}).shift(DOWN * 0.5)
        xl = T("distance from the interface", 22, MUTED).next_to(ax, DOWN, buff=0.15)
        yl = T("stress error", 22, MUTED).next_to(ax, LEFT, buff=0.1).rotate(PI / 2)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl))
        hval = ValueTracker(1.0)
        spike = always_redraw(lambda: ax.plot(lambda x: 1.0 * np.exp(-x / (0.35 * hval.get_value())),
                                              x_range=[0, 4], color=ACC, stroke_width=5))
        area = always_redraw(lambda: ax.get_area(ax.plot(lambda x: np.exp(-x / (0.35 * hval.get_value())),
                                                         x_range=[0, 4]), x_range=[0, 4], color=GOOD, opacity=0.35))
        lab = always_redraw(lambda: VGroup(T(f"h = {hval.get_value():.2f}", 26),
                                           T("max: unchanged", 26, ACC),
                                           T(f"energy ∝ {0.35 * hval.get_value():.2f}", 26, GOOD)
                                           ).arrange(DOWN, aligned_edge=LEFT).to_corner(UR, buff=0.5))
        self.play(Create(spike), FadeIn(area), FadeIn(lab))
        self.play(hval.animate.set_value(0.5), run_time=3)
        self.play(hval.animate.set_value(0.25), run_time=3)
        self.hold()
        self.clear()

        self.say("f")
        h = self.header("Patch test, constant stress, flat face (n = 5): max σ error")
        b = bars([("WACA, none", 8.97, BAD), ("WACA, affine + static", 2e-10, GOOD),
                  ("RL-RBF, none", 15.3, BAD), ("RL-RBF, affine + static", 2e-10, GOOD),
                  ("Mortar, none", 2e-10, GOOD)], unit_w=0.35, maxv=20).shift(DOWN * 0.3)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.3) for r in b], lag_ratio=0.5), run_time=4)
        self.hold()
        self.clear()

        self.say("g")
        h = self.header("Patch test, bending, flat face (n = 5): max von Mises error")
        b = bars([("WACA, none", 20.1, BAD), ("WACA, rigid", 6.21, SLAVE),
                  ("RL-RBF, none", 22.8, BAD), ("RL-RBF, rigid", 7.83, SLAVE), ("RL-RBF, rigid + bending", 3.76, GOOD),
                  ("Mortar", 1.08, GOOD)], unit_w=0.3, maxv=25).shift(DOWN * 0.3)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.3) for r in b], lag_ratio=0.5), run_time=4)
        img = ImageMobject(str(IMG / "bend.png")).scale_to_fit_width(5).to_corner(DR, buff=0.2)
        self.hold()
        self.clear()

        self.say("h")
        h = self.header("Medians over mesh sizes and master choice (configuration 1)")
        st = [("95 → 8.6 %", "WACA, rigid", ACC), ("79 → 4.9 %", "RL-RBF, rigid + bending", MASTER),
              ("1.6 → 1.4 %", "Mortar", GOOD)]
        cards = VGroup(*[VGroup(T(v, 52, c, weight=BOLD), T(l, 26)).arrange(DOWN, buff=0.3) for v, l, c in st]
                       ).arrange(RIGHT, buff=0.7)
        fit(cards, 12.4)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.3) for c in cards], lag_ratio=0.6), run_time=4)
        mom = T("moment error: 1e-12 % in every case", 32, GOOD).shift(DOWN * 2.2)
        self.play(FadeIn(mom))
        self.hold()
        self.clear()


# =========================================================================== 9
def conv_data():
    rows = list(csv.DictReader(open(HERE / "convergence.csv")))
    out = {}
    for r in rows:
        if r["geometry"] != "flat":
            continue
        out.setdefault(r["case"], []).append((float(r["h"]), float(r["e_E"]), float(r["e_S"])))
    return out


class C09_Convergence(Chapter):
    CH = "C09_Convergence"

    def loglog(self, ylo, yhi, ylab):
        x0 = np.log10(0.55)
        ax = Axes(x_range=[0, np.log10(2.8) - x0, 0.2], y_range=[0, yhi - ylo, 1], x_length=7.5, y_length=5,
                  axis_config={"color": MUTED, "include_ticks": False}).shift(LEFT * 2.2 + DOWN * 0.4)
        self.map = lambda h, v: ax.c2p(np.log10(h) - x0, np.log10(v) - ylo)
        xt = VGroup(*[T(f"{h:g}", 20, MUTED).next_to(self.map(h, 10.0 ** ylo), DOWN, buff=0.15)
                      for h in (0.625, 0.833, 1.25, 2.5)])
        yt = VGroup(*[T(f"{100 * 10 ** k:g} %", 20, MUTED).next_to(self.map(0.55, 10.0 ** k), LEFT, buff=0.15)
                      for k in range(ylo, yhi + 1)])
        xl = T("element size h [mm]", 22, MUTED).next_to(xt, DOWN, buff=0.15)
        yl = T(ylab, 24, MUTED).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        return ax, VGroup(xt, yt, xl, yl)

    def curve(self, ax, pts, idx, color, name, dashed=False):
        p = [self.map(h, v[idx - 1]) for h, *v in pts]
        line = VMobject(color=color, stroke_width=5).set_points_as_corners(p)
        if dashed:
            line = DashedVMobject(line, num_dashes=25)
        dots = VGroup(*[Dot(q, color=color, radius=0.07) for q in p])
        lab = T(name, 22, color)
        return VGroup(line, dots), lab

    def construct(self):
        self.chapter_card(9)
        D = conv_data()
        self.say("a")
        h = self.header("Both meshes refined together: four levels")
        side = 4.6

        def level(k):
            sq = Square(side, color=INK, stroke_width=2).shift(LEFT * 2.2 + DOWN * 0.4)
            g = VGroup(sq)
            for n, col, w in ((3 * k, MASTER, 5), (4 * k, SLAVE, 2)):
                for i in range(1, n):
                    o = side * i / n
                    g.add(Line(sq.get_corner(DL) + RIGHT * o, sq.get_corner(UL) + RIGHT * o, color=col, stroke_width=w))
                    g.add(Line(sq.get_corner(DL) + UP * o, sq.get_corner(DR) + UP * o, color=col, stroke_width=w))
            lab = VGroup(T(f"level k = {k}", 36, INK, weight=BOLD), T(f"slave (upper): {4 * k} × {4 * k}", 28, SLAVE),
                         T(f"master (lower): {3 * k} × {3 * k}", 28, MASTER),
                         T(f"h = {2.5 / k:.3g} mm", 28, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            lab.next_to(sq, RIGHT, buff=0.8)
            return VGroup(g, lab)

        cur = level(1)
        self.play(FadeIn(cur))
        for k in (2, 3, 4):
            self.wait(1.2)
            nxt = level(k)
            self.play(ReplacementTransform(cur, nxt), run_time=1.5)
            cur = nxt
        self.hold()
        self.clear()

        cases = [("Mortar", GOOD, "Mortar"), ("INTERNODES Lagrange, fine master", MASTER, "INTERNODES Lagrange"),
                 ("WACA + rigid", SLAVE, "WACA + rigid"), ("RL-RBF + rigid", ACC, "RL-RBF + rigid"),
                 ("WACA", BAD, "WACA, no correction")]
        self.say("b")
        h = self.header("Energy norm (flat interface)")
        ax, deco = self.loglog(-4, 0, "e_E")
        self.play(Create(ax), FadeIn(deco))
        legend = VGroup()
        for key, col, name in [cases[0], cases[2], cases[3], cases[4]]:
            c, lab = self.curve(ax, D[key], 1, col, name)
            legend.add(lab)
            legend.arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_edge(RIGHT, buff=0.4)
            self.play(Create(c), FadeIn(lab), run_time=1.6)
        self.hold()
        self.clear()

        self.say("c")
        h = self.header("Max von Mises stress, first layer (flat interface)")
        ax, deco = self.loglog(-2, 1, "e_S")
        self.play(Create(ax), FadeIn(deco))
        legend = VGroup()
        curves = {}
        for key, col, name in cases[:2]:
            c, lab = self.curve(ax, D[key], 2, col, name)
            legend.add(lab); legend.arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_edge(RIGHT, buff=0.4)
            self.play(Create(c), FadeIn(lab), run_time=1.8)
        self.hold()

        self.say("d")
        for key, col, name in cases[2:4]:
            c, lab = self.curve(ax, D[key], 2, col, name)
            legend.add(lab); legend.arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_edge(RIGHT, buff=0.4)
            self.play(Create(c), FadeIn(lab), run_time=1.8)
        plateau = DashedLine(self.map(0.55, 0.2), self.map(2.8, 0.2),
                             color=BAD)
        pl = T("plateau 20–26 %", 24, BAD).next_to(legend, DOWN, buff=0.5)
        self.play(Create(plateau), FadeIn(pl))
        self.hold()
        self.clear()

        self.say("e")
        h = self.header("Why: the columns scatter nodal forces")
        left = VGroup(T("nodal operator (WACA, RBF)", 26, ACC))
        base = Line(LEFT * 2.5, RIGHT * 2.5, color=MASTER, stroke_width=5)
        mdots = VGroup(*[Dot([x, 0, 0], color=MASTER) for x in np.linspace(-2.5, 2.5, 4)])
        f = Arrow([0.4, 1.6, 0], [0.4, 0.1, 0], buff=0, color=SLAVE)
        sc = VGroup(*[Arrow([0.4, 0.1, 0], mdots[i].get_center() + DOWN * 0.05, buff=0, color=ACC,
                            stroke_width=4) for i in (1, 2)])
        g1 = VGroup(left, VGroup(base, mdots, f, sc)).arrange(DOWN, buff=0.4).shift(LEFT * 3.5)
        right = T("mortar, INTERNODES: M⁻¹ integrates the traction", 26, GOOD)
        base2 = Line(LEFT * 2.5, RIGHT * 2.5, color=MASTER, stroke_width=5)
        dens = VGroup(*[Arrow([x, 0.9 + 0.2 * np.cos(x), 0], [x, 0.05, 0], buff=0, color=GOOD, stroke_width=3,
                              max_tip_length_to_length_ratio=0.2) for x in np.linspace(-2.4, 2.4, 13)])
        g2 = VGroup(right, VGroup(base2, dens)).arrange(DOWN, buff=0.4).shift(RIGHT * 3.3)
        right.set_width(min(right.width, 6))
        self.play(FadeIn(g1))
        self.play(FadeIn(g2))
        self.hold()
        self.clear()

        self.say("f")
        h = self.header("The honest conclusion")
        pts = VGroup(T("rigid correction: resultant and moment exact, for every operator", 28, GOOD),
                     T("cheap operators: ~10× better at a fixed mesh", 28, SLAVE),
                     T("stresses at the joint: use mortar", 28, MASTER),
                     T("+ rigid correction on curved faces", 28, MASTER)).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        self.play(LaggedStart(*[FadeIn(p, shift=RIGHT * 0.3) for p in pts], lag_ratio=0.8), run_time=6)
        self.hold()
        self.clear()


# =========================================================================== 10
class C10_Nastran(Chapter):
    CH = "C10_Nastran"

    def construct(self):
        self.chapter_card(10)
        self.say("a")
        h = self.header("Into the solvers, with the cards they already know")
        logos = VGroup(T("MSC Nastran", 40, MASTER, weight=BOLD), T("OptiStruct", 40, ACC, weight=BOLD)
                       ).arrange(RIGHT, buff=2)
        self.play(FadeIn(logos, lag_ratio=0.5))
        self.hold()
        self.clear()

        self.say("b")
        deck = VGroup(*[T(s, 24, INK, font="Courier New") for s in
                        ["BCTABLE   1", "BCONECT   1   1   2", "BSURF     1   101 102 ...", "TIE       1   32  31",
                         "SURF      32  ...  SET 23 GRID ..."]]).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        box = SurroundingRectangle(deck, color=ACC, buff=0.3)
        VGroup(deck, box).shift(LEFT * 3)
        arr = Arrow(box.get_right(), box.get_right() + RIGHT * 1.6, color=INK)
        out = VGroup(T("grids of each side", 26, MASTER), T("faces of each side", 26, SLAVE)).arrange(
            DOWN, aligned_edge=LEFT).next_to(arr, RIGHT)
        self.play(FadeIn(deck), Create(box))
        self.play(GrowArrow(arr), FadeIn(out))
        self.hold()
        self.clear()

        self.say("c")
        steps = VGroup(*[VGroup(RoundedRectangle(corner_radius=0.15, width=2.6, height=1.1, color=c, fill_opacity=0.15),
                                T(t, 22)).arrange(ORIGIN) for t, c in
                         [("build Π\n(strategy)", MASTER), ("correct\n(rigid)", GOOD), ("write MPC*\nrows", SLAVE),
                          ("MPC = SID\ncontact commented", ACC)]]).arrange(RIGHT, buff=0.5).move_to(UP * 1.6)
        fit(steps, 12.4)
        for s in steps:
            s[1].move_to(s[0])
        arrows = VGroup(*[Arrow(steps[i].get_right(), steps[i + 1].get_left(), buff=0.05, color=INK)
                          for i in range(3)])
        self.play(LaggedStart(*[FadeIn(s) for s in steps], lag_ratio=0.5), Create(arrows), run_time=3)
        card = VGroup(*[T(s, 22, INK, font="Courier New") for s in
                        ["$ ncmproj: strategy = mortar, correction = rigid",
                         "MPC*    1001    1002    1    1.0",
                         "*       12      1       -0.80",
                         "*       13      1       -0.20",
                         "$BCONECT   1   1   2"]]).arrange(DOWN, aligned_edge=LEFT, buff=0.12).shift(DOWN * 1.4)
        card[0].set_color(MUTED); card[4].set_color(MUTED)
        self.play(FadeIn(card, lag_ratio=0.3), run_time=2.5)
        self.hold()
        self.clear()

        self.say("d")
        h = self.header("Audit from the deck alone: examples/audit_mpc.py")
        chk = VGroup(M(r"\textstyle\sum_k w_k = 1", 44), M(r"\textstyle\sum_k w_k\,(x_k-y)\times e = 0", 44)
                     ).arrange(DOWN, buff=0.4).shift(UP * 0.5)
        self.play(Write(chk), run_time=2)
        res = VGroup(T("WACA, no correction: moment 5.2e-1", 28, BAD),
                     T("WACA + rigid: moment 5.2e-10", 28, GOOD)).arrange(DOWN, aligned_edge=LEFT).shift(DOWN * 1.8)
        self.play(FadeIn(res, lag_ratio=0.6), run_time=2)
        self.hold()
        self.clear()

        self.say("e")
        h = self.header("Solved with nastran_sv (open, reads Nastran bulk data)")
        hdr = VGroup(T("mesh", 24, MUTED), T("native glued contact", 24, MUTED), T("ncmproj projection MPC", 24, MUTED))
        rows = [("2×2×2 / 3×3×2", "−4.52 %", "−4.52 %"), ("4×4×4 / 6×6×4", "−1.15 %", "−1.15 %"),
                ("6×6×6 / 9×9×6", "−0.56 %", "−0.56 %")]
        tab = VGroup(hdr, *[VGroup(T(a, 26), T(b, 26, MASTER), T(c, 26, GOOD)) for a, b, c in rows])
        for r in tab:
            for i, x in enumerate(r):
                x.move_to([-4.4 + 4.4 * i, 0.9 - 0.7 * tab.submobjects.index(r), 0])
        cap_ = T("tip displacement error vs a conforming mesh", 22, MUTED).next_to(tab, UP, buff=0.3)
        self.play(FadeIn(cap_), FadeIn(tab[0]))
        self.play(LaggedStart(*[FadeIn(r) for r in tab[1:]], lag_ratio=0.6), run_time=3)
        nxt = T("next step: the same decks in MSC Nastran and OptiStruct", 28, SLAVE).to_edge(DOWN, buff=0.5)
        self.wait(3)
        self.play(FadeIn(nxt))
        self.hold()
        self.clear()

        self.say("f")
        pts = VGroup(T("one operator Π, read by rows and by columns", 30),
                     T("closed-form correction: exact resultant and moment", 30, GOOD),
                     T("mortar for local stresses", 30, MASTER),
                     T("explicit, auditable MPC equations in your solver", 30, SLAVE)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        self.play(LaggedStart(*[FadeIn(p, shift=RIGHT * 0.3) for p in pts], lag_ratio=0.8), run_time=6)
        self.hold()
        self.clear()

        self.say("g")
        end = VGroup(T("pip install ncmproj", 44, INK, font="Courier New"),
                     T("github.com/SimoneConiglio/ncmproj · BSD-3-Clause", 28, MUTED),
                     T("Thank you", 40, ACC, weight=BOLD)).arrange(DOWN, buff=0.5)
        self.play(FadeIn(end, lag_ratio=0.4), run_time=2)
        self.hold()
        self.wait(1.5)
