"""Explainer video: WACA and a priori moment correction for non-matching meshes.

Render (after ``python tts.py``):
    manim -qh explainer.py Explainer
"""
import json
import pathlib

import numpy as np
from manim import *

HERE = pathlib.Path(__file__).parent
AUDIO = HERE / "audio"
DUR = json.load(open(AUDIO / "durations.json"))

MASTER = BLUE_C
SLAVE = YELLOW
ACCENT = TEAL_C
BAD = RED_C
GOOD = GREEN_C


def cap(x, k=0.06):
    """Spherical-cap-like profile translated along y (as in the paper meshes)."""
    return -k * x ** 2


def layered_block(x0, x1, y0, h, nx, ny, color):
    """2D block whose horizontal lines are the same curve translated in y."""
    g = VGroup()
    for j in range(ny + 1):
        y = y0 + h * j / ny
        g.add(FunctionGraph(lambda x, y=y: y + cap(x), x_range=[x0, x1], color=color, stroke_width=2))
    for i in range(nx + 1):
        x = x0 + (x1 - x0) * i / nx
        g.add(Line([x, y0 + cap(x), 0], [x, y0 + h + cap(x), 0], color=color, stroke_width=2))
    return g


def iface_nodes(x0, x1, n, y0, color, r=0.07):
    xs = np.linspace(x0, x1, n)
    return VGroup(*[Dot([x, y0 + cap(x), 0], radius=r, color=color) for x in xs])


class Explainer(Scene):
    def beat(self, key, *anims, run_time=None, lag=0.0):
        """Play narration ``key`` and the animations, padded to the audio length."""
        d = DUR[key]
        self.add_sound(str(AUDIO / f"{key}.wav"))
        used = 0.0
        if lag:
            self.wait(lag); used += lag
        if anims:
            rt = run_time if run_time is not None else min(2.0, 0.6 * d)
            self.play(*anims, run_time=rt)
            used += rt
        self.wait(max(d - used, 0) + 0.35)

    def clear_all(self, rt=0.8):
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=rt)

    def construct(self):
        self.camera.background_color = "#0f1115"
        self.intro()
        self.master_slave()
        self.review()
        self.waca()
        self.moments()
        self.results()
        self.outro()

    # ------------------------------------------------------------------
    def intro(self):
        title = Text("Gluing meshes that don't match", font_size=50, weight=BOLD)
        sub = Text("Weighted Average Continuity  &  Moment Correction", font_size=30, color=ACCENT)
        sub.next_to(title, DOWN)
        self.add_sound(str(AUDIO / "intro1.wav"))
        self.play(Write(title), run_time=1.5)
        self.play(FadeIn(sub, shift=UP * 0.2))
        top = layered_block(-3, 3, 0.25, 2.2, 4, 3, MASTER).shift(UP * 0.6)
        bot = layered_block(-3, 3, -2.2, 2.2, 9, 4, SLAVE).shift(DOWN * 0.6)
        self.wait(max(DUR["intro1"] - 2.5 - 2.0, 0))
        self.play(FadeOut(title), FadeOut(sub), Create(top), Create(bot), run_time=2)
        self.wait(0.3)
        l1 = Text("Ω₁", color=MASTER, font_size=36).move_to([3.7, 1.8, 0])
        l2 = Text("Ω₂", color=SLAVE, font_size=36).move_to([3.7, -1.8, 0])
        self.beat("intro2", top.animate.shift(DOWN * 0.6), bot.animate.shift(UP * 0.6),
                  FadeIn(l1), FadeIn(l2), run_time=2.5)
        n1 = iface_nodes(-3, 3, 5, 0.25, MASTER, r=0.1)
        n2 = iface_nodes(-3, 3, 10, 0.25, SLAVE)
        q = Text("?", font_size=90, color=ACCENT).move_to([0, 1.7, 0])
        self.beat("intro3", FadeIn(n1), FadeIn(n2), Write(q), run_time=2)
        self.clear_all()

    # ------------------------------------------------------------------
    def master_slave(self):
        y0 = -0.6
        curve = FunctionGraph(lambda x: y0 + cap(x), x_range=[-4.5, 4.5], color=GREY_B)
        m = iface_nodes(-4.5, 4.5, 4, y0, MASTER, r=0.11)
        s = iface_nodes(-4.5, 4.5, 10, y0 - 0.25, SLAVE)
        lm = Text("master Γ₁ (coarse)", font_size=28, color=MASTER).next_to(curve, UP).shift(LEFT * 3.5 + UP * 0.2)
        ls = Text("slave Γ₂ (fine)", font_size=28, color=SLAVE).next_to(curve, DOWN).shift(RIGHT * 3.5 + DOWN * 0.4)
        self.add_sound(str(AUDIO / "ms1.wav"))
        self.play(Create(curve), FadeIn(m), FadeIn(lm), run_time=1.5)
        self.play(FadeIn(s), FadeIn(ls), run_time=1)
        target = s[4]
        arrows = VGroup(*[Arrow(m[i].get_center(), target.get_center(), buff=0.1, stroke_width=3,
                                color=ACCENT, max_tip_length_to_length_ratio=0.15) for i in (1, 2)])
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.3), run_time=1.5)
        self.wait(max(DUR["ms1"] - 4, 0) + 0.3)
        eq = MathTex(r"\mathbf u_{\Gamma_2}", "=", r"\boldsymbol\Pi_{21}", r"\mathbf u_{\Gamma_1}", font_size=60).to_edge(UP)
        eq[0].set_color(SLAVE); eq[2].set_color(ACCENT); eq[3].set_color(MASTER)
        self.beat("ms2", Write(eq), run_time=1.5)
        eq2 = MathTex(r"\mathbf r_{\Gamma_1}^T\mathbf u_{\Gamma_1}+\mathbf r_{\Gamma_2}^T\mathbf u_{\Gamma_2}=0",
                      r"\;\Rightarrow\;", r"\mathbf r_{\Gamma_1}=-\boldsymbol\Pi_{21}^T\mathbf r_{\Gamma_2}", font_size=42)
        eq2.next_to(eq, DOWN, buff=0.4)
        self.beat("ms3", Write(eq2), run_time=2.5)
        eq3 = MathTex(r"\boldsymbol\Pi_{21}\,\mathbf 1_{\Gamma_1}=\mathbf 1_{\Gamma_2}", font_size=50, color=GOOD)
        eq3.next_to(eq2, DOWN, buff=0.35)
        box = SurroundingRectangle(eq3, color=GOOD, buff=0.15)
        grp = VGroup(curve, m, s, arrows)
        self.beat("ms4", Write(eq3), Create(box),
                  grp.animate.shift(DOWN * 0.8), lm.animate.shift(DOWN * 0.8), ls.animate.shift(DOWN * 0.8), run_time=2)
        self.clear_all()

    # ------------------------------------------------------------------
    def review(self):
        def panel(title, color, x):
            t = Text(title, font_size=30, color=color).move_to([x, 2.8, 0])
            return t
        x_n, x_m, x_i = -4.3, 0, 4.3
        # node to segment: gap between fine master polyline and coarse slave chords
        xs_m = np.linspace(-1.6, 1.6, 9); xs_s = np.linspace(-1.6, 1.6, 3)
        f = lambda x: 0.35 * np.sin(2.2 * x)
        pm = VMobject(color=SLAVE).set_points_as_corners([[x + x_n, f(x), 0] for x in xs_m])
        ps = VMobject(color=MASTER).set_points_as_corners([[x + x_n, f(x), 0] for x in xs_s])
        dots = VGroup(*[Dot([x + x_n, f(x), 0], color=MASTER, radius=0.08) for x in xs_s])
        gap = Text("gaps", font_size=24, color=BAD).move_to([x_n, -0.9, 0])
        t1 = panel("node-to-segment", MASTER, x_n)
        s1 = Text("RBF, ESF\ncheap", font_size=24, line_spacing=0.8).move_to([x_n, -2, 0])
        self.beat("rev1", FadeIn(t1), Create(pm), Create(ps), FadeIn(dots), FadeIn(gap), FadeIn(s1), run_time=2.5)
        # mortar
        t2 = panel("segment-to-segment", ACCENT, x_m)
        integ = MathTex(r"\int_\Gamma \mathbf v\cdot(\mathbf u_{\Gamma_2}-\mathbf u_{\Gamma_1})\,d\Gamma=0", font_size=34).move_to([x_m, 0.6, 0])
        segs = VGroup(*[Line([x_m - 1.5 + 0.6 * i, -0.4, 0], [x_m - 1.1 + 0.6 * i, -0.4, 0], color=MASTER) for i in range(5)],
                      *[Line([x_m - 1.3 + 0.9 * i, -0.55, 0], [x_m - 0.6 + 0.9 * i, -0.55, 0], color=SLAVE) for i in range(3)])
        s2 = Text("WRM, Mortar\naccurate, costly", font_size=24, line_spacing=0.8).move_to([x_m, -2, 0])
        self.beat("rev2", FadeIn(t2), Write(integ), Create(segs), FadeIn(s2), run_time=2.5)
        t3 = panel("Internodes", GREY_A, x_i)
        s3 = Text("simple", font_size=24).move_to([x_i, 0.6, 0])
        x3 = MathTex(r"\textstyle\sum \mathbf r\neq 0", color=BAD, font_size=40).move_to([x_i, -0.3, 0])
        s3b = Text("not conservative", font_size=24, color=BAD).move_to([x_i, -2, 0])
        self.beat("rev3", FadeIn(t3), FadeIn(s3), Write(x3), FadeIn(s3b), run_time=2)
        self.clear_all()

    # ------------------------------------------------------------------
    def waca(self):
        title = Text("Weighted Average Continuity Approach", font_size=40, color=ACCENT).to_edge(UP)
        self.beat("waca1", Write(title), run_time=1.5)
        ax = Axes(x_range=[0, 6, 1], y_range=[0, 1.6, 0.5], x_length=7, y_length=2.6,
                  tips=False, axis_config={"include_ticks": False}).shift(DOWN * 1.4 + LEFT * 2.5)
        u = ax.plot(lambda x: 0.8 + 0.4 * np.sin(1.3 * x), color=WHITE)
        hat = ax.plot(lambda x: max(0, 1 - abs(x - 3)), x_range=[0, 6, 0.01], color=MASTER)
        prod = ax.get_area(ax.plot(lambda x: (0.8 + 0.4 * np.sin(1.3 * x)) * max(0, 1 - abs(x - 3)),
                                   x_range=[2, 4, 0.01]), x_range=[2, 4], color=ACCENT, opacity=0.5)
        lu = MathTex(r"u(x)", font_size=34).next_to(u, UP, buff=0.05).shift(RIGHT * 3)
        lh = MathTex(r"N_i", color=MASTER, font_size=34).next_to(ax.c2p(3, 1), UP, buff=0.1)
        eq = MathTex(r"(\mathbf M\mathbf u)_i", "=", r"\int_\Gamma u\,N_i\,d\Gamma", font_size=40).move_to([3.6, 0.8, 0])
        self.beat("waca2", Create(ax), Create(u), Create(hat), FadeIn(lu), FadeIn(lh), FadeIn(prod), Write(eq), run_time=3)
        eq2 = MathTex(r"\bar u_i", "=", r"\frac{\int_\Gamma u\,N_i\,d\Gamma}{\int_\Gamma N_i\,d\Gamma}", font_size=40).move_to([3.6, -0.6, 0])
        eq2[0].set_color(ACCENT)
        eq3 = MathTex(r"\mathbf M\mathbf u=\mathbf S\,\bar{\mathbf u}", font_size=40).move_to([3.6, -2.1, 0])
        bar_line = DashedLine(ax.c2p(2, 0.8 + 0.4 * np.sin(3.9) + 0.0), ax.c2p(4, 0.8 + 0.4 * np.sin(3.9)), color=ACCENT)
        self.beat("waca3", Write(eq2), Create(bar_line), Write(eq3), run_time=2.5)
        self.play(*[FadeOut(m) for m in [ax, u, hat, prod, lu, lh, eq, eq2, bar_line]], eq3.animate.move_to([0, 1.6, 0]))
        e4 = MathTex(r"\bar{\mathbf u}_{\Gamma_2}", "=", r"\boldsymbol\Pi_{21}", r"\bar{\mathbf u}_{\Gamma_1}", font_size=52).move_to([0, 0.5, 0])
        e4[0].set_color(SLAVE); e4[3].set_color(MASTER); e4[2].set_color(ACCENT)
        self.beat("waca4", Write(e4), run_time=2)
        e5 = MathTex(r"\boldsymbol\Pi^*_{21}", "=", r"\mathbf M_2^{-1}\mathbf S_2", r"\boldsymbol\Pi_{21}",
                     r"\mathbf S_1^{-1}\mathbf M_1", font_size=56).move_to([0, -0.9, 0])
        e5[0].set_color(ACCENT); e5[3].set_color(ACCENT)
        b5 = SurroundingRectangle(e5, color=ACCENT, buff=0.2)
        self.beat("waca5", TransformFromCopy(e4, e5), Create(b5), run_time=2.5)
        e6 = MathTex(r"\mathbf M_1\mathbf 1=\mathbf S_1\mathbf 1\;\Rightarrow\;\boldsymbol\Pi^*_{21}\mathbf 1=\mathbf 1",
                     font_size=44, color=GOOD).move_to([0, -2.4, 0])
        self.beat("waca6", Write(e6), run_time=2)
        self.clear_all()

    # ------------------------------------------------------------------
    def moments(self):
        bar = Line(LEFT * 2.5, RIGHT * 2.5, stroke_width=8, color=GREY_B).shift(UP * 0.8)
        fa = Arrow(bar.get_left() + RIGHT * 0.5 + DOWN * 1.4, bar.get_left() + RIGHT * 0.5, buff=0, color=MASTER, stroke_width=6)
        fb = Arrow(bar.get_right() + LEFT * 0.5 + UP * 1.4, bar.get_right() + LEFT * 0.5, buff=0, color=MASTER, stroke_width=6)
        rot = Arc(radius=1.0, start_angle=-PI / 3, angle=4 * PI / 3, color=BAD, stroke_width=6).add_tip().move_to(bar.get_center())
        sumF = MathTex(r"\textstyle\sum\mathbf F=\mathbf 0", color=GOOD, font_size=44).move_to([-3, -1.6, 0])
        sumM = MathTex(r"\textstyle\sum\mathbf M\neq\mathbf 0", color=BAD, font_size=44).move_to([3, -1.6, 0])
        self.add_sound(str(AUDIO / "mom1.wav"))
        self.play(Create(bar), GrowArrow(fa), GrowArrow(fb), run_time=1.5)
        self.play(Write(sumF), run_time=1)
        self.play(Create(rot), Write(sumM), Rotate(VGroup(bar, fa, fb), angle=-0.25), run_time=2)
        self.wait(max(DUR["mom1"] - 4.5, 0) + 0.3)
        note = Text("coarse meshes + bending  →  stress errors", font_size=30, color=BAD).to_edge(DOWN)
        self.beat("mom2", FadeIn(note, shift=UP * 0.2), run_time=1.5)
        self.clear_all()
        title = Text("A priori moment correction", font_size=40, color=ACCENT).to_edge(UP)
        c = MathTex(r"(\boldsymbol\Pi_{21})_{k_2}", r"\big[\,", r"\mathbf 1_{\Gamma_1}", r"\;\;",
                    r"\mathbf B_{k_2}", r"\,\big]", r"=", r"\big[\,", r"(\mathbf 1_{\Gamma_2})_{k_2}",
                    r"\;\;", r"\mathbf 0", r"\,\big]", font_size=46).shift(UP * 1.7)
        for i in (2, 8):
            c[i].set_color(GOOD)
        for i in (4, 10):
            c[i].set_color(ACCENT)
        top_lab = VGroup(
            MathTex(r"\mathbf A_{k_2}^T", font_size=30).next_to(VGroup(c[1], c[5]), UP, buff=0.15),
            MathTex(r"\mathbf b^T", font_size=30).next_to(VGroup(c[7], c[11]), UP, buff=0.15))
        bf = VGroup(Brace(c[2], DOWN, color=GOOD), Brace(c[8], DOWN, color=GOOD))
        bm = VGroup(Brace(c[4], DOWN, color=ACCENT), Brace(c[10], DOWN, color=ACCENT))
        lf = VGroup(*[Text("force\nrows 1-3", font_size=18, color=GOOD, line_spacing=0.8).next_to(br, DOWN, buff=0.08)
                      for br in bf])
        lm = VGroup(*[Text("moment\nrows 4-6", font_size=18, color=ACCENT, line_spacing=0.8).next_to(br, DOWN, buff=0.08)
                      .shift(DOWN * 0.55) for br in bm])
        tf, tm = VGroup(), VGroup()
        lab = VGroup(top_lab, bf, bm, lf, lm, tf, tm)
        self.beat("mom3", Write(title), Write(c), FadeIn(top_lab), GrowFromCenter(bf), GrowFromCenter(bm),
                  FadeIn(lf), FadeIn(lm), Create(tf), Create(tm), run_time=3)
        # geometric projection picture
        plane = Line(LEFT * 4 + DOWN * 2.4, RIGHT * 1 + DOWN * 0.8, color=GOOD, stroke_width=5)
        plab = Text("rows satisfying the constraints", font_size=22, color=GOOD).next_to(plane, DOWN, buff=0.15).shift(LEFT * 0.3)
        p = Dot([-1.2, -0.75, 0], color=MASTER, radius=0.1)
        d = plane.get_unit_vector()
        a = plane.get_start()
        v = p.get_center() - a
        proj = a + np.dot(v, d) * d
        q = Dot(proj, color=ACCENT, radius=0.1)
        dash = DashedLine(p.get_center(), proj, color=WHITE)
        lp = MathTex(r"(\boldsymbol\Pi_{21})_{k_2}", color=MASTER, font_size=34).next_to(p, LEFT)
        lq = MathTex(r"(\boldsymbol\Pi^{(c)}_{21})_{k_2}", color=ACCENT, font_size=34).next_to(q, RIGHT, buff=0.25)
        self.beat("mom4", Create(plane), FadeIn(plab), FadeIn(p), FadeIn(lp), Create(dash), FadeIn(q), FadeIn(lq), run_time=3)
        e = MathTex(r"(\boldsymbol\Pi^{(c)}_{21})_{k_2}^T=(\boldsymbol\Pi_{21})_{k_2}^T+\mathbf A_{k_2}^T"
                    r"(\mathbf A_{k_2}\mathbf A_{k_2}^T)^{-1}\big(\mathbf b-\mathbf A_{k_2}(\boldsymbol\Pi_{21})_{k_2}^T\big)",
                    font_size=36).to_edge(DOWN, buff=0.5)
        bx = SurroundingRectangle(e, color=ACCENT, buff=0.15)
        A = Matrix([[r"\mathbf 1_{\Gamma_1}^T"], [r"\mathbf B_{k_2}^T"]], element_to_mobject_config={"font_size": 32},
                   v_buff=0.7, bracket_h_buff=0.15)
        bv = Matrix([[r"(\mathbf 1_{\Gamma_2})_{k_2}^T"], [r"\mathbf 0"]], element_to_mobject_config={"font_size": 32},
                    v_buff=0.7, bracket_h_buff=0.15)
        for M_ in (A, bv):
            M_.get_rows()[0].set_color(GOOD); M_.get_rows()[1].set_color(ACCENT)
        lA = MathTex(r"\mathbf A_{k_2}=", font_size=34).next_to(A, LEFT, buff=0.1)
        lb = MathTex(r"\mathbf b=", font_size=34).next_to(bv, LEFT, buff=0.1)
        rows = VGroup(Text("rows 1-3", font_size=18, color=GOOD), Text("rows 4-6", font_size=18, color=ACCENT))
        defs = VGroup(VGroup(lA, A), VGroup(lb, bv)).arrange(RIGHT, buff=0.5)
        defs.scale(0.8).move_to([3.2, -1.1, 0])
        rows[0].next_to(defs, RIGHT, buff=0.15).match_y(A.get_rows()[0])
        rows[1].next_to(defs, RIGHT, buff=0.15).match_y(A.get_rows()[1])
        self.play(FadeOut(lf), FadeOut(lm), FadeOut(plab), run_time=0.4)
        self.beat("mom5", Write(e), Create(bx), FadeIn(defs), FadeIn(rows), run_time=3)
        self.clear_all()

    # ------------------------------------------------------------------
    def results(self):
        top = layered_block(-1.5, 1.5, 0.0, 1.5, 3, 3, MASTER)
        bot = layered_block(-1.5, 1.5, -2.6, 2.6, 6, 10, SLAVE)
        geo = VGroup(top, bot).scale(0.9).to_edge(LEFT, buff=1.2)
        arrows = VGroup(*[Arrow(UP * 0.6, ORIGIN, buff=0, color=WHITE, stroke_width=3).move_to(top.get_top() + RIGHT * x + UP * 0.35)
                          for x in np.linspace(-1.1, 1.1, 5)])
        ground = VGroup(*[Line([x, 0, 0], [x - 0.2, -0.25, 0], color=GREY) for x in np.linspace(-1.3, 1.4, 10)]).next_to(bot, DOWN, buff=0.02)
        txt = Text("hex8 elasticity\ncurved interface\npure traction / bending", font_size=26, line_spacing=0.9).move_to([3, 0.5, 0])
        self.beat("res1", Create(geo), FadeIn(arrows), FadeIn(ground), FadeIn(txt), run_time=2.5)
        self.play(FadeOut(geo), FadeOut(arrows), FadeOut(ground), FadeOut(txt))
        # bending-traction, configuration (1), max von Mises error (%), from results/summary_config1.txt
        data = [("RL-RBF", 79.1, 12.1), ("WRM/Mortar", 1.6, 1.5), ("Internodes", 34.0, 34.1), ("WACA", 95.0, 8.6)]
        ax = Axes(x_range=[0, 4, 1], y_range=[0, 100, 25], x_length=9, y_length=4.5, tips=False,
                  y_axis_config={"include_numbers": True, "font_size": 24}).shift(DOWN * 0.4)
        ylab = Text("max von Mises error  E_σ  [%]", font_size=24).next_to(ax, UP).shift(LEFT * 2.5)
        bars, cbars, names = VGroup(), VGroup(), VGroup()
        w = 0.7
        for i, (n, v, vc) in enumerate(data):
            x = i + 0.5
            b = Rectangle(width=w, height=ax.c2p(0, v)[1] - ax.c2p(0, 0)[1], fill_color=GREY_B,
                          fill_opacity=0.85, stroke_width=0)
            b.move_to(ax.c2p(x, 0), aligned_edge=DOWN)
            cb = Rectangle(width=w, height=max(ax.c2p(0, vc)[1] - ax.c2p(0, 0)[1], 0.02),
                           fill_color=ACCENT if n != "WACA" else YELLOW, fill_opacity=0.95, stroke_width=0)
            cb.move_to(ax.c2p(x, 0), aligned_edge=DOWN)
            bars.add(b); cbars.add(cb)
            names.add(Text(n, font_size=24).next_to(ax.c2p(x, 0), DOWN))
        self.beat("res2", Create(ax), FadeIn(ylab), FadeIn(names),
                  LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.2), run_time=3)
        leg = VGroup(Square(0.25, fill_color=GREY_B, fill_opacity=1, stroke_width=0), Text("original", font_size=22),
                     Square(0.25, fill_color=ACCENT, fill_opacity=1, stroke_width=0), Text("moment corrected", font_size=22)
                     ).arrange(RIGHT, buff=0.2).to_corner(UR)
        self.beat("res3", *[ReplacementTransform(b, cb) for b, cb in zip(bars, cbars)], FadeIn(leg),
                  Indicate(names[3], color=YELLOW), run_time=3)
        self.clear_all()

    # ------------------------------------------------------------------
    def outro(self):
        a = MathTex(r"\boldsymbol\Pi^*_{21}=\mathbf M_2^{-1}\mathbf S_2\boldsymbol\Pi_{21}\mathbf S_1^{-1}\mathbf M_1", font_size=48, color=ACCENT)
        b = MathTex(r"\min_{\mathbf s}\|\mathbf s-(\boldsymbol\Pi_{21})_{k_2}\|^2\ \ \text{s.t.}\ \ \mathbf s\,\mathbf A_{k_2}^T=\mathbf b^T", font_size=44)
        c = Text("github.com/SimoneConiglio/ncmproj", font_size=28, color=GREY_A)
        ref = Text("Coniglio, Gogu, Morlier — Arch. Comput. Methods Eng. (2018)", font_size=22, color=GREY_B)
        g = VGroup(a, b, c, ref).arrange(DOWN, buff=0.6)
        self.beat("outro", LaggedStart(Write(a), Write(b), FadeIn(c), FadeIn(ref), lag_ratio=0.5), run_time=5)
        self.wait(1)
