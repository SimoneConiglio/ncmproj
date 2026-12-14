from manim import *
INK="#14213D"; PAPER="#F7F6F2"; ACC="#C8611F"; BLUE="#2F6FB0"; GREEN="#3F8F5A"
config.background_color=INK
def cap(t,y=-3.3): return Text(t,font_size=26,color=PAPER).move_to([0,y,0])
class DeckToMPC(Scene):
    def construct(self):
        # 1. the opaque card
        title=Text("From a contact card to auditable equations",font_size=36,color=PAPER).to_edge(UP)
        self.play(FadeIn(title))
        card=VGroup(Text("BCONECT  1  1  2",font="Courier New",font_size=30,color=PAPER),
                    Text("TIE  1  32  31",font="Courier New",font_size=30,color=PAPER)).arrange(DOWN,aligned_edge=LEFT)
        box=SurroundingRectangle(card,color=ACC,buff=0.3)
        c=cap("The solver builds the glue internally: the equations are never shown")
        self.play(FadeIn(card),Create(box),FadeIn(c)); self.wait(2)
        q=Text("?",font_size=90,color=ACC).next_to(box,RIGHT,buff=0.8)
        self.play(FadeIn(q)); self.wait(1)
        self.play(FadeOut(q),FadeOut(c),VGroup(card,box).animate.scale(0.55).to_corner(UR).shift(DOWN*0.9))
        # 2. surfaces and operator
        ys=[1.5,0.5,-0.5,-1.5]; xs=[1.8,0.6,-0.6,-1.8]
        master=VGroup(*[Dot([-4.6,y*1.0,0],color=BLUE,radius=0.1) for y in xs])
        slave=VGroup(*[Dot([-2.8,y,0],color=ACC,radius=0.1) for y in ys])
        ml=Text("master",font_size=22,color=BLUE).next_to(master,DOWN)
        sl=Text("slave",font_size=22,color=ACC).next_to(slave,DOWN)
        c=cap("ncmproj reads the deck and computes the operator  u_s = Π u_m")
        self.play(FadeIn(master),FadeIn(slave),FadeIn(ml),FadeIn(sl),FadeIn(c))
        W=[[.7,.3,0,0],[0,.8,.2,0],[0,.2,.8,0],[0,0,.3,.7]]
        cells=VGroup()
        for i in range(4):
            for j in range(4):
                v=W[i][j]
                r=Square(0.6,stroke_color=PAPER,stroke_width=1,fill_color=ACC,fill_opacity=v)
                r.move_to([-1.0+j*0.6,0.9-i*0.6,0]); cells.add(r)
        pl=MathTex(r"\Pi",font_size=50,color=PAPER).next_to(cells,LEFT)
        lines=VGroup(*[Line(slave[i].get_center(),master[j].get_center(),color=PAPER,stroke_width=3*W[i][j],stroke_opacity=.7)
                       for i in range(4) for j in range(4) if W[i][j]>0])
        self.play(Create(lines),FadeIn(cells),FadeIn(pl)); self.wait(2)
        # 3. one row -> one MPC
        self.play(FadeOut(c))
        row=SurroundingRectangle(VGroup(*cells[4:8]),color=GREEN,buff=0.02,stroke_width=5)
        c=cap("One row of Π  =  one MPC equation, written in the deck")
        self.play(Create(row),slave[1].animate.scale(1.8),FadeIn(c))
        mpc=VGroup(Text("MPC* 1001  1002 1  1.0",font="Courier New",font_size=20,color=PAPER),
                   Text("*      12  1  -0.80",font="Courier New",font_size=20,color=PAPER),
                   Text("*      13  1  -0.20",font="Courier New",font_size=20,color=PAPER)).arrange(DOWN,aligned_edge=LEFT).move_to([4.4,0.3,0])
        arr=Arrow(row.get_right(),mpc.get_left(),color=GREEN,buff=0.1)
        self.play(GrowArrow(arr),FadeIn(mpc)); self.wait(2)
        # 4. the checks
        self.play(FadeOut(c))
        chk=VGroup(MathTex(r"\textstyle\sum_k w_k = 1",font_size=36,color=PAPER),
                   MathTex(r"\textstyle\sum_k w_k\,(x_k-y)\times e = 0",font_size=36,color=PAPER)).arrange(DOWN,aligned_edge=LEFT).move_to([3.9,-1.5,0])
        c=cap("Each equation can be re-checked from the deck alone: resultant and moment")
        self.play(Write(chk),FadeIn(c)); self.wait(2)
        res=VGroup(Text("uncorrected WACA: moment error 0.52",font_size=24,color=ACC),
                   Text("rigid correction:    moment error 1e-10",font_size=24,color=GREEN)).arrange(DOWN,aligned_edge=LEFT).move_to([1.6,-3.1,0])
        self.play(FadeOut(c),FadeIn(res)); self.wait(3)
        end=Text("Same solver. Explicit, auditable equations.",font_size=34,color=PAPER)
        self.play(*[FadeOut(m) for m in self.mobjects]); self.play(FadeIn(end)); self.wait(2)
