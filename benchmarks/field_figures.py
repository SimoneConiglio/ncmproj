"""Field figures of the block benchmarks (mesh, constant-stress and bending patch tests).

Writes setup.png, const_flat.png, const_curved.png and bend.png into the folder given as
the first argument (default: the current folder). Needs matplotlib. About 30 s.

    python benchmarks/field_figures.py results/figures
"""
import os, sys
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from ncmproj.paper import benchmark as B, fem
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
INK="#14213D"; ACC="#C8611F"; BLUE="#2F6FB0"; PAPER="#F7F6F2"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"axes.edgecolor":INK,"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK})
FLAT=replace(B.CONFIG1,radius=float("inf")); R25=B.CONFIG1

def faces_of(mesh):
    q=[]
    for f in ("zmin","zmax"): q+=list(mesh.face(f))
    nx,ny,nz=mesh.shape; nid=lambda i,j,k:i+(nx+1)*(j+(ny+1)*k)
    for k in range(nz):
        for i in range(nx):
            for j in (0,ny): q.append([nid(i,j,k),nid(i+1,j,k),nid(i+1,j,k+1),nid(i,j,k+1)])
        for j in range(ny):
            for i in (0,nx): q.append([nid(i,j,k),nid(i,j+1,k),nid(i,j+1,k+1),nid(i,j,k+1)])
    return [mesh.nodes[x] for x in q]

# 1. setup
fig=plt.figure(figsize=(12.8,6.4),facecolor=PAPER)
ax=fig.add_subplot(1,2,1,projection="3d"); ax.set_facecolor(PAPER)
mu,_,S1=B.domain(R25,"upper",10); ml,_,S2=B.domain(R25,"lower",5)
ax.add_collection3d(Poly3DCollection(faces_of(ml),facecolor=BLUE,alpha=.25,edgecolor=BLUE,lw=.5))
fu=[f+np.array([0,0,4]) for f in faces_of(mu)]
ax.add_collection3d(Poly3DCollection(fu,facecolor=ACC,alpha=.25,edgecolor=ACC,lw=.4))
ax.set_xlim(-6,6);ax.set_ylim(-6,6);ax.set_zlim(0,34);ax.set_box_aspect((1,1,2.6));ax.set_axis_off();ax.view_init(18,-60)
ax.set_title("Two hex8 blocks, curved interface R = 25 mm\n(exploded 4 mm for display)",fontsize=13)
ax2=fig.add_subplot(1,2,2); ax2.set_facecolor(PAPER)
for mesh,face,c,lw,lab in ((mu,"zmin",ACC,1,"upper Γ₁, 10×10 (slave)"),(ml,"zmax",BLUE,2.4,"lower Γ₂, 5×5 (master)")):
    for i,qd in enumerate(mesh.face(face)):
        p=mesh.nodes[qd][:,:2]; p=np.vstack([p,p[:1]]); ax2.plot(p[:,0],p[:,1],color=c,lw=lw,label=lab if i==0 else None)
ax2.set_aspect("equal");ax2.legend(loc="upper center",bbox_to_anchor=(.5,-.06),ncol=2,frameon=False)
ax2.set_title("Interface seen from above: non-matching grids",fontsize=13);ax2.set_xticks([]);ax2.set_yticks([])
fig.tight_layout();fig.savefig(os.path.join(OUT, "setup.png"),dpi=110,facecolor=PAPER)

def layer_field(m,vals):
    nx,ny,_=m.shape; return vals.reshape(-1,8).mean(1)[:nx*ny].reshape(ny,nx)

def panels(name,cases,title,cmap="magma_r",vmax=None):
    fig,axs=plt.subplots(1,len(cases),figsize=(12.8,4.9),facecolor=PAPER)
    ims=[]
    for ax,(lab,F) in zip(axs,cases):
        ax.set_facecolor(PAPER); f,stat=F
        im=ax.imshow(f,origin="lower",extent=(-5,5,-5,5),cmap=cmap,vmin=0,vmax=vmax); ims.append(im)
        ax.set_title(f"{lab}\n{stat}",fontsize=13);ax.set_xticks([]);ax.set_yticks([])
    cb=fig.colorbar(ims[-1],ax=axs,fraction=.025,pad=.02); cb.set_label(title)
    fig.savefig(os.path.join(OUT, name),dpi=110,facecolor=PAPER,bbox_inches="tight")

# 2. constant stress: error of sigma_zz in the upper layer touching the interface
def const_field(cfg,method,lvl,s=30.25):
    B._TIE_CACHE.clear()
    mu,Ku,S1=B.domain(cfg,"upper",10); ml,Kl,S2=B.domain(cfg,"lower",5)
    # rerun internals of patch_test to keep the field
    tol=.25*min(S1.element_size(),S2.element_size()); a1,a2=B.other_tol(S1,S2,tol),B.other_tol(S2,S1,tol)
    sig=np.zeros((3,3));sig[2,2]=s
    fu=fem.stress_load(mu,mu.face("zmax"),sig,1.);fl=fem.stress_load(ml,ml.face("zmin"),sig,-1.)
    nx=ml.shape[0];A,Bn,C=0,nx,(nx+1)*nx
    fixed=[3*A,3*A+1,3*A+2,3*Bn+1,3*Bn+2,3*C+2]
    up=B.Subdomain(Ku,fu,S1.global_nodes[a1]);lo=B.Subdomain(Kl,fl,S2.global_nodes[a2],fixed)
    Pi,Q=B.tie(method,S1,S2,a1,a2,"2",lvl);u_m,u_s=B.solve_tied(lo,up,Pi,Q)
    st=fem.gauss_stresses(mu,u_s,cfg.E,cfg.nu); e=100*np.abs(st-np.array([0,0,s,0,0,0])).max(1)/s
    full=B.patch_test(method,5,"2",lvl,cfg)
    return layer_field(mu,e),f"max error {full:.2g} %"
panels("const_flat.png",[("WACA, no correction",const_field(FLAT,"WACA",None)),("WACA, rigid",const_field(FLAT,"WACA","rigid")),("WACA, affine + static",const_field(FLAT,"WACA","affine+static"))],"stress error [% of σ], first layer above Γ",vmax=12)
R100=replace(B.CONFIG1,radius=100.)
panels("const_curved.png",[("WACA, no correction",const_field(R100,"WACA",None)),("WACA, affine + static (own)",const_field(R100,"WACA","affine+static")),("WACA, affine + common",const_field(R100,"WACA","affine+common"))],"stress error [% of σ], first layer above Γ",vmax=30)

# 3. bending
def bend_field(method,lvl,cfg=FLAT,k=30.25):
    B._TIE_CACHE.clear(); a=cfg.half_width_upper
    def sig(x):
        o=np.zeros((len(x),3,3));o[:,2,2]=k*x[:,0]/a;return o
    fu=lambda m:fem.stress_load(m,m.face("zmax"),sig,1.);fl=lambda m:fem.stress_load(m,m.face("zmin"),sig,-1.)
    mr,_,ur,_=B._free_column(cfg,cfg.n_ref,fu,fl,"ESF","1",None)
    ref=fem.von_mises(fem.gauss_stresses(mr,ur,cfg.E,cfg.nu))
    m,_,u,_=B._free_column(cfg,5,fu,fl,method,"2",lvl)
    e=100*np.abs(fem.von_mises(fem.gauss_stresses(m,u,cfg.E,cfg.nu))-ref)/k
    return layer_field(m,e),f"max {e.max():.3g} %, mean {e.mean():.2g} %"
panels("bend.png",[("RL-RBF, no correction",bend_field("RL-RBF",None)),("RL-RBF, rigid",bend_field("RL-RBF","rigid")),("RL-RBF, rigid + bending",bend_field("RL-RBF","rigid+bending"))],"von Mises error [% of κ] vs conforming tie",vmax=12)
