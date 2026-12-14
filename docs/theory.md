# Theory

This page sets out the mathematics behind `ncmproj`: the tied problem and the interface
operator, the interpolation strategies of Coniglio, Gogu and Morlier (2018), the a priori
moment correction, the extensions developed in this package, and the geometric and
differential tools around them. The [paper page](paper.md) gives the numerical results.

## 1. The tied problem

Two subdomains $\Omega_1$ (master) and $\Omega_2$ (slave) meet along an interface
$\Gamma$. Each is meshed on its own, so the discretised interfaces do not match:
$\Gamma_1^h \neq \Gamma_2^h$. The slave interface displacements are written in terms of the
master ones through the **interface operator** $\Pi_{21}$:

$$
u_{\Gamma_2} = \Pi_{21}\, u_{\Gamma_1},
\qquad \Pi_{21} \in \mathbb{R}^{3 n_2 \times 3 n_1} .
$$

With the independent unknowns $q$ (all master DOFs and the interior slave DOFs),
$u = T q$, where $T$ holds $\Pi_{21}$ in its slave-interface block. Virtual work gives
the reduced system

$$
T^T K\, T\, q = T^T f ,
$$

so the interface forces travel back by the transpose:

$$
f_{\Gamma_1} = \Pi_{21}^T f_{\Gamma_2} .
$$

The pair $(\Pi, \Pi^T)$ makes the coupling conservative: the work of the interface forces
is the same on both sides, $f_{\Gamma_2}^T u_{\Gamma_2} = f_{\Gamma_2}^T \Pi\, u_{\Gamma_1}
= f_{\Gamma_1}^T u_{\Gamma_1}$. `ncmproj` stores $\Pi$ as a sparse matrix with node-major
translational DOFs, applies it with `interpolate`, and its transpose with `transfer`.

### Consistency

A slave node must follow a rigid translation of the master. This is the row-sum condition

$$
\sum_{i} \Pi_{(j,d),(i,e)} = \delta_{de}
\quad \text{for every slave node } j \text{ and directions } d, e ,
$$

which is also the condition that the resultant force is transferred exactly. The second
condition, on the moments, is the subject of section 3.

## 2. Interpolation strategies

Let $N^1_i$ and $N^2_k$ be the shape functions of the master and slave interface meshes.
All strategies below give a node-level matrix $P$ ($n_2 \times n_1$), and
$\Pi = P \otimes I_3$.

### Element shape function projection (ESF)

Each slave node $x_j$ is projected onto the closest point of the master surface,
$\xi_j = \arg\min_{\xi} \| x^1(\xi) - x_j \|$, and takes the master shape functions there:

$$
P_{ji} = N^1_i(\xi_j) .
$$

This is local and consistent ($\sum_i N^1_i = 1$), but it is a pointwise collocation: the
force transfer $\Pi^T$ is not consistent with the slave integration.

### Radial basis functions (RBF, RL-RBF)

With the compactly supported Wendland $C^2$ function of radius $r_s$,

$$
\varphi(r) = \left(1 - \frac{r}{r_s}\right)_+^4 \left(1 + 4\,\frac{r}{r_s}\right),
$$

the interpolant through the master nodes is
$u(x) = \sum_i \alpha_i\, \varphi(\|x - x_i\|)$ with $\Phi_{11}\, \alpha = u_1$, so

$$
P = \Phi_{21}\, \Phi_{11}^{-1},
\qquad (\Phi_{11})_{il} = \varphi(\|x_i - x_l\|),
\quad (\Phi_{21})_{jl} = \varphi(\|x_j - x_l\|) .
$$

The *re-localised* variant (RL-RBF) rescales each row to sum to one, which restores the
consistency of section 1. By default, $r_s$ is three times the mean master edge length.

### Weighted residuals / mortar (WRM)

Continuity is imposed weakly, with test functions from the slave space:

$$
\int_{\Gamma_2} N^2_k \,(u_2 - u_1)\, \mathrm{d}\Gamma = 0
\quad \forall k
\quad\Longrightarrow\quad
M_2\, u_2 = M_{21}\, u_1,
\qquad
\Pi_{21} = M_2^{-1} M_{21},
$$

$$
(M_2)_{kl} = \int_{\Gamma_2} N^2_k N^2_l \,\mathrm{d}\Gamma,
\qquad
(M_{21})_{ki} = \int_{\Gamma_2} N^2_k\, N^1_i \circ p \;\mathrm{d}\Gamma ,
$$

where $p$ projects the slave quadrature points onto the master surface: both sides are
integrated on a *common surface*. Since $\sum_i N^1_i = 1$, the rows of $M_{21}$ add up to
those of $M_2$ and the operator is consistent. Its transpose satisfies the column condition
$\Pi^T M_2 \mathbf{1} = M_{21}^T \mathbf{1} = S_1 \mathbf{1}$: a constant traction is
transferred exactly. The price is $M_2^{-1}$, a dense coupling of every slave node with
every other.

The **lumped mortar** replaces $M_2$ by its row sums $S_2 = \operatorname{diag}(M_2
\mathbf{1})$: $\Pi_{LM} = S_2^{-1} M_{21}$, which is local.

### Internodes

Internodes interpolates in both directions and transfers the forces with a different
operator, built from the interpolation the other way round:

$$
Q_{12} = M_1\, \Pi_{12}\, M_2^{-1}, \qquad f_{\Gamma_1} = -Q_{12}\, f_{\Gamma_2} .
$$

Read from right to left: $M_2^{-1}$ turns the slave nodal forces into a traction density,
$\Pi_{12}$ interpolates that density at the master nodes, and $M_1$ integrates it back into
nodal forces. A traction field is transferred, not nodal forces, which is why Internodes,
like the mortar method, converges for the local stresses at the interface, while the
transpose $\Pi^T$ of a nodal operator (projection, RBF, WACA) does not (see
*Convergence* below).

Since $Q_{12} \neq \Pi_{21}^T$, the system is no longer symmetric, and force, moment and
work are balanced only up to the discretisation error, $O(h^p)$ (Deparis & Gervasio 2022).
The moment correction, applied to the columns of $Q_{12}$ (the rows of $Q_{12}^T$, which map
master to slave like $\Pi$), restores the exact balance without changing the convergence.

Two interpolations are available (Deparis et al. 2016):

- **Lagrange** (default): the finite element trace of the other side, i.e. the node
  projection in both directions; the setting of the analysis, for interfaces whose
  geometries match;
- **RL-RBF**: the rescaled localised RBF, for slightly non-matching geometries. In
  three-dimensional elasticity it is one to two orders of magnitude less accurate than
  the Lagrange form on the benchmark of the paper.

Each side is most accurate when it carries the finer mesh; with equal element orders the
fine side as master is the better choice.

```{important}
A solver always transfers the forces of an MPC or RBE3 constraint by its transpose, so
Internodes **cannot be written into a deck**. `write_mpc`, `replace_bconect` and
`replace_tie` refuse it; use it from Python with `ncmproj.solve_tied`.
```

### Convergence

On the block benchmark refined in both subdomains (`benchmarks/convergence.py`), compared
with the conforming tie of the same level, at the finest level:

| Operator | energy-norm error, flat / curved | slope | max stress error, flat / curved |
|---|---|---|---|
| mortar | 0.078 / 0.076 % | 1.5--1.9 | 1.2 / 1.3 % |
| Internodes, Lagrange, fine master | 0.13 / 0.33 % | 1.6 | 1.8 / 5.0 % |
| WACA + rigid | 1.2 / 1.0 % | 1.0 | 20 / 24 % |
| RL-RBF + rigid | 1.5 / 1.3 % | 0.9 | 24 / 26 % |
| Internodes, RL-RBF, fine master | 3.6 / 3.7 % | 1.2 | 67 / 67 % |

All corrected operators converge in energy; only the mortar method and Internodes-Lagrange
converge for the local stress, whose error the nodal operators keep in a layer of elements
at the interface whatever the correction. The moment correction secures resultants,
moments and stiffness; for local stresses use the mortar method (exportable) or
Internodes-Lagrange (Python only).

### Weighted Average Continuity Approach (WACA)

WACA imposes continuity on the **weighted averages** of the displacement over the support
of each shape function, instead of on nodal values:

$$
\bar u_k = \frac{\int_\Gamma N_k\, u \,\mathrm{d}\Gamma}{\int_\Gamma N_k \,\mathrm{d}\Gamma},
\qquad
\bar u_2 = S_2^{-1} M_2\, u_2,
\qquad
\bar u_1 = S_1^{-1} M_1\, u_1,
$$

with $S_s = \operatorname{diag}(M_s \mathbf{1})$. The averages are linked by any base
operator, $\bar u_2 = \Pi_{21}\, \bar u_1$, which gives

$$
\boxed{\;\Pi^*_{21} = M_2^{-1}\, S_2\, \Pi_{21}\, S_1^{-1}\, M_1\;}
$$

The averages filter the non-matching discretisations, which WACA inherits from mortar
methods without a mortar integration. In `ncmproj` WACA is a decorator over any base
strategy (RL-RBF by default).

## 3. The a priori moment correction

Conservation of the resultant force, $\sum f_{\Gamma_1} = \sum f_{\Gamma_2}$, holds for
any consistent operator. Conservation of the **resultant moment** does not:

$$
\sum_{i \in \Gamma_1} x_i \times f_i
\;=\;
\sum_{j \in \Gamma_2} x_j \times f_j
\quad \text{for every slave force vector } f_{\Gamma_2} .
$$

Take a unit force on one slave DOF $k_2 = (j, d)$. Its image on the master is row $k_2$ of
$\Pi$, read as forces $\Pi_{k_2,(i,\cdot)}$ on the master nodes. Force and moment balance
then give six linear conditions on that row:

$$
\sum_i \Pi_{k_2,(i,\cdot)} = e_d,
\qquad
\sum_i x_i \times \Pi_{k_2,(i,\cdot)} = x_j \times e_d,
\qquad\text{written}\qquad
A_{k_2}\, \Pi_{k_2}^T = b .
$$

The corrected row is the closest one, in the least-squares sense, that satisfies them:

$$
\boxed{\; s = \Pi_{k_2} + A_{k_2}^T \left(A_{k_2} A_{k_2}^T\right)^{-1}
\left(b - A_{k_2}\, \Pi_{k_2}\right) \;}
$$

The correction is applied row by row, a priori, to any elimination operator; for
Internodes it is applied to the columns of $Q_{12}$.

**Kinematic reading.** Let $B_s$ hold the six rigid-body fields evaluated at the nodes of
side $s$. The row conditions are equivalent to $\Pi_{21} B_1 = B_2$: the operator
reproduces every rigid motion $t + \omega \times x$. By duality, for any slave forces,
$B_1^T f_{\Gamma_1} = B_1^T \Pi^T f_{\Gamma_2} = B_2^T f_{\Gamma_2}$, which is the force and
moment balance. Since $\Pi$ does not depend on time, $v_{\Gamma_2} = \Pi\, v_{\Gamma_1}$
also holds for velocities. Rigid velocities, and with them the rigid kinetic energy and
the angular momentum carried across the interface, are therefore transmitted exactly.

## 4. Extensions

### Affine correction (kinematic patch test)

Requiring $\Pi$ to reproduce every **affine** field $u = c + G x$ adds the constant strain
rates to the rigid motions: twelve conditions per row,

$$
\sum_i \Pi_{k_2,(i,d_1)} = \delta_{d d_1},
\qquad
\sum_i \Pi_{k_2,(i,d_1)}\, (x_i - x_j)_m = 0 .
$$

They are exact on flat interfaces. On curved, faceted ones the slave nodes do not lie on
the master facets, and the condition can only be met approximately.

### Static columns and the two-sided correction

Rows act on displacements; **columns** act on forces. A constant stress state $\sigma_s$
on the interface produces the consistent nodal forces

$$
F_{\Gamma}[3i+d,\, s] = \int_{\Gamma} N_i\, (\sigma_s n)_d \,\mathrm{d}\Gamma ,
$$

and the static patch test asks that they be transferred exactly: $\Pi_{21}^T F_{\Gamma_2} =
F_{\Gamma_1}$. On a flat interface this reduces to $\Pi_{21}^T S_2 \mathbf{1} = S_1
\mathbf{1}$, which mortar satisfies by construction. Rows and columns together
over-constrain $\Pi$, and are only compatible if the two sides agree on the total force. On
a curved interface they do not, by $\sigma : G \times \operatorname{vol}(\Gamma_1^h,
\Gamma_2^h)$. The two-sided correction therefore keeps the rows exactly and meets the
columns in the least-squares sense, after a rigid compatibility shift of $F_{\Gamma_1}$.
Integrating both sides on the slave facets (the common surface, as mortar does) removes
most of the mismatch.

**Bending columns.** The six constant states can be extended by the linear states
$\sigma(x) = \sigma_0 + \sum_m S_m\, x_m$ that satisfy $\operatorname{div}\sigma = 0$:
$6 + 15 = 21$ independent states. By the divergence theorem,
$\int_\Gamma (\sigma n)\cdot(\omega \times x)\,\mathrm{d}\Gamma = 0$ for such states, so the
columns stay compatible with the rigid rows. Since moment balance follows from the rows
alone ($B_1^T r_{\Gamma_1} = -B_2^T r_{\Gamma_2}$ whenever $\Pi_{21} B_1 = B_2$), the
columns improve the stresses without touching the balance.

The constrained problem is solved with a Schur complement on the row multipliers. The
column metric is $G = (F_2^T F_2) \otimes I$.

### Operators from scratch: the constrained mortar

Instead of correcting a given operator minimally, a new one can be built: keep every row
constraint hard, and measure the distance to the mortar equations in a chosen norm:

$$
\min_{\Pi}\; \| M_2 \Pi - M_{21} \|_W^2
\quad \text{subject to} \quad A_{k_2}\, \Pi_{k_2}^T = b \;\; \forall k_2 ,
$$

with $W = M_2^{-1}$ (energy, `CM-energy`) or $W = I$ (`CM-L2`). For any objective of the
form $H \otimes I$, stationarity keeps each row's correction in the span of $A_{k_2}^T$,
which is the same for every row. The solution is the corrected mortar whatever the norm.
Replacing $M_2$ by $S_2$ in the objective gives the lumped mortar $\Pi_{LM} = S_2^{-1}
M_{21}$ as the unconstrained minimiser, and WACA built on it gives
$\Pi_{\text{WACA-LM}} = M_2^{-1} M_{21} S_1^{-1} M_1$.

### Localised corrections

The corrections above change every entry of a row. A **localised** correction restricts
row $k_2$ to a pattern $\mathcal{P}_j$, the master nodes within
$(\text{rings} + \tfrac12)\,\max(h_1, h_2(j))$ of the slave node $x_j$:

$$
s = \Pi_{k_2}\big|_{\mathcal{P}_j}
+ A_{k_2,\mathcal{P}_j}^T \left(A_{k_2,\mathcal{P}_j} A_{k_2,\mathcal{P}_j}^T\right)^{-1}
\left(b - A_{k_2,\mathcal{P}_j}\, \Pi_{k_2}\big|_{\mathcal{P}_j}\right) .
$$

The operator stays sparse, and the cost is linear in the number of slave nodes. Static
columns are then met by LSMR in the null space of the row constraints, with early stopping
as the regularisation. On a collinear (1D) master the moment about the line is
undetermined: the force rows are kept exact, and the moments are met in the
least-squares sense.

### Rotational degrees of freedom

When the grid points carry rotations (shells, beams), the rotations are interpolated
independently of the translations, by the node operator $P$ of the strategy applied to
each component, **without the moment correction**:

$$
\begin{pmatrix} u_s \\ \theta_s \end{pmatrix}
=
\begin{pmatrix} \Pi & 0 \\ 0 & P \otimes I_3 \end{pmatrix}
\begin{pmatrix} u_m \\ \theta_m \end{pmatrix},
\qquad
\begin{pmatrix} f_m \\ m_m \end{pmatrix}
=
\begin{pmatrix} \Pi^T & 0 \\ 0 & P^T \otimes I_3 \end{pmatrix}
\begin{pmatrix} f_s \\ m_s \end{pmatrix} .
$$

The correction makes $\Pi$ reproduce the rigid translation field $\omega \times x$, so
that the moments of the forces balance. A rotation has no such lever arm: in a rigid
motion it is constant, which $P$ already reproduces (its rows sum to one), and the slave
moments reach the master with the same resultant, $\sum m_m = \sum m_s$. Applied to the
rotations, the correction would only add terms mixing their components: it loses the
exactness of $P$ on a linear rotation field (exact with $P$ on a flat interface, an error
of about $2\cdot 10^{-3}$ with $\Pi$) and is no better on curved ones. No term couples a
translation with a rotation. For a node slave, $P$ is the projection: a *stick node*,
with the same weights on translations and rotations.

## 5. Geometry: sharp edges, gaps and several masters

Neighbourhoods measured by the Euclidean distance cross sharp edges, and on a narrow
profile they cross the gap between facing flanges. Two tools restrict them.

**Smooth patches.** Two faces sharing an edge belong to the same patch when their normals
satisfy $|n_a \cdot n_b| \geq \cos\theta_f$, with the feature angle $\theta_f$ = 30° by
default. A slave node uses only the nodes of the patches nearest to it.

**Detour test.** A fillet merges the flanges into one smooth patch. A master node $x_i$
inside the search radius of $x_j$ is then dropped when its distance along the master is a
detour:

$$
d_\Gamma(p_j, x_i) > \rho\, \| x_i - p_j \|,
\qquad \rho = 1.5 ,
$$

where $p_j$ is the projection of $x_j$, and $d_\Gamma$ is the shortest path on the element
graph (edges and element diagonals), seeded at the nodes of the projection element. Around
a corner the ratio stays below $\sqrt 2$; across the gap of a U the path goes around the
bottom.

**Several masters.** Masters that share junction nodes are merged into one surface. Each
slave degree of freedom is dependent in a single constraint, tied to the master nearest to
it. In a deck, the MPC dependency graph (slave → master nodes) must be acyclic. Cycles are
detected as strongly connected components and refused.

## 6. Derivatives with respect to node positions

For shape optimisation, $\Pi$ is differentiated with respect to the coordinates $x_1$,
$x_2$, matrix-free:

**Forward mode (JVP).** The directional derivative of $\Pi$ for node moves
$\dot x_1$, $\dot x_2$:

$$
\dot\Pi = \frac{\partial \Pi}{\partial x_1}\,\dot x_1 + \frac{\partial \Pi}{\partial x_2}\,\dot x_2 .
$$

**Reverse mode (VJP).** For a scalar $J = \langle G, \Pi \rangle = \sum_{kl} G_{kl}\, \Pi_{kl}$,
the gradients

$$
\frac{\partial J}{\partial x_1} = \left\langle G, \frac{\partial \Pi}{\partial x_1} \right\rangle,
\qquad
\frac{\partial J}{\partial x_2} = \left\langle G, \frac{\partial \Pi}{\partial x_2} \right\rangle .
$$

**Linear operator.** For a fixed master field $u_1$, the map
$\dot x \mapsto \dot\Pi\, u_1$, applied without forming $\dot\Pi$.

For the projection, $P_{ji} = N_i(\xi_j)$ with $\xi_j$ defined by the closest-point
condition $r(\xi, x) = \partial_\xi x^1(\xi)^T \left(x^1(\xi) - x_j\right) = 0$. The
implicit function theorem gives

$$
\frac{\mathrm{d}\xi_j}{\mathrm{d}x} = -\left(\frac{\partial r}{\partial \xi}\right)^{-1}
\frac{\partial r}{\partial x},
\qquad
\dot P_{ji} = \nabla_\xi N_i(\xi_j)\cdot \dot \xi_j .
$$

For the RBF with a frozen radius,
$\dot P = \left(\dot\Phi_{21} - P\, \dot\Phi_{11}\right)\Phi_{11}^{-1}$, with
$\dot\varphi = \varphi'(r)\, \dot r$, followed by the derivative of the row normalisation\nfor RL-RBF. The other strategies and the corrections are
differentiated by finite differences on the frozen operator: same patterns, same radius.

## 7. Error measures

The paper's measures, in percent, with $r_s$ the interface reactions and $u_s$ the
interface displacements of side $s$ (`ncmproj.paper.metrics`):

$$
E_R = 100\,\frac{\left\| \sum r_1 + \sum r_2 \right\|}{\left\| \sum r_1 \right\|},
\qquad
E_M = 100\,\frac{\left\| \sum x_1 \times r_1 + \sum x_2 \times r_2 \right\|}
{\left\| \sum x_1 \times r_1 \right\|},
$$

$$
E_c = 100\,\left| \frac{r_1^T u_1 + r_2^T u_2}{r_1^T u_1} \right|,
\qquad
E_d = 100\left( \frac{\| u_1 - \Pi_{12} u_2 \|}{2\,\| u_1 \|}
+ \frac{\| u_2 - \Pi_{21} u_1 \|}{2\,\| u_2 \|} \right),
$$

$$
E_U = 100\, \operatorname{mean}_i \frac{\| u_i - u_i^{\text{ref}} \|}{\| u_i^{\text{ref}} \|},
\qquad
E_S = 100\, \operatorname{mean}_e \frac{|\sigma^{vm}_e - \sigma^{vm,\text{ref}}_e|}{|\sigma^{vm,\text{ref}}_e|},
\qquad
E_\sigma = 100\, \max_e \frac{|\sigma^{vm}_e - \sigma^{vm,\text{ref}}_e|}{|\sigma^{vm,\text{ref}}_e|} .
$$

- $E_R$ and $E_M$ measure the force and moment balance.
- $E_c$ measures the residual work of the interface forces.
- $E_d$ measures the displacement gap in both directions.
- $E_U$ measures the displacement error against the conforming reference, and $E_S$,
  $E_\sigma$ the mean and maximum von Mises stress error.

The benchmark values are on the [paper page](paper.md).

## References

- S. Coniglio, C. Gogu, J. Morlier, *Weighted Average Continuity Approach and Moment
  Correction: new strategies for non-consistent mesh projection in structural mechanics*,
  Archives of Computational Methods in Engineering, 2018.
  [doi:10.1007/s11831-018-9285-0](https://doi.org/10.1007/s11831-018-9285-0).
- H. Wendland, *Piecewise polynomial, positive definite and compactly supported radial
  functions of minimal degree*, Advances in Computational Mathematics 4, 1995.
- C. Bernardi, Y. Maday, A. T. Patera, *A new nonconforming approach to domain
  decomposition: the mortar element method*, 1994.
- S. Deparis, D. Forti, P. Gervasio, A. Quarteroni, *INTERNODES: an accurate interpolation-
  based method for coupling the Galerkin solutions of PDEs on subdomains featuring
  non-conforming interfaces*, Computers & Fluids 141, 2016.
- S. Deparis, P. Gervasio, *Conservation of forces and total work at the interface using
  the Internodes method*, Vietnam Journal of Mathematics 50, 2022.
  [doi:10.1007/s10013-022-00560-9](https://doi.org/10.1007/s10013-022-00560-9).
- S. Deparis, D. Forti, A. Quarteroni, *A rescaled localized radial basis function
  interpolation on non-Cartesian and nonconforming grids*, SIAM J. Sci. Comput. 36, 2014.
- M. J. Gander, C. Japhet, *Algorithm 932: PANG: software for nonmatching grid
  projections in 2D and 3D with linear complexity*, ACM TOMS, 2013.
