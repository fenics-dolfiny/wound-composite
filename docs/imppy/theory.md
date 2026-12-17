# Theory and formulations

IMPPY uses explicit finite elements and lumped nodal inertia for
large-deformation solids. Follow [one time step](concepts.md#one-time-step)
for the sequence of operations, or use the table to find a formulation.

| Question                                | Sections                                                                                                                                                                      |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| How do stresses become nodal forces?    | [Notation](#conventions-and-measures), [momentum balance](#kinematics-and-momentum-balance), [cell integration](#integration-over-the-cell)                                   |
| What changes at a material point?       | [Constitutive update](#constitutive-update), [thermal evolution](#thermal-evolution), [damage and removal](#damage-and-material-removal)                                      |
| Which other forces and constraints act? | [Contact](#nodal-penalty-contact), [stabilization](#numerical-stabilization), [distortion control](#distortion-control)                                                       |
| What do the numerical checks establish? | [Time integration](#the-explicit-increment), [step bounds](#frozen-system-step-bounds), [work accounting](#work-and-model-diagnostics), [model boundaries](#model-boundaries) |

The [configuration reference](configuration_reference.md) defines the inputs.
The [output guide](output.md) explains the recorded quantities and checks.

## Conventions and measures

**Notation.** Inputs use SI units. $`\log`$ denotes the natural logarithm.
GP means Gauss point (material integration point). Symbol definitions are
local to each section.

**Tensors.** Six-component symmetric tensors use the order
`(xx, yy, zz, xy, yz, xz)` with **tensorial shear**. Double contractions
weight each shear product twice. For full tensors,
$`A:B=\mathrm{tr}(A^TB)`$ and $`\lVert A\rVert_F^2=A:A`$.
For a tensor $`A`$, $`\mathrm{sym}(A)=(A+A^T)/2`$,
$`\mathrm{skw}(A)=(A-A^T)/2`$, and
$`\mathrm{dev}(A)=A-\mathrm{tr}(A)I/3`$, where $`I`$ is the identity.

**Signs.** Mean stress is positive in tension. Its negative, pressure, is
positive in compression, as are contact normal-force magnitudes.

| Symbol                                                              | Meaning                                                                                                                                                                  |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| $`F`$, $`J=\det F`$                                                 | Dimensionless deformation gradient and local volume ratio.                                                                                                               |
| $`w_q^0`$, $`V_e^0`$                                                | Reference quadrature and cell volumes [m³], excluding density and activity.                                                                                              |
| $`p`$, $`s`$                                                        | Constitutive mean and deviatoric Cauchy stress [Pa], before damage degradation.                                                                                          |
| $`T`$, $`T_{\mathrm{room}}`$, $`T_{\mathrm{melt}}`$                 | Absolute, reference and melting temperatures [K].                                                                                                                        |
| $`q`$                                                               | Point index in quadrature sums or von Mises equivalent stress in plasticity.                                                                                             |
| $`h_n`$, $`h_e`$, $`h_{\mathrm{ref}}`$                              | Time interval, element length and reference length.                                                                                                                      |
| $`\rho_0`$, $`c`$                                                   | Reference density [kg/m³] and material dilatational (P-wave) speed [m/s].                                                                                                |
| $`\mu`$, $`\lambda`$, $`K`$                                         | Shear modulus, Lamé constant and bulk modulus [Pa], derived from the card's Young's modulus and Poisson ratio. The discrete stiffness operator is written $`\mathsf K`$. |
| $`\varepsilon_{\mathrm{cap}}`$, $`\dot\varepsilon_0`$, $`\alpha_T`$ | The material card's hardening cap, reference plastic-strain rate and thermal expansion coefficient.                                                                      |
| $`\theta_{\max}`$                                                   | `model.thermal.theta_max`, the normalized (homologous) temperature cap.                                                                                                  |
| $`\delta`$, $`g_0`$                                                 | Contact penetration and onset offset.                                                                                                                                    |
| $`K_n`$, $`\beta`$                                                  | [Normal penalty stiffness](#reference-stiffness) and its multiplier `contact.kn_beta`.                                                                                   |
| $`K_t`$                                                             | Tangential stiffness equal to `contact.friction.penalty_factor` times $`K_n`$.                                                                                           |
| $`P_t=I-n\otimes n`$                                                | Projection onto the tangent plane.                                                                                                                                       |

## Kinematics and momentum balance

**Kinematics.** Reference coordinates $`X`$ and displacement $`u`$ give
$`x=X+u`$, $`F=I+\nabla_X u`$ and $`J=\det F`$. Velocity $`v=\dot u`$
determines acceleration $`a=\dot v`$, spatial strain rate
$`D=\mathrm{sym}(\nabla_xv)`$ and spin $`W=\mathrm{skw}(\nabla_xv)`$.

**Quadrature.** For shape functions $`N_a`$ and dimensionless reference-cell
coordinates $`\xi`$, let $`A_0=\partial X/\partial\xi`$. Mapped quadrature
uses $`\nabla_X N_a=A_0^{-T}\nabla_\xi N_a`$ and
$`w_q^0=\widehat w_q\det A_0(\xi_q)`$, where $`\widehat w_q`$ is a
dimensionless reference-cell weight.

**Internal force.** For a regular deformation, the first Piola stress
$`P=J\sigma F^{-T}=\sigma \mathrm{cof}(F)`$ uses the Cauchy stress $`\sigma`$
after damage degradation. On the reference configuration, a cell with
activity $`\alpha_e\in[0,1]`$ contributes

```math
 f_{\mathrm{int},a}^{(e)}
 =\alpha_e\sum_q w_{eq}^0 P_{eq}\nabla_X N_a(X_{eq}).
```

**Momentum balance.** On free coordinates, $`M_L a=f_{\mathrm{rhs}}`$
with diagonal nodal inertia $`M_L`$. The right-hand side adds contact and
numerical forces and subtracts the internal force, which already includes
controls assembled as stresses. Initial physical lumped mass is
$`m_a=\int_{\Omega_0}\rho_0 N_a\,dV_0`$. IMPPY tracks removal and numerical
inertia adjustments separately at accepted states.

**Source** · [Array operators](../../imppy/fem/operators.py) ·
[Mass assembly](../../imppy/fem/mass.py) ·
[Force assembly](../../imppy/fem/forces.py)

## Integration over the cell

`model.irs_order` selects material quadrature. Displacement interpolation
stays linear on TET4, trilinear on HEX8 and linear in both the triangular
base and the axial direction on WEDGE6. Mass uses its own rule. Even the
consistent-matrix option sums rows to obtain diagonal inertia.

| Volume cell | One-point (`model.irs_order=0`) | Standard (`1`) | Higher quadrature (`2`) | Mass points |
| ----------- | ------------------------------: | -------------: | ----------------------: | ----------: |
| HEX8        |                               1 |              8 |                      27 |           8 |
| WEDGE6      |                               1 |              6 |                      18 |           6 |
| TET4        |                               1 |              1 |                       1 |           4 |

**One-point integration.** With `uniform_gradient=True`,
[`build_geometry`](../../imppy/fem/operators.py) assigns the material point
the integrated reference volume and volume-averaged reference gradients,

```math
 V_e^0=\sum_m w_m^{\mathrm{mass}},\qquad
 \overline{\nabla_X N_a}
 =\frac{\sum_m w_m^{\mathrm{mass}}\nabla_X N_a(X_m)}{V_e^0}.
```

Here $`m`$ indexes the mass-rule samples and $`w_m^{\mathrm{mass}}`$ is a
mapped volume weight. On a warped cell, this gradient can differ from the
centroid gradient.

**Tetrahedra.** Affine TET4 has constant $`F`$. One point suffices for
uniform material data and initial state, but [plastic locking](#model-boundaries)
remains possible.

**Source** · [Geometry and mass rules](../../imppy/fem/operators.py) ·
[Material rules](../../imppy/fem/quadrature.py)

### Element geometry measures

[`ElementMeasures`](../../imppy/fem/runtime.py) computes the dimensionless
element mean

```math
 J_e^{\mathrm{obs}}=\frac{\sum_q w_{eq}^0J_{eq}}{V_e^0}.
```

`element_J_min` is the minimum over cells with positive activity. The weights
and reference volumes exclude activity. With one-point integration,
$`J_e^{\mathrm{obs}}=\det\overline F_e`$ uses the averaged gradients in
$`\overline F_e`$. For nonaffine deformations, this determinant can differ
from the actual ratio of current to reference volume.

IMPPY checks the volume ratio at three scales.

| Check          | Quantity                                                  | Abort setting                    |
| -------------- | --------------------------------------------------------- | -------------------------------- |
| Element mean   | Material-quadrature mean $`J_e^{\mathrm{obs}}`$           | `limits.abort.j_abort_min`       |
| Material point | Minimum pointwise $`J`$                                   | `limits.abort.j_gp_abort`        |
| Whole cell     | Guaranteed Jacobian-ratio lower bound throughout the cell | `limits.abort.cell_jacobian_min` |

A mean or point check can miss a fold elsewhere in the cell. The solver
also checks the smallest pointwise stretch against `limits.abort.sigma_gp_abort`.
Numerical removal needs its own geometric evidence, which may lie between
material points.

## Constitutive update

Both von Mises (J2) models update the undamaged **effective stress** by
elastic trial and plastic return. The equivalent stress is
$`\sigma_{\mathrm{eq}}=\sqrt{3s:s/2}`$. Mean stress follows cell volume.
[Damage](#stress-and-stored-energy-degradation) converts effective stress to
the mechanical stress used in force assembly.

Write $`\Delta t_n=h_n`$ for the [time increment](#the-explicit-increment).
The reference-volume average of a point quantity $`a_q`$ is

```math
\langle a\rangle_e^0=\frac{\sum_q w_q^0 a_q}{\sum_q w_q^0};
```

in particular, $`\bar J=\langle J\rangle_e^0`$.

### Strength, return and pressure

The [hypoelastic model](#objective-trial-stress)
and [multiplicative return](#multiplicative-return) share the Johnson–Cook
flow stress. It depends on accumulated plastic strain, plastic-strain rate
and temperature.

#### Objective trial stress

For `model.constitutive_model="hypo"`, the trial stress is

```math
s_{\mathrm{trial}}=\mathrm{dev}\!\left(
\Delta R\,s_n\,\Delta R^T+2\mu\,\mathrm{dev}(E_\Delta)\right).
```

The relative deformation is $`f_\Delta=F_{n+1}F_n^{-1}=V_\Delta Q_\Delta`$,
where $`V_\Delta`$ is its positive left stretch and $`Q_\Delta`$ its proper
rotation. The spatial strain increment is $`E_\Delta=\log V_\Delta`$.
The selected stress rate determines $`\Delta R`$.

- Green–Naghdi (`model.stress_rate="gn"`) uses the total-polar increment
  $`\Delta R=R_{n+1}R_n^T`$, where $`F=RU`$ has rotation $`R`$ and right
  stretch $`U`$.
- Jaumann (`"jaumann"`) uses $`\Delta R=Q_\Delta`$.

In the small-step limit, $`E_\Delta/\Delta t_n\to D`$ and
$`(Q_\Delta-I)/\Delta t_n\to W`$, so the two choices retain their distinct
continuous stress rates. A finite rigid rotation gives $`V_\Delta=I`$ and
rotates the old stress without a strain or pressure increment.

**Objectivity.** Under independent observer rotations $`O_n,O_{n+1}`$, the
increments transform as $`E'_\Delta=O_{n+1}E_\Delta O_{n+1}^T`$ and
$`\Delta R'=O_{n+1}\Delta R O_n^T`$. The trial stress and the isotropic
radial return share this covariance. Viscosity and hourglass increments
use the step velocity. They are objective as rates but lack this
two-endpoint property. At eight points the material-hourglass law adds
$`\Gamma v\,\Delta t_n`$ on the cell's end-of-step polar axes. These
increments vanish for a rigid step.

**Source** · [Material increment](../../imppy/constitutive/increment.py) ·
[Corotated trial](../../imppy/fem/kinematics.py)

#### Johnson–Cook strength and radial return

Johnson–Cook strength combines capped hardening, a clamped rate factor
and a thermal multiplier $`S_T`$ held fixed over the step.

```math
\sigma_y=(A+B\min(\bar\varepsilon_p,\varepsilon_{\mathrm{cap}})^n)
 \left[1+C\log\max\!\left(\frac{\dot{\bar\varepsilon}_p}{\dot\varepsilon_0},1\right)\right]
 S_T.
```

The card supplies the initial yield stress $`A`$ [Pa], the hardening
coefficient $`B`$ [Pa], the hardening exponent $`n`$, the rate sensitivity
$`C`$ and the thermal exponent $`m`$. Here $`\bar\varepsilon_p`$ is the
accumulated equivalent plastic strain. The rate multiplier is one below
$`\dot\varepsilon_0`$, zero flow included, and whenever rate dependence is
disabled. For a supplied temperature,

```math
\theta_*=\mathrm{clip}\!\left(
 \frac{T-T_{\mathrm{room}}}{T_{\mathrm{melt}}-T_{\mathrm{room}}},
 0,\theta_{\max}\right),\qquad
S_T=\begin{cases}
1,&\text{no temperature field or }m=0,\\[0pt]
1-\theta_*^m,&\text{otherwise}.
\end{cases}
```

The hardening cap $`\varepsilon_{\mathrm{cap}}`$ changes the flow curve
while accumulated strain continues to grow. The fitted strain range
(`eqp_calibration_max`) serves only as a [validity check](output.md#model-validity-boundary).

At a flowing point, the hypoelastic radial return solves

```math
q_{n+1}=q_{\mathrm{trial}}-3\mu\Delta\bar\varepsilon_p
 =\sigma_y\!\left(\bar\varepsilon_{p,n}+\Delta\bar\varepsilon_p,
                  \Delta\bar\varepsilon_p/\Delta t_n,T_n\right),
\qquad s_{n+1}=\frac{q_{n+1}}{q_{\mathrm{trial}}}s_{\mathrm{trial}}.
```

Here $`q`$ is the effective von Mises stress. Flow uses the plastic-strain
rate of the whole increment and the previously accepted temperature. An
elastic point keeps its trial stress.

#### Hypoelastic mean stress

Without thermal expansion, mean stress follows the cell's volume change.

```math
p_{n+1}=\max\!\left(p_n+K
              \log\frac{V_{e,n+1}}{V_{e,n}},
              K\frac{\log J_c}{J_c}\right).
```

$`J_c`$ is the volumetric continuation threshold set by
`limits.floors.j_comp_min`. Both endpoints use the same reference quadrature,
$`V_{e,n}=\sum_qw_q^0J_{q,n}`$, and the card's constant $`K`$. The update
integrates the current-volume-mean dilatation rate exactly, so it preserves
the initial pressure and any clamp offset.

**When can the floor engage?** The floor limits stress. Starting at zero
pressure and reference volume with no prior clamp, it engages at
$`\bar J=\exp(\log J_c/J_c)`$, about 0.018 for $`J_c=0.3`$. Retained points
must satisfy $`J\ge 0.05`$ at the default `limits.abort.j_gp_abort`.
This keeps the cell mean above the threshold for clamping.

- IMPPY counts every clamp, including those due to other floor settings or
  loaded histories. For the eight material-hourglass pressures it counts
  crossings without clamping the point pressures.
- An invalid included endpoint rejects the step. Removed cells and cells
  selected for removal contribute no volume history to survivors.

**With thermal expansion**, $`p=K\log(\bar J/\bar H)`$, where
$`\bar H=\langle(1+\alpha_T(T-T_{\mathrm{room}}))^3\rangle_e^0`$.
At or below $`K\log J_c/J_c`$ the solver rejects this state.

#### Multiplicative return

Without thermal coupling, `model.constitutive_model="hyper"` splits $`F=F_eF_p`$ into
elastic and plastic deformation gradients and stores
$`C_p^{-1}=F_p^{-1}F_p^{-T}`$. In the isochoric elastic tensor
$`\bar b_e=J^{-2/3}F C_p^{-1}F^T`$, the bar indicates removal of volume
change. The volumetric term still uses a cell mean. The athermal elastic
potential and stresses are

```math
\Psi=U(\bar J)+\frac{\mu}{2}(\mathrm{tr}(\bar b_e)-3),\qquad
U(J)=\frac K2(\log J)^2,\qquad
p=U'(\bar J),\qquad s_q=\frac{\mu}{J_q}\,\mathrm{dev}(\bar b_{e,q}).
```

Below $`J_c`$, $`U`$ continues linearly with slope $`p_c=K\log J_c/J_c`$,
giving $`p=p_c`$. [Isotropic thermal expansion](#thermal-evolution)
changes only the volumetric ratio.

The yield test uses the Cauchy equivalent stress. A bounded sequence of
exponential-map rays updates the plastic metric in the trial principal axes.
Each ray fixes its flow direction. Failure to resolve this nonlinear local
return rejects the trial.

**Source** · [Flow law](../../imppy/constitutive/johnson_cook.py) ·
[Radial return](../../imppy/constitutive/hypo_return.py) ·
[Finite-strain return](../../imppy/constitutive/multiplicative.py)

### Plastic work and stored energy

The Johnson–Cook work integral holds rate and temperature fixed while
integrating hardening. The effective plastic-work density
$`\Delta w_{p,q}^{\mathrm{eff}}`$ is per **current** volume. Each included
point contributes mechanical work

```math
\Delta W_{p,q}=w_q^0 a_q\max(J_q,J_{\min})
 (1-D_{d,q}^{n})\,\Delta w_{p,q}^{\mathrm{eff}}.
```

Here $`a_q`$ is the cell activity, $`D_{d,q}^{n}`$ the previously accepted
degradation and $`J_{\min}`$ the `limits.floors.j_min` volume-weight floor.
`plast_work` sums this work globally in joules. The work balance gives
`internal_work_remainder`.

- **Multiplicative.** Stored-energy densities are per **reference** volume
  and need no extra $`J`$ factor.
- **Hypoelastic.** The current-volume estimate $`p^2/(2K)+s:s/(4\mu)`$ is
  approximate. The deviatoric law lacks a work-conjugate finite-strain
  potential. A closed elastic cycle with rotating stretch axes can leave
  residual deviatoric stress.

**Source** · [Energy kernels](../../imppy/constitutive/energy.py)

### Thermal evolution

After the material return at the previously accepted temperature, the
adiabatic update corrects temperature using the deposited heat density

```math
Q=\beta_T\Delta w_p^0+\beta_d\Delta Y,
```

where $`\beta_T`$ and $`\beta_d`$ are `model.thermal.beta` and
`model.thermal.damage_heat_fraction`. The plastic-work increment
$`\Delta w_p^0`$ and the released damage energy $`\Delta Y`$ are per
reference volume, before activity and quadrature weighting.

**Without expansion**, $`\rho_0 c_p\Delta T=Q`$, with the card's specific
heat $`c_p`$.

**With expansion**, form the ratio of cell means $`x=\bar J/\bar H`$
before evaluating the volume potential. Averaging pointwise ratios would
give a different law. Differentiating the potential per reference volume
with respect to $`\bar J`$ gives the mean stress.

| Model                    | Volume potential $`\Psi_{\mathrm{vol}}`$ | Mean stress $`p`$ |
| ------------------------ | ---------------------------------------- | ----------------- |
| Multiplicative (`hyper`) | $`U(x)`$                                 | $`U'(x)/\bar H`$  |
| Hypoelastic (`hypo`)     | $`K\bar H(x\log x-x+1)`$                 | $`K\log x`$       |

The [pressure law](#hypoelastic-mean-stress) defines $`\bar H`$.
$`U`$ retains its compression continuation. The
[damage split](#stress-and-stored-energy-degradation) applies to the potential.

The temperature then follows from an entropy balance. Let $`\mathcal F_e`$
integrate that potential and the caloric density
$`C_q[(T_q-T_{0,q})-T_q\log(T_q/T_{0,q})]`$ with reference weights, where
$`C_q=\rho_{0,q}c_{p,q}`$ and $`T_{0,q}=T_{\mathrm{room},q}`$. The
temperature-independent deviatoric energy contributes no entropy. The point
entropy densities [J/(m³·K)] and the heat corrector satisfy

```math
\begin{aligned}
\mathcal S_q&=-\frac{1}{w_q^0}\frac{\partial\mathcal F_e}{\partial T_q},\\[0pt]
\mathcal S_{q,n+1}-\mathcal S_{q,n}
  &=\frac{Q_q}{L(T_{q,n},T_{q,n+1})}.
\end{aligned}
```

$`L(a,b)=(b-a)/(\log b-\log a)`$ is the logarithmic mean, with $`L(a,a)=a`$.
Points couple through $`\bar H`$, without conduction between cells. The same
free energy supplies the incremental bulk stiffness at fixed entropy that the
timestep estimates use. A failed pressure or heat-capacity check rejects the
update.

**Source** · [Thermoelastic derivatives](../../imppy/constitutive/thermoelastic.py) ·
[Thermal update](../../imppy/constitutive/thermal.py) ·
[Thermal configuration](configuration_reference.md#thermal-evolution)

#### Melt as damage

At the card's melt temperature, `model.thermal.melt_treatment="abort"`
(default) rejects the update. The `"damage"` option represents melting as
solid degradation. It requires a deformable body with damage enabled and a
complete fracture card, excluding rigid projectiles and the Taylor anvil.

With deletion enabled, a melted point reaches $`D_d=1`$ and loses all
deviatoric support. Without deletion it reaches 0.99 and retains 1%.
A hot point already at its damage target does not itself trigger an abort.

The [failed-point rule](#cell-removal) can retain the cell. Compression
stays intact and tensile pressure uses the mean remaining support. With one
molten point and seven intact points of equal weight, the tensile factor is
0.875 with deletion enabled and 0.87625 without it.

## Damage and material removal

Both constitutive models track Johnson–Cook initiation $`\omega`$ and
subsequent fracture-energy degradation $`D_d`$ separately. The damage card
sets the triaxiality and rate conventions independently of the strength
law's rate clamp. A [separate rule](#cell-removal) decides when to remove
the cell.

### Initiation

For the effective stress, the triaxiality is $`\eta=p/\sigma_{\mathrm{eq}}`$,
positive in tension. The Johnson–Cook failure-strain formula is

```math
\varepsilon_f=[D_1+D_2\exp(D_3\eta)]\,R(r)\,(1+D_5\theta_*),\qquad
r=\dot{\bar\varepsilon}_p/\dot\varepsilon_{0,d}.
```

The damage card supplies the constants $`D_1,\ldots,D_5`$, the reference rate
$`\dot\varepsilon_{0,d}`$ and the rate-factor convention.

| Damage rate law             | $`R(r)`$               |
| --------------------------- | ---------------------- |
| `johnson-cook-1985-clamped` | $`1+D_4\log\max(r,1)`$ |
| `johnson-cook-1985-raw`     | $`1+D_4\log r`$        |
| `borvik-2001-power`         | $`(1+r)^{D_4}`$        |

When $`D_4=0`$, all three rate factors are one, including at zero rate.
The raw logarithmic law requires $`r\gt 0`$ when $`D_4\ne0`$.

**Conventions and guards.** Input conversion puts $`D_3`$ in the
tension-positive Johnson–Cook convention. Abaqus uses the opposite parameter
sign. Numerical guards clip $`\eta`$ to $`[-50,50]`$ and cap the exponential
argument at 700. A flowing point with a nonfinite or nonpositive
$`\varepsilon_f`$ rejects the trial.

**Accumulation.** Holding $`\varepsilon_f`$ fixed over the step gives
$`\omega_{n+1}=\min(1,\omega_n+\Delta\bar\varepsilon_p/\varepsilon_f)`$.
The solver splits a crossing increment at the onset of damage.

**Source** · [Initiation and rate conventions](../../imppy/constitutive/damage.py)

### Fracture-energy evolution

Only the effective plastic work after initiation drives degradation.

```math
D_{d,n+1}=1-(1-D_{d,n})
 \exp\!\left(-\frac{h_e}{G_f}\Delta w_{\mathrm{post}}^0\right),
\qquad h_e=(V_e^0)^{1/3}.
```

$`G_f`$ is fracture energy per area [J/m²]. The driver
$`\Delta w_{\mathrm{post}}^0`$ is effective plastic work converted to
reference volume [J/m³] before degradation. [`plast_work`](#plastic-work-and-stored-energy)
records mechanical work after degradation.

Continuous softening gives
$`h_e(1-D_d)\,d w_{\mathrm{post}}^0=G_f\,dD_d`$. Thus $`G_f`$ controls the
degraded plastic work per reference crack area. `damage_dissip` separately
records stored elastic energy released by damage.

### Stress and stored-energy degradation

The effective stress $`s+pI`$ gives the mechanical stress

```math
\sigma_{\mathrm{mech},q}
  =(1-D_{d,q})s_q+
   \left(\overline{1-D_d}_e\,p_q^+ + p_q^-\right)I,
\quad p^+=\max(p,0),\quad p^-=\min(p,0).
```

Stress and stored energy use the same remaining-stiffness factors.
Deviatoric terms degrade locally. Tensile volume terms use the cell mean
$`\overline{1-D_d}_e=\langle1-D_d\rangle_e^0`$. Compression stays intact.
Force assembly applies cell activity separately.

Mechanical work and plastic heating use the previously accepted damage.
This keeps the coupling first order even with an exact local exponential update.

### Cell removal

With deletion enabled, degradation jumps from $`D_d=0.99`$ to one.
`erosion.element_deletion.min_failed_points` sets how many failed points
remove a cell. Without deletion, degradation stops at 0.99.

Point collapse and geometric erosion can independently remove cells.
Removal changes support and momentum transfer even when the solver accounts
for lost mass and work. Retained cells normally need a [whole-cell pass](#element-geometry-measures).

Under plate-only geometric erosion (`erosion.geometric.bodies="plate"`), the
[projectile-fold rule](configuration_reference.md#projectile-fold-rule)
removes confirmed nonpositive-$`J`$ folds but retains unresolved or
unconfirmed cells. Only those retained cells add a stability reason under
this rule. The [point collapse checks](output.md#conditions-that-stop-a-run)
still apply.

**Source** · [Damage law](../../imppy/constitutive/damage.py) ·
[Mechanical stress](../../imppy/fem/material.py) ·
[Accepted removal](../../imppy/fem/transactions.py)

#### Contact work at removal

A folded cell may leave the old boundary without a valid endpoint contact
force. For undamped contact, the solver tests cells selected for geometric
deletion against a whole-cell lower bound of zero, independently of
`limits.abort.cell_jacobian_min`.

- **Guaranteed positive map.** Ordinary removal applies.
- **Failed or undecided test.** A **joint motion/removal event** transfers
  the valid left spring state to the post-removal boundary. An undecided
  test alone does not stop the run. The new boundary must pass the usual
  contact checks. The next velocity update uses the new force and checked
  stiffness rows.

This choice is independent of the restrictions on
[splitting the velocity update](#the-explicit-increment). Event quadrature
becomes first order while the endpoint force laws stay unchanged.

Let $`f_n^c`$ and $`f^{c,+}_{n+1}`$ be the complete old and new contact force
vectors, $`\Delta u`$ the completed nodal displacement, $`U`$ the contact
storage and $`D_{\mathrm{rem}}`$ the released spring energy. The absorbed
interface work and its numerical correction are

```math
 W_{\mathrm{abs}}=-\tfrac12(f_n^c+f^{c,+}_{n+1})\cdot\Delta u,
 \qquad
 A_{\mathrm{num}}=W_{\mathrm{abs}}-\Delta U-D_{\mathrm{rem}}.
```

The passive transfer supplies $`-\Delta U-D_{\mathrm{rem}}`$. The event adds
$`W_{\mathrm{abs}}`$ once to `artificial_work.algorithmic`, a part of
`numerical_work`. A tangential return here counts as removal loss. Event
work and the new contact set's step bound are separate checks. Neither
establishes stability under changing contact operators.

## Nodal penalty contact

A sampled boundary node (**slave**) interacts with an opposing face
(**master**). [`contact.role`](configuration_reference.md#contact) selects
the only direction that supplies forces.

| Role                     | Sampled nodes | Opposing faces |
| ------------------------ | ------------- | -------------- |
| `bullet_slave` (default) | Projectile    | Target         |
| `plate_slave`            | Target        | Projectile     |

Finite penalties permit penetration. Switching sides can change the
discrete response.

### Reference stiffness

Both bodies contribute elastic stiffness. For vertex $`a`$ of reference cell
$`\Omega_{0,e}`$, the elastic nodal block is

```math
D_{e,a}=\int_{\Omega_{0,e}}\!
 \left[\mu\lVert\nabla_XN_a\rVert^2I+
       (\lambda+\mu)\nabla_XN_a\otimes\nabla_XN_a\right]\,dV_0.
```

Map the current normal into each body's reference material frame, giving
$`n_s`$ on the slave and $`n_m`$ on the master. The slave stiffness and
support area are

```math
K_s=n_s^T\!\left(\sum_{e\ni s,\;\mathrm{active}}D_{e,s}\right)n_s,
\qquad
A_s=\sum_{e\ni s,\;\mathrm{active}}\frac{V_e^0}{\ell_e(n_s)}.
```

Each active incident cell contributes once. Its reference extent along
$`n_s`$ is $`\ell_e(n_s)`$. Averaging vertex blocks of the master owner
cell $`m`$ gives $`\bar D_m`$. The master stiffness per area and pair
stiffness are

```math
k_m=\frac{n_m^T\bar D_m n_m}{V_m^0/\ell_m(n_m)},\qquad
K_n=\beta\,\frac{K_s k_m}{K_s/A_s+k_m}.
```

The multiplier $`\beta`$ is `contact.kn_beta`. Scaling the series combination
of $`K_s`$ and $`k_m A_s`$ by $`\beta`$ gives $`K_n`$. The spring gives an
element-based approximation of the bodies' compliance. Units are N/m for $`K_s`$
and $`K_n`$, N/m³ for $`k_m`$ and m² for $`A_s`$.

The [reported contact area](output.md#numeric-file-columns) uses boundary
tributary area, distinct from $`A_s`$. A retained orphan without active
incident cells keeps its reference support.

**Source** · [Reference blocks](../../imppy/contact/surface.py) ·
[Pair scale](../../imppy/contact/law.py) · [Penalty assembly](../../imppy/contact/setup.py)

### Normal spring and contact history

Let the unit normal $`n`$ point out of the master body, $`\delta\geq0`$ be
the raw penetration, and $`g_0\geq0`$ the unloaded overlap offset. The
elastic compression is $`z=[\delta-g_0]_+`$, giving

```math
f_n=K_n z,\qquad U_n=\tfrac12K_n z^2,\qquad [a]_+=\max(a,0).
```

- A resolved swept approach loads a new spring. An unswept initial overlap
  enters $`g_0`$ and starts unloaded.
- Changing facets under load preserves $`K_n`$ and $`g_0`$. The offset may
  adjust at zero compression.
- [Removal](#contact-work-at-removal) transfers or closes the spring and
  accounts for its work separately.
- If the solver cannot resolve a loaded spring's geometry, it rejects the
  step to avoid losing the spring history.

**Source** · [Episode history](../../imppy/contact/state.py)

### Approach damping

Let $`v_{\mathrm{rel}}`$ be the slave velocity minus the interpolated master
velocity, and $`v_n=n\cdot v_{\mathrm{rel}}`$. Damping acts on approach only.

```math
f_d=c_n[-v_n]_+,\qquad N=f_n+f_d,\qquad
c_n=\tau_n K_n,\qquad \tau_n=\frac{2\zeta\ell_s}{c_s}.
```

$`N`$ is the total compressive force, $`\zeta`$ is `contact.damping_ratio`,
and $`c_s`$ is the P-wave speed of the slave material. Thus $`c_n`$ is in
N·s/m and $`\tau_n`$ in seconds.

The reference layer thickness is $`\ell_s=M_s/\bar k_s`$, with
$`M_s=\lambda_s+2\mu_s`$. The layer stiffness per area, $`\bar k_s`$,
averages support-face values using nodal area shares. This surface-layer
scale is cached until a topology rebuild, and it differs from the volume
support that forms $`K_n`$. Equivalently,
$`\tau_n=2\zeta\sqrt{\rho_s M_s}/\bar k_s`$, with reference density
$`\rho_s`$.

The input $`\zeta`$ generally differs from the modal damping ratio of an
isolated pair, $`c_n/(2\sqrt{K_n m_{\mathrm{red}}})`$, where
$`m_{\mathrm{red}}`$ is the reduced mass.

**Source** · [Damping scale](../../imppy/contact/setup.py)

### Tangential spring and friction

Friction is an elastic tangential spring, limited by a Coulomb disk. Write
$`K_t=\beta_tK_n`$, where $`\beta_t`$ is `contact.friction.penalty_factor`.

**Trial.** Transport stored elastic slip [m] into the current tangent plane
to obtain $`\bar\xi_t`$. Rotate the slip when the normal rotation is
resolved. If the previous normal is missing or the normals are nearly parallel
or antiparallel, use projection, which can reduce slip norm and energy. For $`K_t\gt 0`$,
prepared relative displacement $`d`$ and $`P_t=I-n\otimes n`$, the trial is

```math
\xi_{\mathrm{tr}}=\bar\xi_t+\alpha P_t d,\qquad
f_t^{\mathrm{tr}}=-K_t\xi_{\mathrm{tr}}.
```

Preparing $`d`$ removes material-frame rotation from the relative motion.
Eligible unchanged-facet intervals also average the endpoint interpolation
weights and normal transport. Continuing contact uses $`\alpha=1`$.
[First contact](#first-contact-within-an-increment) can use a smaller fraction.

**Coulomb limit.** By default the normal spring sets
$`f_{\mathrm{lim}}=\mu_f f_n`$, with $`\mu_f`$ from `contact.friction.mu`.
`contact.friction.use_spring_only=false` uses $`f_{\mathrm{lim}}=\mu_f N`$
and is rejected when both friction and damping are positive. Without damping
the limits coincide.

**Return.** The radial return onto the friction disk is

```math
r=\begin{cases}
1,&\lVert\xi_{\mathrm{tr}}\rVert=0,\\[0pt]
\min\!\left(1,\dfrac{f_{\mathrm{lim}}}{K_t\lVert\xi_{\mathrm{tr}}\rVert}\right),
 &\lVert\xi_{\mathrm{tr}}\rVert\gt 0,
\end{cases}
\qquad \xi_{\mathrm{new}}=r\xi_{\mathrm{tr}},\qquad
f_t=-K_t\xi_{\mathrm{new}}.
```

**Energy.** The stored tangential energy is
$`U_t=K_t\lVert\xi_{\mathrm{new}}\rVert^2/2`$. Ordinary sliding dissipates
$`\Delta D_f=f_{\mathrm{lim}}(1-r)\lVert\xi_{\mathrm{tr}}\rVert\geq0`$.
Sticking dissipates zero. At removal, losses from a shrinking friction disk
count as removed contact energy. Assembly includes reactions and rotation
terms from tangential history. IMPPY accounts for force-work remainders
and topology releases separately from sliding dissipation.

**Source** · [Point law and assembly](../../imppy/contact/law.py) ·
[Native law](../../imppy/contact/cpp/law.hpp) · [Slip transport](../../imppy/contact/state.py)

### First contact within an increment

For a resolved first contact, only motion after the crossing loads the
tangential spring. For previous gap $`g_p\gt 0`$ and
current penetration $`\delta\gt 0`$, a resolved crossing gives

```math
\alpha=\frac{\delta}{g_p+\delta},\qquad
\tau_{\mathrm{toi}}=\frac{g_p}{g_p+\delta},\qquad
\alpha=1-\tau_{\mathrm{toi}}.
```

This fraction requires valid interpolation data on the same face from
exactly one step earlier. The previous material point, moved with the face,
must lie within $`h_{\mathrm{contact}}/4`$ of the new closest point.
Otherwise $`\alpha=1`$. The fraction scales only tangential motion. There is
no separate impact impulse and the offset still controls normal loading.

Differentiating the spring trial includes both $`P_t d`$ and $`\alpha`$.
The fraction derivative has a coefficient bounded by

```math
c_{\mathrm{onset}}=
K_t\lVert P_t d\rVert\frac{g_p}{(g_p+\delta)^2}.
```

At onset this term increases the assembled-node and pair-oscillator bounds
used for step acceptance. The finite-motion term uses the preceding geometry
and current weights. With positive friction, rounding a positive contact
interval to zero rejects the step.

**Source** · [Tangent bound](../../imppy/contact/tangent.py) ·
[Native tangent bound](../../imppy/contact/cpp/tangent.hpp)

### Search and exposed-boundary continuation

The ordinary candidate search uses its best point. Some searches
[stop the run](output.md#conditions-that-stop-a-run) if they cannot prove
a point is closest. [Completion](output.md#assessments-at-completion)
alone cannot guarantee every projection.

With `contact.role="plate_slave"`, self-overlap can bury a projectile face.
A target node inside the projectile can then have an opening gap to that
face. For a facet-interior query, the solver must prove two things before
substituting an exposed boundary.

1. Membership identifies a containing cell in a cluster of one-to-one maps.
2. Exact rational checks on the binary64 coordinates show that competing
   cluster patches are farther away and exclude other active cells from
   the possible nearest region.

Failure to establish a replacement stops the run. Unsupported cases include
new intersection edges, exposed-face edges/vertices and required cells with
unresolved one-to-one maps. A subdivision limit never grants acceptance.

The requesting evaluation returns no history or forces. MPI gathers active
projectile cells only for this check. Force, spring-history and removal
laws stay unchanged.

**Source** · [Exposed-boundary check](../../imppy/contact/exposed.py) ·
[Normal law](../../imppy/contact/law.py) ·
[Contact setup](../../imppy/contact/setup.py) · [Contact state](../../imppy/contact/state.py)

## Numerical stabilization

Hourglass control resists modes missed by one-point integration. Viscosity
acts on resolved strain rates. Force assembly scales the contributions below
by cell activity.

### Hourglass stabilization

One-point integration needs native kernels. The cell type determines which
`regularization.hourglass_control` choices apply.

| Cell        | Missed modes per direction | Treatment                                     |
| ----------- | -------------------------: | --------------------------------------------- |
| HEX8        |                          4 | Choose viscous, physical or material control. |
| WEDGE6      |                          2 | All three selections use the viscous law.     |
| Affine TET4 |                          0 | `off` is allowed.                             |

All three laws apply $`\Gamma`$ to each nodal velocity component. Its basis
vectors start with mean-square entry one. Projection makes them orthogonal
to fields linear in the current coordinates. HEX8 forces depend on the span
of the four classical $`\pm1`$ vectors.

#### Viscous control

The projected Flanagan–Belytschko law gives
$`f_h=-a_h\Gamma^T\Gamma v`$, with
$`a_h=0.1\rho_h c V_h^{2/3}/4\geq0`$. Scaling uses the mean map with
$`J_h=\det\overline F`$, $`V_h=|J_h|V_e^0`$ and $`\rho_h=\rho_0/|J_h|`$.
Here $`\overline F`$ comes from the uniform reference gradients, so $`V_h`$
can differ from the integral of $`\det F`$ in a distorted cell.

Thus $`v^Tf_h=-a_h\lVert\Gamma v\rVert^2`$, and the viscous force vanishes
for affine velocity fields on accepted regular cells. The factor 0.1 is
fixed. The damping of this law contributes to the timestep bound.

#### Physical control

On HEX8, corotational assumed-strain stabilization uses material-derived
elastic blocks and twelve stress amplitudes per cell. It combines plane-stress
bending pairs and a uniaxial fourth mode. A radial flow-stress limit supplies
plastic dissipation independently of the centroid stress. Stabilization thus
remains active at yield and can [overpredict bending resistance](#physical-mode-bending-estimate).
The elastic step bound freezes the operator and omits modal geometric stiffness.

#### Material control

On HEX8, material control starts with the physical elastic block. Plastic
activation then switches the cell permanently to constitutive histories at
eight Gauss points, coupled through enhanced modes and a cell equilibrium
solve. Visualization reconstructs the elastic field before this switch and
reads the eight committed points afterward.

Material control requires athermal hypoelastic Green–Naghdi (GN) response
and a failed-point count of one or all. Collapse checks use the full HEX8
Gauss-point geometry even with one-point primary kinematics. See the
[limits under combined plastic loading](#model-boundaries) and
[one-point rejection conditions](output.md#conditions-that-stop-a-run).

#### Physical-mode bending estimate

Consider a rectangular section of width $`b`$, depth $`H=nh`$ and $`n`$
equal layers of rectangular hexahedra. Assume
small-strain pure uniaxial bending, constant $`\sigma_y`$ and full saturation
of both contributions. The centroids supply
$`M_{\mathrm{mean}}=\sigma_y b h\sum_i|y_i|`$, with
$`y_i=(i-\tfrac12)h-H/2`$. Each layer's mode adds $`\sigma_y b h^2/4`$.
Relative to $`M_p=\sigma_y bH^2/4`$,

```math
\frac{M_{\mathrm{mean}}+M_{\mathrm{hg}}}{M_p}=
\begin{cases}
1+1/n,&n\ \text{even},\\[0pt]
1+1/n-1/n^2,&n\ \text{odd}.
\end{cases}
```

The excess is 50%, $`2/9`$ (about 22%) and 25% for two, three and four
layers. These estimates apply only under the stated assumptions. Hardening,
skew, combined loading and large rotation can change the response.

**Source** · [Projected vectors and viscous law](../../imppy/regncontrol/hourglass.py) ·
[Physical implementation](../../imppy/regncontrol/hourglass_physical.py) ·
[Material implementation](../../imppy/regncontrol/hourglass_material.py)

### Bulk viscosity

Bulk viscosity damps volume change and spreads shocks over a few cells. It is
enabled by default (`regularization.bulk_visc.enable`). For positive
geometry, with the numerical floors and the rate cap inactive, let
$`t=\mathrm{tr}(D)`$. The tension-positive viscous mean stress is

```math
p_b=\rho_0\left(b_1c\ell t+b_2^2\ell^2|t|t\,\mathbf1_{t\lt 0}\right),
\qquad \ell=h_{\mathrm{ref}}\sigma_{\min}(F).
```

Here $`\sigma_{\min}(F)`$ is the smallest singular stretch. The inputs
$`b_1,b_2`$ are `regularization.bulk_visc.b1` and
`regularization.bulk_visc.b2`. The quadratic coefficient is **squared**.
Both viscosities use the reference length
$`h_{\mathrm{ref}}=|\det A_0|^{1/3}`$ on the Basix unit cube, prism or
simplex. For affine HEX8, WEDGE6 and TET4 it equals $`(V_e^0)^{1/3}`$,
$`(2V_e^0)^{1/3}`$ and $`(6V_e^0)^{1/3}`$, respectively.

**Work.** Compression gives $`p_b\leq0`$ and a removed-power density
$`p_bt\geq0`$ per current volume. `viscous_dissip.bulk_viscosity` weights the
power of each force evaluation by half the preceding and half the following
interval. At removal, only an old-boundary endpoint can supply the closing
half for the removed cells. Otherwise they contribute neither that force
nor its power.

The difference from the trapezoidal internal-force work includes the explicit
viscous lag

```math
\tfrac12\sum_n\Delta t_n\,f_{v,n}\cdot
 (v_{n+1/2}-v_{n-1/2}),
```

where $`f_{v,n}`$ has the internal-force sign. This lag enters the work
residual. Damping and geometric stiffness enter step selection. Inverse
floors and a finite rate cap regularize both force and bound.

**Source** · [Force](../../imppy/fem/forces.py) ·
[Damping bound](../../imppy/fem/damping.py) · [Work account](../../imppy/regncontrol/work.py)

### Strain-rate viscosity

`regularization.strain_rate_viscosity.enable` adds mesh-scaled compression
and deviatoric viscosity. It requires bulk viscosity off and `model.irs_order`
set to `1` or `2`. Using $`D`$, $`t`$ and $`h_{\mathrm{ref}}`$ above, let
$`d=D-tI/3`$ and

```math
a=\rho_0 c_1 c h_{\mathrm{ref}},\qquad
b=\rho_0 c_2 h_{\mathrm{ref}}^2.
```

The nonnegative dimensionless inputs are
`regularization.strain_rate_viscosity.c1` and
`regularization.strain_rate_viscosity.c2`. The resisting stress is

```math
\sigma_v=a\min(t,0)I+b\lVert d\rVert_F d.
```

Under a rigid observer rotation $`Q`$, the tensors transform as $`QD Q^T`$
and $`Q\sigma_vQ^T`$. The invariant trace and Frobenius norm give the
objective, nonnegative removed-power density

```math
\mathcal D_v=\sigma_v:D
=a\min(t,0)^2+b\lVert d\rVert_F^3\geq0.
```

The right-hand-side stress contribution is $`-\sigma_v \mathrm{cof}(F)`$,
scaled by activity. The reference power is $`J\mathcal D_v`$ on positive,
unfloored geometry. With the regularized inverse, its volume weight becomes
$`\max(J,J_{\mathrm{inv}})`$ for positive $`J`$. `limits.floors.j_inv_min`
sets $`J_{\mathrm{inv}}`$. Damping and geometric stiffness enter the step
bounds.

Its share of `numerical_work` uses the left-endpoint power times the interval
length. A nonnegative continuum power alone does not establish finite-step
passivity.

**Source** · [Force and power](../../imppy/fem/forces.py) ·
[Damping bounds](../../imppy/fem/damping.py) · [Work terms](../../imppy/regncontrol/work.py)

## Distortion control

Distortion controls resist inversion without modelling fracture or
remeshing. [Impulse mode](#velocity-projection) corrects velocities. The
[stretch barrier](#sampled-stretch-force-barrier) and
[corner penalty](#corner-plane-penalty) add forces, work and step bounds.

The [whole-cell check](#element-geometry-measures) runs even with control
off or after a successful projection. Only the [removal and retention
rules](#cell-removal) allow exceptions.

### Velocity projection

`distortion.dc_mode="impulse"` finds the feasible velocity closest to the
trial velocity in the mass metric. On free coordinates it solves

```math
\min_v\ \tfrac12(v-v_{\mathrm{trial}})^TM_L(v-v_{\mathrm{trial}})
\quad\text{subject to}\quad Av\ge\mathbf b_{\mathrm{DC}}
```

The rows of $`A`$ and the targets $`\mathbf b_{\mathrm{DC}}`$ encode the
enabled stretch or whole-cell constraints. Solver acceptance checks
feasibility, stationarity and complementarity.

**Stretch rows.** `distortion.dc_r` sets the sampled-stretch threshold
$`r_{\min}`$, signed at corners. A selected stretch $`s\le r_{\min}`$ imposes
$`\dot s\ge0`$, to arrest further linearized compression. Above the
threshold, a predicted crossing imposes
$`\dot s\ge(r_{\min}-s)/\Delta t`$. These velocity constraints need not
restore every nonlinear endpoint stretch to $`r_{\min}`$.
`distortion.dc_cell=true` adds whole-cell repair rows when the endpoint check
requires them.

**Work.** Projection work can have either sign. With stationary supports
and nonpositive targets, zero velocity is feasible. An exact projection then
cannot increase kinetic energy relative to the trial. Check restoring targets,
solver errors and nonlinear drift before interpreting work as dissipation.

### Sampled-stretch force barrier

`distortion.dc_mode="force"` adds a barrier potential on the singular
stretches sampled at the material points. Define
$`d_i=\sigma_i(F)-r_{\min}`$ and $`\widehat d=r_{\mathrm{act}}-r_{\min}`$.
The stretch parameters $`r_{\min}`$ and $`r_{\mathrm{act}}`$ are set by
`distortion.dc_r` and `distortion.dc_r_act`. The base potential on
$`0\lt d\lt \widehat d`$ is

```math
b(d)=-(d-\widehat d)^2\log(d/\widehat d).
```

With $`0\lt d_f\lt \widehat d`$ set by `distortion.dc_d_floor`, its
continuation is

```math
\widetilde b(d)=\begin{cases}
0,&d\geq\widehat d,\\[0pt]
b(d),&d_f\leq d\lt \widehat d,\\[0pt]
b(d_f)+b'(d_f)(d-d_f),&d\lt d_f,
\end{cases}
\qquad
\Psi_b=\kappa_{\mathrm{dc}}\sum_i\widetilde b(d_i),\quad
\kappa_{\mathrm{dc}}=K+4\mu/3.
```

Below $`d_f`$, $`\widetilde b'`$ is constant and the potential stays
continuous. The load is $`-\partial\int\Psi_b\,dV_0/\partial u`$, with the
force-generating tensor

```math
-\kappa_{\mathrm{dc}}\sum_{i:d_i\lt \widehat d}
b'(\max(d_i,d_f))u_i\otimes v_i.
```

Here $`u_i,v_i`$ are the left and right singular vectors. Activity weights
both the load and the potential.

**What sampling can miss.** Consider the trilinear (Q1) map $`x=X`$, $`y=Y`$,
$`z=(1-X)Z`$ on $`[-1,1]^3`$. Its determinant $`J=1-X`$ vanishes at corners
with $`X=1`$. Yet the minimum stretch at the eight two-point Gauss samples
is about 0.359, above the default `distortion.dc_r_act` of 0.2. The barrier
stays inactive while the [whole-cell check](output.md#conditions-that-stop-a-run)
rejects the map.

### Corner-plane penalty

In impulse mode, `distortion.corner_force.enable` resists a corner's approach
to the plane through its three edge-adjacent neighbours. Let $`n`$ be the
plane's current unit normal oriented by the reference cell and
$`L_0=\ell_{\mathrm{dc},e}`$ the minimum distance between distinct reference
vertices. Here `distortion.dc_r` sets the activation $`r_c\gt 0`$, distinct
from the stretch barrier's $`r_{\mathrm{act}}`$. Define

```math
g=n\cdot(x_a-x_b)-r_cL_0,\qquad
r_L=r_cL_0,\qquad \chi=-g/r_L.
```

The force is zero for $`g\geq0`$. An active pair has $`g\lt 0`$, a force of
magnitude $`f_c=K_e r_L\chi/\max(1-\chi,\epsilon)`$ along $`n`$, and the
potential $`U_c=K_e r_L^2\phi(\chi)`$, where $`\epsilon=1/1024`$,
$`\chi_c=1-\epsilon`$, and

```math
\phi(\chi)=
\begin{cases}
0,&\chi\leq0,\\[0pt]
-\chi-\log(1-\chi),&0\lt \chi\le\chi_c,\\[0pt]
\phi(\chi_c)+(\chi^2-\chi_c^2)/(2\epsilon),&\chi\gt \chi_c.
\end{cases}
```

Reactions at the plane nodes use signed barycentric weights of the
perpendicular projection. They preserve resultant and moment. The stiffness is

```math
K_e=\beta_{\mathrm{corner}}\,m_{\min,e}
       \left(\frac{2c_e}{\ell_{\mathrm{dc},e}}\right)^2.
```

Here $`\beta_{\mathrm{corner}}`$ is `distortion.corner_force.beta`, $`c_e`$
is the P-wave speed of the element material, and $`m_{\min,e}`$ is the
smallest initial nodal mass among its vertices after assembly over incident
elements. $`K_e`$ is in N/m. Reference corners already inside their
activation plane are excluded.

**Source** · [Distortion controls](../../imppy/regncontrol/distortion_control.py) ·
[Whole-cell correction](../../imppy/regncontrol/cell_impulse.py) ·
[Control configuration](configuration_reference.md#distortion)

## The explicit increment

Time advances by variable-step central difference, with lumped mass
$`M_L`$, previous interval $`h_{n-1}`$ and proposed interval $`h_n`$. At a
smooth force level,

```math
 v_{n+1/2}=v_{n-1/2}+\tfrac12(h_{n-1}+h_n)a_n,\qquad
 u_{n+1}=u_n+h_n v_{n+1/2}.
```

Startup sets $`h_{n-1}=0`$ for the initial half-step velocity update.
Constraint impulses may act before the displacement update.
[Trial checks](concepts.md#one-time-step) precede acceptance and output.

A force or mass discontinuity can split the velocity update between pre-event
and post-event accelerations. This requires undamped nodal contact and
retained orphan inertia (`erosion.orphan_node_treatment="retain"`).
A force barrier, corner force, hourglass control or rigid-body runtime
precludes the split. Undamped geometric deletion without a guaranteed positive map
uses the [joint motion/removal event](#contact-work-at-removal).

**Source** · [Velocity update and constraints](../../imppy/regncontrol/runtime.py) ·
[Advance implementation](../../imppy/solver.py)

### Frozen-system step bounds

For a frozen undamped system at constant step $`h`$, positive stiffness modes
require $`h^2\lambda_{\max}\lt 4`$, where $`\lambda_{\max}`$ bounds the
mass-scaled stiffness eigenvalues [s⁻²]. Live
[step selection](configuration_reference.md#time) also handles damping,
active constraints, step changes and accepted events, at their declared time
levels.

**Contact.** The solver compares nodal blocks without summing absolute
tangent entries. For nodal vector blocks $`z_i`$, stiffness $`\mathsf K`$,
symmetric entrywise-nonnegative $`B`$ and $`r_i=\sum_jB_{ij}`$, require

```math
z^T\mathsf Kz\le\sum_{ij}B_{ij}\lVert z_i\rVert\lVert z_j\rVert
       \le\sum_i r_i\lVert z_i\rVert^2.
```

Then each real mass-scaled eigenvalue is bounded by
$`\max_{i,k\;\mathrm{free}}(r_i/m_{ik})`$, for the diagonal mass $`m_{ik}`$
of free component $`k`$ at node $`i`$. Pair rows add. The comparison covers
only terms dominated by $`B`$, including the assembled friction, frame
rotation and [onset terms](#first-contact-within-an-increment). Even with
finite comparison rows, an undamped nonsymmetric tangent with complex
eigenvalues admits no stable positive central-difference step.

**Estimated rows.** Corner force or `time.dt_composite.enable` activates
finite-difference estimates of contact curvature. These rows provide no
guaranteed upper bound. The corner-force derivative itself is analytic.

### Variable-step scope

Assume fixed positive mass, fixed symmetric positive-semidefinite stiffness,
a valid fixed comparison bound $`L`$ and no damping. Let $`\gamma`$ be
`time.cfl_safety` with $`0\lt \gamma\lt 1`$. Starting with
$`h_{\mathrm{first}}^2L\leq4\gamma^2`$, nonincreasing steps satisfy in exact
arithmetic

```math
H_n\leq\frac{H_0}{1-\gamma^2},\qquad
w_n=v_{n-1/2}+\frac{h_{n-1}}2a_n.
```

Here $`H_n=\tfrac12w_n^TM_Lw_n+\tfrac12u_n^T\mathsf Ku_n`$ uses the
synchronous velocity. The bounded-growth controller enforces the same
cumulative amplification ceiling, startup included. Damping, contact
switching, plasticity, removal and changing operators are outside this
result, even at constant step.

**Source** · [Timestep selection and sequence bounds](../../imppy/regncontrol/stability.py)

## Work and model diagnostics

IMPPY tracks plastic work, strain energy, dissipation, constraint work and
removed energy separately. The [observation times](output.md#observation-times-and-meanings)
differ by quantity.

- Displacement and stress use accepted endpoints.
- Kinetic energy uses half-step velocities.
- Deferred internal work closes at the next force evaluation or, for the
  last interval, at successful finalization.

[Energy reconstruction](output.md#energy-reconstruction) includes the
work-split residual. Agreement with the unsplit sum therefore gives no
independent conservation check. Assess energy drift, the work residual on
closed intervals and momentum balance with their recorded coverage.

**Source** · [Work account](../../imppy/regncontrol/work.py) ·
[Reporting definitions](../../imppy/reporting/diagnostics.py) ·
[Observation API](../../imppy/solver.py)

## Model boundaries

Use these limits alongside the [numerical assessments](concepts.md#judging-a-result)
when interpreting a run.

### Material response

- **Strong compression.** Both laws use a fixed bulk modulus without a shock
  equation of state. [Pressure continuation](#strength-return-and-pressure)
  enters `stability_reasons`. The [hypoelastic floor](#hypoelastic-mean-stress)
  has separate rules for cell means, material-hourglass points and thermal
  expansion. Read these reasons separately from point-level `model_validity`.
- **Heating.** The [adiabatic update](#thermal-evolution) includes plastic
  work, damage and optional reversible expansion. It omits conduction,
  interfacial heat transfer, latent heat, liquid mechanics and heat from
  friction or numerical viscosity.
- **Removal.** Collapse, geometric erosion and fold removal can delete
  unfailed material. First-point damage deletion removes the rest of the
  cell too. Check the [removed mass, momentum and work](output.md#removed-material-and-projectile-averages)
  together with the orphan-node treatment, which controls retained inertia.

### Mesh and stabilization

- **Linear tetrahedra.** Near-isochoric plastic flow can lock TET4. Changing
  `model.irs_order` leaves interpolation unchanged. No scope flag detects
  locking. Compare with a hexahedral mesh because two tetrahedral meshes
  alone cannot rule it out.
- **Physical hourglass control.** Independent yield limits can
  [overpredict bending](#physical-mode-bending-estimate). Skew and combined
  modes affect the response. Modal dissipation leaves temperature, plastic
  strain and damage unchanged. Compare with standard integration and refine
  through the thickness. A large hourglass-work share can reflect bending.
- **Material hourglass control.** In combined plastic states, enhanced modes
  cannot relax both lateral strains independently. Plane stress is approximate
  and skew matters. Compare with standard integration.

### Interfaces and contact

- **Bonded assemblies.** Shared plate, flange and shaft nodes enforce an intact
  bond. One target card covers every region. There is no separate joint or
  interface failure law.
- **Nodal contact.** Only constrained nodes act against opposing faces.
  Face or edge crossings without node entry, projectile-to-projectile contact
  and target self-contact produce no force. Resolve the contact zone with
  constrained nodes. [Projection guarantees](#search-and-exposed-boundary-continuation)
  depend on the search.
- **Reverse ownership (`plate_slave`).** The search screens nearby target
  nodes at each step. Projectile nodes can cross target faces. The
  exposed-boundary proof covers only the stated facet-interior cases and
  excludes general self-intersection.
- **Several projectiles.** Instances share shape, material and speed and must
  remain separate. The monitor averages velocity and displacement and sums
  work and impulse. The VTK `projectile_instance` field distinguishes instances.

### Interpreting refinement

Vary mesh resolution and step size separately to distinguish spatial and
temporal effects. Two levels cannot establish asymptotic convergence order.
Also assess sensitivity to contact penalty and stabilization. Use the
[output guide](output.md#reading-a-result) to check coverage and
[stopping conditions](output.md#conditions-that-stop-a-run).
