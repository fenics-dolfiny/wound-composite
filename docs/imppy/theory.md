# Theory and formulations

IMPPY advances large-deformation solids with explicit finite elements and
lumped nodal inertia. This page states the equations it solves: it connects
the material laws, the contact law and the numerical controls to the discrete
momentum balance they act on.

For a first picture of how these pieces work together in a run, read
[How IMPPY runs a case](concepts.md). The
[configuration reference](configuration_reference.md) defines the controls
named here, and the [output guide](output.md) defines the recorded quantities
and checks.

The page goes from the model to the algorithm:

1. [Kinematics](#kinematics-and-momentum-balance) and [cell integration](#integration-over-the-cell).
2. [Constitutive response](#constitutive-update), [thermal evolution](#thermal-evolution) and [damage/removal](#damage-and-material-removal).
3. [Contact](#nodal-penalty-contact), [stabilization](#numerical-stabilization) and [distortion control](#distortion-control).
4. [Time advancement](#the-explicit-increment), [work accounting](#work-and-model-diagnostics) and [model boundaries](#model-boundaries).

Most sections end with links to the source files that implement them.

## Conventions and measures

**Units and notation.** Inputs use SI units, and $`\log`$ is the natural
logarithm. A Gauss point (GP) is a material integration point. Symbols
defined within a section apply to that section.

**Tensors.** Six-component symmetric tensors use the order
`(xx, yy, zz, xy, yz, xz)` with **tensorial shear**: double contractions
weight each shear product twice. For full tensors,
$`A:B=\mathrm{tr}(A^TB)`$ and $`\lVert A\rVert_F^2=A:A`$.
For a tensor $`A`$, $`\mathrm{sym}(A)=(A+A^T)/2`$,
$`\mathrm{skw}(A)=(A-A^T)/2`$, and
$`\mathrm{dev}(A)=A-\mathrm{tr}(A)I/3`$, where $`I`$ is the identity.

**Signs.** Mean stress is positive in tension; the compression-positive
pressure is its negative. Contact normal-force magnitudes are positive in
compression.

| Symbol                                                              | Meaning                                                                                                                                                                  |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| $`F`$, $`J=\det F`$                                                 | Deformation gradient and local volume ratio; both dimensionless.                                                                                                         |
| $`w_q^0`$, $`V_e^0`$                                                | Reference quadrature volume and cell volume [m³]; neither includes density or activity.                                                                                  |
| $`p`$, $`s`$                                                        | Constitutive mean and deviatoric Cauchy stress [Pa], before damage degradation.                                                                                          |
| $`T`$, $`T_{\mathrm{room}}`$, $`T_{\mathrm{melt}}`$                 | Absolute, reference and melting temperatures [K].                                                                                                                        |
| $`q`$                                                               | Quadrature sums: point index; plasticity: von Mises equivalent stress.                                                                                                   |
| $`h_n`$ / $`h_e`$ / $`h_{\mathrm{ref}}`$                            | Time-integration interval / element length / reference length.                                                                                                           |
| $`\rho_0`$, $`c`$                                                   | Reference density [kg/m³] and material dilatational (P-wave) speed [m/s].                                                                                                |
| $`\mu`$, $`\lambda`$, $`K`$                                         | Shear modulus, Lamé constant and bulk modulus [Pa], derived from the card's Young's modulus and Poisson ratio. The discrete stiffness operator is written $`\mathsf K`$. |
| $`\varepsilon_{\mathrm{cap}}`$, $`\dot\varepsilon_0`$, $`\alpha_T`$ | The material card's hardening cap, reference plastic-strain rate and thermal expansion coefficient.                                                                      |
| $`\theta_{\max}`$                                                   | `model.thermal.theta_max`, the normalized (homologous) temperature cap.                                                                                                  |
| $`\delta`$ / $`g_0`$                                                | Contact penetration / onset offset.                                                                                                                                      |
| $`K_n`$ / $`\beta`$                                                 | Contact normal penalty stiffness, defined in [Nodal penalty contact](#nodal-penalty-contact) / its multiplier `contact.kn_beta`.                                         |
| $`K_t`$                                                             | Tangential contact stiffness: `contact.friction.penalty_factor` times $`K_n`$.                                                                                           |
| $`P_t=I-n\otimes n`$                                                | Projection onto the tangent plane.                                                                                                                                       |

## Kinematics and momentum balance

Internal forces are assembled on the reference configuration.

**Kinematics.** With reference coordinates $`X`$ and displacement $`u`$, the
current coordinates are $`x=X+u`$, the deformation gradient is
$`F=I+\nabla_X u`$, and $`J=\det F`$. With Cauchy stress $`\sigma`$, the
first Piola stress for a regular deformation is
$`P=J\sigma F^{-T}=\sigma \mathrm{cof}(F)`$. The velocity is $`v=\dot u`$ and
the acceleration is $`a=\dot v`$; the spatial strain rate and spin are
$`D=\mathrm{sym}(\nabla_xv)`$ and $`W=\mathrm{skw}(\nabla_xv)`$.

**Quadrature.** For shape functions $`N_a`$ and dimensionless reference-cell
coordinates $`\xi`$, let $`A_0=\partial X/\partial\xi`$. Mapped quadrature
uses $`\nabla_X N_a=A_0^{-T}\nabla_\xi N_a`$ and
$`w_q^0=\widehat w_q\det A_0(\xi_q)`$, where $`\widehat w_q`$ is a
dimensionless reference-cell weight.

**Internal force.** With the mechanical stress taken after damage
degradation, a cell with activity $`\alpha_e\in[0,1]`$ contributes

```math
 f_{\mathrm{int},a}^{(e)}
 =\alpha_e\sum_q w_{eq}^0 P_{eq}\nabla_X N_a(X_{eq}).
```

**Momentum balance.** $`M_L`$ is the diagonal nodal inertia. On the free
coordinates, $`M_L a=f_{\mathrm{rhs}}`$: the assembled right-hand side
includes contact, the numerical controls and the negative internal force. A
control that is assembled as a stress is already part of that internal force.
The initial physical lumped mass is $`m_a=\int_{\Omega_0}\rho_0 N_a\,dV_0`$;
removal and the numerical inertia treatments have separate accepted-state
accounts.

Implementation: [array operators](../../imppy/fem/operators.py) ·
[Mass assembly](../../imppy/fem/mass.py) ·
[Force assembly](../../imppy/fem/forces.py)

## Integration over the cell

`model.irs_order` selects the material quadrature, not the displacement
interpolation. The interpolation is linear on TET4, trilinear on HEX8, and
linear-triangular times linear-axial on WEDGE6. Mass has a separate rule; the
consistent-matrix option row-sums that matrix to a diagonal inertia rather
than solving a coupled mass system.

| Volume cell | One-point (`model.irs_order=0`) | Standard (`1`) | Higher quadrature (`2`) | Mass points |
| ----------- | ------------------------------: | -------------: | ----------------------: | ----------: |
| HEX8        |                               1 |              8 |                      27 |           8 |
| WEDGE6      |                               1 |              6 |                      18 |           6 |
| TET4        |                               1 |              1 |                       1 |           4 |

**One-point integration** uses `uniform_gradient=True` in
[`build_geometry`](../../imppy/fem/operators.py): the material point receives the
integrated reference volume and the volume-averaged reference gradients,

```math
 V_e^0=\sum_m w_m^{\mathrm{mass}},\qquad
 \overline{\nabla_X N_a}
 =\frac{\sum_m w_m^{\mathrm{mass}}\nabla_X N_a(X_m)}{V_e^0}.
```

Here $`m`$ indexes the mass-rule samples and $`w_m^{\mathrm{mass}}`$ is a
mapped volume weight. On a warped cell, this gradient can differ from the
centroid gradient.

**Tetrahedra.** For affine TET4, $`F`$ is constant, so one material point
suffices for uniform material data and initial state. This does not cure
plastic locking; see [model boundaries](#model-boundaries).

Implementation: [geometry and mass rules](../../imppy/fem/operators.py) ·
[Material rules](../../imppy/fem/quadrature.py)

### Element geometry measures

IMPPY measures the geometry of a cell at three levels, and the checks built
on them are not interchangeable.

The first level is an element mean.
[`ElementMeasures`](../../imppy/fem/runtime.py) computes the dimensionless
observation

```math
 J_e^{\mathrm{obs}}=\frac{\sum_q w_{eq}^0J_{eq}}{V_e^0}.
```

`element_J_min` is its minimum over the cells with positive activity. The
weights and the reference volumes are not activity-scaled. With
uniform-gradient one-point integration,
$`J_e^{\mathrm{obs}}=\det\overline F_e`$, where $`\overline F_e`$ uses the
averaged reference gradients above. For a nonaffine deformation, this can
differ from the actual geometric ratio of current to reference volume.

The geometry checks measure different quantities:

| Check          | Quantity                                                  | Abort setting                    |
| -------------- | --------------------------------------------------------- | -------------------------------- |
| Element mean   | Material-quadrature mean $`J_e^{\mathrm{obs}}`$           | `limits.abort.j_abort_min`       |
| Material point | Minimum pointwise $`J`$                                   | `limits.abort.j_gp_abort`        |
| Whole cell     | Guaranteed Jacobian-ratio lower bound throughout the cell | `limits.abort.cell_jacobian_min` |

Passing a mean or a point check does not imply a whole-cell pass. Numerical
removal needs its own geometric witness, which need not be a material point.

## Constitutive update

The von Mises (J2) models update the effective stress with an elastic trial
followed by a plastic return. The equivalent stress is
$`\sigma_{\mathrm{eq}}=\sqrt{3s:s/2}`$; the flow law uses the accumulated
plastic strain, the plastic-strain rate and the temperature of the increment.
The mean stress follows the volume change of the cell. Write
$`\Delta t_n=h_n`$ for the [time increment](#the-explicit-increment).

The reference-volume element average of a point quantity $`a_q`$ is

```math
\langle a\rangle_e^0=\frac{\sum_q w_q^0 a_q}{\sum_q w_q^0};
```

in particular, $`\bar J=\langle J\rangle_e^0`$.

Effective stress describes the undamaged material.
[Damage degradation](#damage-and-material-removal) converts it into the
mechanical stress used in force assembly.

### Strength, return and pressure

Two constitutive paths share the Johnson–Cook flow stress: a hypoelastic
radial return and a multiplicative finite-strain return.

#### Objective trial stress

For `model.constitutive_model="hypo"`, the trial stress is

```math
s_{\mathrm{trial}}=\mathrm{dev}\!\left(
\Delta R\,s_n\,\Delta R^T+2\mu\,\mathrm{dev}(E_\Delta)\right).
```

The relative deformation is $`f_\Delta=F_{n+1}F_n^{-1}=V_\Delta Q_\Delta`$,
where $`V_\Delta`$ is its positive left stretch and $`Q_\Delta`$ its proper
rotation. The spatial strain increment is $`E_\Delta=\log V_\Delta`$. The two
stress rates differ in the rotation $`\Delta R`$:

- Green–Naghdi (`model.stress_rate="gn"`) uses the total-polar increment
  $`\Delta R=R_{n+1}R_n^T`$, where $`F=RU`$ has rotation $`R`$ and right
  stretch $`U`$.
- Jaumann (`"jaumann"`) uses $`\Delta R=Q_\Delta`$.

In the small-step limit, $`E_\Delta/\Delta t_n\to D`$ and
$`(Q_\Delta-I)/\Delta t_n\to W`$, so the two choices retain their distinct
continuous stress rates. A finite rigid rotation gives $`V_\Delta=I`$: the
old stress rotates without a strain or pressure increment.

**Objectivity.** Under independent observer rotations $`O_n,O_{n+1}`$, the
increments transform as $`E'_\Delta=O_{n+1}E_\Delta O_{n+1}^T`$ and
$`\Delta R'=O_{n+1}\Delta R O_n^T`$. The trial stress and the isotropic
radial return have the same covariance. The viscosity and hourglass
increments use the step velocity instead: they are objective as rates,
without this two-endpoint property. The material-hourglass law adds
$`\Gamma v\,\Delta t_n`$ on the cell's end-of-step polar axes at its eight
points; these increments vanish for a rigid step.

Implementation: [material increment](../../imppy/constitutive/increment.py) ·
[Corotated trial](../../imppy/fem/kinematics.py)

#### Johnson–Cook strength and radial return

The Johnson–Cook strength uses a hardening cap, a reference-rate clamp and a
step-frozen thermal multiplier $`S_T`$:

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

The hardening cap $`\varepsilon_{\mathrm{cap}}`$ changes the flow curve, not
the accumulated strain. A card's fitted strain range (`eqp_calibration_max`)
is observed and reported; it does not change the law.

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

Without thermal expansion, the mean stress integrates the volume change of
the cell:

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

The floor is a **stress** threshold. From zero pressure at the reference
volume, without a prior clamp, it is reached at
$`\bar J=\exp(\log J_c/J_c)`$, about 0.018 for $`J_c=0.3`$. Retained material
points in solver runs must satisfy $`J\ge`$ `limits.abort.j_gp_abort`
(default 0.05), so with both defaults the cell pressure cannot reach the
floor. Three qualifications apply:

- This bound does not cover the material-hourglass eight-point pressures:
  past the floor they are counted, not held.
- Other permitted floors, or loaded histories, can engage the safeguard;
  every engagement is counted.
- Invalid included endpoints reject the increment; removed or
  removal-selected cells supply no volume history to the survivors.

Thermal expansion uses a state law instead,
$`p=K\log(\bar J/\bar H)`$, with
$`\bar H=\langle(1+\alpha_T(T-T_{\mathrm{room}}))^3\rangle_e^0`$.
At or below $`K\log J_c/J_c`$, this thermal state is rejected rather than
clamped.

#### Multiplicative return

`model.constitutive_model="hyper"` splits $`F=F_eF_p`$ into elastic and
plastic deformation gradients in the athermal model, and stores
$`C_p^{-1}=F_p^{-1}F_p^{-T}`$. Its isochoric elastic tensor is
$`\bar b_e=J^{-2/3}F C_p^{-1}F^T`$; this bar removes the volume change, and
does not denote an element average. The athermal elastic potential and
stresses are

```math
\Psi=U(\bar J)+\frac{\mu}{2}(\mathrm{tr}(\bar b_e)-3),\qquad
U(J)=\frac K2(\log J)^2,\qquad
p=U'(\bar J),\qquad s_q=\frac{\mu}{J_q}\,\mathrm{dev}(\bar b_{e,q}).
```

Below $`J_c`$, $`U`$ continues linearly with slope $`p_c=K\log J_c/J_c`$,
giving $`p=p_c`$. Isotropic thermal expansion changes only the volumetric
ratio, as described [below](#thermal-evolution).

The yield test uses the Cauchy equivalent stress. A bounded sequence of
exponential-map rays updates the plastic metric in the trial principal axes,
and each ray freezes its flow direction. This nonlinear return differs from
the hypoelastic relation above. An unresolved local return rejects the trial.

Implementation: [flow law](../../imppy/constitutive/johnson_cook.py) ·
[Radial return](../../imppy/constitutive/hypo_return.py) ·
[Finite-strain return](../../imppy/constitutive/multiplicative.py)

### Plastic work and stored energy

The Johnson–Cook work integral holds the rate and the temperature of the
increment fixed while it integrates the hardening. Its effective plastic-work
density $`\Delta w_{p,q}^{\mathrm{eff}}`$ is per **current** volume. For an
included point, the recorded mechanical work is

```math
\Delta W_{p,q}=w_q^0 a_q\max(J_q,J_{\min})
 (1-D_{d,q}^{n})\,\Delta w_{p,q}^{\mathrm{eff}}.
```

Here $`a_q`$ is the cell activity, $`D_{d,q}^{n}`$ the previously accepted
degradation and $`J_{\min}`$ the `limits.floors.j_min` volume-weight floor.
This work is in joules. The output `plast_work` is its global cumulative sum;
`internal_work_remainder` is derived from the work balance instead.

Stored energy differs between the two models. The multiplicative
stored-energy densities are already per **reference** volume, so their
integration needs no extra $`J`$. Hypoelasticity reports the current-volume
quadratic estimate $`p^2/(2K)+s:s/(4\mu)`$. Its deviatoric law has no stored
potential: a closed elastic cycle with rotating stretch axes can leave
deviatoric stress. This energy is therefore an approximate diagnostic, not an
exactly work-conjugate finite-strain potential.

Implementation: [energy kernels](../../imppy/constitutive/energy.py)

### Thermal evolution

Adiabatic coupling evaluates the material return at the previously accepted
temperature, and then corrects the temperature. The deposited heat density is

```math
Q=\beta_T\Delta w_p^0+\beta_d\Delta Y,
```

where $`\beta_T`$ and $`\beta_d`$ are `model.thermal.beta` and
`model.thermal.damage_heat_fraction`. The plastic-work increment
$`\Delta w_p^0`$ and the released damage energy $`\Delta Y`$ are per
reference volume, before activity and quadrature weighting.

**Without expansion**, $`\rho_0 c_p\Delta T=Q`$, with the card's specific
heat $`c_p`$.

**With expansion**, use the cell means $`x=\bar J/\bar H`$, not the mean of
pointwise volume ratios. The effective volume potential is per reference
volume, and its derivative with respect to $`\bar J`$ gives the mean stress:

| Model                    | Volume potential $`\Psi_{\mathrm{vol}}`$ | Mean stress $`p`$ |
| ------------------------ | ---------------------------------------- | ----------------- |
| Multiplicative (`hyper`) | $`U(x)`$                                 | $`U'(x)/\bar H`$  |
| Hypoelastic (`hypo`)     | $`K\bar H(x\log x-x+1)`$                 | $`K\log x`$       |

Here $`\bar H`$ is the mean thermal volume factor defined in the
[pressure law](#hypoelastic-mean-stress); $`U`$ retains its compression
continuation. Apply the [damage split](#damage-and-material-removal) to this
potential.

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

Implementation: [thermoelastic derivatives](../../imppy/constitutive/thermoelastic.py) ·
[Thermal update](../../imppy/constitutive/thermal.py) ·
[Thermal configuration](configuration_reference.md#thermal-evolution)

#### Melt as damage

At the card's melt temperature, the default
`model.thermal.melt_treatment="abort"` rejects the update. The alternative,
`"damage"`, is a solid-degradation surrogate, without latent heat or liquid
mechanics. A point is eligible only in a deformable, damage-enabled body with
a complete fracture card; rigid projectiles and the Taylor anvil are
excluded.

A melted point reaches $`D_d=1`$ with deletion enabled, or 0.99 without, and
so retains 0% or 1% of its deviatoric support. The failed-point rule can
still retain the cell. Compression remains undegraded, and tensile pressure
uses the mean remaining support. For eight equal-weight points with one
molten point, that factor is 0.87625 without deletion, or 0.875 with deletion
while the cell remains. A hot point that is already at its damage target does
not itself abort the run.

## Damage and material removal

Ductile damage has two stages on both constitutive paths: Johnson–Cook
initiation, then fracture-energy degradation of the stress. A separate
removal rule decides when a cell becomes inactive.

Two histories are kept apart: the initiation index $`\omega`$ and the
stiffness degradation $`D_d`$. Initiation uses the triaxiality and
damage-rate conventions of the card, independently of the rate clamp of the
strength law.

### Initiation

For the effective stress, the triaxiality is $`\eta=p/\sigma_{\mathrm{eq}}`$,
positive in tension. The Johnson–Cook failure-strain formula is

```math
\varepsilon_f=[D_1+D_2\exp(D_3\eta)]\,R(r)\,(1+D_5\theta_*),\qquad
r=\dot{\bar\varepsilon}_p/\dot\varepsilon_{0,d}.
```

The damage card supplies the constants $`D_1,\ldots,D_5`$, the reference rate
$`\dot\varepsilon_{0,d}`$ and its rate-factor convention:

| Damage rate law             | $`R(r)`$               |
| --------------------------- | ---------------------- |
| `johnson-cook-1985-clamped` | $`1+D_4\log\max(r,1)`$ |
| `johnson-cook-1985-raw`     | $`1+D_4\log r`$        |
| `borvik-2001-power`         | $`(1+r)^{D_4}`$        |

When $`D_4=0`$, all three rate factors are one, including at zero rate.
The raw logarithmic law requires $`r\gt 0`$ when $`D_4\ne0`$.

**Conventions and guards.** Input conversion puts $`D_3`$ in the
tension-positive Johnson–Cook convention; Abaqus uses the opposite parameter
sign. Numerical guards clip $`\eta`$ to $`[-50,50]`$ and cap the exponential
argument at 700. A flowing point with a nonfinite or nonpositive
$`\varepsilon_f`$ rejects the trial.

**Accumulation.** For increment-frozen $`\varepsilon_f`$,
$`\omega_{n+1}=\min(1,\omega_n+\Delta\bar\varepsilon_p/\varepsilon_f)`$.
An increment that crosses one is split into a pre-initiation and a
post-initiation portion.

Implementation: [initiation and rate conventions](../../imppy/constitutive/damage.py)

### Fracture-energy evolution

After initiation, exponential degradation is driven by the effective plastic
work per reference volume:

```math
D_{d,n+1}=1-(1-D_{d,n})
 \exp\!\left(-\frac{h_e}{G_f}\Delta w_{\mathrm{post}}^0\right),
\qquad h_e=(V_e^0)^{1/3}.
```

$`G_f`$ is the fracture energy per area, in J/m², and
$`\Delta w_{\mathrm{post}}^0`$ is the effective plastic work of the
post-initiation portion, in J/m³. This driver is converted to reference
volume before degradation; it is not the damage-degraded mechanical work
recorded as `plast_work`.

Along continuous softening the law gives
$`h_e(1-D_d)\,d w_{\mathrm{post}}^0=G_f\,dD_d`$. So $`G_f`$ controls the
degraded plastic work per reference crack area, not the stored elastic energy
that damage releases; that release is recorded separately as `damage_dissip`.

### Stress and stored-energy degradation

The effective stress $`s+pI`$ gives the mechanical stress

```math
\sigma_{\mathrm{mech},q}
  =(1-D_{d,q})s_q+
   \left(\overline{1-D_d}_e\,p_q^+ + p_q^-\right)I,
\quad p^+=\max(p,0),\quad p^-=\min(p,0).
```

Here $`\overline{1-D_d}_e=\langle1-D_d\rangle_e^0`$. The parts of the stress
degrade differently: deviatoric degradation is local, tensile pressure uses
the cell mean, and compression is undegraded. The stored deviatoric and
tensile-volume energy components use the same linear remaining-stiffness
factors, and compression remains intact. Cell activity is applied separately,
during force assembly.

Finite-step mechanical work and plastic heating freeze the previously
accepted damage, so the coupling remains first order even with an exact local
exponential update.

### Cell removal

With damage deletion enabled, reaching $`D_d=0.99`$ triggers the jump to one;
without it, the degradation is capped at 0.99. The failed-point count needed
to remove a cell is `erosion.element_deletion.min_failed_points`.

Damage, point collapse and geometric erosion are different removal criteria.
Accounting for the removed mass and work does not remove their effect on
support or on momentum transfer. Retained cells normally need a whole-cell
pass.

Under plate-only geometric erosion (`erosion.geometric.bodies="plate"`), the
[projectile-fold rule](configuration_reference.md#projectile-fold-rule)
removes confirmed nonpositive-$`J`$ folds but retains unresolved or
unconfirmed cells. Those retained cells add a stability reason; removed folds
add none. The point collapse checks still apply; see the
[conditions that stop a run](output.md#conditions-that-stop-a-run).

Implementation: [damage law](../../imppy/constitutive/damage.py) ·
[Mechanical stress](../../imppy/fem/material.py) ·
[Accepted removal](../../imppy/fem/transactions.py)

#### Contact work at removal

Removing a cell under a loaded contact needs care, because the old boundary
may no longer supply a valid contact force.

With undamped contact, a selected geometric deletion uses a **joint
motion/removal event** if the old map is not guaranteed positive. The test
applies the whole-cell lower bound at zero, rather than
`limits.abort.cell_jacobian_min`, to the cells selected for removal. An
undecided result selects the joint event without stopping the run; otherwise
the ordinary removal path applies. This decision is independent of the other
restrictions on splitting the ordinary velocity update.

A folded cell may not admit an old-boundary endpoint force. The joint event
therefore transfers the valid left spring state to the post-removal boundary,
which must pass the ordinary contact checks. The next velocity update uses its new force
and its checked stiffness rows. The event quadrature becomes first order; the
endpoint force laws remain unchanged.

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
`numerical_work`. A tangential return here is removal loss, not sliding
friction. The event work and the step bound of the new contact set are
separate checks; neither establishes stability under changing contact
operators.

## Nodal penalty contact

Contact is evaluated at selected boundary nodes against the faces of the
opposing body. The sampled node is the **slave**; the opposing face is the
**master**. `contact.role="bullet_slave"` samples projectile nodes against
the target; `"plate_slave"` samples target nodes against the projectile. Only
one direction supplies forces.

A finite penalty permits penetration, and changing the sampled side can
change the discrete response.
[Direction and search settings](configuration_reference.md#contact)

### Reference stiffness

The penalty stiffness is derived from the elastic stiffness of the elements
on both sides. For vertex $`a`$ of reference cell $`\Omega_{0,e}`$, the
elastic nodal block is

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

Each active incident cell contributes once; $`\ell_e(n_s)`$ is its reference
extent along $`n_s`$. For the master owner cell $`m`$, let $`\bar D_m`$
average its vertex blocks. Its stiffness per area and the pair coefficient
are

```math
k_m=\frac{n_m^T\bar D_m n_m}{V_m^0/\ell_m(n_m)},\qquad
K_n=\beta\,\frac{K_s k_m}{K_s/A_s+k_m}.
```

Here $`\beta`$ is `contact.kn_beta`; $`K_s`$ and $`K_n`$ are in N/m,
$`k_m`$ in N/m³ and $`A_s`$ in m². Thus $`K_n`$ is the $`\beta`$-scaled
series combination of $`K_s`$ and $`k_m A_s`$: a numerical, element-based
stiffness rather than an exact body compliance. $`A_s`$ differs from the
boundary tributary area in the
[contact-area output](output.md#numeric-file-columns). A retained orphan
without active incident cells uses its carried reference support.

Implementation: [reference blocks](../../imppy/contact/surface.py) ·
[Pair scale](../../imppy/contact/law.py) · [Penalty assembly](../../imppy/contact/setup.py)

### Normal spring and contact history

Let the unit normal $`n`$ point out of the master body, $`\delta\geq0`$ be
the raw penetration, and $`g_0\geq0`$ the unloaded overlap offset. The
elastic compression is $`z=[\delta-g_0]_+`$, giving

```math
f_n=K_n z,\qquad U_n=\tfrac12K_n z^2,\qquad [a]_+=\max(a,0).
```

The spring carries a history, under these rules:

- Only a resolved swept approach loads a new spring. An unswept initial
  overlap enters $`g_0`$ and starts unloaded.
- A loaded facet change retains $`K_n`$ and $`g_0`$; the offset may adjust at
  zero compression.
- Removal transfers or closes the spring, with its own work account.
- Unresolved loaded geometry rejects the step rather than erasing the
  history.

Implementation: [episode history](../../imppy/contact/state.py) ·
[Removal accounting](#damage-and-material-removal)

### Approach damping

Let $`v_{\mathrm{rel}}`$ be the slave velocity minus the interpolated master
velocity, and $`v_n=n\cdot v_{\mathrm{rel}}`$. Damping acts on approach only:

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

Implementation: [damping scale](../../imppy/contact/setup.py)

### Tangential spring and friction

Friction is an elastic tangential spring, limited by a Coulomb disk. Write
$`K_t=\beta_tK_n`$, where $`\beta_t`$ is `contact.friction.penalty_factor`.

**Trial.** Transport the stored elastic tangential slip [m] into the current
plane to obtain $`\bar\xi_t`$. A resolved normal rotation uses rotational
transport; a missing previous normal, or nearly parallel/antiparallel
normals, use projection, which can reduce the slip norm and energy. For
$`K_t\gt 0`$, prepared relative displacement $`d`$ and
$`P_t=I-n\otimes n`$, the trial is

```math
\xi_{\mathrm{tr}}=\bar\xi_t+\alpha P_t d,\qquad
f_t^{\mathrm{tr}}=-K_t\xi_{\mathrm{tr}}.
```

Preparation removes the material-frame rotation. Eligible unchanged-facet
intervals also average the endpoint interpolation weights and the normal
transport, so $`d`$ differs from the raw slave-node displacement. Continuing
contact uses $`\alpha=1`$; [first contact](#first-contact-within-an-increment)
can use a smaller fraction.

**Coulomb limit.** The limit is $`f_{\mathrm{lim}}=\mu_f f_n`$, where
$`\mu_f`$ is `contact.friction.mu`: the normal spring force sets it.
`contact.friction.use_spring_only=false` uses $`f_{\mathrm{lim}}=\mu_f N`$
instead, but is rejected with both friction and damping positive. Without
damping, the two limits coincide.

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
$`\Delta D_f=f_{\mathrm{lim}}(1-r)\lVert\xi_{\mathrm{tr}}\rVert\geq0`$;
sticking gives zero. At removal, the loss from a shrinking friction disk is
removed contact energy instead. Assembly includes the reactions and the
material-frame rotation terms of the tangential history. Force-work
remainders and topology releases are accounted separately from sliding
dissipation.

Implementation: [point law and assembly](../../imppy/contact/law.py) ·
[Native law](../../imppy/contact/cpp/law.hpp) · [Slip transport](../../imppy/contact/state.py)

### First contact within an increment

When contact begins partway through a step, only the motion after the
crossing should load the tangential spring. For previous gap $`g_p\gt 0`$ and
current penetration $`\delta\gt 0`$, a resolved crossing gives

```math
\alpha=\frac{\delta}{g_p+\delta},\qquad
\tau_{\mathrm{toi}}=\frac{g_p}{g_p+\delta},\qquad
\alpha=1-\tau_{\mathrm{toi}}.
```

The fraction applies under these conditions: the previous observation must be
one step old, on the same face, with valid interpolation data, and its
material point, moved with the face, must be within
$`h_{\mathrm{contact}}/4`$ of the new closest point. Otherwise $`\alpha=1`$.
The fraction scales the tangential motion without a separate impact impulse;
the normal offset still controls the normal loading.

Differentiating the spring trial includes both $`P_t d`$ and $`\alpha`$.
The fraction derivative has a coefficient bounded by

```math
c_{\mathrm{onset}}=
K_t\lVert P_t d\rVert\frac{g_p}{(g_p+\delta)^2}.
```

At onset, this term enlarges the assembled-node and pair-oscillator step
bounds; the finite-motion term uses the preceding geometry and the current
weights. With positive friction, a rounded fraction that erases a positive
contact interval is rejected. These comparisons constrain step acceptance.

Implementation: [tangent bound](../../imppy/contact/tangent.py) ·
[native implementation](../../imppy/contact/cpp/tangent.hpp)

### Search and exposed-boundary continuation

Some searches reject a closest point that they cannot guarantee; the ordinary
candidate search uses its best point. Completion therefore does not guarantee
every projection (see the
[conditions that stop a run](output.md#conditions-that-stop-a-run) and the
[assessments at completion](output.md#assessments-at-completion)).

With `contact.role="plate_slave"`, self-overlap can bury a projectile face,
which leaves a target node inside the projectile with an opening gap to that
face. For a facet-interior query, an exposed-boundary replacement requires:

1. A containing cell identified by membership, within a cluster whose maps
   are shown one-to-one.
2. Exact rational checks on the binary64 coordinates showing competing
   cluster patches are farther and excluding other active cells from the
   possible nearest region.

Failure to establish a replacement stops the run. Unsupported cases include
new intersection edges, exposed-face edges/vertices and required cells with
unresolved one-to-one maps. A subdivision limit never grants acceptance.

The requesting evaluation returns no history and no forces; MPI gathers the
active projectile cells only for this exceptional check. The force,
spring-history and removal laws stay unchanged.

Implementation: [exposed-boundary check](../../imppy/contact/exposed.py) ·
[Normal law](../../imppy/contact/law.py) ·
[Contact setup](../../imppy/contact/setup.py) · [Contact state](../../imppy/contact/state.py)

## Numerical stabilization

Two kinds of stabilization act on the mesh. Hourglass control resists the
modes that one-point integration misses; viscosity acts on the resolved
strain rates. The laws below give unit-activity contributions, which assembly
scales by the cell activity.

### Hourglass stabilization

One-point HEX8 and WEDGE6 integration misses four and two hourglass modes
per direction, respectively; TET4 has none. `regularization.hourglass_control`
selects viscous, physical or material stabilization. On WEDGE6, all three
selections use the viscous law. `off` is rejected for one-point HEX8/WEDGE6
cells; affine TET4 is exempt.

All three laws apply the operator $`\Gamma`$ componentwise to the nodal
velocity. Its base vectors have mean-square entry one, and are then projected
orthogonal to the fields that are linear in the current coordinates. The HEX8
bases span the four classical $`\pm1`$ vectors; the forces depend on the
span.

#### Viscous control

The projected Flanagan–Belytschko law gives
$`f_h=-a_h\Gamma^T\Gamma v`$, with
$`a_h=0.1\rho_h c V_h^{2/3}/4\geq0`$. The scaling uses the mean map:
$`J_h=\det\overline F`$, $`V_h=|J_h|V_e^0`$ and $`\rho_h=\rho_0/|J_h|`$.
Here $`\overline F`$ comes from the uniform reference gradients, so $`V_h`$
can differ from the integral of $`\det F`$ in a distorted cell.

Thus $`v^Tf_h=-a_h\lVert\Gamma v\rVert^2`$, and the viscous force vanishes
for affine velocity fields on accepted regular cells. The factor 0.1 is
fixed. The damping of this law contributes to the timestep bound.

#### Physical control

On HEX8, corotational assumed-strain stabilization uses material-derived
elastic blocks and twelve stress amplitudes per cell. The modes use
plane-stress bending pairs and a uniaxial fourth mode. A radial flow-stress
limit supplies plastic dissipation, independently of the material stress at
the centroid. This keeps the stabilization active at yield, but it can
overpredict bending resistance, as the
[estimate below](#physical-mode-bending-estimate) illustrates. The elastic
step bound freezes the operator and omits the modal geometric stiffness.

#### Material control

On HEX8, material control starts with the physical elastic block. Plastic
activation then switches the cell permanently to constitutive histories at
eight Gauss points, coupled through enhanced modes and a cell equilibrium
solve. Visualization reconstructs the elastic field before this switch and
reads the eight committed points afterward.

This selection requires the hypoelastic Green–Naghdi (GN) path and rejects
thermal coupling, and the failed-point count must be one or all. The collapse
checks keep the full hexahedral Gauss-point geometry, despite the one-point
primary kinematics. Combined plastic states have the limitations stated in
[model boundaries](#model-boundaries). Assess the chosen stabilization as
part of the numerical model (see the one-point row of the
[conditions that stop a run](output.md#conditions-that-stop-a-run)).

#### Physical-mode bending estimate

A simple section shows how independent centroid and modal yield limits can
overpredict bending. Take an idealized rectangular section of width $`b`$,
depth $`H=nh`$ and $`n`$ equal layers of rectangular hexahedra. Assume
small-strain pure uniaxial bending, constant $`\sigma_y`$ and full saturation
of both contributions. The centroids supply
$`M_{\mathrm{mean}}=\sigma_y b h\sum_i|y_i|`$, with
$`y_i=(i-\tfrac12)h-H/2`$; each layer's mode adds $`\sigma_y b h^2/4`$.
Relative to $`M_p=\sigma_y bH^2/4`$,

```math
\frac{M_{\mathrm{mean}}+M_{\mathrm{hg}}}{M_p}=
\begin{cases}
1+1/n,&n\ \text{even},\\[0pt]
1+1/n-1/n^2,&n\ \text{odd}.
\end{cases}
```

The excess is 50%, $`2/9`$ (about 22%) and 25% for two, three and four
layers. These are analytical values under the stated assumptions, not general
mesh or impact errors: hardening, skew, combined loading and large rotation
can change the response.

Implementation: [projected vectors and viscous law](../../imppy/regncontrol/hourglass.py) ·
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
`regularization.bulk_visc.b2`; the quadratic coefficient is **squared**. The
reference length shared by both viscosities is
$`h_{\mathrm{ref}}=|\det A_0|^{1/3}`$ on the Basix unit cube, prism or
simplex. For affine HEX8, WEDGE6 and TET4 it equals $`(V_e^0)^{1/3}`$,
$`(2V_e^0)^{1/3}`$ and $`(6V_e^0)^{1/3}`$, respectively.

**Work.** Compression gives $`p_b\leq0`$ and a removed-power density
$`p_bt\geq0`$ per current volume. `viscous_dissip.bulk_viscosity` weights the
power of each force evaluation by half the preceding and half the following
interval. At removal, an old-boundary endpoint supplies the closing half when
it closes the interval; otherwise the removed cells contribute neither that
force nor its power.

The difference from the trapezoidal internal-force work includes the explicit
viscous lag

```math
\tfrac12\sum_n\Delta t_n\,f_{v,n}\cdot
 (v_{n+1/2}-v_{n-1/2}),
```

where $`f_{v,n}`$ has the internal-force sign. This lag enters the work
residual. Damping and geometric stiffness enter timestep selection; inverse
floors and a finite rate cap regularize the force and the bound consistently.

Implementation: [force](../../imppy/fem/forces.py) ·
[damping bound](../../imppy/fem/damping.py) · [work account](../../imppy/regncontrol/work.py)

### Strain-rate viscosity

Strain-rate viscosity is the alternative to bulk viscosity.
`regularization.strain_rate_viscosity.enable` requires bulk viscosity off and
`model.irs_order=1` or `2`, and it adds mesh-scaled compression and
deviatoric viscosity. Using $`D`$, $`t`$ and $`h_{\mathrm{ref}}`$ above, let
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
$`\max(J,J_{\mathrm{inv}})`$ for positive $`J`$; `limits.floors.j_inv_min`
sets $`J_{\mathrm{inv}}`$. Damping and geometric stiffness enter the step
bounds.

Its share of `numerical_work` uses the left-endpoint power times the interval
length. A nonnegative continuum power alone does not establish finite-step
passivity.

Implementation: [force and power](../../imppy/fem/forces.py) ·
[Damping bounds](../../imppy/fem/damping.py) · [Work terms](../../imppy/regncontrol/work.py)

## Distortion control

Distortion controls resist inversion; they do not replace fracture or
remeshing. Impulse mode corrects the velocity, while the force barrier and
the corner penalty add forces, work and timestep contributions.

The **whole-cell check** still runs with control off, and the
[removal/retention rules](#cell-removal) govern its exceptions. A successful
projection alone does not establish a whole-cell pass.

### Velocity projection

The optional `distortion.dc_mode="impulse"` finds the velocity closest to the
trial velocity, in the mass metric, that satisfies the distortion
constraints. On the free coordinates it solves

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

**Work.** The projection has signed kinetic work. With stationary supports
and nonpositive targets, zero velocity is feasible, so an exact projection
cannot increase the kinetic energy relative to the trial velocity. Restoring
targets, finite solver errors and nonlinear drift need separate checks;
control work is not automatically physical dissipation.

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

**What sampling can miss.** Sampling at material points can miss a bad
corner: the whole-cell check may reject a drift while every sampled stretch
exceeds `distortion.dc_r_act` and the barrier stays inactive (see the
[conditions that stop a run](output.md#conditions-that-stop-a-run)).

For example, the trilinear (Q1) map $`x=X`$, $`y=Y`$, $`z=(1-X)Z`$ on the
reference cube $`[-1,1]^3`$ has $`J=1-X`$. A corner at $`X=1`$ is singular,
but the minimum stretch at the eight two-point Gauss samples is about 0.359,
above the default activation of 0.2. The whole-cell check must reject that
map although the barrier is inactive.

### Corner-plane penalty

`distortion.corner_force.enable` adds a corner-to-plane force in impulse
mode: it resists motion of a cell corner toward the plane through its three
neighbouring vertices. Let $`n`$ be the reference-oriented current unit
normal through a corner's three edge-adjacent neighbours, and
$`L_0=\ell_{\mathrm{dc},e}`$ the minimum distance between distinct reference
vertices. Here `distortion.dc_r` sets the activation $`r_c\gt 0`$, which is
distinct from the GP barrier's $`r_{\mathrm{act}}`$. Define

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

Signed perpendicular-foot barycentric reactions on the plane nodes preserve
the resultant and the moment. The numerical stiffness is

```math
K_e=\beta_{\mathrm{corner}}\,m_{\min,e}
       \left(\frac{2c_e}{\ell_{\mathrm{dc},e}}\right)^2.
```

Here $`\beta_{\mathrm{corner}}`$ is `distortion.corner_force.beta`, $`c_e`$
is the P-wave speed of the element material, and $`m_{\min,e}`$ is the
smallest initial assembled nodal mass among its vertices, not an isolated
element contribution. $`K_e`$ is in N/m. Reference corners that are already
inside their activation plane are excluded.

Implementation: [distortion controls](../../imppy/regncontrol/distortion_control.py) ·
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
Constraint impulses may act before the displacement update. The trial
configuration and material update must pass their checks before the accepted
clock advances; output then samples the committed state at its configured cadence.
[One time step](concepts.md#one-time-step) lists the operations of a step in
order.

A supported force or mass discontinuity splits the velocity update between the pre-event
and post-event accelerations. This split requires undamped nodal contact,
retained orphan inertia (`erosion.orphan_node_treatment="retain"`), and no
force barrier, corner force, hourglass control or rigid-body runtime; other
paths do not use it. An undamped geometric deletion without a guaranteed
positive map uses the
[joint motion/removal event](#contact-work-at-removal) instead.

Implementation: [velocity update and constraints](../../imppy/regncontrol/runtime.py) ·
[Advance implementation](../../imppy/solver.py)

### Frozen-system step bounds

For a frozen undamped system at constant step $`h`$, positive stiffness modes
require $`h^2\lambda_{\max}\lt 4`$, where $`\lambda_{\max}`$ bounds the
mass-scaled stiffness eigenvalues [s⁻²]. Live
[step selection](configuration_reference.md#time) also handles damping,
active constraints, step changes and accepted events, at their declared time
levels.

**Contact.** Contact uses a block comparison, not absolute row sums of the
tangent. For nodal vector blocks $`z_i`$, discrete stiffness $`\mathsf K`$,
symmetric entrywise-nonnegative $`B`$ and $`r_i=\sum_jB_{ij}`$, require

```math
z^T\mathsf Kz\le\sum_{ij}B_{ij}\lVert z_i\rVert\lVert z_j\rVert
       \le\sum_i r_i\lVert z_i\rVert^2.
```

Then each real mass-scaled eigenvalue is bounded by
$`\max_{i,k\;\mathrm{free}}(r_i/m_{ik})`$, for the diagonal mass $`m_{ik}`$
of free component $`k`$ at node $`i`$. Pair rows add. Only the terms
dominated by $`B`$ are covered; they include the entered friction,
frame-rotation and
[onset terms](#first-contact-within-an-increment). An undamped nonsymmetric
tangent with complex eigenvalues admits no stable positive central-difference
step, and finite comparison rows do not cure it.

**Estimated rows.** The contact geometric-curvature rows enabled by corner
force or `time.dt_composite.enable` use finite differences: they are
estimates, not upper bounds. The corner-force derivative itself is analytic.

### Variable-step scope

A stability result exists for a sequence of varying steps, under narrow
conditions: fixed positive mass, fixed symmetric positive-semidefinite
stiffness, a valid fixed comparison bound and no damping. Let $`L`$ be that
comparison bound and $`\gamma`$ the safety factor `time.cfl_safety`, with
$`0\lt \gamma\lt 1`$. Starting with $`h_{\mathrm{first}}^2L\leq4\gamma^2`$,
nonincreasing steps satisfy in exact arithmetic

```math
H_n\leq\frac{H_0}{1-\gamma^2},\qquad
w_n=v_{n-1/2}+\frac{h_{n-1}}2a_n.
```

Here $`H_n=\tfrac12w_n^TM_Lw_n+\tfrac12u_n^T\mathsf Ku_n`$ uses the
synchronous velocity. The bounded-growth controller enforces the same
cumulative amplification ceiling, startup included. Damping, contact
switching, plasticity, removal and changing operators are outside this
result, even at constant step.

Implementation: [timestep selection and sequence bounds](../../imppy/regncontrol/stability.py)

## Work and model diagnostics

Plastic work, strain-energy diagnostics, dissipation, constraint work and
removed energy have separate accounts. They are sampled at staggered levels:
displacement and stress use accepted endpoints, and kinetic energy uses the
staggered half-step velocity. Deferred internal work closes at the next force
evaluation, and the final interval closes at successful finalization.

The reconstructed total includes the work-split residual, so its agreement
with an unsplit sum is not an independent conservation check. Assess the
energy drift, the closed-level work residual and the momentum balance, each
with its recorded coverage. The
[output guide](output.md#observation-times-and-meanings) defines the terms
and the time levels of the rows.

Implementation: [work account](../../imppy/regncontrol/work.py) ·
[Reporting definitions](../../imppy/reporting/diagnostics.py) ·
[Observation API](../../imppy/solver.py)

## Model boundaries

Every formulation above leaves something out. These are the limits to keep in
mind when you design a case and when you read its result.

- **Pressure under strong compression.** Both laws use a fixed bulk modulus,
  without a shock equation of state. The
  [pressure continuation](#strength-return-and-pressure) differs by
  formulation. With zero initial pressure at the reference volume, the
  default hypo limits avoid the cell-mean clamp; material-hourglass point
  pressures can still be counted past it. A pressure continuation enters
  `stability_reasons`, and thermal expansion makes the hypo clamp a stop.
  Read the pressure reasons and the point-level `model_validity` separately.

- **Thermal evolution.** Heating is adiabatic, from plastic work and damage,
  with optional reversible expansion. There is no conduction, interfacial
  heat transfer, latent heat or liquid mechanics, and friction and numerical
  viscosity do not heat the material.

- **Linear tetrahedra.** Near-isochoric plastic flow can lock TET4. Changing
  `model.irs_order` does not enrich the element, and no scope flag detects
  locking. Compare with a hexahedral mesh; two tetrahedral meshes alone
  cannot exclude it.

- **Physical hourglass.** Independent centroid and modal yield limits can
  overpredict bending resistance; skew and combined modes matter. Modal
  dissipation does not update temperature, plastic strain or damage. Compare
  with standard integration and with thickness refinement. A large
  hourglass-work share alone does not establish an error, because that work
  also carries bending.

- **Material hourglass.** The enhanced modes cannot relax both lateral
  strains independently in combined plastic states. The plane-stress
  conditions are approximate, and skew matters. Compare with standard
  integration.

- **Nodal contact.** Only the nodes on the selected constrained surface act
  against the opposite faces. Face/edge crossings without node entry,
  projectile-to-projectile contact and target self-contact produce no force.
  Resolve the contact zone with constrained nodes, and keep projectiles
  apart. Closest-point guarantees depend on the search; completion does not
  prove that every projection was guaranteed.

- **Reverse ownership (`plate_slave`).** Target nodes are constrained, so
  projectile nodes can cross target faces. The search screens the target
  nodes near the projectile at each step. The exposed-boundary proof supports
  its stated facet-interior cases, not general self-intersection.

- **Bonded assemblies.** Shared plate/flange/shaft nodes enforce an intact
  bond, with one target card for all target regions. There is no separate
  joint or interface failure law.

- **Several projectiles.** Shape, material and speed are shared. The monitor
  velocities and displacements average the projectile population; work and
  impulse sum it. Use the VTK `projectile_instance` field for individual
  responses.

- **Removal.** Collapse, geometric and fold removal can delete unfailed
  material. First-point damage deletion also removes the rest of the cell.
  The selected orphan-node treatment controls the retained inertia; inspect
  the removed mass, momentum and work. These are numerical rules, not
  additional fracture laws.

The [assessment overview](concepts.md#judging-a-result) separates numerical
checks from calibration and experimental validation. Assess sensitivity to
mesh, step size, contact penalty and stabilization for the intended case.
Spatial and temporal refinement answer different questions,
and two levels do not establish an asymptotic convergence order.

The [output guide](output.md#reading-a-result) defines the measured checks
and the [conditions that stop a run](output.md#conditions-that-stop-a-run).
