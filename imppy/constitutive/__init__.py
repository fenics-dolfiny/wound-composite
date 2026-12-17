"""Material laws, proposed point state and constitutive energy accounting.

Start with material.J2Material for prescribed point trials. It borrows card
arrays and returns proposed stress/history without updating the supplied
state. runtime.ConstitutiveRuntime connects these laws to FEM fields: its
updates write provisional histories, while FEM transactions own step
acceptance, rollback and removal. Importing this package creates neither
owner.

increment supplies objective deformation increments; hypo_return and
multiplicative implement the two J2 paths. Both use johnson_cook and
plastic_return for strength and consistency, and damage for initiation and
fracture evolution. thermal and thermoelastic handle adiabatic proposals
and optional expansion. energy distinguishes stored energy, work and its
shares.

kernels selects the Python or native implementation. Native cpp/ routines
operate on rank-local arrays; they do not accept a global solver step. The
equations are in docs/imppy/theory.md, under Constitutive update and Damage
and material removal; settings are in
docs/imppy/configuration_reference.md.
"""
