"""Contact direction selection and weights for directed interface passes.

The configuration validates one owning nodal slave direction. Weighting two
nodal samples does not turn them into a geometric partition or provide
complete crossing coverage.
"""


def role_nodes_disjoint(slave_nodes: list[int], plate_slave_nodes: list[int]) -> tuple[int, ...]:
    """Check that the two candidate slave populations are disjoint.

    Raises RuntimeError naming the offending ids; a plain assert would
    vanish under python -O. Returns (n_bullet_slave, n_plate_slave).
    """
    a = set(int(n) for n in slave_nodes)
    b = set(int(n) for n in plate_slave_nodes)
    both = sorted(a & b)
    if both:
        raise RuntimeError(
            f"contact roles must key disjoint node sets: {len(both)} node(s) in both "
            f"candidate populations, e.g. {both[:8]}"
        )
    return len(a), len(b)


def role_resolve(role_cfg: str) -> str:
    """Resolve auto to bullet_slave, or retain an explicit direction.

    A bounded projectile is the default slave against an extended target.
    Nodal plate-slave execution is available in serial and native MPI. The
    configuration validates the selected owning direction.
    """
    r = str(role_cfg).strip().lower()
    if r in ("auto", "bullet_slave"):
        return "bullet_slave"
    if r == "plate_slave":
        return "plate_slave"
    if r == "both":
        return "both"
    raise ValueError(
        f"contact.role must be auto | bullet_slave | plate_slave | both, got {role_cfg!r}"
    )


def pass_weight(role: str, partitioned: bool = False) -> float:
    """Return a directed pass weight: one, or half for unpartitioned both.

    A caller with a disjoint interface partition retains unit weights. The
    weight scales stiffness, damping and caps together, preserving the same
    force, potential and dissipation scaling. Configuration admission
    decides whether a particular role and partition combination is
    supported.
    """
    if role not in ("bullet_slave", "plate_slave", "both"):
        raise ValueError(f"pass_weight takes a resolved role, got {role!r}")
    return 0.5 if (role == "both" and not partitioned) else 1.0
