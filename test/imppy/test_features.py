"""Functional checks for installed modeling paths.

Run after check-install; distributed cases require three MPI ranks.
Cases are grouped in _feature_* modules. This entry point collects them
once; conftest.py orders them by test method name, so serial and MPI runs
share one order. These checks establish activation and basic invariants,
not impact accuracy.
"""

from _feature_contact import ContactFeatureTests
from _feature_coupling import CouplingFeatureTests
from _feature_geometry import GeometryFeatureTests
from _feature_material import MaterialFeatureTests
from _feature_migration import MigrationFeatureTests
from _feature_removal import RemovalFeatureTests
from _feature_runtime import RuntimeFeatureTests
from _feature_stabilization import StabilizationFeatureTests
from _feature_surface import SurfaceFeatureTests
from _feature_transport import ReductionFeatureTests, TransportFeatureTests

# The imported classes are this module's cases; pytest collects them here.
__all__ = [
    "ContactFeatureTests",
    "CouplingFeatureTests",
    "GeometryFeatureTests",
    "MaterialFeatureTests",
    "MigrationFeatureTests",
    "ReductionFeatureTests",
    "RemovalFeatureTests",
    "RuntimeFeatureTests",
    "StabilizationFeatureTests",
    "SurfaceFeatureTests",
    "TransportFeatureTests",
]
