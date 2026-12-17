"""pytest configuration for the IMPPY tests.

Under MPI every rank runs its own pytest session, and the functional cases
agree their checks collectively, so all ranks must run them in one order.
"""

from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from imppy.constitutive.kernels import ConstitutiveKernels
    from imppy.contact.kernels import ContactKernels

FEATURES = Path(__file__).resolve().with_name("test_features.py")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Run the functional cases in test method name order on every rank."""
    slots = [i for i, item in enumerate(items) if item.path.resolve() == FEATURES]
    ordered = sorted((items[i] for i in slots), key=lambda item: item.name)
    for slot, item in zip(slots, ordered, strict=True):
        items[slot] = item


@pytest.fixture
def native_contact() -> ModuleType:
    from _contact_fixture import contact_extension

    return contact_extension()


@pytest.fixture(params=[False, True])
def contact_ops(request: pytest.FixtureRequest) -> "ContactKernels":
    """Fresh Python or single-thread native kernels for geometry checks."""
    from imppy.contact.kernels import cpp_kernels, python_kernels

    return cpp_kernels(1) if request.param else python_kernels()


@pytest.fixture(params=[False, True], ids=["python", "native"])
def material_ops(request: pytest.FixtureRequest) -> "ConstitutiveKernels":
    """Run each analytical case with independent material kernels."""
    from imppy.constitutive.kernels import cpp_kernels, python_kernels

    return cpp_kernels(1) if request.param else python_kernels()
