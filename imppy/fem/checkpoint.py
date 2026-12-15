"""Ordered in-memory rollback images, not serialization or restart.

Each capture registers its restoration at the same place. Numerical owners
retain their own snapshot formats and alias rules. The coordinator knows
only the ordered restore contract, not material/contact implementation
details.
"""

import copy
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy.typing as npt
    from _typeshed import DataclassInstance

    from imppy.mpi.parallel import PhysicalVector


@dataclass(frozen=True, slots=True)
class _OwnerImage:
    owner: Any
    image: object

    def restore(self) -> None:
        self.owner.restore(self.image)


@dataclass(frozen=True, slots=True)
class _RecordImage:
    owner: "DataclassInstance"
    image: dict[str, tuple[Any, ...]]

    def restore(self) -> None:
        for name, record in self.image.items():
            if record[0] == "vector":
                vector, data, status = record[1:]
                vector.NumPy()[:] = data
                if status is not None:
                    vector.SetParallelStatus(status)
                object.__setattr__(self.owner, name, vector)
            elif record[0] == "hash":
                object.__setattr__(self.owner, name, record[1].copy())
            elif record[0] == "container":
                # A trial may have rebound the field. Restore the original
                # object so its other owners see the accepted values too.
                target, contents = record[1], copy.deepcopy(record[2])
                if isinstance(target, dict):
                    target.clear()
                    target.update(contents)
                else:
                    target[:] = contents
                object.__setattr__(self.owner, name, target)
            else:
                object.__setattr__(self.owner, name, copy.deepcopy(record[1]))


@dataclass(frozen=True, slots=True)
class _AttributeImage:
    owner: object
    image: tuple[tuple[str, Any, bool], ...]

    def restore(self) -> None:
        for name, value, recopy in self.image:
            object.__setattr__(self.owner, name, copy.deepcopy(value) if recopy else value)


@dataclass(frozen=True, slots=True)
class _BufferImage:
    target: Any
    values: "npt.NDArray[Any]"
    status: str | None = None
    attribute: str | None = None
    parallel: bool = False

    def restore(self) -> None:
        target = self.target if self.attribute is None else getattr(self.target, self.attribute)
        if hasattr(target, "NumPy"):
            target.NumPy()[:] = self.values
            if self.parallel:
                target.SetParallelStatus(self.status)
        else:
            target[:] = self.values


class StateCheckpoint:
    """Capture/restore registration in numerical dependency order.

    Existing owners implement ``snapshot(**context)`` and
    ``restore(image)``. Records and buffers use explicit adapters; no
    generic deepcopy of an assembled solver or communicator is attempted.
    Capture ordering is restore ordering, so a new component cannot be
    captured without its restore action.
    """

    __slots__ = ("_images",)

    def __init__(self) -> None:
        self._images: list[_OwnerImage | _RecordImage | _AttributeImage | _BufferImage] = []

    def owner(self, owner: Any, **context: Any) -> object:
        image = owner.snapshot(**context)
        self._images.append(_OwnerImage(owner, image))
        return image

    def record(self, owner: "DataclassInstance", *, omit: tuple[str, ...] = ()) -> None:
        saved: dict[str, tuple[Any, ...]] = {}
        for member in fields(owner):
            if member.name in omit:
                continue
            value = getattr(owner, member.name)
            if hasattr(value, "NumPy"):
                saved[member.name] = (
                    "vector",
                    value,
                    value.NumPy().copy(),
                    getattr(value, "GetParallelStatus", lambda: None)(),
                )
            elif member.name == "grid_hash":
                saved[member.name] = ("hash", value.copy())
            elif isinstance(value, (dict, list)):
                saved[member.name] = ("container", value, copy.deepcopy(value))
            else:
                saved[member.name] = ("value", copy.deepcopy(value))
        self._images.append(_RecordImage(owner, saved))

    def attributes(
        self, owner: object, *names: str, deep: tuple[str, ...] = (), recopy: tuple[str, ...] = ()
    ) -> None:
        self._images.append(
            _AttributeImage(
                owner,
                tuple(
                    (
                        name,
                        copy.deepcopy(getattr(owner, name))
                        if name in deep
                        else getattr(owner, name),
                        name in recopy,
                    )
                    for name in names
                ),
            )
        )

    def vector(self, vector: "PhysicalVector | None") -> None:
        if vector is not None:
            self._images.append(
                _BufferImage(
                    vector, vector.NumPy().copy(), vector.GetParallelStatus(), parallel=True
                )
            )

    def array(self, array: "npt.NDArray[Any]") -> None:
        self._images.append(_BufferImage(array, array.copy()))

    def attribute_buffer(self, owner: object, name: str) -> None:
        target = getattr(owner, name)
        values = target.NumPy() if hasattr(target, "NumPy") else target
        self._images.append(_BufferImage(owner, values.copy(), attribute=name))

    def restore(self) -> None:
        for image in self._images:
            image.restore()
