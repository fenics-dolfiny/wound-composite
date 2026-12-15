"""Topology transfer-energy guard shared with the native mirror."""

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from imppy.contact.state import ContactStepAccum


def transfer_bound(acc: "ContactStepAccum", *, deletion_closures: bool = False) -> None:
    """Check 0 <= deletion_E <= released_Et of ONE rank's accumulator.

    Explicit material-removal closures validate each owned normal/stick
    energy before mutation. Their mixed total and independently rounded
    release channels have no exact floating-point subset inequality; only
    finite/nonnegative aggregation is checked here. The flag comes from the
    producer, never inferred from totals. Reduced accumulators likewise
    combine in different orders and are checked finite/nonnegative only.
    """
    x = float(acc.deletion_E)
    releases = (float(acc.released_E), float(acc.released_Et), float(acc.sep_E))
    if not (
        math.isfinite(x)
        and 0.0 <= x
        and all(math.isfinite(e) and e >= 0.0 for e in releases)
        and (deletion_closures or x <= float(acc.released_Et))
    ):
        raise RuntimeError(
            f"the topology accumulator fails 0 <= deletion_E <= released_Et (deletion_E {x!r}, "
            f"released_Et {acc.released_Et!r}; a non-finite released_Et is refused too)"
        )
