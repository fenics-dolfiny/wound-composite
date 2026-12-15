"""Accepted-state observations and scoped numerical assessments.

Import explicit modules; this package creates no run state or output files.
"""

from collections.abc import Mapping

# History rows include scalar observations, optional contact samples and
# grouped accounts. Energy shares group scalar values one level further.
HistoryRow = dict[str, float | Mapping[str, float | Mapping[str, float]] | None]
