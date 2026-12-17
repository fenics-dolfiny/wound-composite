"""Compatibility import for archived capture tools and frozen pickles.

The optional forensic implementation lives in imppy.tools, outside the
numerical modules. Normal contact execution does not import this module.
"""

import sys
from typing import TYPE_CHECKING

from imppy.tools import contact_capture as _capture

if TYPE_CHECKING:
    from imppy.tools.contact_capture import (
        FORMAT as FORMAT,
    )
    from imppy.tools.contact_capture import (
        dump_name as dump_name,
    )
    from imppy.tools.contact_capture import (
        freeze as freeze,
    )
    from imppy.tools.contact_capture import (
        read_state as read_state,
    )
    from imppy.tools.contact_capture import (
        searchable as searchable,
    )
    from imppy.tools.contact_capture import (
        state_arrays as state_arrays,
    )
    from imppy.tools.contact_capture import (
        topology_arrays as topology_arrays,
    )
    from imppy.tools.contact_capture import (
        witness as witness,
    )
    from imppy.tools.contact_capture import (
        witness_parameters as witness_parameters,
    )
    from imppy.tools.contact_capture import (
        write_dump as write_dump,
    )
    from imppy.tools.contact_capture import (
        write_frozen as write_frozen,
    )

sys.modules[__name__] = _capture
