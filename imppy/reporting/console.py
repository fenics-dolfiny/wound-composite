"""Console presentation without changing observations or run files."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import IO, TypedDict, Unpack

    class _PrintOptions(TypedDict, total=False):
        sep: str | None
        end: str | None
        file: IO[str] | None
        flush: bool


class Console:
    """Print shared messages in both modes, detailed ones in full mode.

    The caller owns rank selection. Streams follow normal print semantics,
    so the CLI's existing worker redirection still applies. No MPI
    operation, observation, file write or numerical decision belongs to
    this presenter.
    """

    def __init__(self, mode: str = "standard") -> None:
        if mode not in ("standard", "full"):
            raise ValueError('console mode must be "standard" or "full"')
        self.mode = mode

    def write(
        self, *messages: object, detail: bool = False, **print_options: "Unpack[_PrintOptions]"
    ) -> None:
        """Preserve print formatting; suppress only detailed messages."""
        if not detail or self.mode == "full":
            print(*messages, **print_options)
