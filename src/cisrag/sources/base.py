from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SourceResult:
    """Uniform return type across all sources."""
    content: Any                  # label, annotation row, or motif hits
    score: float                  # confidence / similarity / -log10(p)
    source_name: str
    metadata: dict = field(default_factory=dict)


class Source(ABC):
    """Every retrieval source implements this. Adding a fourth source
    means one new file — no changes to the router."""

    name: str

    @abstractmethod
    def query(self, input_data: str) -> SourceResult:
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Health check — used by the setup verification script."""
        ...