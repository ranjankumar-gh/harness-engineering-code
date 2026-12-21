"""Faults injected around a live model. A placeholder until the fault injectors land.

`Faults` has no fields yet, `NO_FAULTS` is the default, and `wrap` returns the model
unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from live.model import ChatModel


@dataclass(frozen=True)
class Faults:
    def as_record(self) -> dict[str, object]:
        return asdict(self)


NO_FAULTS = Faults()


def wrap(model: ChatModel, faults: Faults) -> ChatModel:
    """The model with FAULTS injected around it. Identity for now."""
    return model
