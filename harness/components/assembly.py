"""Context assembly. Chapter 5.

Two components, deliberately not one, as at Chapter 4's entry point. `ContextAssembler` is
a sensor: it fills, places and records, and it never refuses. `FloorGate` is a gate: it
refuses a run below the context floor, and it never transforms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from harness.boundary import TRUSTED_ORIGINS, Context, Origin
from harness.budget import (
    BudgetError,
    ContextBudget,
    FloorBreached,
    Placement,
    Requirement,
    SpanBudget,
)
from harness.roles import Observation, Role
from harness.state import RunContext

#: A crude proxy. Real token counts come from your provider's tokeniser, and the point of
#: injecting the counter is that swapping it is one argument rather than a refactor.
#: Chapter 2's plant model is where you find out how wrong this is for your text.
def approximate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


@dataclass(frozen=True)
class Candidate:
    """Something that would like to be in the window."""

    label: str
    text: str


@dataclass(frozen=True)
class Eviction:
    """A span that did not make it, or did not make it whole."""

    label: str
    requirement: Requirement
    tokens_dropped: int
    reason: str


_ORDER = (Requirement.REQUIRED, Requirement.PREFERRED, Requirement.OPTIONAL)
_PLACEMENT_ORDER = (Placement.HEAD, Placement.MIDDLE, Placement.TAIL)


@dataclass
class ContextAssembler:
    """Sensor. Decides what the system will know, and says what it dropped."""

    budget: ContextBudget
    count_tokens: Callable[[str], int] = approximate_tokens
    name: str = "context-assembler"
    role: Role = Role.SENSOR

    def assemble(
        self, candidates: Sequence[Candidate]
    ) -> tuple[Context, tuple[Eviction, ...]]:
        evictions: list[Eviction] = []
        sized: dict[str, tuple[SpanBudget, str, int]] = {}

        for candidate in candidates:
            try:
                spec = self.budget.for_label(candidate.label)
            except BudgetError:
                # Undeclared text has no tier. It is recorded, never sent, and it ranks
                # with what goes first; refusing the run is the floor gate's job.
                evictions.append(
                    Eviction(
                        candidate.label,
                        Requirement.OPTIONAL,
                        self.count_tokens(candidate.text),
                        "undeclared",
                    )
                )
                continue
            text, lost = self._truncate(candidate.text, spec.max_tokens)
            if lost:
                evictions.append(
                    Eviction(spec.label, spec.requirement, lost, "over its own cap")
                )
            sized[spec.label] = (spec, text, self.count_tokens(text))

        for label in self.budget.required_labels:
            if label not in sized:                  # recorded, even with no gate in front
                evictions.append(Eviction(label, Requirement.REQUIRED, 0, "absent"))

        kept: list[tuple[SpanBudget, str]] = []
        spent = 0
        retrieved_spent = 0
        retrieval_cap = int(self.budget.available * self.budget.max_retrieved_share)

        for requirement in _ORDER:
            for spec, text, tokens in self._in_declared_order(sized, requirement):
                retrieved = spec.origin is Origin.RETRIEVED
                if retrieved and retrieved_spent + tokens > retrieval_cap:      # <1>
                    evictions.append(
                        Eviction(
                            spec.label,
                            spec.requirement,
                            tokens,
                            f"retrieval ceiling: {retrieved_spent} of {retrieval_cap}",
                        )
                    )
                    continue
                if spent + tokens > self.budget.available:
                    evictions.append(
                        Eviction(
                            spec.label,
                            spec.requirement,
                            tokens,
                            f"no room: {spent} of {self.budget.available} spent",
                        )
                    )
                    continue
                kept.append((spec, text))
                spent += tokens
                if retrieved:
                    retrieved_spent += tokens

        return self._place(kept), tuple(evictions)

    # ------------------------------------------------------------------ parts

    def _truncate(self, text: str, cap: int) -> tuple[str, int]:
        tokens = self.count_tokens(text)
        if tokens <= cap:
            return text, 0
        keep_chars = cap * 4
        return text[:keep_chars], tokens - self.count_tokens(text[:keep_chars])

    def _in_declared_order(
        self,
        sized: dict[str, tuple[SpanBudget, str, int]],
        requirement: Requirement,
    ) -> list[tuple[SpanBudget, str, int]]:
        return [
            sized[s.label]
            for s in self.budget.spans
            if s.requirement is requirement and s.label in sized
        ]

    def _place(self, kept: list[tuple[SpanBudget, str]]) -> Context:
        context = Context()
        for placement in _PLACEMENT_ORDER:
            group = [(spec, text) for spec, text in kept if spec.placement is placement]
            if placement is Placement.TAIL:
                # The last span in the window is the most influential position in it.
                # It belongs to you. Trusted origins sort last; everything else keeps
                # its declared order ahead of them.
                group.sort(key=lambda pair: pair[0].origin in TRUSTED_ORIGINS)
            for spec, text in group:
                context = context.add(spec.origin, text)
        return context

    def observe(self, run: RunContext[object]) -> Observation:
        return Observation(context=run.context, notes=())


@dataclass
class FloorGate:
    """Gate. Refuses a run below the context floor, before the model is called.

    It is a gate by the Role Test, and like Chapter 4's admission gate it does not satisfy
    Chapter 3's `Gate` protocol: that protocol decides about a subject, and until Chapter 9
    the only subject is a proposal, which does not exist yet when the window is assembled.
    So it is wired by hand, in front of the assembler, and cannot be registered.
    """

    budget: ContextBudget
    count_tokens: Callable[[str], int] = approximate_tokens
    name: str = "floor-gate"
    role: Role = Role.GATE
    judges: str = "context"

    def admit(self, candidates: Sequence[Candidate]) -> None:
        sized: dict[str, tuple[SpanBudget, int]] = {}
        for candidate in candidates:
            spec = self.budget.for_label(candidate.label)      # undeclared: refused
            sized[spec.label] = (spec, self.count_tokens(candidate.text))

        missing = tuple(
            label for label in self.budget.required_labels if label not in sized
        )
        if missing:                                            # absent: a lookup failed
            raise FloorBreached(missing, missing=True)
        required = [
            (spec, tokens)
            for spec, tokens in sized.values()
            if spec.requirement is Requirement.REQUIRED
        ]
        for spec, tokens in required:                          # a required span is never cut
            if tokens > spec.max_tokens:
                raise FloorBreached(
                    (spec.label,),
                    missing=False,
                    needed=tokens,
                    available=spec.max_tokens,
                    over_cap=True,
                )
        needed = sum(tokens for _spec, tokens in required)
        if needed > self.budget.available:                     # does not fit: arithmetic
            raise FloorBreached(
                self.budget.required_labels,
                missing=False,
                needed=needed,
                available=self.budget.available,
            )
