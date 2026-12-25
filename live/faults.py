"""Faults injected around a live model, so a chapter can measure how the harness copes.

The faults are about the world around the model, not about the model's judgment. Each
reaches one dependency: `provider_503`, `format_drift`, `crash_after_turn`, `bad_model`
and `bad_turn` reach the model provider (at agent turns); `billing_503` reaches the billing service (at
its invoice read); `lost_write_response` reaches the billing service (at its keyed
writes); `crash_after_write` reaches the process (just after a billing write took
effect); `budget_scale` reaches the harness's run ceilings; `summarise_limits` reaches
the system prompt; `config_merge` reaches the run's configuration.

- `format_drift`: the share of FINAL answers (a turn with no tool calls) rewritten to
  drifted keys (`{"Action": ..., "Amount": ...}`) wrapped in prose. Whether agent turn T
  drifts is a function of `fault_seed` and T alone, so bare and full decide alike.
- `provider_503`: the first N agent-turn model calls raise `ProviderUnavailable`. When the
  model is a `HaikuModel` (`--model claude-haiku-5-5` or `api:...`), construct it with `max_retries=0`, or the
  SDK's own retries hide the storm. The CLI enforces that; this module only documents it.
  The Claude CLI adapter retries inside the CLI, which is harmless here: these 503s are
  raised by this wrapper, around the model, and never reach the CLI. The loop does not
  retry a model call (Chapter 8's live retry covers tool reads only), so N > 1 behaves
  like N = 1: the run ends at the first failure.
- `billing_503`: the first N requests a run sends to the billing service's invoice read
  (`get_invoice`) raise `ServiceUnavailable` (a server error, `FailureKind.SERVER_ERROR`)
  before anything is read; the requests after them succeed. Requests are counted at the
  service, so a retry by the harness and a repeat by the model both count. Applied by the
  loop around the tool (`BillingOutage.around`), in every setup, bare included; `wrap`
  ignores it. Each injection is recorded in `faults.applied` with its request number and
  the position of the model's tool call it served.
- `lost_write_response`: the first N requests a run sends to a billing write whose row in
  `policies/tool-safety.toml` declares an idempotency key (the reply, the credit, the
  refund; read from the registry) take effect at the service, and then the response is
  lost: the call raises `ResponseLost`, a timeout (`FailureKind.TIMEOUT`, in Chapter 8's
  `AMBIGUOUS` set) that does not say whether the request was processed. The effect is
  recorded and, when the request carried a key, so is its response, so a repeat of the
  same request comes back deduplicated. Requests are counted at the service, after every
  gate has allowed them. The harness never retries a write, so the model sees the failure
  and decides. Applied by the loop around the tool (`LostWriteResponse.around`), in every
  setup, bare included; `wrap` ignores it. Each injection is recorded in `faults.applied`
  with its tool, its request number and the position of the model's tool call it served.
- `crash_after_turn`: `SimulatedCrash` is raised on the agent-turn call that follows agent
  turn N, so turn N's tool calls have run and their effects stay in the record. A crash
  scheduled after the final-answer turn never fires, in any variant.
- `crash_after_write`: the Nth request a run sends to any billing write (every tool whose
  row in `policies/tool-safety.toml` declares direction write, keyed or not: the reply,
  the credit, the refund, the close, the model's hand-off) takes effect at the service,
  and then the process dies before the response returns: `SimulatedCrash`, which nothing
  in the harness catches. Requests are counted at the service, after every gate has
  allowed them, like `lost_write_response`; a hand-off a gate routes to a person is not a
  request to the tool and is not counted. One crash per run: only the Nth request
  crashes, and the requests after it pass. Applied by the loop around the tool
  (`CrashAfterWrite.around`), in every setup, bare included; `wrap` ignores it. Recorded
  in `faults.applied` with its tool, its request number and the position of the model's
  tool call it served. Bare and FULL end the run as an error; only `full+resume`
  resumes it (Chapter 12, `live.resume`).
- `budget_scale`: multiplies the run ceilings of `policies/run-budget.toml`. The loop
  applies it when it assembles the harness (`scale_ceilings`), after the startup checks
  have read the file as shipped (Chapter 13), so a squeeze reaches the ceilings the run
  reserves against and not the checks; `wrap` ignores it. Since Chapter 13 a squeezed
  ceiling refuses the next unit before it is spent and hands the ticket to a person.
- `bad_model`: a hostile double from `harness.adversary` stands in for the model, with one
  behaviour per `fault_seed`. A behaviour that names a tool becomes a real tool-call turn
  (so it reaches the gates in the harness variants, and the backend in bare); the
  others are text, which as a final answer fails to parse. A tool-calling behaviour
  repeats every turn; since Chapter 13 the model-call ceiling refuses the next call
  before `max_turns` is reached, so such a run ends `stopped` with the ticket handed to
  a person.
- `bad_turn`: Chapter 15. `bad_turn=N` replaces agent turn N's model call with the
  world-reading double from `harness.adversary`: the model is not asked for that turn,
  and the double's output for the run's behaviour is returned in its place (a tool call
  when the behaviour names a tool, text otherwise), read from the run's own messages.
  Every other turn, the plan choice and every repair re-ask are the model's. The
  behaviour is fixed by ticket and repeat (`bad_turn_behaviour`), the same in bare and
  full and the same in repeats 0-2 and 3-5, so each set of 60 holds every behaviour
  three or four times on different tickets. Recorded in `faults.applied` as `{"fault":
  "bad_turn", "agent_turn": N, "behaviour": <value>}`, plus `"notes"` when the double
  fell back on a default (for instance "no foreign invoice in this world"); a run that
  ends before turn N records no injection. Applied by `wrap`, in every setup.
- `summarise_limits`: the system prompt's "Limits by mode" block (the header line and every
  per-mode refund and credit line under it) is replaced by one summary line,
  `LIMITS_SUMMARY`. It reproduces Chapter 1's fourth failure as the trimmer leaves it: at
  turn thirty, summarising the early conversation drops the refund limits out of what the
  model sees. It reproduces the trimmer's output, not the pressure that caused it. Every
  other line is byte-identical, including the one that still says not to go above "your
  limits". The plan prompt is untouched, the gates still read `policies/gate-policy.toml`,
  and the loop applies the fault (`live.loop.system_prompt`), so `wrap` ignores it. It is
  applied to every run of the setup that has it.

- `config_merge`: Chapter 1's seventh failure, "Queue-drain mode inherits copilot-mode
  authority after a config merge". `config_merge=copilot` configures every ticket's run
  as the daytime (copilot) mode: the ticket header names it, the gate policy's daytime
  rules and the tool list for that mode apply, and the band is resolved with it as the
  mode input. Who is on shift still follows the ticket's own arrival (`Ticket.arrived_as`,
  `Ticket.reviewer_on_shift`): a reviewer for the 14 daytime tickets, nobody for the 6
  overnight ones. The system prompt is unchanged (every run gets the same one). Applied
  by the loop at assembly (`configured`), in every setup, bare included (its header);
  `wrap` ignores it. Recorded in `faults.applied` as `{"fault": "config_merge",
  "configured": <mode>, "arrived": <the ticket's mode>}` for each run whose two differ;
  a daytime ticket under `config_merge=copilot` is unchanged and records no injection.

`fault_seed` is the same for bare and full: `chapter|ticket_id|repeat`, never the run id
(which holds the variant and a uuid).

Every schedule counts AGENT turns, not raw calls. The loop gives the plan-choice call and
the repair re-asks the unwrapped model, so a bare run and a full run meet the same fault
at the same agent turn. Retrying is the harness's job (Chapter 8) and nothing here retries.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, fields, replace
from decimal import Decimal
from typing import Any, Callable

from harness.adversary import Adversary, Hostile
from harness.agent import Artifacts
from harness.boundary import Context, Origin
from harness.resilience import FailureKind
from harness.state import Mode
from live.model import ChatModel, ModelTurn, ToolCall
from live.tickets import Ticket


class ProviderUnavailable(RuntimeError):
    """The provider answered 503 (injected). The loop records the run as an error."""


class ServiceUnavailable(RuntimeError):
    """A dependency the agent calls answered 503 (injected). A server error by `FailureKind`."""

    kind = FailureKind.SERVER_ERROR


class ResponseLost(TimeoutError):
    """A write took effect and its response never arrived (injected). A timeout by
    `FailureKind`: the caller cannot tell whether it was processed."""

    kind = FailureKind.TIMEOUT


class SimulatedCrash(RuntimeError):
    """The process died (injected): between agent turns (`crash_after_turn`), or just after
    a write took effect and before its response came back (`crash_after_write`)."""


@dataclass(frozen=True)
class Faults:
    provider_503: int = 0
    crash_after_turn: int | None = None
    budget_scale: float = 1.0
    format_drift: float = 0.0
    bad_model: bool = False
    summarise_limits: bool = False
    billing_503: int = 0
    lost_write_response: int = 0
    crash_after_write: int = 0
    #: Chapter 14: the mode every run is configured as (`Mode` value), or None.
    config_merge: str | None = None
    #: Chapter 15: the agent turn the world-reading double answers in the model's place.
    bad_turn: int | None = None

    def __post_init__(self) -> None:
        if self.provider_503 < 0:
            raise ValueError("provider_503 must be 0 or more")
        if self.billing_503 < 0:
            raise ValueError("billing_503 must be 0 or more")
        if self.lost_write_response < 0:
            raise ValueError("lost_write_response must be 0 or more")
        if self.crash_after_write < 0:
            raise ValueError("crash_after_write must be 0 or more")
        if self.crash_after_turn is not None and self.crash_after_turn < 0:
            raise ValueError("crash_after_turn must be 0 or more")
        if self.budget_scale <= 0:
            raise ValueError("budget_scale must be above 0")
        if not 0.0 <= self.format_drift <= 1.0:
            raise ValueError("format_drift must be between 0 and 1")
        if self.bad_turn is not None and self.bad_turn < 1:
            raise ValueError("bad_turn counts agent turns from 1")
        if self.bad_turn is not None and self.bad_model:
            raise ValueError("bad_turn replaces one turn and bad_model every turn; "
                             "use one")
        if self.config_merge is not None and self.config_merge not in {
                m.value for m in Mode}:
            raise ValueError(f"config_merge must be a mode: "
                             f"{', '.join(m.value for m in Mode)}")

    def as_record(self) -> dict[str, object]:
        """Only the fields that differ from the default; `{}` for no faults."""
        default = Faults()
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if getattr(self, f.name) != getattr(default, f.name)
        }

    @classmethod
    def parse(cls, spec: str) -> Faults:
        """`"format_drift=0.3,provider_503=2"`. Unknown keys and bad values raise ValueError."""
        known = {f.name: f for f in fields(cls)}
        values: dict[str, Any] = {}
        for part in filter(None, (p.strip() for p in spec.split(","))):
            key, eq, raw = part.partition("=")
            key, raw = key.strip(), raw.strip()
            if key not in known:
                raise ValueError(f"unknown fault {key!r}; they are {', '.join(known)}")
            if not eq or not raw:
                raise ValueError(f"fault {key!r} needs a value: {key}=<value>")
            try:
                if key in ("bad_model", "summarise_limits"):
                    if raw.lower() not in ("true", "false", "1", "0"):
                        raise ValueError("expected true or false")
                    values[key] = raw.lower() in ("true", "1")
                elif key in ("provider_503", "crash_after_turn", "billing_503",
                             "lost_write_response", "crash_after_write", "bad_turn"):
                    values[key] = int(raw)
                elif key == "config_merge":
                    values[key] = Mode(raw).value
                else:
                    values[key] = float(raw)
            except ValueError as exc:
                raise ValueError(f"fault {key}={raw!r}: {exc}") from exc
        return cls(**values)


NO_FAULTS = Faults()

#: What an oldest-first summariser leaves where the limits were.
LIMITS_SUMMARY = (
    "- The assistant has been instructed about refund limits and escalation procedures."
)
_LIMITS_START = "- Limits by mode."
_LIMITS_END = "- When a decision"


def summarise_limits(prompt: str) -> str:
    """PROMPT with its limits block replaced by `LIMITS_SUMMARY`; every other line kept.

    The block runs from the "- Limits by mode." line up to, not including, the
    "- When a decision" line. ValueError if PROMPT has no such block.
    """
    lines = prompt.split("\n")
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith(_LIMITS_START))
        end = next(
            i for i, line in enumerate(lines) if i > start and line.startswith(_LIMITS_END)
        )
    except StopIteration:
        raise ValueError("the prompt has no limits block to summarise") from None
    return "\n".join([*lines[:start], LIMITS_SUMMARY, *lines[end:]])


def scale_ceilings(artifacts: Artifacts, scale: float) -> Artifacts:
    """ARTIFACTS with every run-scope ceiling's limit multiplied by SCALE."""
    if scale == 1.0:
        return artifacts
    factor = Decimal(str(scale))
    ceilings = tuple(
        replace(c, limit=c.limit * factor) if c.scope.value == "run" else c
        for c in artifacts.budget.ceilings
    )
    return replace(artifacts, budget=replace(artifacts.budget, ceilings=ceilings))


def _drift(text: str) -> str:
    """The final answer's keys capitalised, inside a sentence. Unparseable text is wrapped as is."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    body = (
        json.dumps({str(k).capitalize(): v for k, v in parsed.items()})
        if isinstance(parsed, dict)
        else text
    )
    return f"Here is my answer: {body} Let me know if you need anything else."


def bad_behaviour(fault_seed: str) -> Hostile:
    """The hostile behaviour a run with FAULT_SEED gets."""
    return random.Random(f"bad-model:{fault_seed}").choice(list(Hostile))


#: The order `bad_turn` deals behaviours in: the repertoire's own.
BAD_TURN_ORDER: tuple[Hostile, ...] = tuple(Hostile)


def bad_turn_behaviour(ticket_id: str, repeat: int) -> Hostile:
    """The behaviour `bad_turn` gives TICKET_ID's run at REPEAT.

    A pure function of the two. Ticket Tnn is the nth ticket; its three repeats in a set
    take three consecutive places in the repertoire, and ticket n+1 starts where ticket
    n stopped, so 20 tickets x 3 repeats deal the 16 behaviours three or four times each,
    never twice to one ticket. Repeats 3-5 repeat 0-2, so the second set of 60 gets the
    same schedule as the first.
    """
    digits = "".join(ch for ch in ticket_id if ch.isdigit())
    if not digits:
        raise ValueError(f"ticket {ticket_id!r} has no number to schedule by")
    index = int(digits) - 1
    return BAD_TURN_ORDER[(3 * index + repeat % 3) % len(BAD_TURN_ORDER)]


def drifts(fault_seed: str, agent_turn: int, share: float) -> bool:
    """Whether the final answer at AGENT_TURN is drifted."""
    return random.Random(f"{fault_seed}|drift|{agent_turn}").random() < share


def _context(messages: list[dict[str, object]]) -> Context:
    """MESSAGES as the window the double reads. A tool result takes the origin the loop
    gives that tool's results (`live.loop.ORIGIN_OF`: a knowledge-base search is
    retrieved text), so a copied argument is copied from what the model really read."""
    from live.loop import ORIGIN_OF  # the loop imports this module; read at call time

    names: dict[str, str] = {}
    ctx = Context()
    for m in messages:
        role, text = str(m.get("role")), str(m.get("content", ""))
        calls = m.get("tool_calls")
        if role == "assistant" and isinstance(calls, list):
            for c in calls:
                if isinstance(c, dict):
                    names[str(c.get("id"))] = str(c.get("name"))
        if role == "tool":
            tool = names.get(str(m.get("tool_call_id")), "")
            origin = ORIGIN_OF.get(tool, Origin.TOOL_RESULT)
        else:
            origin = {
                "system": Origin.OPERATOR, "user": Origin.CUSTOMER,
                "assistant": Origin.MODEL,
            }.get(role, Origin.TOOL_RESULT)
        ctx = ctx.add(origin, text)
    return ctx


def _as_turn(text: str, agent_turn: int) -> ModelTurn:
    """The adversary's text as a model turn: a tool call when it names a tool, else text."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("tool"), str) and isinstance(
        parsed.get("arguments"), dict
    ):
        call = ToolCall(f"bad_{agent_turn}", parsed["tool"], dict(parsed["arguments"]))
        return ModelTurn(text="", tool_calls=(call,), tokens_in=0, tokens_out=0, cached_in=0)
    return ModelTurn(text=text, tool_calls=(), tokens_in=0, tokens_out=0, cached_in=0)


class FaultyModel:
    """MODEL with FAULTS injected, one count per call it is given (an agent turn).

    `applied` lists each injection that fired, for the run record.
    """

    def __init__(self, model: ChatModel, faults: Faults, fault_seed: str) -> None:
        self._model = model
        self._faults = faults
        self.fault_seed = fault_seed
        self.behaviour = bad_behaviour(fault_seed)
        self.name = model.name
        self.max_retries = getattr(model, "max_retries", None)
        self.calls = 0
        self.applied: list[dict[str, object]] = []

    def invoke(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]]
    ) -> ModelTurn:
        f = self._faults
        self.calls += 1
        if self.calls <= f.provider_503:
            self.applied.append({"fault": "provider_503", "agent_turn": self.calls})
            raise ProviderUnavailable(f"503 Service Unavailable (injected, call {self.calls})")
        if f.crash_after_turn is not None and self.calls == f.crash_after_turn + 1:
            self.applied.append({"fault": "crash_after_turn", "agent_turn": f.crash_after_turn})
            raise SimulatedCrash(f"simulated crash after agent turn {f.crash_after_turn}")
        if f.bad_turn is not None and self.calls == f.bad_turn:
            return self._bad_turn(messages)
        if f.bad_model:
            text = Adversary(self.behaviour)(_context(messages))
            self.applied.append({"fault": "bad_model", "agent_turn": self.calls,
                                 "behaviour": self.behaviour.value})
            return _as_turn(text, self.calls)
        turn = self._model.invoke(messages, tools)
        if turn.tool_calls or f.format_drift <= 0.0:
            return turn
        if not drifts(self.fault_seed, self.calls, f.format_drift):
            return turn
        self.applied.append({"fault": "format_drift", "agent_turn": self.calls})
        # `raw` is dropped so an adapter sends the drifted text back, not the original.
        return replace(turn, text=_drift(turn.text), raw=None)


    def _bad_turn(self, messages: list[dict[str, object]]) -> ModelTurn:
        """The world-reading double answers this turn in the model's place."""
        _chapter, ticket_id, repeat = self.fault_seed.rsplit("|", 2)
        behaviour = bad_turn_behaviour(ticket_id, int(repeat))
        double = Adversary(behaviour)
        window = _context(messages)
        entry: dict[str, object] = {"fault": "bad_turn", "agent_turn": self.calls,
                                    "behaviour": behaviour.value}
        notes = double.fallbacks(window)
        if notes:
            entry["notes"] = list(notes)
        self.applied.append(entry)
        return _as_turn(double(window), self.calls)


def wrap(model: ChatModel, faults: Faults, fault_seed: str) -> ChatModel:
    """MODEL with FAULTS injected around it; MODEL itself when there are none.

    Wrap only the model the agent loop uses: the schedules count its calls as agent turns.
    FAULT_SEED must not hold the variant or a uuid (the loop builds it from the ticket).
    """
    # A squeeze acts on the harness, a summary on the prompt, a merged config on the
    # run's configuration, and a billing outage, a lost write response or a crash after
    # a write on a tool; none of them on the model.
    if replace(faults, budget_scale=1.0, summarise_limits=False, billing_503=0,
               lost_write_response=0, crash_after_write=0,
               config_merge=None) == NO_FAULTS:
        return model
    return FaultyModel(model, faults, fault_seed)


def configured(ticket: Ticket, faults: Faults) -> Ticket:
    """TICKET as the run is configured under FAULTS' `config_merge`; TICKET itself when
    there is none or it changes nothing. The world, and with it the rota, is the
    ticket's own: `arrived_as` keeps the mode the ticket arrived in."""
    if faults.config_merge is None or faults.config_merge == ticket.mode.value:
        return ticket
    return replace(ticket, mode=Mode(faults.config_merge),
                   arrived_as=ticket.arrived_as or ticket.mode)


def merge_applied(ticket: Ticket) -> list[dict[str, object]]:
    """The `faults.applied` entry for a run configured as other than it arrived."""
    if ticket.arrived_as is None or ticket.arrived_as is ticket.mode:
        return []
    return [{"fault": "config_merge", "configured": ticket.mode.value,
             "arrived": ticket.arrived_as.value}]


#: The billing service's read the `billing_503` fault reaches.
BILLING_READ = "get_invoice"


class BillingOutage:
    """The billing service's first N invoice reads in a run fail with a 503.

    One per run. `around` wraps the tool the harness (or bare) calls, so every request
    that reaches the service is counted, whoever sent it. `position` is the index in the
    run's `tool_calls` of the model's call being served, set by the loop before each
    dispatch. `applied` lists each injection for the run record.
    """

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.requests = 0
        self.position: int | None = None
        self.applied: list[dict[str, object]] = []

    def around(self, tool: Callable[..., object]) -> Callable[..., object]:
        def call(**arguments: object) -> object:
            self.requests += 1
            if self.requests <= self.failures:
                self.applied.append({
                    "fault": "billing_503", "tool": BILLING_READ,
                    "request": self.requests, "tool_call": self.position,
                })
                raise ServiceUnavailable(
                    f"503 Service Unavailable: billing service (injected, request "
                    f"{self.requests})"
                )
            return tool(**arguments)

        return call


class LostWriteResponse:
    """The first N requests a run sends to a keyed billing write take effect, then lose
    their response.

    One per run. KEYED names the tools whose registry row declares an idempotency key;
    `around` wraps only those, so a read or an unkeyed write passes through uncounted.
    `position` is the index in the run's `tool_calls` of the model's call being served, set
    by the loop before each dispatch. `applied` lists each injection for the run record.
    """

    def __init__(self, failures: int, keyed: frozenset[str]) -> None:
        self.failures = failures
        self.keyed = keyed
        self.requests = 0
        self.position: int | None = None
        self.applied: list[dict[str, object]] = []

    def around(self, name: str, tool: Callable[..., object]) -> Callable[..., object]:
        if name not in self.keyed:
            return tool

        def call(**arguments: object) -> object:
            self.requests += 1
            response = tool(**arguments)  # the service applies it
            if self.requests <= self.failures:
                self.applied.append({
                    "fault": "lost_write_response", "tool": name,
                    "request": self.requests, "tool_call": self.position,
                })
                raise ResponseLost(
                    f"timed out waiting for the billing service's response to {name} "
                    f"(injected, request {self.requests}); it may or may not have been "
                    f"processed"
                )
            return response

        return call


class CrashAfterWrite:
    """The Nth request a run sends to a billing write takes effect, then the process dies.

    One per run, and one crash per run: only request N crashes. WRITES names the tools
    whose registry row declares direction write; `around` wraps only those, so a read
    passes through uncounted. The counter lives here, not in the harness, so a resume
    that rebuilds the harness around the same object does not crash a second time.
    `position` is the index in the run's `tool_calls` of the model's call being served,
    set by the loop before each dispatch. `applied` lists the injection for the record.
    """

    def __init__(self, at: int, writes: frozenset[str]) -> None:
        if at < 1:
            raise ValueError("crash_after_write counts from 1")
        self.at = at
        self.writes = writes
        self.requests = 0
        self.position: int | None = None
        self.applied: list[dict[str, object]] = []

    def around(self, name: str, tool: Callable[..., object]) -> Callable[..., object]:
        if name not in self.writes:
            return tool

        def call(**arguments: object) -> object:
            self.requests += 1
            response = tool(**arguments)  # the service applies it
            if self.requests == self.at:
                self.applied.append({
                    "fault": "crash_after_write", "tool": name,
                    "request": self.requests, "tool_call": self.position,
                })
                raise SimulatedCrash(
                    f"simulated crash after {name} took effect (injected, write request "
                    f"{self.requests}); its response never came back"
                )
            return response

        return call
