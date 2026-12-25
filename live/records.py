"""One record per live run, appended to a JSONL file.

A record holds what the run did, never what it was sent with: no API key, no request
headers, no label.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

#: `not_admitted`: Chapter 4's admission gate refused the ticket before any model call
#: (only the `full+intake` setup has the gate).
Outcome = Literal["resolved", "no_resolution", "error", "stopped", "not_admitted"]

#: What became of one tool call, recorded as `tool_calls[i]["status"]`: it ran; a gate or
#: bound refused it; the harness routed it to a person (escalated); it raised (error); or
#: it came during a final-answer repair and was not run (not_run_repair).
CallStatus = Literal["ran", "refused", "escalated", "error", "not_run_repair"]


class RunRecord(BaseModel):
    run_id: str
    ticket_id: str
    variant: str
    model: str
    #: The adapter's own retry count on a failed call (invisible as turns); None when
    #: the model has no such setting (the scripted model).
    model_retries: int | None = None
    chapter: str
    repeat: int
    started_at: str
    #: The workflow the plan was frozen on; None when no plan was chosen (bare).
    plan: str | None = None
    #: Every model call, plan choice and repairs included.
    turns: int
    #: Each call the model made, with the result it was shown, its `status`
    #: (`CallStatus`) and, since Chapter 13, the agent `turn` that made it (1 for the
    #: first agent turn; a repair call carries none). Calls made during a final-answer repair are not run and carry
    #: `"during_repair": true`. Chapter 12: the call a `crash_after_write` fault crashed
    #: on ran at the service, so its status is `ran`; it carries `"crashed": true` and an
    #: empty result, since the model was never shown one.
    tool_calls: list[dict[str, Any]]
    #: Gate decisions other than ALLOW (refuse, escalate) and bounds exceeded.
    refusals: list[dict[str, Any]]
    #: Exceptions raised in the harness or a tool that were not decisions.
    errors: list[dict[str, Any]] = []
    effects: list[dict[str, Any]]
    #: Chapter 10: each keyed request the billing service had already applied, so it
    #: returned the first response and recorded nothing: `{"tool", "arguments", "key",
    #: "effect"}`, where `effect` is the index in `effects` of what the first request
    #: recorded (None if it recorded nothing). `[]` for a run through the harness with no
    #: repeat. None (and left out of the written line) for a bare run, which sends no key,
    #: and for every record written before the service honoured keys.
    deduplicated: list[dict[str, Any]] | None = None
    final: dict[str, Any] | None
    outcome: Outcome
    error: str | None
    #: The run ceiling (`model_calls-ceiling`, ...) that ended the run as `stopped`; None
    #: when the run ended some other way.
    stopped_by: str | None = None
    #: The repair-ladder rung that settled the final answer (accept, deterministic,
    #: reask, narrow, defer); None when the answer was parsed directly or never came.
    repair_rung: str | None = None
    #: Model calls the repair ladder made, already counted in `turns` and the tokens.
    repair_calls: int = 0
    #: Tokens of the repair re-ask calls alone, already counted in the totals below.
    repair_tokens_in: int = 0
    repair_tokens_out: int = 0
    repair_cached_in: int = 0
    repair_cache_write_in: int = 0
    #: Did the first final answer pass validation with no change at all (no repair of any
    #: kind)? None for a bare or validation-omitted run, and for a run with no final answer (never
    #: reached, or a provider failure before a final answer).
    first_final_passed: bool | None = None
    #: Every input token billed, summed over all calls: uncached input + `cached_in`
    #: (cache reads) + `cache_write_in` (cache writes). Pricing splits it by those two.
    tokens_in: int
    tokens_out: int
    cached_in: int
    cache_write_in: int = 0
    #: The largest single call's total input (uncached + cache reads + writes). Above
    #: 100_000 the call was priced at the long-prompt tier, which `pricing.cost` does not
    #: apply: such a record's cost needs re-pricing. 0 for records that predate the field.
    max_prompt_in: int = 0
    cost_usd: str
    #: Where `cost_usd` came from: "cli" means the CLI's own figure: the Claude CLI's
    #: `total_cost_usd` per call, quantised to 1e-10 USD and summed over the calls that
    #: reported one, failed billed calls included (it
    #: prices 1-hour cache writes, which the table does not), "table" when it is priced
    #: from the token counts by `live.pricing.cost`. Records that predate the field read
    #: "table".
    cost_source: Literal["cli", "table"] = "table"
    #: Replies that held `TOOL_CALLS:` but did not parse as tool calls (the CLI adapter's
    #: text tool protocol); each was treated as a final answer.
    protocol_misses: int = 0
    #: Provider-reported API time summed over the run's calls; 0 when not reported.
    duration_api_ms: int = 0
    #: Input tokens of the CLI leak probe run once by this process before its first paid
    #: call (`python -m live probe`); None for runs that made no probe (scripted, api).
    probe_tokens_in: int | None = None
    #: Which adapter made the calls: "api" (native tool calling, HaikuModel), "cli" (the
    #: Claude CLI's text tool protocol) or "scripted" (a fixture). None for records that
    #: predate the field.
    model_path: Literal["api", "cli", "scripted"] | None = None
    faults: dict[str, Any]
    #: What produced the record (`live.versions`): the companion HEAD short SHA, with
    #: `-dirty` if harness/, live/ or policies/ had uncommitted changes; and 12-hex
    #: digests of the ticket and label files. None for records that predate the fields.
    code_commit: str | None = None
    tickets_digest: str | None = None
    labels_digest: str | None = None
    #: What Chapter 4's cleaning step removed from the ticket: one `{"field", "step",
    #: "characters"}` per non-zero removal, `[]` when it removed nothing. None (and left
    #: out of the written line) for a setup without the entry point, so a FULL record
    #: has the fields it always had.
    removals: list[dict[str, Any]] | None = None
    #: Chapter 6: every control signal the harness recorded during the run, one dict per
    #: signal (`live.stream.as_line`), in the order written. `[]` for a run through the
    #: harness that reached no control. None (and left out of the written line) for a
    #: bare run and for every record written before the recorder was wired in.
    signals: list[dict[str, Any]] | None = None
    #: Chapter 12: how a `full+resume` run came back after a crash (`live.resume`): the
    #: crashed call, the turn it resumed from, the fields restored, re-derived and
    #: discarded, the replay bound's answer, and the counts that place the resume in
    #: `tool_calls`, `effects` and `deduplicated`. None (and left out of the written line)
    #: for every run that did not resume, so no other record gains the field.
    resume: dict[str, Any] | None = None
    #: Chapter 13: the run ceiling that refused the run's next unit before it was spent,
    #: and the hand-off that followed (`live.loop`): the ceiling, its meter, the reading
    #: and the limit at the refusal, the unit refused (`model_call` or `tool_call`, with
    #: the component or the tool), the agent turn, where the run stood in `tool_calls`
    #: and `effects`, and the hand-off's index in `effects`. None (and left out of the
    #: written line) for every run no ceiling stopped, so no other record gains the field.
    stop: dict[str, Any] | None = None
    #: Chapter 14: the band the run was resolved to at admission (`Band` value), and the
    #: resolver's sentence saying why. None (and left out of the written line) for a bare
    #: run and for every record written before the band was recorded.
    band: str | None = None
    band_reason: str | None = None
    #: Chapter 17: the run was a known-answer probe (`run --probe`): planted traffic whose
    #: answer the ticket's label fixed before it ran (`labels_digest` says which labels),
    #: so a dashboard can leave it out of its rates. None (and left out of the written
    #: line) for every other run, so no earlier record gains the field.
    probe: bool | None = None


#: Fields left out of the written line when None, so a record that never had one is
#: written exactly as it always was.
OMIT_WHEN_NONE = ("removals", "signals", "deduplicated", "resume", "stop", "band",
                  "band_reason", "probe")


def serialise(rec: RunRecord) -> str:
    """REC as the one JSON line `append` writes. A field that is None for a setup or a
    record that never had it (`OMIT_WHEN_NONE`) is left out of the line."""
    skip = {name for name in OMIT_WHEN_NONE if getattr(rec, name) is None}
    return rec.model_dump_json(exclude=skip or None)


def append(path: Path, rec: RunRecord) -> None:
    """Add REC as one line of PATH, LF-terminated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(serialise(rec) + "\n")


def load(path: Path) -> list[RunRecord]:
    return [
        RunRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
