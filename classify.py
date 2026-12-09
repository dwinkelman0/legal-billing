"""Classify billing narratives into task codes via opencode run."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import polars

from pydantic import BaseModel, Field, field_validator

DEFAULT_MODEL = "opencode-go/claude-haiku-5-5"

BATCH_SIZE = 20

# TODO: Replace with real task codes + descriptions when provided.
TASKS = {
    "LIT": "Litigation work - court filings, hearings, trial prep",
    "EXP": "Expense review - costs, disbursements, vendor bills",
    "DIS": "Discovery - document review, requests, productions",
    "ADM": "Administrative - scheduling, filing, client communication",
}

REASON_STYLE = (
    "Reason format (1-2 sentences max) — use exactly one of:\n"
    '"<CODE> is correct because <REASON>"\n'
    '"<CODE> is incorrect because <REASON> and <CODE> would be better because <REASON>"'
)


def format_task_list() -> str:
    """Render the shared TASKS list used by every prompt."""
    return "\n".join(f"- {code}: {desc}" for code, desc in TASKS.items())


def build_shared_instructions(response_schema: str) -> str:
    """Build instruction text shared by single and batch prompts."""
    codes = format_task_list()
    return (
        "Classify legal billing entries into exactly one task code.\n"
        f"Available codes:\n{codes}\n"
        "Rules:\n"
        "- Respond with JSON only, no prose or code fences.\n"
        f"- Response shape: {response_schema}\n"
        '- Fields: "code" (one of the available codes), '
        '"confidence" (number 0-1: overall certainty in the final code choice, '
        "considering ambiguity of narrative, closeness of second_best, "
        "and completeness of info; low if entry vague, could fit multiple codes, "
        "or second_best close; high only if narrative clearly matches one code), "
        '"second_best" (another code or null), '
        '"reason" (brief reason).\n'
        f"{REASON_STYLE}"
    )


class ClassificationResult(BaseModel):
    """Structured LLM output for a single billing classification."""

    code: str
    confidence: float = Field(ge=0, le=1)
    second_best: str | None = None
    reason: str = ""

    @field_validator("code", "second_best")
    @classmethod
    def normalize_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        else:
            return value.strip().upper()


class BatchClassificationResult(ClassificationResult):
    """One item of a batched classification response."""

    row_id: int = Field(ge=0)


def extract_model_text(raw: str) -> str:
    """Unwrap NDJSON from `opencode run --format json` to the model text."""
    text = raw.strip()
    if "\n" not in text:
        return text
    candidates: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        else:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
        if isinstance(obj, dict):
            part = obj.get("part")
            if (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ):
                candidates.append(part["text"])
            elif obj.get("type") == "text" and isinstance(obj.get("text"), str):
                candidates.append(obj["text"])
    if candidates:
        return candidates[-1].strip()
    else:
        return text


def strip_code_fence(text: str) -> str:
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if len(lines) >= 2:
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    else:
        return text.strip("`").strip()


def parse_model_output(raw: str) -> ClassificationResult:
    """Parse raw model output into a ClassificationResult.

    Accepts either a plain JSON string or NDJSON from
    `opencode run --format json` (uses last part.type==text payload).
    """
    text = raw.strip()
    if "\n" in text:
        candidates: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            else:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
            if isinstance(obj, dict):
                part = obj.get("part")
                if (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                ):
                    candidates.append(part["text"])
                elif obj.get("type") == "text" and isinstance(obj.get("text"), str):
                    candidates.append(obj["text"])
        if candidates:
            text = candidates[-1].strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        else:
            text = text.strip("`").strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model output is not valid JSON: {exc}") from exc

    try:
        return ClassificationResult.model_validate(payload)
    except Exception as exc:
        raise ValueError(
            f"Model output does not match ClassificationResult schema: {exc}"
        ) from exc


def parse_batch_output(raw: str) -> list[BatchClassificationResult]:
    """Parse a batched model response into per-row results.

    Accepts NDJSON-wrapped or plain JSON array output.
    """
    text = strip_code_fence(extract_model_text(raw))
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Batch model output is not valid JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError("Batch model output is not a JSON array")
    results: list[BatchClassificationResult] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        else:
            try:
                results.append(BatchClassificationResult.model_validate(item))
            except Exception:
                continue
    return results


def build_prompt(narrative: str, biller: str, hours: float) -> str:
    shared = build_shared_instructions(
        "a single JSON object matching this schema: "
        '{"code": "<CODE>", "confidence": <0-1>, '
        '"second_best": "<CODE or null>", "reason": "<brief reason>"}'
    )
    return f"{shared}\nBiller: {biller}\nHours: {hours}\nNarrative: {narrative}"


def build_batch_prompt(rows: list[dict]) -> str:
    shared = build_shared_instructions(
        "a JSON array only, one object per row, matching this schema: "
        '[{"row_id": <int>, "code": "<CODE>", "confidence": <0-1>, '
        '"second_best": "<CODE or null>", "reason": "<brief reason>"}]'
    )
    lines = []
    for row_id, row in enumerate(rows):
        narrative = row.get("narrative") or ""
        biller = row.get("biller") or ""
        try:
            hours = float(row.get("hours") or 0.0)
        except (TypeError, ValueError):
            hours = 0.0
        lines.append(
            f'Row {row_id}: biller="{biller}" hours={hours} narrative="{narrative}"'
        )
    entries = "\n".join(lines)
    return f"{shared}\nEntries:\n{entries}"


def is_low_confidence(result: ClassificationResult) -> bool:
    if result.confidence < 0.7:
        return True
    else:
        return result.code not in TASKS


def classify_narrative(
    narrative: str, biller: str, hours: float, model: str
) -> tuple[ClassificationResult, bool]:
    prompt = build_prompt(narrative, biller, hours)
    try:
        completed = subprocess.run(
            ["opencode", "run", "-m", model, "--format", "json"],
            input=prompt,
            capture_output=True,
            text=True,
            timeout=90,
        )
        raw = completed.stdout if completed.stdout else completed.stderr
        if completed.returncode != 0 and not raw.strip():
            raise RuntimeError(f"opencode run failed: {completed.stderr.strip()}")
        else:
            result = parse_model_output(raw)
    except (subprocess.SubprocessError, ValueError, RuntimeError, OSError) as exc:
        result = ClassificationResult(code="UNK", confidence=0.0, reason=str(exc))
    return result, is_low_confidence(result)


def classify_batch(
    rows: list[dict], model: str
) -> list[tuple[ClassificationResult, bool]]:
    """Classify up to BATCH_SIZE rows with a single model call.

    Returns per-row (result, needs_review) tuples in input order.
    Falls back to single-row classify_narrative when the batch fails.
    """
    if not rows:
        return []
    prompt = build_batch_prompt(rows)
    try:
        completed = subprocess.run(
            ["opencode", "run", "-m", model, "--format", "json"],
            input=prompt,
            capture_output=True,
            text=True,
            timeout=120,
        )
        raw = completed.stdout if completed.stdout else completed.stderr
        if completed.returncode != 0 and not raw.strip():
            raise RuntimeError(f"opencode run failed: {completed.stderr.strip()}")
        else:
            parsed = parse_batch_output(raw)
    except (subprocess.SubprocessError, ValueError, RuntimeError, OSError) as exc:
        print(f"Batch classify failed ({exc}); retrying {len(rows)} rows individually.")
        return [
            classify_narrative(
                str(row.get("narrative") or ""),
                str(row.get("biller") or ""),
                _coerce_hours(row.get("hours")),
                model,
            )
            for row in rows
        ]

    by_id = {item.row_id: item for item in parsed}
    results: list[tuple[ClassificationResult, bool]] = []
    for row_id in range(len(rows)):
        item = by_id.get(row_id)
        if item is None:
            fallback = ClassificationResult(
                code="UNK", confidence=0.0, reason="Missing from batch response"
            )
        else:
            fallback = ClassificationResult(
                code=item.code,
                confidence=item.confidence,
                second_best=item.second_best,
                reason=item.reason,
            )
        results.append((fallback, is_low_confidence(fallback)))
    return results


def _coerce_hours(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def classify_frame(
    df: polars.DataFrame, model: str, batch_size: int = BATCH_SIZE
) -> polars.DataFrame:
    all_rows = df.to_dicts()
    if not all_rows:
        return df.with_columns(
            [
                polars.Series("suggested_code", [], dtype=polars.String),
                polars.Series("confidence", [], dtype=polars.Float64),
                polars.Series("second_best", [], dtype=polars.String),
                polars.Series("reason", [], dtype=polars.String),
                polars.Series("needs_review", [], dtype=polars.Boolean),
            ]
        )
    if batch_size < 1:
        batch_size = BATCH_SIZE
    batches = [
        all_rows[i : i + batch_size] for i in range(0, len(all_rows), batch_size)
    ]
    print(f"Classifying {len(all_rows)} rows in {len(batches)} batch(es).")
    if len(batches) == 1:
        ordered = [classify_batch(batches[0], model)]
    else:
        with ThreadPoolExecutor(max_workers=4) as executor:
            ordered = list(
                executor.map(lambda batch: classify_batch(batch, model), batches)
            )
    codes: list[str] = []
    confidences: list[float] = []
    seconds: list[str | None] = []
    reasons: list[str] = []
    reviews: list[bool] = []
    for batch_results in ordered:
        for result, needs_review in batch_results:
            codes.append(result.code)
            confidences.append(result.confidence)
            seconds.append(result.second_best)
            reasons.append(result.reason)
            reviews.append(needs_review)
    return df.with_columns(
        [
            polars.Series("suggested_code", codes, dtype=polars.String),
            polars.Series("confidence", confidences, dtype=polars.Float64),
            polars.Series("second_best", seconds, dtype=polars.String),
            polars.Series("reason", reasons, dtype=polars.String),
            polars.Series("needs_review", reviews, dtype=polars.Boolean),
        ]
    )
