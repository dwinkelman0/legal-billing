"""Task-code definitions for billing classification (placeholder)."""

import argparse
import json

from pydantic import BaseModel, Field, field_validator

# TODO: Replace with real task codes + descriptions when provided.
TASKS = {
    "LIT": "Litigation work - court filings, hearings, trial prep",
    "EXP": "Expense review - costs, disbursements, vendor bills",
    "DIS": "Discovery - document review, requests, productions",
    "ADM": "Administrative - scheduling, filing, client communication",
}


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
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(
                    part.get("text"), str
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
        raise ValueError(f"Model output does not match ClassificationResult schema: {exc}") from exc


def main() -> None:
    """CLI entrypoint (placeholder until subprocess classification lands)."""
    parser = argparse.ArgumentParser(description="Classify billing records.")
    parser.parse_args()


if __name__ == "__main__":
    main()
