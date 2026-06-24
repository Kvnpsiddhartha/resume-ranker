#!/usr/bin/env python3
"""Step 3: submit or run LLM-oracle scoring for the stratified candidate sample."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path as _BootPath

    _repo_root = str(_BootPath(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import argparse
import asyncio
import gzip
import json
import os
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from loguru import logger
from tqdm import tqdm

from config.settings import configure_logging, pipeline_cfg
from core.providers.anthropic_provider import AnthropicProvider
from core.providers.base import BatchRequest, BatchResult
from core.providers.factory import get_provider


SYSTEM_PROMPT = """You are a senior technical recruiter and ML engineer evaluating candidates for a specific role.
You understand both technical depth (ML systems, embeddings, retrieval) and cultural fit
(shipper vs researcher, product vs consulting mindset).
You return ONLY valid JSON. No preamble, no explanation, no markdown."""

SCORE_PROMPT_TEMPLATE = """\
You are evaluating a candidate for this role:

<role>
Summary: {role_summary}
Ideal candidate: {ideal}
Must have: {hard_reqs}
Disqualifiers: {disqualifiers}
Cultural signals: {culture}
</role>

<candidate>
Title: {title} | YoE: {yoe} | Company: {company} ({size}, {industry})
Location: {location} | Relocate: {relocate}

Career history (most recent first):
{career}

Advanced/expert skills:
{skills}

Platform behavioral signals:
- Last active: {last_active} | Open to work: {open_to_work}
- Recruiter response rate: {rr:.0%} | Notice period: {notice}d
- GitHub activity score: {github} | Saved by recruiters (30d): {saved}
- Interview completion rate: {icr:.0%}
- Assessment scores: {assessments}

Education:
{education}

Certifications: {certs}
</candidate>

Score this candidate 0-100 for this specific role. Use the full range.

Scoring guide:
0-15: Wrong domain, clear disqualifier, or honeypot profile
16-35: Adjacent skills; missing core requirements or production experience
36-55: Partial fit — some relevant background, meaningful gaps
56-75: Good fit — meets most requirements, minor concerns
76-90: Strong fit — meets all requirements, clear production ML signals
91-100: Exceptional — rare profile, all signals align

Return ONLY this JSON (no extra keys, no markdown):
{{
  "score": <integer 0-100>,
  "tier": <integer 1-5>,
  "key_strength": "<the single most compelling signal for this role>",
  "key_concern": "<the most important gap or risk, or null>",
  "disqualifier_triggered": <true|false>,
  "disqualifier_reason": "<specific reason or null>",
  "production_signals_found": ["<specific phrase from career description showing production ML>"],
  "is_keyword_stuffer": <true|false>,
  "shipper_vs_researcher": "shipper" | "researcher" | "unclear",
  "career_description_quality": <integer 1-5>
}}"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_RESULT_KEYS = frozenset({
    "candidate_id", "score", "tier", "key_strength", "key_concern",
    "disqualifier_triggered", "disqualifier_reason", "production_signals_found",
    "is_keyword_stuffer", "shipper_vs_researcher", "career_description_quality", "parse_error",
})


def _text(value: Any, limit: int | None = None) -> str:
    if value is None:
        result = ""
    else:
        result = str(value).encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        result = " ".join(result.split())
    return result[:limit].rstrip() if limit is not None else result


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_candidate_prompt(candidate: dict, jd: dict) -> str:
    """Build a bounded, role-specific scoring prompt from raw source records."""
    profile, signals = _mapping(candidate.get("profile")), _mapping(candidate.get("redrob_signals"))
    career_history = candidate.get("career_history") if isinstance(candidate.get("career_history"), list) else []
    career_lines: list[str] = []
    for job in career_history[:4]:
        job = _mapping(job)
        career_lines.append(
            f"- {_text(job.get('title'), 120) or '?'} @ {_text(job.get('company'), 120) or '?'} "
            f"({_text(job.get('industry'), 80) or '?'}, {_text(job.get('company_size'), 80) or '?'}, "
            f"{_number(job.get('duration_months')):g}mo): {_text(job.get('description'), 300)}"
        )
    skills = candidate.get("skills") if isinstance(candidate.get("skills"), list) else []
    skills_str = ", ".join(
        f"{_text(skill.get('name'), 80)} ({_text(skill.get('proficiency')).lower()}, {_number(skill.get('duration_months')):g}mo)"
        for raw_skill in skills
        if isinstance(raw_skill, dict)
        for skill in [raw_skill]
        if _text(skill.get("proficiency")).lower() in {"advanced", "expert"}
    )[:500]
    education = candidate.get("education") if isinstance(candidate.get("education"), list) else []
    education_str = "; ".join(
        f"{_text(item.get('degree'), 100)} {_text(item.get('field_of_study'), 100)} @ "
        f"{_text(item.get('institution'), 120)} ({_text(item.get('tier'), 30) or '?'})"
        for raw_item in education[:2] if isinstance(raw_item, dict) for item in [raw_item]
    ) or "Not specified"
    certifications = candidate.get("certifications") if isinstance(candidate.get("certifications"), list) else []
    certs_str = "; ".join(_text(item.get("name"), 150) for item in certifications[:3] if isinstance(item, dict)) or "None"
    assessments = json.dumps(_mapping(signals.get("skill_assessment_scores")), ensure_ascii=False, separators=(",", ":"))[:500]
    return SCORE_PROMPT_TEMPLATE.format(
        role_summary=_text(jd.get("role_summary"), 800),
        ideal=_text(jd.get("ideal_candidate_description"), 1_500),
        hard_reqs="; ".join(_text(v, 250) for v in jd.get("hard_requirements", []) if v)[:1_500],
        disqualifiers="; ".join(_text(v, 250) for v in (jd.get("explicit_disqualifiers", []) + jd.get("implicit_disqualifiers", [])) if v)[:1_500],
        culture="; ".join(_text(v, 180) for v in jd.get("cultural_signals", []) if v)[:800],
        title=_text(profile.get("current_title"), 150), yoe=_number(profile.get("years_of_experience")),
        company=_text(profile.get("current_company"), 150), size=_text(profile.get("current_company_size"), 80),
        industry=_text(profile.get("current_industry"), 100), location=_text(profile.get("location"), 100),
        relocate=bool(signals.get("willing_to_relocate")), career="\n".join(career_lines) or "Not specified",
        skills=skills_str or "None listed at advanced/expert level", last_active=_text(signals.get("last_active_date"), 40),
        open_to_work=bool(signals.get("open_to_work_flag")), rr=max(0.0, min(1.0, _number(signals.get("recruiter_response_rate")))),
        notice=_number(signals.get("notice_period_days")), github=_number(signals.get("github_activity_score")),
        saved=_number(signals.get("saved_by_recruiters_30d")), icr=max(0.0, min(1.0, _number(signals.get("interview_completion_rate")))),
        assessments=assessments or "{}", education=education_str, certs=certs_str,
    )


def _default_result(candidate_id: str, error: str) -> dict[str, Any]:
    return {"candidate_id": candidate_id, "score": 10, "tier": 5, "key_strength": None,
            "key_concern": "LLM scoring failed", "disqualifier_triggered": False, "disqualifier_reason": None,
            "production_signals_found": [], "is_keyword_stuffer": False, "shipper_vs_researcher": "unclear",
            "career_description_quality": 1, "parse_error": True, "parse_error_message": error[:300]}


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _parse_llm_response(text: str, cid: str) -> dict[str, Any]:
    """Parse and strictly normalize one LLM JSON response into the training-label schema."""
    try:
        cleaned = _FENCE_RE.sub("", (text or "").strip()).strip()
        start = cleaned.find("{")
        if start < 0:
            raise ValueError("response contains no JSON object")
        parsed, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        if not isinstance(parsed, dict):
            raise ValueError("JSON response must be an object")
        score = max(0, min(100, int(_number(parsed.get("score"), 10))))
        tier = max(1, min(5, int(_number(parsed.get("tier"), 3))))
        quality = max(1, min(5, int(_number(parsed.get("career_description_quality"), 1))))
        production = parsed.get("production_signals_found")
        if not isinstance(production, list):
            production = []
        orientation = _text(parsed.get("shipper_vs_researcher")).lower()
        if orientation not in {"shipper", "researcher", "unclear"}:
            orientation = "unclear"
        return {"candidate_id": cid, "score": score, "tier": tier,
                "key_strength": _text(parsed.get("key_strength"), 500) or None,
                "key_concern": _text(parsed.get("key_concern"), 500) or None,
                "disqualifier_triggered": _coerce_bool(parsed.get("disqualifier_triggered")),
                "disqualifier_reason": _text(parsed.get("disqualifier_reason"), 500) or None,
                "production_signals_found": [_text(item, 300) for item in production if _text(item, 300)][:20],
                "is_keyword_stuffer": _coerce_bool(parsed.get("is_keyword_stuffer")),
                "shipper_vs_researcher": orientation, "career_description_quality": quality, "parse_error": False}
    except Exception as exc:  # malformed model output must never kill a long scoring job
        logger.warning("LLM score parse failed", candidate_id=cid, error=str(exc), raw_response=(text or "")[:200])
        return _default_result(cid, str(exc))


def _load_scored_ids(path: Path) -> set[str]:
    """Return only successfully parsed labels; malformed output must be retried."""
    ids: set[str] = set()
    if not path.exists():
        return ids
    for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        try:
            record = json.loads(line)
            candidate_id = record.get("candidate_id")
            if isinstance(candidate_id, str) and candidate_id and not bool(record.get("parse_error")):
                ids.add(candidate_id)
        except (json.JSONDecodeError, AttributeError):
            logger.warning("Ignoring malformed existing score record", path=str(path), line_number=line_number)
    return ids


def _save_results(results: list[BatchResult] | list[dict[str, Any]], path: Path) -> int:
    """Append de-duplicated, independently-valid JSONL records and fsync them."""
    existing = _load_scored_ids(path)
    records: list[dict[str, Any]] = []
    for item in results:
        if isinstance(item, BatchResult):
            record = _parse_llm_response(item.response, item.id) if item.ok else _default_result(item.id, item.error or "provider error")
        else:
            record = item
        candidate_id = record.get("candidate_id")
        if isinstance(candidate_id, str) and candidate_id and candidate_id not in existing:
            records.append(record)
            existing.add(candidate_id)
    if not records:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        output.flush()
        os.fsync(output.fileno())
    return len(records)


async def _complete_and_save_in_chunks(
    provider: Any,
    requests: list[BatchRequest],
    *,
    max_tokens: int,
    temperature: float,
    chunk_size: int,
    scores_path: Path,
) -> int:
    """Complete immediate-provider requests in durable chunks.

    A long run may be interrupted. Saving each completed chunk means at most one
    chunk needs to be reconstructed from the response cache on the next resume.
    """
    saved_total = 0
    effective_chunk_size = max(1, chunk_size)
    for offset in range(0, len(requests), effective_chunk_size):
        chunk = requests[offset: offset + effective_chunk_size]
        results = await provider.complete_batch(chunk, max_tokens=max_tokens, temperature=temperature)
        saved = _save_results(results, scores_path)
        saved_total += saved
        logger.info(
            "Immediate-provider chunk saved",
            completed=min(offset + len(chunk), len(requests)),
            total=len(requests),
            chunk_size=len(chunk),
            saved=saved,
            saved_total=saved_total,
        )
    return saved_total


def _mock_oracle_record(candidate: dict[str, Any]) -> dict[str, Any]:
    """Deterministic test-only label generator for offline pipeline verification."""
    profile = _mapping(candidate.get("profile"))
    skills = candidate.get("skills") if isinstance(candidate.get("skills"), list) else []
    career = candidate.get("career_history") if isinstance(candidate.get("career_history"), list) else []
    title = _text(profile.get("current_title")).lower()
    corpus = " ".join(_text(job.get("description")) for job in career if isinstance(job, dict)).lower()
    skill_names = {_text(skill.get("name")).lower() for skill in skills if isinstance(skill, dict)}
    relevant = ("embedding", "retrieval", "vector", "ranking", "search", "faiss", "qdrant", "elasticsearch", "pytorch", "ndcg", "mrr")
    hits = sum(token in corpus or any(token in skill for skill in skill_names) for token in relevant)
    production = [token for token in ("deployed", "production", "scale", "latency", "a/b test", "evaluation") if token in corpus]
    score = 8 + min(55, hits * 6) + min(18, len(production) * 4)
    if any(token in title for token in ("ml", "ai", "nlp", "data scientist")):
        score += 15
    if 5 <= _number(profile.get("years_of_experience")) <= 9:
        score += 4
    consulting_only = bool(career) and all("consult" in _text(job.get("company")).lower() or _text(job.get("company")).lower() in {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"} for job in career if isinstance(job, dict))
    disqualified = consulting_only or ("research" in corpus and not production)
    if disqualified:
        score = min(score, 15)
    score = int(max(0, min(100, score)))
    return {"candidate_id": str(candidate["candidate_id"]), "score": score, "tier": max(1, min(5, 5 - score // 20)),
            "key_strength": "deterministic offline fixture score", "key_concern": "offline fixture label; not an LLM assessment",
            "disqualifier_triggered": disqualified, "disqualifier_reason": "consulting-only or research-only fixture signal" if disqualified else None,
            "production_signals_found": production, "is_keyword_stuffer": False,
            "shipper_vs_researcher": "researcher" if "research" in corpus and not production else "shipper",
            "career_description_quality": 3, "parse_error": False, "label_source": "offline_fixture"}


def load_candidates_streaming(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as source:  # type: ignore[arg-type]
        for line_number, line in enumerate(source, 1):
            try:
                record = json.loads(line)
                if isinstance(record, dict):
                    yield record
            except json.JSONDecodeError:
                logger.warning("Skipping malformed candidate JSON", line_number=line_number)


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        json.dump(value, temporary, indent=2)
        temporary.write("\n")
        temporary_name = temporary.name
    os.replace(temporary_name, path)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    paths = pipeline_cfg["paths"]
    parser = argparse.ArgumentParser(description="Submit LLM oracle scoring requests (Step 3).")
    parser.add_argument("--candidates", type=Path, default=Path(paths["candidates_file"]))
    parser.add_argument("--sample-ids", type=Path, default=Path(paths["artifacts_dir"]) / "scoring_sample_ids.json")
    parser.add_argument("--jd-structure", type=Path, default=Path(paths["artifacts_dir"]) / "jd_structure.json")
    parser.add_argument("--out-dir", type=Path, default=Path(paths["artifacts_dir"]))
    parser.add_argument("--provider", choices=("featherless", "anthropic", "openrouter", "aiml"))
    parser.add_argument("--limit", type=int, help="Score at most this many remaining candidates; use with --resume for a live smoke test.")
    parser.add_argument("--no-batch", action="store_true", help="Use immediate provider batch completion instead of Anthropic Message Batches.")
    parser.add_argument("--resume", action="store_true", help="Skip candidate IDs already persisted to llm_scores.jsonl.")
    parser.add_argument("--force", action="store_true", help="Allow replacing an existing Anthropic batch manifest (may submit duplicates).")
    parser.add_argument("--mock", action="store_true", help="Write deterministic test-only oracle labels without an API call.")
    return parser.parse_args(argv)


async def async_main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    for source in (args.candidates, args.sample_ids, args.jd_structure):
        if not source.is_file():
            logger.error("Required input file not found", path=str(source))
            return 1
    try:
        sample_ids = set(json.loads(args.sample_ids.read_text(encoding="utf-8")))
        jd = json.loads(args.jd_structure.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("Unable to load scoring inputs", error=str(exc))
        return 1
    if not isinstance(jd, dict) or not all(isinstance(value, str) for value in (jd.get("role_summary"), jd.get("ideal_candidate_description"))):
        logger.error("JD structure is missing required role text", path=str(args.jd_structure))
        return 1
    scores_path = args.out_dir / "llm_scores.jsonl"
    already_scored = _load_scored_ids(scores_path) if args.resume else set()
    candidates = [candidate for candidate in tqdm(load_candidates_streaming(args.candidates), desc="Loading sample candidates", unit="candidate")
                  if candidate.get("candidate_id") in sample_ids and candidate.get("candidate_id") not in already_scored]
    if args.limit is not None:
        if args.limit < 1:
            logger.error("--limit must be at least 1", limit=args.limit)
            return 1
        candidates = candidates[:args.limit]
    if not candidates:
        logger.info("No candidates require scoring", sample_size=len(sample_ids), already_scored=len(already_scored))
        return 0
    if args.mock:
        saved = _save_results([_mock_oracle_record(candidate) for candidate in candidates], scores_path)
        logger.warning("Wrote test-only offline fixture labels; do not use as live oracle results", submitted=len(candidates), saved=saved)
        return 0
    provider_cfg = dict(pipeline_cfg["pipeline"]["llm_scoring"])
    if args.provider:
        # Factory reads settings.provider; this explicit override keeps it isolated from .env mutation.
        from config.settings import settings
        provider = get_provider(
            settings=settings.model_copy(update={"provider": args.provider}),
            cfg=provider_cfg,
            model=provider_cfg.get("scoring_model"),
        )
    else:
        provider = get_provider(cfg=provider_cfg, model=provider_cfg.get("scoring_model"))
    requests = [BatchRequest(id=candidate["candidate_id"], prompt=format_candidate_prompt(candidate, jd), system=SYSTEM_PROMPT)
                for candidate in candidates]
    max_tokens, temperature = int(provider_cfg.get("max_tokens", 512)), float(provider_cfg.get("temperature", 0.0))
    use_native_batch = isinstance(provider, AnthropicProvider) and bool(provider_cfg.get("use_batch_api", True)) and not args.no_batch
    if not use_native_batch:
        saved = await _complete_and_save_in_chunks(
            provider,
            requests,
            max_tokens=max_tokens,
            temperature=temperature,
            chunk_size=int(provider_cfg.get("immediate_batch_chunk_size", 20)),
            scores_path=scores_path,
        )
        logger.success("LLM scores saved", submitted=len(requests), saved=saved, path=str(scores_path))
        return 0

    manifest_path = args.out_dir / "batch_ids.json"
    if manifest_path.exists() and not args.force:
        logger.error(
            "Existing batch manifest found; refusing to submit possible duplicate requests",
            path=str(manifest_path),
            hint="Run step3b_retrieve_batch.py, or pass --force only if intentional.",
        )
        return 1
    chunk_size = min(100, max(1, int(provider_cfg.get("batch_size", 50))))
    batch_ids: list[str] = []
    for offset in range(0, len(requests), chunk_size):
        batch_ids.append(await provider.submit_batch(requests[offset: offset + chunk_size], max_tokens=max_tokens, temperature=temperature))
    _atomic_write_json(manifest_path, {"batch_ids": batch_ids, "candidate_count": len(requests)})
    (args.out_dir / "batch_id.txt").write_text("\n".join(batch_ids) + "\n", encoding="utf-8")
    logger.success("Anthropic batches submitted", batches=len(batch_ids), candidates=len(requests), manifest=str(manifest_path))
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    try:
        return asyncio.run(async_main(argv))
    except (OSError, ValueError) as exc:
        logger.error("LLM scoring submission failed", error=str(exc), error_type=type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
