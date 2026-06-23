#!/usr/bin/env python3
"""
Step 1: LLM-based JD decomposition.

Reads the raw job description, sends it to the configured LLM provider, and
extracts a structured ``JDStructure`` JSON.  The output drives every downstream
precompute step — embedding, feature extraction, and LightGBM training.

Usage
-----
    python precompute/step1_parse_jd.py                        # default settings
    python precompute/step1_parse_jd.py --dry-run              # print prompt, no API call
    python precompute/step1_parse_jd.py --smoke-test           # offline self-test, no API key needed
    python precompute/step1_parse_jd.py --provider openrouter  # switch provider
    python precompute/step1_parse_jd.py --jd path/to/jd.txt   # custom JD file
    python precompute/step1_parse_jd.py --out-dir /tmp/arts    # custom output dir

Outputs (all written to ``artifacts/`` by default)
--------------------------------------------------
    jd_structure.json            Validated JDStructure as JSON
    jd_embedding_text.txt        LLM-distilled text for JD embedding (full)
    jd_skills_embedding_text.txt Skills-facet text for sim_skills embedding
    jd_parse_raw_error.txt       Written only on complete parse failure (debug)
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Direct-run sys.path bootstrap — allows ``python precompute/step1_parse_jd.py``
# from the repo root without PYTHONPATH tricks.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path as _BootPath

    _repo_root = str(_BootPath(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import argparse
import asyncio
import json
import re
import sys
import time
import zipfile
from xml.etree import ElementTree
from pathlib import Path
from typing import Any, Final

from loguru import logger
from pydantic import ValidationError

from config.settings import configure_logging, pipeline_cfg, settings
from core.providers.base import BaseProvider
from core.schemas.jd_structure import JDStructure, parse_jd_structure

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: System prompt instructs the LLM to behave as a technical recruiter and
#: return only raw JSON — no preamble, no markdown fences.
_SYSTEM_PROMPT: Final[str] = (
    "You are an expert technical recruiter and ML engineer. "
    "You extract structured hiring intent from job descriptions with high precision. "
    "You understand the difference between what a JD says and what it means — "
    "especially for AI/ML roles where keyword lists often obscure actual requirements. "
    "Return ONLY valid JSON matching the requested schema. "
    "No preamble, no markdown fences, no explanation."
)

#: Maximum LLM retries for JSON-parse or Pydantic-validation failures.
#: (Transient API errors are handled separately by the provider's own retry.)
_MAX_PARSE_ATTEMPTS: Final[int] = 3

#: Regex to strip leading/trailing markdown code fences (```json ... ``` or ``` ... ```)
_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"^```(?:json)?\s*\n|^```\s*$", re.MULTILINE
)

_DOCX_NAMESPACE: Final[dict[str, str]] = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
}


def _extract_docx_plain_text(path: Path) -> str:
    """Dependency-free DOCX text fallback, preserving paragraph boundaries only."""
    try:
        with zipfile.ZipFile(path) as document:
            root = ElementTree.fromstring(document.read("word/document.xml"))
    except (KeyError, OSError, zipfile.BadZipFile, ElementTree.ParseError) as exc:
        raise ValueError(f"Unable to read DOCX job description '{path}': {exc}") from exc

    paragraphs = []
    for paragraph in root.findall(".//w:p", _DOCX_NAMESPACE):
        text = "".join(node.text or "" for node in paragraph.findall(".//w:t", _DOCX_NAMESPACE)).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs).strip()


def _extract_docx_markdown(path: Path) -> str:
    """Convert semantic DOCX structure to compact Markdown for the LLM prompt."""
    try:
        import mammoth
        from markdownify import markdownify
    except ImportError:
        logger.warning(
            "DOCX semantic conversion dependencies are unavailable; falling back to plain text",
            path=str(path),
            hint="Install requirements.txt to preserve headings, lists, bold text, and tables.",
        )
        return _extract_docx_plain_text(path)

    try:
        with path.open("rb") as source:
            result = mammoth.convert_to_html(source)
    except OSError as exc:
        raise ValueError(f"Unable to read DOCX job description '{path}': {exc}") from exc

    for message in result.messages:
        logger.warning("DOCX conversion warning", path=str(path), conversion_message=str(message))
    markdown = markdownify(
        result.value,
        heading_style="ATX",
        bullets="-",
        strip=["img"],  # Images add tokens but do not contain usable JD requirements.
    )
    markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()
    return markdown or _extract_docx_plain_text(path)


def load_jd_text(path: Path) -> str:
    """Load a text JD or turn a DOCX's semantic structure into Markdown."""
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".docx":
        return _extract_docx_markdown(path)
    raise ValueError(f"Unsupported JD file type '{path.suffix}'. Use .txt or .docx.")


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_jd_parse_prompt(jd_text: str) -> str:
    """
    Construct the user-turn prompt for LLM-based JD decomposition.

    The prompt requests the LLM to extract *intent*, not just keywords —
    including disqualifiers that the JD implies but does not state explicitly.
    The schema template is embedded inline so the model has an exact target.

    Parameters
    ----------
    jd_text:
        Raw job description text (UTF-8 string).

    Returns
    -------
    str
        Fully formed prompt ready to pass to ``provider.complete()``.
    """
    return f"""\
Read this job description and extract structured intent — not just keywords,
but what the role *actually* requires.

<jd>
{jd_text}
</jd>

Return ONLY valid JSON with this exact schema:
{{
  "role_summary": "one sentence: core function of this role",
  "ideal_candidate_description": "3-4 sentences describing the perfect hire profile",
  "hard_requirements": ["concrete must-have things; be specific about tech stack intent not just names"],
  "soft_requirements": ["nice-to-haves"],
  "explicit_disqualifiers": ["things the JD explicitly says they do not want"],
  "implicit_disqualifiers": ["things a skilled recruiter would infer as disqualifying from context"],
  "key_skills_ranked": ["skills in priority order; top 15 max; lowercase"],
  "company_type_signal": "product",
  "location_preference": {{
    "preferred": ["pune", "noida"],
    "acceptable": ["hyderabad", "mumbai", "delhi ncr", "bangalore", "bengaluru"],
    "hard_exclude": []
  }},
  "experience_range": {{
    "min_years": 4,
    "max_years": 12,
    "sweet_spot": [5, 9]
  }},
  "cultural_signals": ["what kind of person succeeds at this company"],
  "shipper_vs_researcher": "shipper"
}}\
"""


# ---------------------------------------------------------------------------
# Embedding text builders
# ---------------------------------------------------------------------------


def build_jd_embedding_text(jd: JDStructure) -> str:
    """
    Build a rich plain-text representation of the JD optimised for embedding.

    This is **not** the raw JD text — it is the LLM-distilled *intent*,
    ordered so that the highest-signal content appears first.  Embedding this
    instead of the raw JD yields sharper cosine-similarity scores against
    candidate profiles.

    Used to produce ``artifacts/jd_embedding_text.txt`` and, at rank time,
    to embed the JD into the ``sim_work`` and ``sim_identity`` spaces.

    Parameters
    ----------
    jd:
        Validated ``JDStructure`` instance.

    Returns
    -------
    str
        Plain-text embedding input (typically 200–500 words).
    """
    parts: list[str] = [
        jd.ideal_candidate_description,
        "",
        f"Required capabilities: {'. '.join(jd.hard_requirements)}.",
        "",
        f"Priority skills: {', '.join(jd.key_skills_ranked[:15])}.",
        "",
        "Disqualifiers: "
        + ". ".join(jd.explicit_disqualifiers + jd.implicit_disqualifiers)
        + ".",
        "",
        jd.role_summary,
        "",
        f"Cultural fit: {'. '.join(jd.cultural_signals)}.",
    ]
    return "\n".join(parts)


def build_jd_skills_embedding_text(jd: JDStructure) -> str:
    """
    Build a concise skills-facet text for the ``sim_skills`` embedding column.

    Kept separate from the full embedding text so the skill-specific cosine
    similarity (``sim_skills`` feature in LightGBM) is computed against a
    skills-optimised representation rather than a diluted full-JD embedding.

    Parameters
    ----------
    jd:
        Validated ``JDStructure`` instance.

    Returns
    -------
    str
        Short skills-focused plain text.
    """
    skills_str = ", ".join(jd.key_skills_ranked[:20]) if jd.key_skills_ranked else "ML engineering"
    return (
        f"Expert skills required: {skills_str}. "
        "Production experience required in: embeddings, vector search, ranking, retrieval systems. "
        "Proficiency expected: advanced to expert level."
    )


# ---------------------------------------------------------------------------
# Core: LLM parse with retry
# ---------------------------------------------------------------------------


async def parse_jd_with_retry(
    provider: BaseProvider,
    prompt: str,
    *,
    out_dir: Path,
    max_attempts: int = _MAX_PARSE_ATTEMPTS,
) -> JDStructure:
    """
    Invoke the LLM to parse the JD, retrying on JSON / validation failures.

    Retry triggers
    ~~~~~~~~~~~~~~
    - ``json.JSONDecodeError``  — malformed JSON in the LLM response
    - ``pydantic.ValidationError`` — structurally invalid parsed dict
    - Detected truncation (response does not end with ``}``)

    Each retry appends a correction hint to the original prompt.  Transient
    API errors (rate limits, network timeouts) are handled by the provider's
    own tenacity retry logic and do **not** count as parse attempts.

    Parameters
    ----------
    provider:
        Configured ``BaseProvider`` (Featherless / Anthropic / OpenRouter / AIML).
    prompt:
        User-turn prompt built by ``build_jd_parse_prompt()``.
    out_dir:
        Directory for debug artefacts written on final failure.
    max_attempts:
        Maximum total parse attempts (default: 3).

    Returns
    -------
    JDStructure
        Fully validated, deduplicated ``JDStructure``.

    Raises
    ------
    RuntimeError
        All attempts exhausted without a valid parse.  Raw response is saved
        to ``<out_dir>/jd_parse_raw_error.txt`` for inspection.
    """
    bound_log = logger.bind(step="step1_parse_jd", provider=provider.provider_name)
    last_error: Exception | None = None
    last_raw_text: str = ""
    current_prompt = prompt

    for attempt in range(1, max_attempts + 1):
        bound_log.info(f"Parse attempt {attempt}/{max_attempts}")
        t0 = time.monotonic()

        # --- LLM call (provider handles transient API retries internally) ---
        try:
            raw_text = await provider.complete(
                prompt=current_prompt,
                system=_SYSTEM_PROMPT,
                max_tokens=2000,
                temperature=0.0,
                response_format="json",
            )
            last_raw_text = raw_text
        except Exception as exc:
            # API-level failure after provider exhausted its own retries
            bound_log.error(
                "LLM API call failed after provider retries",
                attempt=attempt,
                error=str(exc),
                error_type=type(exc).__name__,
            )
            raise RuntimeError(
                f"LLM API call failed (attempt {attempt}/{max_attempts}): {exc}"
            ) from exc

        elapsed_ms = (time.monotonic() - t0) * 1_000
        bound_log.debug(
            "LLM response received",
            attempt=attempt,
            elapsed_ms=round(elapsed_ms, 1),
            response_chars=len(raw_text),
        )

        # --- Strip markdown fences ---
        cleaned = _FENCE_RE.sub("", raw_text).strip()

        # --- Truncation detection ---
        # A valid JSON object must end with '}'; trailing '...' or ',' signals
        # the model was cut off mid-output.
        last_char = cleaned[-1] if cleaned else ""
        if last_char not in ("}", "]"):
            bound_log.warning(
                "Possible truncated response — closing brace or bracket not found",
                attempt=attempt,
                truncation_detected=True,
                last_char=repr(last_char),
                suffix=repr(cleaned[-30:]),
            )
            last_error = ValueError(
                f"Response appears truncated (last char: {last_char!r})"
            )
            current_prompt = (
                prompt
                + "\n\nIMPORTANT: Your previous response appeared truncated "
                "and did not contain complete JSON. Return the COMPLETE JSON "
                "object — do not omit or cut off any field."
            )
            continue

        # --- JSON decode ---
        try:
            parsed: dict[str, Any] = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            bound_log.warning(
                "JSON decode failed",
                attempt=attempt,
                json_error=str(exc),
                raw_preview=repr(raw_text[:300]),
            )
            last_error = exc
            current_prompt = (
                prompt
                + "\n\nThe previous JSON was malformed. "
                "Return only valid JSON with no extra text."
            )
            continue

        if not isinstance(parsed, dict):
            bound_log.warning(
                "LLM returned non-object JSON root",
                attempt=attempt,
                root_type=type(parsed).__name__,
            )
            last_error = ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            current_prompt = (
                prompt
                + "\n\nThe previous response was not a JSON object. "
                "Return a single JSON object (starts with '{', ends with '}')."
            )
            continue

        # --- Deduplicate key_skills_ranked while preserving order ---
        if "key_skills_ranked" in parsed and isinstance(
            parsed["key_skills_ranked"], list
        ):
            seen_skills: set[str] = set()
            deduped: list[str] = []
            for skill in parsed["key_skills_ranked"]:
                if isinstance(skill, str):
                    normalised = skill.strip().lower()
                    if normalised and normalised not in seen_skills:
                        seen_skills.add(normalised)
                        deduped.append(normalised)
            parsed["key_skills_ranked"] = deduped

        # --- Pydantic validation ---
        try:
            jd_structure = parse_jd_structure(parsed)
        except ValidationError as exc:
            error_summary = "; ".join(
                f"{'.'.join(str(loc) for loc in e['loc'])} — {e['msg']}"
                for e in exc.errors()[:5]
            )
            bound_log.warning(
                "Pydantic validation failed",
                attempt=attempt,
                validation_errors=exc.error_count(),
                error_summary=error_summary,
            )
            last_error = exc
            current_prompt = (
                prompt
                + f"\n\nThe previous JSON failed schema validation with these errors: "
                f"{error_summary}. "
                "Fix ALL validation errors and return valid JSON only."
            )
            continue

        # --- Success ---
        bound_log.success(
            "JD parsed and validated",
            attempt=attempt,
            elapsed_ms=round(elapsed_ms, 1),
            role_summary=jd_structure.role_summary[:80],
            hard_req_count=len(jd_structure.hard_requirements),
            skill_count=len(jd_structure.key_skills_ranked),
            top_skills=jd_structure.key_skills_ranked[:5],
        )
        return jd_structure

    # --- All attempts exhausted ---
    error_path = out_dir / "jd_parse_raw_error.txt"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        error_path.write_text(
            f"All {max_attempts} parse attempts failed.\n"
            f"Last error: {last_error}\n\n"
            f"Last raw LLM response:\n{last_raw_text}",
            encoding="utf-8",
        )
        bound_log.error(
            "All parse attempts exhausted — raw response saved",
            debug_path=str(error_path),
            last_error=str(last_error),
        )
    except OSError as save_err:
        bound_log.error(
            "Could not save debug file",
            path=str(error_path),
            save_error=str(save_err),
        )

    raise RuntimeError(
        f"JD parse failed after {max_attempts} attempts. "
        f"Last error: {last_error}. "
        f"Raw response saved to: {error_path}"
    )


# ---------------------------------------------------------------------------
# Main async pipeline
# ---------------------------------------------------------------------------


async def run(
    jd_path: Path,
    provider_override: str | None,
    out_dir: Path,
    dry_run: bool,
) -> None:
    """
    Full JD parse pipeline: load → prompt → LLM → validate → save artefacts.

    Parameters
    ----------
    jd_path:
        Path to the raw JD source file (.txt or .docx).
    provider_override:
        If set, overrides the provider configured in settings / ``.env``.
    out_dir:
        Directory to write output artefacts.
    dry_run:
        If True, print the system + user prompts to stdout and exit without
        making any API call.
    """
    bound_log = logger.bind(step="step1_parse_jd")

    # ------------------------------------------------------------------
    # Validate inputs
    # ------------------------------------------------------------------
    if not jd_path.exists():
        raise FileNotFoundError(
            f"JD file not found: {jd_path.resolve()}\n"
            "Ensure the file exists or pass --jd <path> to override."
        )

    jd_text = load_jd_text(jd_path)
    if not jd_text:
        raise ValueError(f"JD file is empty: {jd_path.resolve()}")

    bound_log.info(
        "JD file loaded",
        jd_path=str(jd_path.resolve()),
        char_count=len(jd_text),
        line_count=jd_text.count("\n") + 1,
        estimated_prompt_tokens=len(jd_text) // 4,
    )

    # ------------------------------------------------------------------
    # Build prompt
    # ------------------------------------------------------------------
    prompt = build_jd_parse_prompt(jd_text)
    bound_log.info(f"Prompt tokens estimated: ~{len(prompt) // 4}")

    # ------------------------------------------------------------------
    # Dry-run: dump both prompts and exit
    # ------------------------------------------------------------------
    if dry_run:
        separator = "=" * 72
        print(separator)
        print("SYSTEM PROMPT")
        print(separator)
        print(_SYSTEM_PROMPT)
        print()
        print(separator)
        print("USER PROMPT")
        print(separator)
        print(prompt)
        print()
        print("(dry-run — no API call made)")
        return

    # ------------------------------------------------------------------
    # Resolve provider
    # ------------------------------------------------------------------
    if provider_override:
        bound_log.info(
            "Provider override requested",
            original=settings.provider,
            override=provider_override,
        )
        # Build a fresh Settings instance with the override injected
        import os
        os.environ["PROVIDER"] = provider_override
        from config.settings import Settings as _Settings
        _overridden = _Settings()
        from core.providers.factory import get_provider as _gpv
        provider = _gpv(
            settings=_overridden,
            model=pipeline_cfg["pipeline"]["llm_scoring"].get("jd_model"),
        )
    else:
        from core.providers.factory import get_provider as _gpv
        provider = _gpv(model=pipeline_cfg["pipeline"]["llm_scoring"].get("jd_model"))

    bound_log.bind(provider=provider.provider_name, model=provider.model_name).info(
        "Starting JD parse"
    )

    # ------------------------------------------------------------------
    # Ensure output directory exists
    # ------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Parse with retry
    # ------------------------------------------------------------------
    t_pipeline_start = time.monotonic()

    jd_structure = await parse_jd_with_retry(
        provider=provider,
        prompt=prompt,
        out_dir=out_dir,
    )

    pipeline_elapsed_s = time.monotonic() - t_pipeline_start

    # ------------------------------------------------------------------
    # Save: artifacts/jd_structure.json
    # ------------------------------------------------------------------
    json_path = out_dir / "jd_structure.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(jd_structure.model_dump(), fh, indent=2, ensure_ascii=False)
    bound_log.success(f"JD structure saved → {json_path}")

    # ------------------------------------------------------------------
    # Save: artifacts/jd_embedding_text.txt
    # ------------------------------------------------------------------
    emb_text = build_jd_embedding_text(jd_structure)
    emb_path = out_dir / "jd_embedding_text.txt"
    emb_path.write_text(emb_text, encoding="utf-8")
    bound_log.success(f"JD embedding text saved → {emb_path}")

    # ------------------------------------------------------------------
    # Save: artifacts/jd_skills_embedding_text.txt
    # ------------------------------------------------------------------
    skills_emb_text = build_jd_skills_embedding_text(jd_structure)
    skills_emb_path = out_dir / "jd_skills_embedding_text.txt"
    skills_emb_path.write_text(skills_emb_text, encoding="utf-8")
    bound_log.success(f"JD skills embedding text saved → {skills_emb_path}")

    # ------------------------------------------------------------------
    # Summary log
    # ------------------------------------------------------------------
    bound_log.info(
        "JD parse pipeline complete",
        pipeline_elapsed_seconds=round(pipeline_elapsed_s, 2),
        role_summary=jd_structure.role_summary,
        hard_requirements=len(jd_structure.hard_requirements),
        soft_requirements=len(jd_structure.soft_requirements),
        explicit_disqualifiers=len(jd_structure.explicit_disqualifiers),
        implicit_disqualifiers=len(jd_structure.implicit_disqualifiers),
        key_skills_count=len(jd_structure.key_skills_ranked),
        key_skills_top5=jd_structure.key_skills_ranked[:5],
        experience_range=f"{jd_structure.experience_range.min_years}–"
        f"{jd_structure.experience_range.max_years} years",
        sweet_spot=list(jd_structure.experience_range.sweet_spot),
        company_type=jd_structure.company_type_signal,
        shipper_vs_researcher=jd_structure.shipper_vs_researcher,
        cultural_signals_count=len(jd_structure.cultural_signals),
        preferred_locations=jd_structure.location_preference.preferred,
        acceptable_locations=jd_structure.location_preference.acceptable,
    )
    # Also emit the two summary lines the spec's verification checklist checks for
    bound_log.info(f"Hard requirements: {len(jd_structure.hard_requirements)}")
    bound_log.info(f"Key skills (top 5): {jd_structure.key_skills_ranked[:5]}")


# ---------------------------------------------------------------------------
# Smoke test — no API key required
# ---------------------------------------------------------------------------


def _smoke_test() -> None:
    """
    Self-contained offline smoke test.

    Uses a ``_MockProvider`` that returns a hardcoded JSON string so the full
    parse → validate → embed pipeline can be exercised without an API key or
    network access.

    Asserts
    -------
    - ``hard_requirements`` non-empty
    - ``key_skills_ranked`` non-empty and contains expected skills
    - ``company_type_signal`` == "product"
    - ``experience_range.sweet_spot`` == (5.0, 9.0)
    - ``shipper_vs_researcher`` == "shipper"
    - Embedding texts non-empty and contain key content
    """
    bound_log = logger.bind(step="step1_parse_jd", mode="smoke_test")
    bound_log.info("Starting offline smoke test")

    # ------------------------------------------------------------------
    # Hardcoded mock response (realistic JD parse output)
    # ------------------------------------------------------------------
    _MOCK_JSON_RESPONSE = json.dumps({
        "role_summary": (
            "Senior ML Engineer to own the intelligence layer of Redrob's "
            "product — ranking, retrieval, and candidate-JD matching systems."
        ),
        "ideal_candidate_description": (
            "6-8 years total experience, 4-5 in applied ML at product companies. "
            "Has shipped at least one end-to-end ranking or semantic search system "
            "to real users at meaningful scale. Strong opinions on hybrid vs dense "
            "retrieval and offline vs online evaluation. Located in or willing to "
            "relocate to Noida or Pune."
        ),
        "hard_requirements": [
            "Production experience with embeddings-based retrieval (sentence-transformers, BGE, E5, etc.)",
            "Production experience with vector databases or hybrid search (Pinecone, Qdrant, Elasticsearch, FAISS)",
            "Strong Python with emphasis on code quality",
            "Hands-on experience designing evaluation frameworks (NDCG, MRR, MAP, A/B testing)",
        ],
        "soft_requirements": [
            "LLM fine-tuning experience (LoRA, QLoRA, PEFT)",
            "Learning-to-rank models (XGBoost or neural LTR)",
            "HR-tech, recruiting tech, or marketplace product background",
            "Open-source contributions in AI/ML space",
            "Distributed systems or large-scale inference optimisation",
        ],
        "explicit_disqualifiers": [
            "Title-chasers switching companies every 1.5 years to climb levels",
            "Framework enthusiasts (LangChain tutorials, hot-framework demos without systems depth)",
            "Entire career at consulting firms (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini)",
            "Primary expertise in computer vision, speech, or robotics without NLP/IR exposure",
            "Tech-leads who have not written production code in the last 18 months",
        ],
        "implicit_disqualifiers": [
            "Pure research lab background with no production deployment experience",
            "Under 12 months AI experience using only LangChain/OpenAI wrapper tooling",
            "Entire career on closed-source proprietary systems with no external validation",
        ],
        "key_skills_ranked": [
            "embeddings", "vector search", "python", "information retrieval",
            "elasticsearch", "sentence transformers", "ranking", "ndcg",
            "a/b testing", "faiss", "lightgbm", "pytorch", "rag",
            "learning to rank", "fine-tuning",
        ],
        "company_type_signal": "product",
        "location_preference": {
            "preferred": ["pune", "noida"],
            "acceptable": ["hyderabad", "mumbai", "delhi ncr", "bangalore", "bengaluru"],
            "hard_exclude": [],
        },
        "experience_range": {
            "min_years": 4,
            "max_years": 12,
            "sweet_spot": [5, 9],
        },
        "cultural_signals": [
            "async-first and write-heavy communication style",
            "disagrees openly and decides quickly",
            "comfortable with ambiguity and rapid cadence of change",
            "ships working systems before perfect ones",
            "plans to stay 3+ years — not a title-chaser",
        ],
        "shipper_vs_researcher": "shipper",
    })

    # ------------------------------------------------------------------
    # Mock provider — returns fixed JSON, no API call
    # ------------------------------------------------------------------
    class _MockProvider(BaseProvider):
        """Stub provider for offline testing."""

        @property
        def provider_name(self) -> str:
            return "mock"

        @property
        def model_name(self) -> str:
            return "mock-model-v1"

        async def complete(
            self,
            prompt: str,
            system: str = "",
            max_tokens: int = 1000,
            temperature: float = 0.0,
            response_format: str = "text",
        ) -> str:
            return _MOCK_JSON_RESPONSE

        async def complete_batch(
            self,
            requests: list,
            max_tokens: int = 512,
            temperature: float = 0.0,
        ) -> list:
            return []

    # ------------------------------------------------------------------
    # Run the async parse pipeline
    # ------------------------------------------------------------------
    async def _run() -> None:
        mock_jd_text = (
            "We need a Senior ML Engineer with 5+ years of experience in "
            "embeddings and vector search to lead our AI ranking team in Pune."
        )
        prompt = build_jd_parse_prompt(mock_jd_text)
        provider = _MockProvider()

        import tempfile
        tmp_dir = Path(tempfile.mkdtemp(prefix="redrob_smoke_"))
        bound_log.info(f"Using temp artefact dir: {tmp_dir}")

        result = await parse_jd_with_retry(
            provider=provider,
            prompt=prompt,
            out_dir=tmp_dir,
            max_attempts=3,
        )

        # --- Core assertions ---
        assert result.hard_requirements, "hard_requirements must be non-empty"
        assert result.key_skills_ranked, "key_skills_ranked must be non-empty"
        assert result.company_type_signal == "product", (
            f"company_type_signal: expected 'product', got {result.company_type_signal!r}"
        )
        assert result.experience_range.sweet_spot == (5.0, 9.0), (
            f"sweet_spot: expected (5.0, 9.0), got {result.experience_range.sweet_spot!r}"
        )
        assert "embeddings" in result.key_skills_ranked, (
            "'embeddings' must appear in key_skills_ranked"
        )
        assert result.shipper_vs_researcher == "shipper", (
            f"shipper_vs_researcher: expected 'shipper', got {result.shipper_vs_researcher!r}"
        )
        assert result.location_preference.preferred, "preferred locations must be non-empty"
        assert "pune" in result.location_preference.preferred, "'pune' must be in preferred"

        # --- Embedding text assertions ---
        emb_text = build_jd_embedding_text(result)
        assert len(emb_text) > 100, f"embedding text too short: {len(emb_text)} chars"
        assert "embeddings" in emb_text.lower(), "'embeddings' must appear in embedding text"
        assert "required capabilities" in emb_text.lower(), "expected 'Required capabilities' section"

        skills_emb_text = build_jd_skills_embedding_text(result)
        assert len(skills_emb_text) > 50, f"skills embedding text too short: {len(skills_emb_text)} chars"
        assert "embeddings" in skills_emb_text.lower(), "'embeddings' must appear in skills text"
        assert "expert skills required" in skills_emb_text.lower(), (
            "expected 'Expert skills required' in skills text"
        )

        # --- Deduplication check ---
        assert len(result.key_skills_ranked) == len(set(result.key_skills_ranked)), (
            "key_skills_ranked must not contain duplicates"
        )

        # --- Dry-run guard (build_jd_parse_prompt must be deterministic) ---
        prompt_a = build_jd_parse_prompt("test jd text")
        prompt_b = build_jd_parse_prompt("test jd text")
        assert prompt_a == prompt_b, "build_jd_parse_prompt must be deterministic"

        bound_log.success(
            "All smoke test assertions passed",
            hard_req_count=len(result.hard_requirements),
            skill_count=len(result.key_skills_ranked),
            emb_text_chars=len(emb_text),
            skills_text_chars=len(skills_emb_text),
        )
        print("✓ precompute/step1_parse_jd.py smoke test passed")

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for this script."""
    default_jd = pipeline_cfg.get("paths", {}).get("jd_file", "./data/job_description.docx")
    default_out = pipeline_cfg.get("paths", {}).get("artifacts_dir", "./artifacts")

    parser = argparse.ArgumentParser(
        prog="step1_parse_jd",
        description=(
            "Step 1: LLM-based JD decomposition. "
            "Reads a job description, calls the configured LLM provider, "
            "and saves a validated JDStructure JSON + embedding texts."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--jd",
        type=Path,
        default=Path(default_jd),
        metavar="PATH",
        help=f"Path to the JD source (.txt or .docx; default: {default_jd})",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["featherless", "anthropic", "openrouter", "aiml"],
        metavar="NAME",
        help="Override the provider from settings (featherless | anthropic | openrouter | aiml)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(default_out),
        metavar="DIR",
        help=f"Directory to write artefacts (default: {default_out})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print the full prompt to stdout without making any API call",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        default=False,
        help="Run offline self-test using a mock provider (no API key required)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Write deterministic test-only JD artifacts without an LLM API call.",
    )
    parser.add_argument(
        "--log-format",
        choices=["json", "text"],
        default=None,
        help="Override log format (json | text). Default: from settings / LOG_FORMAT env var",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override log level. Default: from settings / LOG_LEVEL env var",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """
    CLI entry point.

    Returns
    -------
    int
        Exit code: 0 on success, 1 on failure.
    """
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    # ------------------------------------------------------------------
    # Configure logging as early as possible
    # ------------------------------------------------------------------
    configure_logging(
        level=args.log_level,
        fmt=args.log_format,
    )

    # ------------------------------------------------------------------
    # Smoke test mode (offline, no API key)
    # ------------------------------------------------------------------
    if args.smoke_test:
        try:
            _smoke_test()
            return 0
        except AssertionError as exc:
            logger.error(f"Smoke test FAILED: {exc}")
            return 1
        except Exception as exc:
            logger.exception(f"Smoke test raised unexpected error: {exc}")
            return 1

    if args.mock:
        fixture = {
            "role_summary": "Senior AI Engineer for production ranking, retrieval, and matching systems.",
            "ideal_candidate_description": "Product-minded ML engineer with applied retrieval, ranking, and evaluation experience.",
            "hard_requirements": ["production embeddings and retrieval", "vector search", "strong python", "ranking evaluation"],
            "soft_requirements": ["learning to rank", "LLM fine-tuning"],
            "explicit_disqualifiers": ["consulting-only background", "pure research without production deployment"],
            "implicit_disqualifiers": ["keyword-only AI experience"],
            "key_skills_ranked": ["embeddings", "vector search", "python", "information retrieval", "ranking", "ndcg", "faiss", "pytorch"],
            "company_type_signal": "product",
            "location_preference": {"preferred": ["pune", "noida"], "acceptable": ["hyderabad", "mumbai", "delhi ncr", "bangalore"], "hard_exclude": []},
            "experience_range": {"min_years": 4, "max_years": 12, "sweet_spot": [5, 9]},
            "cultural_signals": ["shipper", "product minded"],
            "shipper_vs_researcher": "shipper",
        }
        jd = JDStructure.model_validate(fixture)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "jd_structure.json").write_text(jd.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (args.out_dir / "jd_embedding_text.txt").write_text(build_jd_embedding_text(jd), encoding="utf-8")
        (args.out_dir / "jd_skills_embedding_text.txt").write_text(build_jd_skills_embedding_text(jd), encoding="utf-8")
        logger.warning("Wrote test-only mock JD artifacts; do not use for live submission labels", out_dir=str(args.out_dir))
        return 0

    # ------------------------------------------------------------------
    # Normal / dry-run mode
    # ------------------------------------------------------------------
    try:
        asyncio.run(
            run(
                jd_path=args.jd,
                provider_override=args.provider,
                out_dir=args.out_dir,
                dry_run=args.dry_run,
            )
        )
        return 0

    except FileNotFoundError as exc:
        logger.error(f"File not found: {exc}")
        return 1

    except ValueError as exc:
        logger.error(f"Configuration or input error: {exc}")
        return 1

    except RuntimeError as exc:
        logger.error(f"Parse pipeline failed: {exc}")
        return 1

    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        return 1

    except Exception as exc:
        logger.exception(f"Unexpected error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
