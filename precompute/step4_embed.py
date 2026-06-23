#!/usr/bin/env python3
"""Step 4: create normalized identity, work, skills, and JD embedding artifacts."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path as _BootPath

    _repo_root = str(_BootPath(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import argparse
import gzip
import json
import os
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from tqdm import tqdm

from config.settings import configure_logging, pipeline_cfg
from core.embeddings.embedder import EmbeddingEngine
from core.embeddings.text_builder import build_identity_text, build_skills_text, build_work_text
from precompute.step1_parse_jd import build_jd_skills_embedding_text
from core.schemas.jd_structure import parse_jd_structure


def load_candidates_streaming(path: Path) -> Iterator[dict[str, Any]]:
    """Yield valid JSONL candidate records, transparently supporting gzip input."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as source:  # type: ignore[arg-type]
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed candidate JSON", line_number=line_number, error=str(exc))
                continue
            if not isinstance(value, dict):
                logger.warning("Skipping non-object candidate record", line_number=line_number)
                continue
            yield value


def _atomic_json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        json.dump(value, temp)
        temp.write("\n")
        temp_name = temp.name
    os.replace(temp_name, path)


def _atomic_save_npy(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".npy", dir=path.parent, delete=False) as temp:
        temp_name = temp.name
    try:
        np.save(temp_name, matrix)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _read_jd_skills_text(out_dir: Path) -> str:
    skills_path = out_dir / "jd_skills_embedding_text.txt"
    if skills_path.exists():
        return skills_path.read_text(encoding="utf-8", errors="replace")
    structure_path = out_dir / "jd_structure.json"
    if not structure_path.exists():
        raise FileNotFoundError(
            f"Neither {skills_path} nor {structure_path} exists. Run step1_parse_jd.py first."
        )
    raw = json.loads(structure_path.read_text(encoding="utf-8", errors="replace"))
    return build_jd_skills_embedding_text(parse_jd_structure(raw))


def _embed_facet(engine: EmbeddingEngine, texts: list[str], out_path: Path, desc: str,
                 skip_existing: bool) -> np.ndarray | None:
    if skip_existing and out_path.exists():
        existing = np.load(out_path, mmap_mode="r")
        expected = (len(texts), engine.embedding_dim)
        if existing.shape == expected and existing.dtype == np.float32 and engine.verify_normalization(existing):
            logger.info("Using existing embedding artifact", facet=desc, path=str(out_path))
            return None
        logger.warning("Existing embedding artifact failed validation; rebuilding", facet=desc, path=str(out_path))
    started = time.monotonic()
    matrix = engine.encode_batch(texts, desc=desc)
    expected = (len(texts), engine.embedding_dim)
    if matrix.shape != expected or matrix.dtype != np.float32 or not engine.verify_normalization(matrix):
        raise RuntimeError(f"{desc} embedding verification failed (shape={matrix.shape}, dtype={matrix.dtype})")
    _atomic_save_npy(out_path, matrix)
    logger.info("Embedding artifact saved", facet=desc, path=str(out_path), shape=matrix.shape,
                elapsed_seconds=round(time.monotonic() - started, 1))
    return matrix


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    paths_cfg, embedding_cfg = pipeline_cfg["paths"], pipeline_cfg["pipeline"]
    parser = argparse.ArgumentParser(description="Create candidate and JD embedding artifacts (Step 4).")
    parser.add_argument("--candidates", type=Path, default=Path(paths_cfg["candidates_file"]))
    parser.add_argument("--jd-embedding-text", type=Path,
                        default=Path(paths_cfg["artifacts_dir"]) / "jd_embedding_text.txt")
    parser.add_argument("--out-dir", type=Path, default=Path(paths_cfg["artifacts_dir"]))
    parser.add_argument("--model", default=embedding_cfg["embedding_model"])
    parser.add_argument("--batch-size", type=int, default=int(embedding_cfg["embedding_batch_size"]))
    parser.add_argument("--skip-existing", action="store_true",
                        help="Reuse valid facet matrices already in the output directory.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    if not args.candidates.is_file():
        logger.error("Candidates file not found", path=str(args.candidates))
        return 1
    if not args.jd_embedding_text.is_file():
        logger.error("JD embedding text file not found", path=str(args.jd_embedding_text))
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidate_ids: list[str] = []
    identity_texts: list[str] = []
    work_texts: list[str] = []
    skills_texts: list[str] = []
    for record in tqdm(load_candidates_streaming(args.candidates), desc="Building faceted texts", unit="candidate"):
        candidate_id = record.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            logger.warning("Skipping candidate without candidate_id")
            continue
        candidate_ids.append(candidate_id)
        try:
            identity_texts.append(build_identity_text(record))
            work_texts.append(build_work_text(record))
            skills_texts.append(build_skills_text(record))
        except Exception as exc:
            logger.warning("Facet construction failed; using empty facets", candidate_id=candidate_id,
                           error_type=type(exc).__name__)
            identity_texts.append("")
            work_texts.append("")
            skills_texts.append("")
    if not candidate_ids:
        logger.error("No valid candidate records found", path=str(args.candidates))
        return 1
    if len(set(candidate_ids)) != len(candidate_ids):
        logger.error("Duplicate candidate IDs prevent safe row mapping")
        return 1
    _atomic_json_dump(args.out_dir / "candidate_ids.json", candidate_ids)
    logger.info("Candidate ID order saved", count=len(candidate_ids))

    try:
        engine = EmbeddingEngine(model_name=args.model, batch_size=args.batch_size, device="cpu")
        for texts, filename, desc in (
            (identity_texts, "emb_identity.npy", "Identity"),
            (work_texts, "emb_work.npy", "Work"),
            (skills_texts, "emb_skills.npy", "Skills"),
        ):
            _embed_facet(engine, texts, args.out_dir / filename, desc, args.skip_existing)

        jd_text = args.jd_embedding_text.read_text(encoding="utf-8", errors="replace")
        jd_skills_text = _read_jd_skills_text(args.out_dir)
        if not jd_text.strip() or not jd_skills_text.strip():
            raise ValueError("JD embedding input text must not be empty")
        jd_embedding = engine.encode_single(jd_text)
        jd_skills_embedding = engine.encode_single(jd_skills_text)
        if not engine.verify_normalization(jd_embedding.reshape(1, -1)) or not engine.verify_normalization(jd_skills_embedding.reshape(1, -1)):
            raise RuntimeError("JD embedding normalization failed; JD text must not be empty")
        _atomic_save_npy(args.out_dir / "jd_embedding.npy", jd_embedding)
        _atomic_save_npy(args.out_dir / "jd_skills_embedding.npy", jd_skills_embedding)

        work = np.load(args.out_dir / "emb_work.npy", mmap_mode="r")
        similarities = work @ jd_embedding
        logger.info("Top candidates by work similarity", top5=[
            {"candidate_id": candidate_ids[int(i)], "sim_work": round(float(similarities[int(i)]), 4)}
            for i in np.argsort(similarities)[-5:][::-1]
        ])
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        logger.error("Embedding step failed", error=str(exc), error_type=type(exc).__name__)
        return 1
    logger.success("Step 4 complete", candidates=len(candidate_ids), dimension=engine.embedding_dim)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
