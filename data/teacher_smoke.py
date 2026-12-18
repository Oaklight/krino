"""Bounded end-to-end novel-task generation and multi-teacher smoke pipeline.

The pipeline never seeds generation from a benchmark. An ALCF/Rosetta chat model
creates novel typed decision items, three decision endpoints label the same items
(local Drex, commercial Drex, Jev preview), disagreements are reconciled, and a
normalized exact plus MinHash-LSH benchmark gate rejects collisions before any
persistent artifact is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from data.lsh import LSHIndex

NON_WORD = re.compile(r"[\W_]+", re.UNICODE)
TYPES = ("noul", "choice", "score")
MAX_SMOKE_ROWS = 30


class SmokeError(RuntimeError):
    pass


def normalize_text(text: str) -> str:
    return NON_WORD.sub(" ", unicodedata.normalize("NFC", str(text)).casefold()).strip()


def state_digest(state: str) -> str:
    return hashlib.sha256(normalize_text(state).encode("utf-8")).hexdigest()


def _post_json(url: str, key: str, payload: dict[str, Any], timeout: float) -> tuple[dict[str, Any], float]:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(url, data=body, headers=headers)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise SmokeError(f"HTTP {exc.code} from endpoint: {detail}") from exc
    except Exception as exc:
        raise SmokeError(f"request failed: {type(exc).__name__}: {str(exc)[:200]}") from exc
    elapsed = time.perf_counter() - started
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SmokeError(f"non-JSON response: {raw[:200]}") from exc
    return parsed, elapsed


def parse_generated_items(response: dict[str, Any], count: int) -> list[dict[str, Any]]:
    choices = response.get("choices") or []
    if not choices:
        raise SmokeError("generation response has no choices")
    content = (choices[0].get("message") or {}).get("content") or ""
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    text = str(content).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    end = max(text.rfind("}"), text.rfind("]"))
    if start < 0 or end < start:
        raise SmokeError("generation response does not contain JSON")
    obj = json.loads(text[start:end + 1])
    items = obj.get("items") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise SmokeError("generated JSON is not a list of items")
    if len(items) != count:
        raise SmokeError(f"requested {count} items, generation returned {len(items)}")
    validated = []
    seen_states = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise SmokeError(f"item {index} is not an object")
        state = str(item.get("state", "")).strip()
        question = item.get("question")
        if not state or not isinstance(question, dict):
            raise SmokeError(f"item {index} needs state and question object")
        qtype = str(question.get("type", item.get("type", "")))
        instructions = str(question.get("instructions", "")).strip()
        if qtype not in TYPES or not instructions:
            raise SmokeError(f"item {index} has invalid type/instructions")
        if qtype == "choice":
            criteria = question.get("criteria")
            if not isinstance(criteria, dict) or len(criteria) < 2:
                raise SmokeError(f"choice item {index} needs >=2 criteria")
        elif qtype == "score":
            criteria = question.get("criteria")
            if not isinstance(criteria, list) or len(criteria) < 2:
                raise SmokeError(f"score item {index} needs >=2 criteria levels")
        digest = state_digest(state)
        if digest in seen_states:
            raise SmokeError(f"duplicate generated state at item {index}")
        seen_states.add(digest)
        clean_q = {"type": qtype, "instructions": instructions}
        if "criteria" in question:
            clean_q["criteria"] = question["criteria"]
        validated.append({
            "id": str(item.get("id") or f"novel-{index:03d}"),
            "state": state,
            "question": clean_q,
            "source": "novel_generated",
            "split": "unassigned",
            "group": f"novel-{index:03d}",
            "provenance": "generated",
        })
    return validated


def generate_novel_items(base_url: str, key: str, model: str, count: int, seed: int, timeout: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prompt = (
        f"Create exactly {count} ORIGINAL, NOVEL typed decision tasks. Do not use, copy, paraphrase, "
        "or adapt any existing benchmark dataset, exam question, license-plate task, or known dataset. "
        "Use invented everyday or technical situations. Produce a balanced mix of noul (yes/no), "
        "choice (3-5 options), and score (3-5 ordered levels) questions. Return ONLY valid JSON: "
        '{"items":[{"id":"novel-000","type":"noul|choice|score","state":"...",'
        '"question":{"type":"...","instructions":"...","criteria": ...}}]}. '
        "For noul omit criteria or use true/false; for choice criteria is an object mapping option keys to descriptions; "
        "for score criteria is an ordered list of level labels. Do not include labels or probabilities. "
        f"Use deterministic variation seed {seed}."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.9,
        "max_tokens": 5000,
    }
    response, elapsed = _post_json(base_url.rstrip("/") + "/v1/chat/completions", key, payload, timeout)
    items = parse_generated_items(response, count)
    meta = {
        "model": model,
        "elapsed_s": elapsed,
        "response_id": response.get("id"),
        "usage": response.get("usage"),
    }
    return items, meta


def _label_request(state: str, question: dict[str, Any], qid: str) -> dict[str, Any]:
    return {"state": state, "questions": {qid: question}}


def label_with_systemone(url: str, key: str, model: str | None, item: dict[str, Any], timeout: float) -> dict[str, Any]:
    payload = _label_request(item["state"], item["question"], item["id"])
    if model:
        payload["model"] = model
    response, elapsed = _post_json(url, key, payload, timeout)
    answers = response.get("answers")
    if not isinstance(answers, dict) or item["id"] not in answers:
        raise SmokeError("SystemOne response missing requested answer")
    return {
        "answer": answers[item["id"]],
        "latency_s": elapsed,
        "reported_latency_ms": response.get("latency_ms") or response.get("evaluation_time_ms"),
        "model": response.get("model"),
        "usage": response.get("usage"),
        "request_id": response.get("request_id"),
    }


def probability_map(question: dict[str, Any], answer: dict[str, Any]) -> dict[str, float]:
    qtype = question.get("type")
    if qtype == "noul":
        p = float(answer.get("noul", answer.get("confidence", 0.0)))
        p = min(max(p, 0.0), 1.0)
        return {"true": p, "false": 1.0 - p}
    if qtype == "choice":
        probs = answer.get("probabilities")
        if isinstance(probs, dict):
            return {str(k): float(v) for k, v in probs.items()}
        return {str(answer.get("choice")): 1.0}
    probs = answer.get("probabilities")
    if isinstance(probs, dict):
        return {str(k): float(v) for k, v in probs.items()}
    return {str(answer.get("score")): 1.0}


def label_all(items: list[dict[str, Any]], labelers: dict[str, tuple[str, str, str | None]], timeout: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    labeled = []
    raw_rows = []
    for item in items:
        row = dict(item)
        teacher_probs: dict[str, Any] = {}
        raw_item = {"id": item["id"], "teachers": {}}
        for name, (url, key, model) in labelers.items():
            result = label_with_systemone(url, key, model, item, timeout)
            answer = result["answer"]
            probs = probability_map(item["question"], answer)
            teacher_probs[name] = probs
            raw_item["teachers"][name] = result
            if item["question"]["type"] == "noul":
                raw_item["teachers"][name]["prob_true"] = probs["true"]
            elif item["question"]["type"] == "score":
                raw_item["teachers"][name]["expected"] = answer.get("score")
        row["teacher_probs"] = teacher_probs
        labeled.append(row)
        raw_rows.append(raw_item)
    return labeled, raw_rows


def reconcile_items(labeled: list[dict[str, Any]]) -> dict[str, Any]:
    summary = Counter()
    disagreements = []
    for item in labeled:
        tp = item.get("teacher_probs") or {}
        names = sorted(tp)
        if not names:
            continue
        qtype = item["question"]["type"]
        argmaxes = {name: max(probs, key=probs.get) for name, probs in tp.items() if probs}
        agree = len(set(argmaxes.values())) == 1
        summary["total"] += 1
        summary["agree" if agree else "disagree"] += 1
        max_pair_diff = 0.0
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pa, pb = tp[a], tp[b]
                keys = set(pa) | set(pb)
                diff = 0.5 * sum(abs(float(pa.get(k, 0)) - float(pb.get(k, 0))) for k in keys)
                max_pair_diff = max(max_pair_diff, diff)
        if not agree:
            disagreements.append({
                "id": item["id"],
                "type": qtype,
                "argmax": argmaxes,
                "max_pair_abs_diff": round(max_pair_diff, 6),
            })
        item["reconciliation"] = {
            "agree": agree,
            "argmax": argmaxes,
            "max_pair_abs_diff": round(max_pair_diff, 6),
        }
    return {"counts": dict(summary), "disagreements": disagreements}


def _iter_reference_states(reference_paths: Iterable[Path], max_rows: int | None = None) -> Iterable[tuple[str, str, str]]:
    yielded = 0
    for path in reference_paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                state = row.get("state")
                if isinstance(state, str) and state.strip():
                    yield str(row.get("id", "")), str(row.get("source", path.stem)), state
                    yielded += 1
                    if max_rows is not None and yielded >= max_rows:
                        return


def benchmark_gate(items: list[dict[str, Any]], reference_paths: list[Path], threshold: float, max_reference_rows: int | None = None) -> dict[str, Any]:
    exact: dict[str, list[tuple[str, str]]] = {}
    lsh = LSHIndex(num_perm=128, bands=16, seed=42)
    ref_meta: list[tuple[str, str, str]] = []
    ref_sigs: list[Any] = []
    for ref_id, ref_source, state in _iter_reference_states(reference_paths, max_reference_rows):
        digest = state_digest(state)
        exact.setdefault(digest, []).append((ref_id, ref_source))
        mh = lsh.make_minhash(state)
        lsh.insert(len(ref_meta), mh.signature)
        ref_meta.append((ref_id, ref_source, state))
        ref_sigs.append(mh)
    collisions = []
    for item in items:
        norm = normalize_text(item["state"])
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        exact_hits = exact.get(digest, [])
        mh = lsh.make_minhash(item["state"])
        candidates = lsh.query(mh.signature)
        near_hits = []
        for index in candidates:
            similarity = mh.jaccard(ref_sigs[index])
            if similarity >= threshold:
                ref_id, ref_source, _ = ref_meta[index]
                near_hits.append({"id": ref_id, "source": ref_source, "jaccard": round(similarity, 6)})
        if exact_hits or near_hits:
            collisions.append({
                "id": item["id"],
                "normalized_state_sha256": digest,
                "exact": [{"id": i, "source": s} for i, s in exact_hits],
                "near": near_hits[:5],
            })
    return {
        "reference_rows": len(ref_meta),
        "reference_files": [str(p) for p in reference_paths],
        "max_reference_rows": max_reference_rows,
        "near_threshold": threshold,
        "near_method": "minhash-lsh-128-bands16-char5 + exact-jaccard-confirmation",
        "exact_collisions": sum(1 for c in collisions if c["exact"]),
        "near_collisions": sum(1 for c in collisions if c["near"]),
        "passed": not collisions,
        "collisions": collisions,
    }


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def persist_run(out_dir: Path, items: list[dict[str, Any]], raw_rows: list[dict[str, Any]], reconciliation: dict[str, Any], gate: dict[str, Any], provenance: dict[str, Any]) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "samples.jsonl": "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in items).encode("utf-8"),
        "teacher_raw.jsonl": "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in raw_rows).encode("utf-8"),
        "reconciliation.json": (json.dumps(reconciliation, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"),
        "benchmark_gate.json": (json.dumps(gate, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"),
        "provenance.json": (json.dumps(provenance, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"),
    }
    digests = {}
    for name, payload in files.items():
        atomic_write(out_dir / name, payload)
        digests[name] = hashlib.sha256(payload).hexdigest()
    manifest = {"schema": "krino-teacher-smoke/v1", "files": digests}
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    atomic_write(out_dir / "manifest.json", manifest_bytes)
    digests["manifest.json"] = hashlib.sha256(manifest_bytes).hexdigest()
    atomic_write(out_dir / "SHA256SUMS", "".join(f"{digests[k]}  {k}\n" for k in sorted(digests)).encode("utf-8"))
    return digests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL", ""))
    parser.add_argument("--llm-api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--generator-model", default="mistral-large-4")
    parser.add_argument("--commercial-drex-url", default="")
    parser.add_argument("--commercial-drex-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--jev-url", default="")
    parser.add_argument("--jev-key", default=os.environ.get("TYPESAFE_API_KEY", os.environ.get("LLM_API_KEY", "")))
    parser.add_argument("--local-drex-url", default=os.environ.get("KRINO_DREX_LOCAL_URL", ""))
    parser.add_argument("--local-drex-key", default=os.environ.get("KRINO_DREX_LOCAL_API_KEY", ""))
    parser.add_argument("--benchmark-reference", type=Path, action="append", default=[])
    parser.add_argument("--max-reference-rows", type=int, default=None)
    parser.add_argument("--near-threshold", type=float, default=0.85)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)
    if not 1 <= args.count <= MAX_SMOKE_ROWS:
        parser.error(f"--count must be 1..{MAX_SMOKE_ROWS}")
    if not args.llm_base_url:
        parser.error("LLM base URL is required")
    llm_base = args.llm_base_url.rstrip("/")
    commercial_url = args.commercial_drex_url or llm_base + "/v1/systemone"
    jev_url = args.jev_url or llm_base + "/v1/systemone"
    if not args.local_drex_url:
        parser.error("local Drex URL is required")

    started = time.time()
    items, gen_meta = generate_novel_items(llm_base, args.llm_api_key, args.generator_model, args.count, args.seed, args.timeout)
    labelers = {
        "drex_local": (args.local_drex_url, args.local_drex_key, None),
        "drex_commercial": (commercial_url, args.commercial_drex_key, "drex-v2.0"),
        "jev_preview": (jev_url, args.jev_key, "jev-preview"),
    }
    labeled, raw_rows = label_all(items, labelers, args.timeout)
    reconciliation = reconcile_items(labeled)
    reference_paths = []
    for ref in args.benchmark_reference:
        if ref.is_dir():
            reference_paths.extend(sorted(ref.glob("*.jsonl")))
            reference_paths.extend(sorted(ref.rglob("*.jsonl")))
        else:
            reference_paths.append(ref)
    # De-duplicate paths while preserving order.
    reference_paths = list(dict.fromkeys(reference_paths))
    gate = benchmark_gate(labeled, reference_paths, args.near_threshold, args.max_reference_rows) if reference_paths else {
        "reference_rows": 0, "reference_files": [], "near_threshold": args.near_threshold,
        "passed": False, "collisions": [], "error": "no benchmark reference supplied; refusing to mark benchmark-clean",
    }
    if not gate["passed"]:
        raise SmokeError(f"benchmark gate refused run: {gate.get('error') or gate['collisions'][:3]}")
    provenance = {
        "schema": "krino-teacher-smoke-provenance/v1",
        "run_id": args.out_dir.name,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "count": len(labeled),
        "seed": args.seed,
        "generator": gen_meta,
        "generation_policy": "novel_reverse_prompt_no_benchmark_seeds",
        "teacher_models": {
            "drex_local": {"endpoint": "local_drex", "model": "drex-v2.0-Q4_K_M", "version": "local"},
            "drex_commercial": {"endpoint": "rosetta_systemone", "model": "drex-v2.0"},
            "jev_preview": {"endpoint": "rosetta_systemone", "model": "jev-preview"},
        },
        "benchmark_gate": {k: gate[k] for k in ("reference_rows", "near_threshold", "passed")},
        "total_elapsed_s": round(time.time() - started, 3),
    }
    digests = persist_run(args.out_dir, labeled, raw_rows, reconciliation, gate, provenance)
    print(json.dumps({
        "status": "ok",
        "out_dir": str(args.out_dir),
        "count": len(labeled),
        "reconciliation": reconciliation["counts"],
        "gate": {k: gate[k] for k in ("reference_rows", "passed")},
        "files": digests,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
