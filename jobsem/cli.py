"""CLI: 방법별 동일 데이터/동일 평가, 터미널+CSV+JSON 저장."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

from .database import load_json_posts, load_query
from .evaluation import evaluate, read_labels
from .llm import LLMClient, EmbeddingClient, MockLLMClient, MockEmbeddingClient, CallBudget
from .metrics import Metrics
from .pipelines import METHODS, run_pipeline
from .schemas import UserProfile


def create_run_directory(root: Path, methods: list[str]) -> Path:
    """KST timestamp and method name; atomic creation avoids overwrites."""
    timestamp = datetime.now(timezone(timedelta(hours=9))).strftime("%y%m%d%H%M%S")
    method = methods[0] if len(methods) == 1 else "multi"
    base_name = f"{timestamp}_{method}"
    root.mkdir(parents=True, exist_ok=True)
    suffix = 0
    while True:
        name = base_name if suffix == 0 else f"{base_name}_{suffix:02d}"
        path = root / name
        try:
            path.mkdir(exist_ok=False)
            return path
        except FileExistsError:
            suffix += 1


def write_csv(path: Path, rows: list[dict]):
    """입력: 경로·동일 구조의 딕셔너리. 출력: CSV 파일."""
    if not rows:
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    parser = argparse.ArgumentParser(description="HN Semantic Job 실험")
    parser.add_argument("--dataset", required=True, help="공고 JSON 또는 JSONL")
    profile_source = parser.add_mutually_exclusive_group(required=True)
    profile_source.add_argument("--query", help="Evaluation query JSON")
    profile_source.add_argument("--profile", help="UTF-8 프로필 텍스트 파일 경로")
    profile_source.add_argument("--profile-text", help="자연어 프로필 직접 입력")
    parser.add_argument("--query-id", help="Select a query from the query JSON array")
    parser.add_argument("--labels", help="query_id,post_id,role,grade CSV; legacy score CSV/JSON supported")
    parser.add_argument("--eval-kind", choices=["synthetic", "real", "demo"], default="demo")
    parser.add_argument("--methods", nargs="+", default=["baseline-bm25", "original-pointwise", "structured-pointwise"], help="방법명 또는 all")
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--embedding-model", default=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"))
    parser.add_argument("--concurrency", type=int, default=5, help="Maximum concurrent independent API requests (default: 5)")
    parser.add_argument("--candidate-count", type=int, default=50)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--sample-size", type=int, help="Smoke test: sample labeled posts, skip ranking evaluation")
    parser.add_argument("--sample-per-score", action="store_true",
                        help="Smoke test: select one post for each score 0, 1, 2, 3")
    parser.add_argument("--sample-scores", nargs="+", type=int, default=[0, 1, 2, 3],
                        help="Scores to sample with --sample-per-score (default: 0 1 2 3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-llm-calls", type=int, default=None,
                        help="Maximum generation API calls across methods (default: unlimited)")
    parser.add_argument("--out", default="results/example")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.sample_per_score:
        if len(set(args.sample_scores)) != len(args.sample_scores):
            parser.error("--sample-scores must not contain duplicates")
        if args.sample_size not in (None, len(args.sample_scores)):
            parser.error("--sample-size must match the number of --sample-scores (or be omitted)")
        args.sample_size = len(args.sample_scores)
    if args.k is not None and args.k < 10:
        parser.error("평가 지표가 @10까지이므로 --k는 최소 10이어야 함")
    methods = list(METHODS) if args.methods == ["all"] else args.methods
    invalid = set(methods) - set(METHODS)
    if invalid:
        parser.error(f"알 수 없는 method: {sorted(invalid)}")
    if args.backend == "openai" and not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY 환경변수가 필요함")

    query = None
    if args.query:
        query_path = Path(args.query).resolve()
        query = load_query(query_path, args.query_id)
        profile_text = query.query_text
        if args.labels:
            labels_path = Path(args.labels)
        elif query.candidate_post_ids_file:
            labels_path = query_path.parent / query.candidate_post_ids_file
        else:
            parser.error("--labels is required when the query has no candidate_post_ids_file")
    else:
        if args.query_id:
            parser.error("--query-id requires --query")
        if not args.labels:
            parser.error("--labels is required without --query")
        labels_path = Path(args.labels)
        profile_text = Path(args.profile).read_text(encoding="utf-8-sig") if args.profile else args.profile_text
    if not profile_text.strip():
        parser.error("프로필 텍스트는 비어 있을 수 없음")
    args.k = args.k if args.k is not None else query.top_k if query else 10
    profile = UserProfile(text=profile_text)
    all_jobs = load_json_posts(args.dataset)
    max_score = query.max_score if query else 3
    if args.sample_per_score and any(score < 0 or score > max_score for score in args.sample_scores):
        parser.error("--sample-scores must be within the query grading scale")
    labels = read_labels(labels_path, all_jobs, args.eval_kind, allow_subset=True, max_score=max_score,
                         query_id=query.query_id if query else None)
    by_id = {job.post_id: job for job in all_jobs}
    jobs = [by_id[post_id] for post_id in sorted(labels)]
    n_labeled = len(jobs)
    if args.sample_size is not None:
        if not 1 <= args.sample_size <= len(jobs):
            parser.error("--sample-size must be between 1 and the labeled post count")
        rng = random.Random(args.seed)
        if args.sample_per_score:
            groups = {score: [job for job in jobs if labels[job.post_id] == score]
                      for score in args.sample_scores}
            missing = [score for score, group in groups.items() if not group]
            if missing:
                parser.error(f"Cannot sample one post per score: no posts with score {missing}")
            jobs = [rng.choice(groups[score]) for score in args.sample_scores]
        else:
            jobs = rng.sample(jobs, args.sample_size)
    selected_labels = {job.post_id: labels[job.post_id] for job in jobs}

    out = create_run_directory(Path(args.out), methods)
    run_id = out.name
    (out / "rankings").mkdir()
    (out / "intermediates").mkdir()
    snapshot = {
        "query": query.model_dump() if query else {"query_text": profile_text},
        "dataset_path": str(Path(args.dataset).resolve()), "labels_path": str(labels_path.resolve()),
        "posts": [job.model_dump() for job in jobs], "labels": selected_labels,
    }
    (out / "inputs.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf8")
    summary_rows, stage_rows, errors = [], [], []
    global_budget = CallBudget(max_calls=args.max_llm_calls)
    for method in methods:
        metrics = Metrics(concurrency=args.concurrency, progress=True, method=method)
        llm = MockLLMClient(metrics) if args.backend == "mock" else LLMClient(
            metrics, model=args.model, budget=global_budget)
        embedder = MockEmbeddingClient(metrics) if args.backend == "mock" else EmbeddingClient(
            metrics, model=args.embedding_model)
        try:
            ranked = run_pipeline(method, jobs, profile, metrics, llm, embedder,
                                  k=args.k, candidate_count=args.candidate_count)
            values = {} if args.sample_size is not None else evaluate(ranked, labels, args.eval_kind, relevant_score=max_score)
            row = {"method": method, "backend": args.backend, "n_input": len(jobs),
                   "n_recommended": len(ranked), **values, **metrics.totals()}
            summary_rows.append(row)
            (out / "rankings" / f"{method}.json").write_text(
                json.dumps([x.model_dump() for x in ranked], ensure_ascii=False, indent=2), encoding="utf8")
            print(f"[OK] {method}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                                      for k, v in {**values, **metrics.totals()}.items()))
        except Exception as exc:
            # 실패를 숨기지 않고 기록하고 나머지 방법은 계속 실행
            errors.append({"method": method, "error": str(exc)})
            print(f"[FAIL] {method}: {exc}", file=sys.stderr)
        for item in metrics.stage_rows():
            stage_rows.append({"method": method, "backend": args.backend, **item})
        (out / "intermediates" / f"{method}.json").write_text(
            json.dumps(metrics.intermediates, ensure_ascii=False, indent=2), encoding="utf8")

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "run_type": "smoke" if args.sample_size is not None else "evaluation",
        "backend": args.backend,
        "note": "mock 결과는 API/실제 LLM 성능 측정이 아님" if args.backend == "mock" else "실제 API 호출 측정",
        "config": {"concurrency": args.concurrency, "query_id": query.query_id if query else None,
                   "sample_size": args.sample_size, "sample_per_score": args.sample_per_score,
                   "sample_scores": args.sample_scores if args.sample_per_score else None,
                   "max_score": max_score, "recall_relevant_score": max_score,
                   "seed": args.seed, "n_labeled": n_labeled,
                   "selected_post_ids": [job.post_id for job in jobs], "methods": methods, "k": args.k, "candidate_count": args.candidate_count,
                   "max_llm_calls_across_methods": args.max_llm_calls, "attempted_llm_calls": global_budget.used,
                   "eval_kind": args.eval_kind, "model": args.model, "embedding_model": args.embedding_model},
        "results": summary_rows,
        "errors": errors,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    write_csv(out / "summary.csv", summary_rows)
    write_csv(out / "stages.csv", stage_rows)
    print(f"\n결과 저장: {out.resolve()}/ (summary.json, summary.csv, stages.csv, rankings/*.json, intermediates/*.json)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
