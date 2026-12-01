"""비교 가능한 파이프라인 등록 및 실행."""
from __future__ import annotations

from typing import Any

from .metrics import Metrics
from .schemas import JobPost, UserProfile, RankedJob
from .operators import SemProfileExtract, SemJobFilter, PointwiseJobRanking, PairwiseJobRanking, top_k, SemJobExtract, NonSemanticFilter
from .baselines import baseline_bm25, baseline_embedding, baseline_single_prompt, prefilter_bm25

METHODS = (
    "original-pointwise", "original-pairwise",
    "structured-pointwise", "structured-pairwise",
    "bm25-prefilter-pointwise", "bm25-prefilter-pairwise",
    "structured-bm25-prefilter-pointwise",
    "extract-filter-pointwise", "extract-filter-pairwise",
    "extract-bm25-filter-pointwise", "extract-no-filter-pointwise",
    "baseline-bm25", "baseline-embedding", "baseline-single",
)


def run_pipeline(
    method: str,
    jobs: list[JobPost],
    profile: UserProfile | str,
    metrics: Metrics,
    llm: Any | None = None,
    embedder: Any | None = None,
    *,
    k: int = 10,
    candidate_count: int = 50,
) -> list[RankedJob]:
    """입력: 방법명·공고·프로필·API 객체. 출력: 추천 상위 K개."""
    if isinstance(profile, str):
        profile = UserProfile(text=profile)
    if method not in METHODS:
        raise ValueError(f"알 수 없는 방법: {method}")
    if method == "baseline-bm25":
        ranked = baseline_bm25(jobs, profile.text, metrics)
    elif method == "baseline-embedding":
        if embedder is None:
            raise ValueError("EmbeddingClient가 필요함")
        ranked = baseline_embedding(jobs, profile, embedder, metrics)
    elif method == "baseline-single":
        if llm is None:
            raise ValueError("LLMClient가 필요함")
        ranked = baseline_single_prompt(jobs, profile, llm, metrics)
    else:
        if llm is None:
            raise ValueError("LLMClient가 필요함")
        extracted = method.startswith("extract-")
        if extracted or method.startswith("structured-"):
            parsed = SemProfileExtract(llm, metrics).run(profile, structured=extracted)
            requirements, preferences = parsed.required_conditions, parsed.preferences
        else:
            requirements, preferences = profile.text, profile.text
        if "bm25-prefilter" in method or method == "extract-bm25-filter-pointwise":
            jobs = prefilter_bm25(jobs, profile.text, candidate_count, metrics)
        if extracted:
            jobs = SemJobExtract(llm, metrics).run(jobs)
            if method != "extract-no-filter-pointwise":
                jobs = NonSemanticFilter(metrics).run(jobs, parsed.filter_rules)
        filtered = SemJobFilter(llm, metrics).run(jobs, requirements)
        ranker = PairwiseJobRanking(llm, metrics) if method.endswith("pairwise") else PointwiseJobRanking(llm, metrics)
        ranked = ranker.run(filtered, preferences)
    return top_k(ranked, k, metrics)
