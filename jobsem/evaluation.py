"""Recall@K, nDCG@K 및 정답 라벨 검증."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .schemas import JobPost, RankedJob, normalize_post_id


def read_labels(path: str | Path, jobs: list[JobPost], kind: str, *, allow_subset: bool = False, max_score: int = 3, query_id: str | None = None) -> dict[str, int]:
    """입력: post_id,relevance(0..max_score) JSON 배열. 출력: 전체 게시물 정답."""
    if max_score not in (2, 3):
        raise ValueError("max_score must be 2 or 3")
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            fields = set(reader.fieldnames or [])
            score_column = "grade" if "grade" in fields else "score"
            if not {"post_id", score_column}.issubset(fields):
                raise ValueError("CSV requires post_id,grade columns (legacy score supported)")
            raw_rows = list(reader)
            if "query_id" in fields:
                ids = {(row.get("query_id") or "").strip() for row in raw_rows}
                if "" in ids:
                    raise ValueError("Label query_id must not be blank")
                if query_id is None:
                    if len(ids) != 1:
                        raise ValueError("Multiple label queries; specify query_id")
                    selected_query = next(iter(ids))
                else:
                    selected_query = query_id
                if selected_query not in ids:
                    raise ValueError(f"No labels for query_id={selected_query}")
                raw_rows = [row for row in raw_rows if row["query_id"].strip() == selected_query]
            rows = []
            for row in raw_rows:
                score = (row.get(score_column) or "").strip()
                if score not in {str(i) for i in range(max_score + 1)}:
                    raise ValueError(f"Invalid grade for post_id={row.get('post_id')}")
                rows.append({"post_id": row["post_id"], "relevance": int(score)})
    else:
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError("평가 JSON은 배열이어야 함")
    labels: dict[str, int] = {}
    for row in rows:
        if not isinstance(row, dict) or not {"post_id", "relevance"}.issubset(row):
            raise ValueError("평가 행에는 post_id,relevance가 필요함")
        post_id, value = normalize_post_id(row["post_id"]), row["relevance"]
        if post_id in labels:
            raise ValueError(f"중복 라벨 ID: {post_id}")
        if type(value) is not int or value not in range(max_score + 1):
            raise ValueError(f"유효하지 않은 라벨: {post_id}={value}")
        labels[post_id] = value
    job_ids = {j.post_id for j in jobs}
    if not labels:
        raise ValueError("Labels must not be empty")
    if set(labels) - job_ids or (not allow_subset and job_ids != set(labels)):
        missing = sorted(job_ids - set(labels))[:5]
        extra = sorted(set(labels) - job_ids)[:5]
        raise ValueError(f"정답 라벨과 공고 ID 불일치: 누락={missing}, 초과={extra}")
    if kind in ("synthetic", "real") and len(labels) != 100:
        raise ValueError(f"{kind} 평가는 정확히 100개 공고가 필요함")
    return labels


def recall_at_k(ranked: list[RankedJob], labels: dict[str, int], k: int, *, relevant_score: int = 3) -> float:
    """입력: 추천 공고·정답 라벨. 출력: 지정한 정답 등급 공고에 대한 Recall@K."""
    gold = {key for key, val in labels.items() if val == relevant_score}
    if not gold:
        return 0.0
    found = {row.post_id for row in ranked[:k]}
    return len(found & gold) / len(gold)


def ndcg_at_k(ranked: list[RankedJob], labels: dict[str, int], k: int) -> float:
    """입력: 추천 순위·등급 정답. 출력: 표준 exponential gain nDCG@K."""
    def dcg(values: list[int]) -> float:
        return sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(values))

    actual = [labels.get(row.post_id, 0) for row in ranked[:k]]
    ideal = sorted(labels.values(), reverse=True)[:k]
    denom = dcg(ideal)
    return dcg(actual) / denom if denom else 0.0


def evaluate(ranked: list[RankedJob], labels: dict[str, int], kind: str | None = None, *, relevant_score: int = 3) -> dict:
    """공고 등급 전체를 사용한다. kind와 relevant_score는 이전 호출 방식과의 호환용이다."""
    return {"ndcg@10": ndcg_at_k(ranked, labels, 10)}
