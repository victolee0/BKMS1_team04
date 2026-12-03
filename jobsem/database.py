"""JSON/JSONL 데이터 로더."""
import json
from pathlib import Path
from .schemas import JobPost, EvaluationQuery


def load_json_posts(path: str | Path) -> list[JobPost]:
    """입력: 공고 JSON 배열 또는 JSONL 파일 경로. 출력: JobPost 목록."""
    path = Path(path)
    if path.suffix == ".jsonl":
        data = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    else:
        data = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data, list):
        raise ValueError("공고 JSON은 배열이어야 함")
    jobs = [JobPost.model_validate(x) for x in data]
    if len({p.post_id for p in jobs}) != len(jobs):
        raise ValueError("입력 데이터의 post_id는 중복될 수 없음")
    return jobs



def load_query(path: str | Path, query_id: str | None = None) -> EvaluationQuery:
    """Select one query from a JSON array; legacy single objects also supported."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    rows = data if isinstance(data, list) else [data]
    queries = [EvaluationQuery.model_validate(row) for row in rows]
    if not queries:
        raise ValueError("Query list is empty")
    if len({q.query_id for q in queries}) != len(queries):
        raise ValueError("Duplicate query_id in query file")
    if query_id is not None:
        for query in queries:
            if query.query_id == query_id:
                return query
        raise ValueError(f"Query not found: {query_id}")
    if len(queries) != 1:
        raise ValueError("Multiple queries found; specify --query-id")
    return queries[0]
