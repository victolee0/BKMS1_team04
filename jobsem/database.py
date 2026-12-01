"""JSON/JSONL 데이터 로더."""
import json
from pathlib import Path
from .schemas import JobPost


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

