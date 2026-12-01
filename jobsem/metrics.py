"""단계별 처리시간·호출수·토큰 측정 (실제 API 사용량 기준)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict
from time import perf_counter


@dataclass
class StageMetric:
    stage: str
    input_rows: int = 0
    output_rows: int = 0
    llm_calls: int = 0
    embedding_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_seconds: float = 0.0


class Metrics:
    def __init__(self):
        self.rows: dict[str, StageMetric] = {}
        self.intermediates: dict[str, object] = {}

    def get(self, name: str) -> StageMetric:
        if name not in self.rows:
            self.rows[name] = StageMetric(stage=name)
        return self.rows[name]

    @contextmanager
    def stage(self, name: str, input_rows: int):
        """입력: 단계명·행 수. 출력: 단계별 실행시간이 기록된 메트릭."""
        item = self.get(name)
        item.input_rows += input_rows
        start = perf_counter()
        try:
            yield item
        finally:
            item.elapsed_seconds += perf_counter() - start

    def usage(self, stage: str, input_tokens: int, output_tokens: int, *, embedding: bool = False):
        """입력: API 응답 usage. 출력: 단계별 호출 수·토큰 사용량 누적."""
        item = self.get(stage)
        if embedding:
            item.embedding_calls += 1
        else:
            item.llm_calls += 1
        item.input_tokens += input_tokens
        item.output_tokens += output_tokens

    def totals(self) -> dict:
        """출력: 모든 단계의 호출·토큰·소요시간 합계."""
        return {
            "llm_calls": sum(x.llm_calls for x in self.rows.values()),
            "embedding_calls": sum(x.embedding_calls for x in self.rows.values()),
            "input_tokens": sum(x.input_tokens for x in self.rows.values()),
            "output_tokens": sum(x.output_tokens for x in self.rows.values()),
            "elapsed_seconds": sum(x.elapsed_seconds for x in self.rows.values()),
        }

    def trace(self, stage: str, data: object):
        """입력: 중간 연산자 결과. 출력: 평가/발표용 중간값 저장."""
        self.intermediates[stage] = data

    def stage_rows(self) -> list[dict]:
        return [asdict(row) for row in self.rows.values()]
