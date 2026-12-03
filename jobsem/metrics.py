"""단계별 처리시간·호출수·토큰 측정 (실제 API 사용량 기준)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict
from time import perf_counter
from threading import RLock
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import sys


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
    def __init__(self, concurrency: int = 5, progress: bool = False, method: str = ""):
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        self.concurrency = concurrency
        self.show_progress = progress
        self.method = method
        self._lock = RLock()
        self.rows: dict[str, StageMetric] = {}
        self.intermediates: dict[str, object] = {}

    def get(self, name: str) -> StageMetric:
        with self._lock:
            if name not in self.rows:
                self.rows[name] = StageMetric(stage=name)
            return self.rows[name]

    def progress(self, stage: str, message: str):
        if self.show_progress:
            with self._lock:
                print(f"[PROGRESS] {self.method} / {stage}: {message}", file=sys.stderr, flush=True)

    def map(self, stage: str, function, items):
        """Bounded independent work; completion progress, input-ordered results."""
        items = list(items)
        total = len(items)
        self.progress(stage, f"0/{total}")
        if not items:
            return
        if self.concurrency == 1:
            for index, item in enumerate(items):
                result = function(item)
                if (index + 1) % 10 == 0 or index + 1 == total:
                    self.progress(stage, f"{index + 1}/{total} ({(index + 1) / total:.0%})")
                yield result
            return
        executor = ThreadPoolExecutor(max_workers=self.concurrency)
        pending, ready = {}, {}
        submitted = completed = next_output = 0
        failure = None
        try:
            while submitted < min(total, self.concurrency):
                pending[executor.submit(function, items[submitted])] = submitted
                submitted += 1
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    try:
                        ready[index] = future.result()
                    except Exception as exc:
                        if failure is None:
                            failure = exc
                        self.progress(stage, f"request {index + 1} failed; draining active requests")
                    completed += 1
                    if completed % 10 == 0 or completed == total:
                        self.progress(stage, f"{completed}/{total} ({completed / total:.0%}) requests finished")
                while next_output in ready:
                    yield ready.pop(next_output)
                    next_output += 1
                while failure is None and submitted < total and len(pending) < self.concurrency:
                    pending[executor.submit(function, items[submitted])] = submitted
                    submitted += 1
            if failure is not None:
                for index in sorted(ready):
                    yield ready[index]
                raise failure
        finally:
            # Stop queued work on failure and finish active calls before the next method.
            for future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)

    @contextmanager
    def stage(self, name: str, input_rows: int):
        """입력: 단계명·행 수. 출력: 단계별 실행시간이 기록된 메트릭."""
        item = self.get(name)
        item.input_rows += input_rows
        start = perf_counter()
        self.progress(name, f"start (input={input_rows})")
        try:
            yield item
        except BaseException:
            self.progress(name, "failed")
            raise
        else:
            self.progress(name, f"done (output={item.output_rows}, elapsed={perf_counter() - start:.2f}s)")
        finally:
            item.elapsed_seconds += perf_counter() - start

    def usage(self, stage: str, input_tokens: int, output_tokens: int, *, embedding: bool = False):
        """입력: API 응답 usage. 출력: 단계별 호출 수·토큰 사용량 누적."""
        with self._lock:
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
