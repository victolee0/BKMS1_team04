"""공통 OpenAI Structured Outputs 및 Embedding 호출 계층."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from threading import Lock
from typing import TypeVar

from pydantic import BaseModel

from .metrics import Metrics
from .schemas import (
    StructuredProfileResponse, FilterRules, JobExtractResponse, ExtractedRole, EligibilityResponse,
    ProfileExtractResponse, JobFilterResponse, JobRoleDecision, PointwiseResponse,
    PairwiseResponse, SinglePromptResponse, SingleRoleAssessment,
)

T = TypeVar("T", bound=BaseModel)


@dataclass
class CallBudget:
    """여러 파이프라인이 공유하는 최대 API 요청 횟수 (실패한 시도 포함)."""
    max_calls: int | None = None
    used: int = 0
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def reserve(self):
        with self._lock:
            if self.max_calls is not None and self.used >= self.max_calls:
                raise RuntimeError(f"전체 API 호출 한도({self.max_calls}) 초과: --max-llm-calls 확인")
            self.used += 1



class LLMClient:
    def __init__(self, metrics: Metrics, model: str = "gpt-4.1-mini", budget: CallBudget | None = None):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model
        self.metrics = metrics
        self.budget = budget or CallBudget()

    def generate(self, stage: str, system: str, payload: dict, response_model: type[T]) -> T:
        """입력: 단계·지시문·JSON 데이터·응답 스키마. 출력: 검증된 Pydantic 객체."""
        self.budget.reserve()
        response = self.client.responses.parse(
            model=self.model,
            instructions=system,
            input=json.dumps(payload, ensure_ascii=False),
            text_format=response_model,
        )
        usage = response.usage
        self.metrics.usage(stage, usage.input_tokens if usage else 0,
                           usage.output_tokens if usage else 0)
        if response.output_parsed is None:
            raise ValueError("구조화된 LLM 응답 없음(거부/미완료 가능)")
        return response.output_parsed


class EmbeddingClient:
    def __init__(self, metrics: Metrics, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI()
        self.metrics = metrics
        self.model = model

    def embed(self, stage: str, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """입력: 텍스트 배열. 출력: 동일한 순서의 임베딩 배열."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        vectors: list[list[float]] = []
        chunks = [texts[offset:offset + batch_size] for offset in range(0, len(texts), batch_size)]
        def process(chunk):
            result = self.client.embeddings.create(model=self.model, input=chunk)
            self.metrics.usage(stage, result.usage.prompt_tokens, 0, embedding=True)
            return [x.embedding for x in sorted(result.data, key=lambda v: v.index)]
        for chunk_vectors in self.metrics.map(stage, process, chunks):
            vectors.extend(chunk_vectors)
        return vectors


class MockLLMClient:
    """오프라인 연동 테스트 전용. 실제 모델 정확도·토큰 사용량과 무관."""
    def __init__(self, metrics: Metrics):
        self.metrics = metrics

    @staticmethod
    def _assess(content: str) -> tuple[str, float]:
        low = content.lower()
        if any(x in low for x in ["remote: us only", "onsite:", "remote: europe only"]):
            return "ineligible", 0.0
        if any(x in low for x in ["experience: 6+", "experience: 7+", "salary: 70,000", "salary: 80,000"]):
            return "ineligible", 0.0
        if "computer vision" in low or "model training" in low:
            return "eligible", 95.0
        return "eligible", 35.0

    def generate(self, stage: str, system: str, payload: dict, response_model: type[T]) -> T:
        self.metrics.usage(stage, 0, 0)  # Mock: 호출 수만 기록, 토큰은 실제 측정 불가
        if response_model in (ProfileExtractResponse, StructuredProfileResponse):
            # 모의 응답: 자연어 샘플 프로필에서 조건을 간단히 고정 추출
            text = payload["text"].lower()
            required = []
            if "south korea" in text:
                required.append("Remote work from South Korea is permitted")
            if "3 years" in text:
                required.append("Required minimum experience is at most 3 years")
            if "100,000" in text:
                required.append("Salary must be at least USD 100,000")
            preferences = []
            if "computer vision" in text:
                preferences.append("Computer vision model training")
            if "machine learning" in text:
                preferences.append("Hands-on machine learning engineering")
            extra = {}
            if response_model is StructuredProfileResponse:
                extra["filter_rules"] = FilterRules(
                    allowed_locations=[], remote_policy="remote" if "remote" in text else None,
                    max_experience_years=3 if "3 years" in text else None,
                    min_salary_usd=100000 if "100,000" in text else None,
                )
            return response_model(required_conditions=required, preferences=preferences, **extra)
        if response_model is JobExtractResponse:
            text = payload["job"]["content"].lower()
            years = re.search(r"experience:\s*(\d+)\+", text)
            salary = re.search(r"salary:\s*([\d,]+)", text)
            amount = float(salary.group(1).replace(",", "")) if salary else None
            return response_model(roles=[ExtractedRole(
                company="Mock Company", role="Engineer", location=None,
                remote_policy="onsite" if "onsite:" in text else "remote" if "remote:" in text and "remote: unspecified" not in text else None,
                required_skills=["Python"], required_experience=years.group(0) if years else None,
                min_experience_years=float(years.group(1)) if years else None,
                salary_min_usd=amount, salary_max_usd=amount,
            )])
        if response_model is EligibilityResponse:
            eligible, _ = self._assess(payload["job"]["content"])
            return response_model(eligibility=eligible, reason="테스트 전용: 명시적 조건 불충족 여부로 판정; 미기재 조건은 미확인 상태로 통과 가능")
        if response_model is JobFilterResponse:
            text = payload["job"]["content"]
            eligible, _ = self._assess(text)
            role = "ML Engineer" if "machine learning" in text.lower() else "Software Engineer"
            return response_model(roles=[JobRoleDecision(
                company="Mock Company", role=role, location=None, remote_policy=None,
                required_skills=["Python"], required_experience=None,
                eligibility=eligible, reason="테스트 전용: 명시적 조건 불충족 여부로 판정; 미기재 조건은 미확인 상태로 통과 가능")])
        if response_model is PointwiseResponse:
            _, score = self._assess(payload["job"]["content"])
            return response_model(score=score, reason="테스트 전용 규칙 기반 점수")
        if response_model is PairwiseResponse:
            _, a = self._assess(payload["a"]["content"])
            _, b = self._assess(payload["b"]["content"])
            winner = "a" if a > b else "b" if b > a else "tie"
            return response_model(winner=winner, reason="테스트 전용 규칙 기반 비교")
        if response_model is SinglePromptResponse:
            eligible, score = self._assess(payload["job"]["content"])
            return response_model(roles=[SingleRoleAssessment(
                company="Mock Company", role="Engineer", eligibility=eligible,
                score=score, reason="테스트 전용: 명시적 조건 불충족 여부로 판정; 미기재 조건은 미확인 상태로 통과 가능")])
        raise TypeError(f"Mock에서 미지원 스키마: {response_model.__name__}")


class MockEmbeddingClient:
    """테스트 전용 토큰 해시 벡터(실제 의미 임베딩이 아님)."""
    def __init__(self, metrics: Metrics):
        self.metrics = metrics

    def embed(self, stage: str, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        import hashlib
        import math
        output = []
        for text in texts:
            vector = [0.0] * 64
            for token in re.findall(r"[a-z0-9+#.]+", text.lower()):
                index = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % 64
                vector[index] += 1
            norm = math.sqrt(sum(x*x for x in vector)) or 1.0
            output.append([x/norm for x in vector])
        for _ in range(0, len(texts), batch_size):
            self.metrics.usage(stage, 0, 0, embedding=True)
        return output
