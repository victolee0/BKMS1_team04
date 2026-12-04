"""팀원들이 공유할 입출력 스키마 및 LLM 응답 형식."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


def normalize_post_id(value: object) -> str:
    """JSON 정수/문자열 ID를 손실 없이 내부 문자열 ID로 통일한다."""
    if type(value) is int:
        return str(value)
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError("post_id는 정수 또는 비어 있지 않은 문자열이어야 함")


class JobPost(BaseModel):
    """HN 원본의 text를 내부 content로 읽고 게시물 메타데이터를 보존한다."""
    post_id: str
    content: str = Field(validation_alias=AliasChoices("text", "content"))
    url: str | None = None
    thread_id: str | None = None
    thread_title: str | None = None
    posted_at: str | None = None

    @field_validator("post_id", mode="before")
    @classmethod
    def validate_post_id(cls, value: object) -> str:
        return normalize_post_id(value)


class UserProfile(BaseModel):
    """자연어 프로필을 담는 내부 타입. 외부 입력은 일반 텍스트이다."""
    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("프로필 텍스트는 비어 있을 수 없음")
        return value


class ProfileExtractResponse(BaseModel):
    """LLM 입력: 사용자 프로필 자연어. 출력: 필수조건/선호조건의 두 배열."""
    required_conditions: list[str]
    preferences: list[str]


class JobRoleDecision(BaseModel):
    """LLM 입력: 게시물 1개+필수조건. 출력: 게시물 내 직무 1개의 추출 및 판정."""
    company: str | None
    role: str
    location: str | None
    remote_policy: str | None
    required_skills: list[str]
    required_experience: str | None
    eligibility: Literal["eligible", "ineligible"]
    reason: str


class JobFilterResponse(BaseModel):
    """LLM 입력: 원본 게시물 1개. 출력: 해당 게시물 속 여러 직무의 판정."""
    roles: list[JobRoleDecision]


class PointwiseResponse(BaseModel):
    """LLM 입력: 적격 직무 1개+선호조건. 출력: 적합도(0~100)와 근거."""
    score: float = Field(ge=0, le=100)
    reason: str


class PairwiseResponse(BaseModel):
    """LLM 입력: 후보 직무 A,B+선호조건. 출력: 상대 우위 및 근거."""
    winner: Literal["a", "b", "tie"]
    reason: str


class SingleRoleAssessment(BaseModel):
    """LLM 입력: 원본 게시물+전체 프로필. 출력: 해당 직무의 적격 여부와 점수."""
    company: str | None
    role: str
    eligibility: Literal["eligible", "ineligible"]
    score: float = Field(ge=0, le=100)
    reason: str


class SinglePromptResponse(BaseModel):
    """LLM 입력: 원본 게시물 1개. 출력: 단일 프롬프트의 직무별 결과."""
    roles: list[SingleRoleAssessment]


class Candidate(BaseModel):
    """SemJobFilter 출력: 적격 직무 1행; post_id를 유지해 게시물 단위 평가 가능."""
    post_id: str
    job_id: str
    content: str
    url: str | None
    company: str | None
    role: str
    location: str | None
    required_skills: list[str]
    required_experience: str | None
    remote_policy: str | None
    filter_reason: str


class RankedJob(BaseModel):
    """Ranking/TopK 출력: 원본 post_id와 순위, 선택적인 점수 및 근거."""
    post_id: str
    job_id: str
    role: str
    company: str | None
    url: str | None
    score: float | None
    rank: int
    reason: str


def post_rankings_from_scores(items: list[tuple[Candidate, float, str]]) -> list[RankedJob]:
    """입력: (직무, 점수, 근거) 목록. 출력: 게시물 중복 없는 점수 내림차순 결과."""
    ordered = sorted(items, key=lambda x: (-x[1], x[0].post_id, x[0].job_id))
    seen: set[str] = set()
    result: list[RankedJob] = []
    for job, score, reason in ordered:
        if job.post_id in seen:
            continue
        seen.add(job.post_id)
        result.append(RankedJob(post_id=job.post_id, job_id=job.job_id, role=job.role,
                                company=job.company, url=job.url, score=score,
                                rank=len(result) + 1, reason=reason))
    return result


class FilterRules(BaseModel):
    """Required role, country, employment and experience only; no preferences."""
    model_config = ConfigDict(extra="forbid")
    allowed_role_categories: list[str] = Field(description="Allowed role expressions verbatim from user input; no predefined categories or inferred synonyms")
    allowed_countries: list[str] = Field(description="Official English country names; e.g. United States of America")
    allowed_employment_types: list[str] = Field(description="Required employment types verbatim from user input")
    max_experience_years: float | None = Field(ge=0)
    excluded_seniority_levels: list[str] = Field(description="Explicitly excluded seniority expressions verbatim from user input; do not infer from years of experience")



class RequiredJobAttributes(BaseModel):
    role_category: str | None = Field(default=None, description="Role expression verbatim from the posting; no predefined categories")
    eligible_countries: list[str] | None = Field(default=None, description="Countries where this role can employ the candidate, official English names; null if uncertain")
    worldwide: bool | None = None
    employment_type: str | None = Field(default=None, description="Employment type verbatim from the posting; null if unstated")
    seniority_level: str | None = Field(default=None, description="Seniority expression verbatim from the posting; null if unstated")



class StructuredProfileResponse(ProfileExtractResponse):
    filter_rules: FilterRules


class ExtractedRole(RequiredJobAttributes):
    company: str | None
    role: str
    location: str | None
    remote_policy: Literal["remote", "hybrid", "onsite"] | None
    required_skills: list[str]
    required_experience: str | None
    min_experience_years: float | None = Field(ge=0)
    salary_min_usd: float | None = Field(ge=0)
    salary_max_usd: float | None = Field(ge=0)


class JobExtractResponse(BaseModel):
    roles: list[ExtractedRole]


class ExtractedJob(Candidate, RequiredJobAttributes):
    min_experience_years: float | None = Field(ge=0)
    salary_min_usd: float | None = Field(ge=0)
    salary_max_usd: float | None = Field(ge=0)


class EligibilityResponse(BaseModel):
    eligibility: Literal["eligible", "ineligible"]
    reason: str


class EvaluationQuery(BaseModel):
    """query_text is model input; profile/grading retain evaluation metadata."""
    model_config = ConfigDict(extra="forbid")
    query_id: str = Field(min_length=1)
    query_text: str = Field(min_length=1)
    profile: dict[str, dict[str, Any]] | None = None
    grading: dict[str, str] | None = None
    candidate_post_ids_file: str | None = Field(default=None, min_length=1)
    top_k: int = Field(default=10, ge=10, strict=True)

    @field_validator("query_id", "query_text")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query fields must not be blank")
        return value

    @field_validator("grading")
    @classmethod
    def validate_grading(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is not None:
            if set(value) not in ({"0", "1", "2"}, {"0", "1", "2", "3"}):
                raise ValueError("grading must define scores 0..2 or 0..3")
            if any(not description.strip() for description in value.values()):
                raise ValueError("grading descriptions must not be blank")
        return value

    @property
    def max_score(self) -> int:
        return max(map(int, self.grading)) if self.grading else 3
