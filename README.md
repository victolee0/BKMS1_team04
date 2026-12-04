# Semantic Job Operators

## 설치

Python 3.10 이상

```powershell
pip install -e '.[test]'
python -m pytest -q
```

프로젝트 루트 `.env`에 `OPENAI_API_KEY` 설정


## 파이프라인

### 전체 파이프라인

모든 방법에 동일한 `query_text`·평가 대상 공고 제공. 아래 `Filter`는 일반 코드 비교(non-semantic), `SemJobFilter`는 LLM 기반 필수조건 판정. BM25 상위 N은 `--candidate-count` 기준

| 방법 (`--methods`) | 처리 순서 |
|---|---|
| `original-pointwise` | SemJobFilter → Pointwise Ranking → TopK |
| `original-pairwise` | SemJobFilter → Pairwise Ranking → TopK |
| `structured-pointwise` | ProfileExtract → SemJobFilter → Pointwise Ranking → TopK |
| `structured-pairwise` | ProfileExtract → SemJobFilter → Pairwise Ranking → TopK |
| `bm25-prefilter-pointwise` | BM25 상위 N → SemJobFilter → Pointwise Ranking → TopK |
| `bm25-prefilter-pairwise` | BM25 상위 N → SemJobFilter → Pairwise Ranking → TopK |
| `structured-bm25-prefilter-pointwise` | ProfileExtract → BM25 상위 N → SemJobFilter → Pointwise Ranking → TopK |
| `extract-filter-pointwise` | ProfileExtract & JobExtract → Filter → SemJobFilter → Pointwise Ranking → TopK |
| `extract-filter-pairwise` | ProfileExtract & JobExtract → Filter → SemJobFilter → Pairwise Ranking → TopK |
| `extract-bm25-filter-pointwise` | ProfileExtract + (BM25 상위 N → JobExtract) → Filter → SemJobFilter → Pointwise Ranking → TopK |
| `extract-no-filter-pointwise` | ProfileExtract & JobExtract → SemJobFilter → Pointwise Ranking → TopK |
| `baseline-bm25` | BM25 전체 점수 정렬 → TopK |
| `baseline-embedding` | 임베딩 코사인 유사도 정렬 → TopK |
| `baseline-single` | 공고별 단일 LLM 호출로 적격 여부·점수 판단 → 적격 후보 정렬 → TopK |

- ProfileExtract 없는 방법: query 원문을 필터·순위화에 직접 전달
- JobExtract 없는 의미 필터 방법: SemJobFilter에서 직무 추출과 적격 판정 함께 수행
- Filter: 직무 범주·지원 가능 국가·고용 형태·경력 필수조건 비교. 원격·급여·LLM 업무 선호는 순위화에 사용
- `&`: 두 추출 결과의 결합 의미, 현재 실행은 순차 처리
- Pointwise: 직무별 0~100점 산출 후 동일 공고의 최고 점수 선택
- Pairwise: 공고별 첫 적격 직무를 선택한 뒤 두 후보씩 비교 정렬
- BM25·임베딩: 동일 query 원문 사용, 별도 필수조건 필터 없이 관련도 정렬

구현 목록: [pipelines.py](jobsem/pipelines.py)의 `METHODS`. `--methods all`로 14개 방법 전체 실행

## 평가 데이터

| 파일 (`data/eval/`) | 용도 |
|---|---|
| `queries.json` | 쿼리 배열: `query_id`, `query_text`, `top_k` |
| `real_postings.jsonl`, `real_labels.csv` | 실데이터 100개와 정답 |
| `synthetic_postings.jsonl`, `synthetic_labels.csv` | 합성데이터 100개와 정답 |
| `real_prelabels.csv` | 사전 라벨 참고용, 기본 평가에서 미사용 |
| `labeling_guide.md` | 조건별 라벨링 기준 |

라벨 CSV: `query_id,post_id,role,grade`. 선택한 query_id의 라벨만 평가에 사용. `role`은 정답 검수용으로 모델 입력에서 제외, `grade`는 0~3점

- 0: 필수조건 불충족
- 1: 필수조건 충족·주요 업무 선호 불일치
- 2: 필수조건 충족·production LLM 업무 일치
- 3: 2점 조건 + 완전 원격근무 + 명시 급여 범위 상한 $120K 이상


## 실행


**실데이터 100개 평가 — nDCG@10**

```powershell
python -m jobsem.cli --dataset data/eval/real_postings.jsonl --query data/eval/queries.json --query-id US_AI_engineer --labels data/eval/real_labels.csv --eval-kind real --backend openai --methods extract-filter-pointwise --out results/eval
```

**합성 데이터 100개 평가 — Recall@5·10**

```powershell
python -m jobsem.cli --dataset data/eval/synthetic_postings.jsonl --query data/eval/queries.json --query-id US_AI_engineer --labels data/eval/synthetic_labels.csv --eval-kind synthetic --backend openai --methods extract-filter-pointwise --out results/synthetic
```

`--methods all`로 전체 비교, `--candidate-count`로 BM25 후보 수 지정. 호출 제한 필요 시 `--max-llm-calls 500`처럼 명시. 미지정 시 제한 없음, 결과 설정의 호출 상한은 `null`

## 결과

매 실행마다 `<out>/<YYMMDDHHMMSS>_<PIPELINENAME>/` 신규 생성. 같은 초에 이름 중복 시 `_01`, `_02` 순으로 추가하여 기존 결과 보존

```text
results/eval/261203103000_extract-filter-pointwise/
├── inputs.json
├── summary.json
├── summary.csv
├── stages.csv
├── rankings/
│   └── extract-filter-pointwise.json
└── intermediates/
    └── extract-filter-pointwise.json
```


### `inputs.json` — 실행 입력 재확인

쿼리 원문·원본 파일 경로·실행 대상 공고·정답 라벨 스냅샷.
 공고의 `text`는 내부 필드 `content`로 저장, 라벨은 ID별 점수로 저장

```json
{
  "query": {
    "query_id": "US_AI_engineer",
    "query_text": "I require remote work from the US...",
    "top_k": 10
  },
  "dataset_path": "C:/project/data/eval/real_postings.jsonl",
  "labels_path": "C:/project/data/eval/real_labels.csv",
  "posts": [{"post_id": "49922584", "content": "Example AI role...", "url": null}],
  "labels": {"49922584": 2}
}
```

### `summary.json` — 실행 설정·평가·오류

- `created_at`, `run_id`, `run_type`, `backend`: 실행 시각·식별자·평가/샘플 구분·API 유형
- `config`: 쿼리 ID, 모델, 방법 목록, TopK, 후보 수, 호출 상한, 샘플 seed, 전체 라벨 수, 실제 선택 ID
- `results`: 성공한 방법별 입력/추천 개수, 정확도, 호출·토큰·시간 합계
- `errors`: 실패한 방법명과 오류 메시지. 정상 실행 시 빈 배열

```json
{
  "run_type": "evaluation",
  "backend": "openai",
  "config": {"query_id": "US_AI_engineer", "sample_size": null, "n_labeled": 100, "k": 10},
  "results": [{
    "method": "extract-filter-pointwise", "backend": "openai",
    "n_input": 100, "n_recommended": 10, "ndcg@10": 0.82,
    "llm_calls": 171, "embedding_calls": 0,
    "input_tokens": 120000, "output_tokens": 15000, "elapsed_seconds": 90.5
  }],
  "errors": []
}
```

`real`: nDCG@10 / `synthetic`: Recall@5·10 / `demo`: 모두. 평가 단위 `post_id`, Recall 정답 `grade=3`. `run_type=smoke`에서는 정확도 필드 없음. 비용은 호출·토큰 기준이며 금액 환산 없음

### `summary.csv` — 방법 간 비교표

`summary.json`의 `results`를 방법당 한 행으로 저장. 전체 설정·오류는 JSON에서 확인. 성공한 방법이 없으면 파일 미생성

```csv
method,backend,n_input,n_recommended,ndcg@10,llm_calls,embedding_calls,input_tokens,output_tokens,elapsed_seconds
extract-filter-pointwise,openai,100,10,0.82,171,0,120000,15000,90.5
```

### `stages.csv` — 단계별 처리량·비용

방법·연산자별 입력/출력 행 수, 생성/임베딩 호출 수, 입력/출력 토큰, 실행 시간(초). JobExtract 입력은 공고 수, 출력은 분리된 직무 수. 일반 Filter의 호출·토큰은 0. ProfileExtract의 출력 행 수는 조건 테이블 2개 의미

```csv
method,backend,stage,input_rows,output_rows,llm_calls,embedding_calls,input_tokens,output_tokens,elapsed_seconds
extract-filter-pointwise,openai,sem_job_extract,100,120,100,0,80000,12000,50.0
extract-filter-pointwise,openai,non_semantic_filter,120,50,0,0,0,0,0.001
```

### `rankings/<method>.json` — 최종 추천

TopK 순서의 공고 ID·직무 ID·회사·직무명·URL·점수·순위·근거. 동일 공고 중복 제거, `rank`는 1부터 시작. Pointwise 점수는 0~100, Pairwise 점수는 null. 추천 후보가 없으면 `[]`, 방법 실행 실패 시 파일 미생성

```json
[
  {
    "post_id": "49922584", "job_id": "49922584:0",
    "role": "ML Engineer", "company": "Example AI", "url": null,
    "score": 87.0, "rank": 1,
    "reason": "Strong match for hands-on ML model development."
  }
]
```

### `intermediates/<method>.json` — 단계별 판단 확인

| 키 | 저장 내용 |
|---|---|
| `sem_profile_extract` | 필수조건·선호조건·일반 필터 조건 |
| `sem_job_extract` | 추출된 직무 목록, 원문, 경력·급여·원격 정책 |
| `non_semantic_filter` | 적용 조건과 직무별 통과 여부·제거 사유 |
| `sem_job_filter` | 의미 필터 통과 직무와 통과 근거 |
| `sem_job_filter_decisions` | 적용 필수조건 및 모든 판정 직무의 통과/부적합 상태·근거·미확인 조건 |
| `ranking_pointwise` | TopK 적용 전 전체 순위 |
| `top_k` | 최종 추천 목록 |


```json
{
  "non_semantic_filter": {
    "rules": {
      "allowed_role_categories": ["ML engineer", "AI engineer", "LLM engineer", "applied scientist", "research engineer"],
      "allowed_countries": ["United States of America"],
      "allowed_employment_types": ["full-time"],
      "max_experience_years": 5,
      "excluded_seniority_levels": []
    },
    "decisions": [
      {"job_id": "49922584:0", "kept": true, "reasons": []},
      {"job_id": "49922584:1", "kept": false, "reasons": ["experience", "employment"]}
    ]
  }
}
```

의미 필터 판정 예시 (`intermediates/<method>.json` 내부):

```json
{
  "sem_job_filter_decisions": {
    "required_conditions": ["Remote work from the US", "Annual salary at least USD 120,000"],
    "decisions": [
      {"post_id": "101", "job_id": "101:0", "company": "Example AI", "role": "ML Engineer", "url": null, "eligibility": "eligible", "kept": true, "reason": "US remote work allowed; annual salary USD 140,000."},
      {"post_id": "102", "job_id": "102:0", "company": "Example Lab", "role": "AI Engineer", "url": null, "eligibility": "ineligible", "kept": false, "reason": "Onsite work required in London."},
      {"post_id": "103", "job_id": "103:0", "company": "Example Tech", "role": "ML Engineer", "url": null, "eligibility": "eligible", "kept": true, "reason": "No explicit mismatch. Salary not disclosed; minimum pay remains unverified."}
    ]
  }
}
```
