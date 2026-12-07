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

**합성 데이터 100개 평가 — nDCG@10**

```powershell
python -m jobsem.cli --dataset data/eval/synthetic_postings.jsonl --query data/eval/queries.json --query-id US_AI_engineer --labels data/eval/synthetic_labels.csv --eval-kind synthetic --backend openai --methods extract-filter-pointwise --out results/synthetic
```

`--methods all`로 전체 비교, `--candidate-count`로 BM25 후보 수 지정. 호출 제한 필요 시 `--max-llm-calls 500`처럼 명시. 미지정 시 제한 없음, 결과 설정의 호출 상한은 `null`

## 결과

### 2026년 12월 7일 nDCG@10 평가

각 데이터셋의 공고 100개를 동일 질의 `US_AI_engineer`로 평가했다. 생성 모델은 `gpt-6-luna`, 임베딩 모델은 `text-embedding-3-small`이며 BM25 후보는 50개, 방법별 동시 요청은 최대 5개다. 두 데이터셋 모두 공고별 0~3등급을 사용해 nDCG@10을 계산했다.

#### 전체 14개 방법의 3회 평균

공고 100개씩에 대해 14개 방법을 각각 3회 실행했다(실데이터 42건, 합성 데이터 42건). 평균은 각 회차 nDCG@10을 반올림하기 전에 합산해 3으로 나눈 값이다. 입력 공고·라벨·질의·모델·파이프라인 설정은 세 회차에서 동일하다.

[전체 3회 실험 보고서 PDF](results/ndcg_20261207/all_three_run_report.pdf) · [회차별 점수·평균 사용량·84개 실행 경로 CSV](results/ndcg_20261207/all_three_run_means.csv)

| 순위 | 실데이터 방법 | 평균 nDCG@10 | 합성 데이터 방법 | 평균 nDCG@10 |
|---:|---|---:|---|---:|
| 1 | `structured-bm25-prefilter-pointwise` | 0.9303 | `original-pairwise` | 0.9659 |
| 2 | `bm25-prefilter-pointwise` | 0.9132 | `original-pointwise` | 0.9525 |
| 3 | `structured-pairwise` | 0.9051 | `baseline-single` | 0.8994 |
| 4 | `structured-pointwise` | 0.8999 | `structured-pointwise` | 0.8313 |
| 5 | `bm25-prefilter-pairwise` | 0.8872 | `bm25-prefilter-pairwise` | 0.7436 |
| 6 | `extract-no-filter-pointwise` | 0.8836 | `bm25-prefilter-pointwise` | 0.7190 |
| 7 | `original-pairwise` | 0.8776 | `structured-pairwise` | 0.6808 |
| 8 | `original-pointwise` | 0.8409 | `structured-bm25-prefilter-pointwise` | 0.6470 |
| 9 | `baseline-single` | 0.8021 | `extract-filter-pointwise` | 0.6191 |
| 10 | `baseline-embedding` | 0.4381 | `extract-filter-pairwise` | 0.6030 |
| 11 | `extract-filter-pairwise` | 0.3383 | `extract-no-filter-pointwise` | 0.5353 |
| 12 | `extract-filter-pointwise` | 0.3368 | `extract-bm25-filter-pointwise` | 0.2387 |
| 13 | `baseline-bm25` | 0.3065 | `baseline-embedding` | 0.1737 |
| 14 | `extract-bm25-filter-pointwise` | 0.2073 | `baseline-bm25` | 0.0744 |

첫 실행 28건과 상위 3개 방법의 기존 추가 실행 12건을 포함했다. 각 데이터셋의 나머지 11개 방법은 두 번씩 추가 실행했다. 아래에 첫 실행과 상위 3개 방법의 당시 결과를 함께 보관했다.

#### 14개 방법의 첫 실행

각 점수는 해당 실행의 요약 파일로 연결된다. 실데이터 점수가 높은 순서로 정렬했다. [전체 측정값 CSV](results/ndcg_20261207/comparison.csv) · [실험 보고서 PDF](results/ndcg_20261207/job_recommendation_ndcg_20261207.pdf)

| 방법 | 실데이터 nDCG@10 | 합성 데이터 nDCG@10 |
|---|---:|---:|
| `bm25-prefilter-pairwise` | [0.9439](results/eval/261207104736_bm25-prefilter-pairwise/summary.json) | [0.7854](results/synthetic/261207103934_bm25-prefilter-pairwise/summary.json) |
| `structured-bm25-prefilter-pointwise` | [0.9321](results/eval/261207103221_structured-bm25-prefilter-pointwise/summary.json) | [0.6670](results/synthetic/261207103106_structured-bm25-prefilter-pointwise/summary.json) |
| `structured-pairwise` | [0.9313](results/eval/261207110324_structured-pairwise/summary.json) | [0.5588](results/synthetic/261207104911_structured-pairwise/summary.json) |
| `bm25-prefilter-pointwise` | [0.9034](results/eval/261207103057_bm25-prefilter-pointwise/summary.json) | [0.7565](results/synthetic/261207103019_bm25-prefilter-pointwise/summary.json) |
| `extract-no-filter-pointwise` | [0.8772](results/eval/261207104222_extract-no-filter-pointwise/summary.json) | [0.4412](results/synthetic/261207103707_extract-no-filter-pointwise/summary.json) |
| `structured-pointwise` | [0.8738](results/eval/261207103737_structured-pointwise/summary.json) | [0.8595](results/synthetic/261207103415_structured-pointwise/summary.json) |
| `original-pairwise` | [0.8646](results/eval/261207105111_original-pairwise/summary.json) | [0.9819](results/synthetic/261207104211_original-pairwise/summary.json) |
| `baseline-single` | [0.8426](results/eval/261207102910_baseline-single/summary.json) | [0.9490](results/synthetic/261207102910_baseline-single/summary.json) |
| `original-pointwise` | [0.8103](results/eval/261207103453_original-pointwise/summary.json) | [0.9659](results/synthetic/261207103243_original-pointwise/summary.json) |
| `baseline-embedding` | [0.4381](results/eval/261207102907_baseline-embedding/summary.json) | [0.1737](results/synthetic/261207102907_baseline-embedding/summary.json) |
| `extract-filter-pairwise` | [0.3872](results/eval/261207111442_extract-filter-pairwise/summary.json) | [0.6187](results/synthetic/261207105842_extract-filter-pairwise/summary.json) |
| `extract-filter-pointwise` | [0.3567](results/eval/261207104011_extract-filter-pointwise/summary.json) | [0.6208](results/synthetic/261207103535_extract-filter-pointwise/summary.json) |
| `baseline-bm25` | [0.3065](results/eval/261207102806_baseline-bm25/summary.json) | [0.0744](results/synthetic/261207102806_baseline-bm25/summary.json) |
| `extract-bm25-filter-pointwise` | [0.1521](results/eval/261207103345_extract-bm25-filter-pointwise/summary.json) | [0.2187](results/synthetic/261207103152_extract-bm25-filter-pointwise/summary.json) |

#### 데이터별 상위 3개 방법의 3회 평균

첫 실행에서 각 데이터셋의 nDCG@10 상위 3개 방법을 선정해 같은 공고·라벨·질의·모델 설정으로 두 번 더 실행했다. 평균은 첫 실행을 포함한 세 점수의 산술평균이며, 표시는 소수점 넷째 자리로 반올림했다. 각 회차 점수는 해당 실행의 요약 파일로 연결된다.

[3회 평균과 실행 경로 CSV](results/ndcg_20261207/top3_three_run_means.csv) · [반복 실험 보고서 PDF](results/ndcg_20261207/top3_three_run_summary.pdf)

| 데이터 | 방법 | 1회 | 2회 | 3회 | 평균 nDCG@10 | 평균 LLM 호출 | 평균 시간(초) |
|---|---|---:|---:|---:|---:|---:|---:|
| 실데이터 | `structured-bm25-prefilter-pointwise` | [0.9321](results/eval/261207103221_structured-bm25-prefilter-pointwise/summary.json) | [0.9256](results/eval/repeats/run2/261207113816_structured-bm25-prefilter-pointwise/summary.json) | [0.9331](results/eval/repeats/run3/261207113742_structured-bm25-prefilter-pointwise/summary.json) | **0.9303** | 86.3 | 80.20 |
| 실데이터 | `structured-pairwise` | [0.9313](results/eval/261207110324_structured-pairwise/summary.json) | [0.9078](results/eval/repeats/run2/261207112621_structured-pairwise/summary.json) | [0.8762](results/eval/repeats/run3/261207112621_structured-pairwise/summary.json) | **0.9051** | 289.3 | 677.16 |
| 실데이터 | `bm25-prefilter-pairwise` | [0.9439](results/eval/261207104736_bm25-prefilter-pairwise/summary.json) | [0.8448](results/eval/repeats/run2/261207113402_bm25-prefilter-pairwise/summary.json) | [0.8728](results/eval/repeats/run3/261207113342_bm25-prefilter-pairwise/summary.json) | **0.8872** | 101.0 | 218.52 |
| 합성 데이터 | `original-pairwise` | [0.9819](results/synthetic/261207104211_original-pairwise/summary.json) | [0.9883](results/synthetic/repeats/run2/261207112621_original-pairwise/summary.json) | [0.9274](results/synthetic/repeats/run3/261207112621_original-pairwise/summary.json) | **0.9659** | 217.0 | 440.30 |
| 합성 데이터 | `original-pointwise` | [0.9659](results/synthetic/261207103243_original-pointwise/summary.json) | [0.9688](results/synthetic/repeats/run2/261207113724_original-pointwise/summary.json) | [0.9227](results/synthetic/repeats/run3/261207113640_original-pointwise/summary.json) | **0.9525** | 130.3 | 91.82 |
| 합성 데이터 | `baseline-single` | [0.9490](results/synthetic/261207102910_baseline-single/summary.json) | [0.8762](results/synthetic/repeats/run2/261207113854_baseline-single/summary.json) | [0.8730](results/synthetic/repeats/run3/261207113836_baseline-single/summary.json) | **0.8994** | 100.0 | 68.51 |

표는 각 데이터셋의 선정된 세 방법을 평균 nDCG@10 순으로 정렬했다. 시간은 방법별 단계 경과시간 합계다. 추가 실행은 방법당 최대 5개 요청, 동시에 최대 4개 실험으로 진행했다.

12월 7일 공개 결과의 `inputs.json`에는 입력을 재현할 수 있도록 원본 데이터·라벨·질의의 저장소 경로, 커밋 및 SHA-256이 있다. `rankings/`와 `intermediates/`에는 공고·직무 ID, 순위·점수, 필터 통과 여부와 사유 코드가 있다. 아래 예시는 로컬 CLI가 생성하는 전체 파일 형식이다.

### 실행별 파일 구성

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

모든 데이터셋에서 nDCG@10 사용. 평가 단위는 `post_id`이며 모든 관련도 등급을 반영. `run_type=smoke`에서는 정확도 필드 없음. 비용은 호출·토큰 기준이며 금액 환산 없음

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
