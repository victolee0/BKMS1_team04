"""JSON 계약, 일반 필터 경계와 추출 파이프라인의 ID/호출 순서 검증."""
import json
import pytest

from jobsem.database import load_json_posts
from jobsem.evaluation import read_labels
from jobsem.llm import MockLLMClient
from jobsem.metrics import Metrics
from jobsem.operators import NonSemanticFilter
from jobsem.pipelines import run_pipeline
from jobsem.schemas import (
    JobPost, UserProfile, FilterRules, ExtractedJob, JobExtractResponse,
    ExtractedRole, StructuredProfileResponse, EligibilityResponse, PointwiseResponse,
)


def job(**updates):
    values = dict(post_id='p', job_id='p:0', content='source', url=None,
                  company=None, role='Engineer', location=None, remote_policy=None,
                  required_skills=[], required_experience=None, filter_reason='',
                  min_experience_years=None, salary_min_usd=None, salary_max_usd=None)
    return ExtractedJob(**(values | updates))


def rules(**updates):
    return FilterRules(**(dict(allowed_role_categories=[], allowed_countries=[],
                              allowed_employment_types=['full_time'],
                              max_experience_years=3, excluded_seniority_levels=[]) | updates))


@pytest.mark.parametrize('updates,keep', [
    ({}, True),
    ({'min_experience_years': 3}, True),
    ({'min_experience_years': 4}, False),
    ({'salary_max_usd': 100000}, True),
    ({'salary_max_usd': 99999}, True),
    ({'salary_min_usd': 70000}, True),
    ({'salary_min_usd': 70000, 'salary_max_usd': 150000}, True),
    ({'remote_policy': 'onsite'}, True),
])
def test_non_semantic_boundaries(updates, keep):
    metrics = Metrics()
    assert bool(NonSemanticFilter(metrics).run([job(**updates)], rules())) is keep
    assert metrics.totals()['llm_calls'] == 0
    assert metrics.intermediates['non_semantic_filter']['decisions'][0]['kept'] is keep


def test_location_and_disabled_rules():
    metrics = Metrics()
    selected = NonSemanticFilter(metrics).run(
        [job(location='US', eligible_countries=['United States of America']),
         job(location='London', eligible_countries=['United Kingdom']), job(location=None)],
        rules(allowed_countries=['United States of America']),
    )
    assert len(selected) == 2
    assert NonSemanticFilter(Metrics()).run([job(employment_type='contract', min_experience_years=20)],
        rules(allowed_employment_types=[], max_experience_years=None))


@pytest.mark.parametrize('rows', [
    [{'post_id': 'p', 'relevance': True}],
    [{'post_id': 'p', 'relevance': '2'}],
    [{'post_id': 'p', 'relevance': 2.0}],
    [{'post_id': 'p', 'relevance': 4}],
    [{'post_id': 'p', 'relevance': 2}] * 2,
    [{'post_id': 'other', 'relevance': 2}],
    {'p': 2},
])
def test_invalid_labels(tmp_path, rows):
    path = tmp_path / 'labels.json'
    path.write_text(json.dumps(rows), encoding='utf8')
    with pytest.raises(ValueError):
        read_labels(path, [JobPost(post_id='p', content='x')], 'demo')


def test_json_and_jsonl(tmp_path):
    rows = [{'post_id': 'p', 'content': 'x'}]
    for suffix, text in [('json', json.dumps(rows)), ('jsonl', json.dumps(rows[0]) + '\n')]:
        path = tmp_path / f'posts.{suffix}'
        path.write_text(text, encoding='utf8')
        assert load_json_posts(path)[0].post_id == 'p'
    path.write_text(json.dumps(rows[0]) + '\n' + json.dumps(rows[0]), encoding='utf8')
    with pytest.raises(ValueError, match='post_id'):
        load_json_posts(path)


class MultiRoleLLM(MockLLMClient):
    def __init__(self, metrics):
        super().__init__(metrics)
        self.seen = []

    def generate(self, stage, system, payload, response_model):
        self.metrics.usage(stage, 0, 0)
        self.seen.append((stage, payload))
        if response_model is StructuredProfileResponse:
            return response_model(required_conditions=['remote'], preferences=['ML'], filter_rules=rules())
        if response_model is JobExtractResponse:
            fields = set(ExtractedRole.model_fields)
            return response_model(roles=[ExtractedRole(**{k: v for k, v in job(remote_policy=p, employment_type='contract' if p == 'onsite' else 'full_time').model_dump().items() if k in fields})
                                         for p in ['onsite', 'remote', 'remote']])
        if response_model is EligibilityResponse:
            return response_model(eligibility='eligible', reason='ok')
        if response_model is PointwiseResponse:
            return response_model(score=90 if payload['job']['job_id'].endswith(':2') else 60, reason='ok')
        raise AssertionError(response_model)


@pytest.mark.parametrize('method,expected_count', [
    ('extract-filter-pointwise', 2),
    ('extract-no-filter-pointwise', 3),
    ('extract-bm25-filter-pointwise', 2),
])
def test_multirole_identity_and_call_reduction(method, expected_count):
    metrics = Metrics()
    llm = MultiRoleLLM(metrics)
    profile = UserProfile(text='remote')
    ranked = run_pipeline(method, [JobPost(post_id='p', content='ML')], profile, metrics, llm)
    assert len(ranked) == 1
    assert ranked[0].job_id == 'p:2'
    seen_ids = [payload['job']['job_id'] for stage, payload in llm.seen if stage == 'sem_job_filter']
    assert len(seen_ids) == expected_count
    assert seen_ids[-2:] == ['p:1', 'p:2']
    assert metrics.rows['sem_job_filter'].llm_calls == expected_count
    stages = list(metrics.rows)
    assert stages.index('sem_profile_extract') < stages.index('sem_job_extract') < stages.index('sem_job_filter')
    if method != 'extract-no-filter-pointwise':
        assert stages.index('sem_job_extract') < stages.index('non_semantic_filter') < stages.index('sem_job_filter')


@pytest.mark.parametrize('extension', ['json', 'jsonl'])
def test_hn_original_format(tmp_path, extension):
    row = dict(post_id=49922584, thread_id='49922569',
               thread_title='Ask HN: Who is hiring? (October 2026)',
               posted_at='2026-10-01T15:02:37.000Z', text='PrairieLearn (Remote US)...')
    path = tmp_path / f'posts.{extension}'
    path.write_text(json.dumps([row] if extension == 'json' else row), encoding='utf8')
    posts = load_json_posts(path)
    post = posts[0]
    assert post.post_id == '49922584'
    assert post.content == row['text']
    assert post.url is None
    for field in ['thread_id', 'thread_title', 'posted_at']:
        assert getattr(post, field) == row[field]
    labels_path = tmp_path / 'labels.json'
    for post_id in [49922584, '49922584']:
        labels_path.write_text(json.dumps([dict(post_id=post_id, relevance=0)]), encoding='utf8')
        assert read_labels(labels_path, posts, 'demo') == {'49922584': 0}
    profile = UserProfile(text='remote')
    metrics = Metrics()
    result = run_pipeline('extract-filter-pointwise', posts, profile, metrics, MockLLMClient(metrics))
    assert result[0].post_id == '49922584'


def test_id_duplicates_after_normalization(tmp_path):
    path = tmp_path / 'posts.json'
    path.write_text(json.dumps([dict(post_id=p, text='x') for p in [49922584, '49922584']]), encoding='utf8')
    with pytest.raises(ValueError, match='중복'):
        load_json_posts(path)
    path.write_text(json.dumps([dict(post_id=p, relevance=0) for p in [49922584, '49922584']]), encoding='utf8')
    with pytest.raises(ValueError, match='중복'):
        read_labels(path, [JobPost(post_id=49922584, text='x')], 'demo')


@pytest.mark.parametrize('value', [True, 49922584.5, None, ''])
def test_invalid_post_id(value):
    with pytest.raises(ValueError):
        JobPost(post_id=value, text='x')


def test_text_takes_priority():
    assert JobPost(post_id=1, text='original', content='legacy').content == 'original'


def test_raw_profile_routing():
    from jobsem.schemas import ProfileExtractResponse
    class RecordingLLM(MockLLMClient):
        def __init__(self, metrics):
            super().__init__(metrics)
            self.payloads = []

        def generate(self, stage, system, payload, response_model):
            self.payloads.append((stage, payload))
            return super().generate(stage, system, payload, response_model)

    text = 'I prefer computer vision and need remote work.'
    for method in ['original-pointwise', 'structured-pointwise']:
        metrics = Metrics()
        llm = RecordingLLM(metrics)
        run_pipeline(method, [JobPost(post_id=1, text='ML engineer')], text, metrics, llm)
        filtering = next(p for stage, p in llm.payloads if stage == 'sem_job_filter')
        ranking = next(p for stage, p in llm.payloads if stage == 'ranking_pointwise')
        if method == 'original-pointwise':
            assert filtering['required_conditions'] == text
            assert ranking['preferences'] == text
        else:
            assert isinstance(filtering['required_conditions'], list)
            assert isinstance(ranking['preferences'], list)


@pytest.mark.parametrize('extracted', [False, True])
def test_semantic_filter_records_every_decision(extracted):
    from jobsem.operators import SemJobFilter
    from jobsem.schemas import JobFilterResponse, JobRoleDecision
    class DecisionsLLM:
        def generate(self, stage, system, payload, response_model):
            if response_model is EligibilityResponse:
                status = payload['job']['role']
                return response_model(eligibility=status, reason=f'Evidence for {status}')
            return JobFilterResponse(roles=[JobRoleDecision(
                company='Example', role=status, location=None, remote_policy=None,
                required_skills=[], required_experience=None,
                eligibility=status, reason=f'Evidence for {status}',
            ) for status in ['eligible', 'ineligible', 'eligible']])
    metrics = Metrics()
    jobs = [job(job_id=f'p:{i}', role=status) for i, status in enumerate(['eligible', 'ineligible', 'eligible'])] if extracted else [JobPost(post_id='p', text='source')]
    kept = SemJobFilter(DecisionsLLM(), metrics).run(jobs, ['Remote required'])
    assert [j.job_id for j in kept] == ['p:0', 'p:2']
    trace = metrics.intermediates['sem_job_filter_decisions']
    assert trace['required_conditions'] == ['Remote required']
    assert [d['eligibility'] for d in trace['decisions']] == ['eligible', 'ineligible', 'eligible']
    assert [d['kept'] for d in trace['decisions']] == [True, False, True]
    assert all(d['reason'] == f"Evidence for {d['eligibility']}" for d in trace['decisions'])
    assert metrics.rows['sem_job_filter'].output_rows == 2


def test_filter_preserves_decisions_on_failure():
    from jobsem.operators import SemJobFilter
    class FailingLLM:
        def generate(self, stage, system, payload, response_model):
            if payload['job']['job_id'] == 'p:1':
                raise RuntimeError('API failure')
            return EligibilityResponse(eligibility='ineligible', reason='Salary below requirement')
    metrics = Metrics()
    with pytest.raises(RuntimeError):
        SemJobFilter(FailingLLM(), metrics).run([job(job_id='p:0'), job(job_id='p:1')], [])
    assert metrics.intermediates['sem_job_filter_decisions']['decisions'][0]['reason'] == 'Salary below requirement'


def test_filter_empty_roles_recorded():
    from jobsem.operators import SemJobFilter
    from jobsem.schemas import JobFilterResponse
    class EmptyLLM:
        def generate(self, *args):
            return JobFilterResponse(roles=[])
    metrics = Metrics()
    assert SemJobFilter(EmptyLLM(), metrics).run([JobPost(post_id='p', text='No job')], []) == []
    decision = metrics.intermediates['sem_job_filter_decisions']['decisions'][0]
    assert decision['eligibility'] == 'ineligible'
    assert decision['job_id'] is None


@pytest.mark.parametrize('method', ['original-pointwise', 'structured-pointwise', 'extract-filter-pointwise', 'baseline-single'])
@pytest.mark.parametrize('content,kept', [
    ('Machine learning. Remote: unspecified. Salary: unspecified.', True),
    ('Machine learning. Salary: unspecified. Onsite: London.', False),
    ('Machine learning. Remote: unspecified. Experience: 7+ years.', False),
    ('Machine learning. Remote: unspecified. Salary: 70,000.', False),
])
def test_missing_information_does_not_reject_but_explicit_conflicts_do(method, content, kept):
    metrics = Metrics()
    result = run_pipeline(method, [JobPost(post_id='p', text=content)],
                          'I need remote work and salary of USD 100,000. I have 3 years of experience.',
                          metrics, MockLLMClient(metrics))
    assert bool(result) is kept
    if 'sem_job_filter_decisions' in metrics.intermediates:
        decisions = metrics.intermediates['sem_job_filter_decisions']['decisions']
        assert all(d['eligibility'] in ('eligible', 'ineligible') for d in decisions)


def test_semantic_response_schemas_reject_unknown():
    from jobsem.schemas import JobRoleDecision, SingleRoleAssessment
    for schema in [EligibilityResponse, JobRoleDecision, SingleRoleAssessment]:
        assert schema.model_json_schema()['properties']['eligibility']['enum'] == ['eligible', 'ineligible']
