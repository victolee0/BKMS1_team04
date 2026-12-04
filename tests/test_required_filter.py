"""Required-condition filters and canonical-country regression cases."""
import pytest
from jobsem.metrics import Metrics
from jobsem.operators import NonSemanticFilter, SemJobExtract, SemProfileExtract
from jobsem.schemas import FilterRules, ExtractedJob, ExtractedRole, JobPost, UserProfile, JobExtractResponse


def guide_rules():
    return FilterRules(allowed_role_categories=['ml_engineering', 'applied_science', 'research_engineering'],
                       allowed_countries=['United States of America'], allowed_employment_types=['full_time'],
                       max_experience_years=5, excluded_seniority_levels=['intern', 'new_grad', 'junior', 'staff', 'principal'])


def candidate(**values):
    return ExtractedJob(**(dict(post_id='p', job_id='p:0', content='source', url=None,
        company=None, role='ML Engineer', location=None, remote_policy=None,
        required_skills=[], required_experience=None, filter_reason='', min_experience_years=None,
        salary_min_usd=None, salary_max_usd=None) | values))


@pytest.mark.parametrize('location,countries,worldwide,keep', [
    ('US', ['United States of America'], False, True),
    ('US or Canada', ['United States of America', 'Canada'], False, True),
    ('San Francisco', ['United States of America'], False, True),
    ('Remote (US only; LA/SF preferred)', ['United States of America'], False, True),
    ('Remote North America', ['United States of America', 'Canada', 'United Mexican States'], False, True),
    ('Remote Americas', ['United States of America', 'Federative Republic of Brazil'], False, True),
    ('Worldwide', None, True, True),
    ('London', ['United Kingdom of Great Britain and Northern Ireland'], False, False),
    ('EU only', ['Federal Republic of Germany', 'French Republic'], False, False),
    ('Unclear', None, None, True),
    ('Unclear', None, None, True),
    ('San Francisco', None, None, True),
])
def test_country_membership_not_location_string(location, countries, worldwide, keep):
    metrics = Metrics()
    assert bool(NonSemanticFilter(metrics).run([candidate(location=location, eligible_countries=countries, worldwide=worldwide)], guide_rules())) is keep
    assert guide_rules().allowed_countries == ['United States of America']
    assert metrics.totals()['llm_calls'] == 0
    if not keep:
        assert metrics.intermediates['non_semantic_filter']['decisions'][0]['reasons'] == ['location']


@pytest.mark.parametrize('values,reason', [
    ({'role_category': 'other'}, 'role'),
    ({'employment_type': 'contract'}, 'employment'),
    ({'employment_type': 'contract_to_hire'}, 'employment'),
    ({'employment_type': 'part_time'}, 'employment'),
    ({'employment_type': 'internship'}, 'employment'),
    ({'min_experience_years': 7}, 'experience'),
    ({'seniority_level': 'staff'}, 'seniority'),
    ({'seniority_level': 'principal'}, 'seniority'),
    ({'seniority_level': 'new_grad'}, 'seniority'),
    ({'seniority_level': 'junior'}, 'seniority'),
])
def test_required_violations(values, reason):
    metrics = Metrics()
    assert not NonSemanticFilter(metrics).run([candidate(**values)], guide_rules())
    assert reason in metrics.intermediates['non_semantic_filter']['decisions'][0]['reasons']


@pytest.mark.parametrize('category', ['ml_engineering', 'applied_science', 'research_engineering', None])
def test_preferences_never_exclude(category):
    job = candidate(role_category=category, eligible_countries=['United States of America'], employment_type='full_time',
                    min_experience_years=5, seniority_level='senior', remote_policy='onsite', salary_max_usd=70000)
    assert NonSemanticFilter(Metrics()).run([job], guide_rules()) == [job]
    assert NonSemanticFilter(Metrics()).run([candidate()], guide_rules())


def test_extraction_keeps_llm_normalized_names_and_role_identity():
    class LLM:
        def generate(self, stage, system, payload, response_model):
            assert 'eligible_countries' in system
            assert '공식 영문 명칭' in system
            assert 'United States of America' in system
            return JobExtractResponse(roles=[ExtractedRole(
                company='X', role='ML Engineer', location='US or Canada', remote_policy='remote',
                required_skills=[], required_experience=None, min_experience_years=3,
                salary_min_usd=None, salary_max_usd=None, role_category='ml_engineering',
                eligible_countries=['Canada', 'United States of America'], worldwide=False, employment_type='full_time', seniority_level='mid')])
    metrics = Metrics()
    jobs = SemJobExtract(LLM(), metrics).run([JobPost(post_id='p', text='US or Canada')])
    assert jobs[0].eligible_countries == ['Canada', 'United States of America']
    assert jobs[0].location == 'US or Canada'
    assert jobs[0].job_id == 'p:0'
    assert NonSemanticFilter(metrics).run(jobs, guide_rules()) == jobs
    assert metrics.intermediates['sem_job_extract'][0]['eligible_countries'] == jobs[0].eligible_countries


def test_filter_schema_excludes_preferences_and_prompt_separates_them():
    assert set(FilterRules.model_fields) == {'allowed_role_categories', 'allowed_countries', 'allowed_employment_types', 'max_experience_years', 'excluded_seniority_levels'}
    class LLM:
        def generate(self, stage, system, payload, response_model):
            assert 'preferences에만' in system
            return response_model(required_conditions=['US full-time AI role'], preferences=['Remote', 'High salary'], filter_rules=guide_rules())
    result = SemProfileExtract(LLM(), Metrics()).run(UserProfile(text='US full-time AI role; remote preferred'), structured=True)
    assert result.filter_rules == guide_rules()


def test_country_fields_are_not_rewritten_by_code():
    rules = guide_rules()
    rules_with_alias = rules.model_copy(update={'allowed_countries': ['US']})
    assert FilterRules.model_validate(rules_with_alias.model_dump()).allowed_countries == ['US']
    job = candidate(eligible_countries=['US', 'Canada'])
    assert job.eligible_countries == ['US', 'Canada']
    # The filter compares structured values, without guessing aliases from raw location.
    assert not NonSemanticFilter(Metrics()).run([job], rules)
    assert NonSemanticFilter(Metrics()).run([candidate(location='US or Canada')], rules)


@pytest.mark.parametrize('values,reasons', [
    ({}, []),
    ({'role_category': ' PLATFORM-architect\t', 'employment_type': 'Full Time'}, []),
    ({'employment_type': 'FULL\u2011TIME'}, []),
    ({'employment_type': 'Full-time'}, []),
    ({'employment_type': 'FT'}, ['employment']),
    ({'seniority_level': ' EXE-CUTIVE\t'}, ['seniority']),
    ({'role_category': 'Software Architect'}, ['role']),
    ({'employment_type': 'permanent'}, ['employment']),
    ({'seniority_level': 'Executive'}, ['seniority']),
    ({'role_category': None, 'employment_type': None, 'seniority_level': None}, []),
])
def test_free_text_conditions_compare_without_category_mapping(values, reasons):
    rules = FilterRules(
        allowed_role_categories=['Platform Architect'], allowed_countries=[],
        allowed_employment_types=['full-time'], max_experience_years=None,
        excluded_seniority_levels=['Executive'],
    )
    job = candidate(**(dict(role_category='Platform Architect', employment_type='full-time',
                           seniority_level='Lead II') | values))
    original_job, original_rules = job.model_dump(), rules.model_dump()
    metrics = Metrics()
    kept = NonSemanticFilter(metrics).run([job], rules)
    assert bool(kept) is (not reasons)
    decision = metrics.intermediates['non_semantic_filter']['decisions'][0]
    assert decision['reasons'] == reasons
    assert decision['attributes']['role_category'] == job.role_category
    assert decision['attributes']['employment_type'] == job.employment_type
    assert decision['attributes']['seniority_level'] == job.seniority_level
    assert job.model_dump() == original_job
    assert rules.model_dump() == original_rules
    assert metrics.intermediates['non_semantic_filter']['rules'] == original_rules
