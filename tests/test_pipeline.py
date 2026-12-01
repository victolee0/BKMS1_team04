"""API 없이 핵심 파이프라인 및 지표 계약 검증."""
from pathlib import Path
import pytest

from jobsem.schemas import JobPost, UserProfile, RankedJob
from jobsem.database import load_json_posts
from jobsem.evaluation import read_labels, recall_at_k, ndcg_at_k, evaluate
from jobsem.llm import MockLLMClient, MockEmbeddingClient
from jobsem.metrics import Metrics
from jobsem.operators import bm25_scores, SemJobFilter, PointwiseJobRanking, PairwiseJobRanking
from jobsem.pipelines import METHODS, run_pipeline

BASE = Path(__file__).resolve().parents[1]


def inputs():
    import json
    posts = load_json_posts(BASE / 'data/raw/postings.jsonl')
    query = json.loads((BASE / 'eval/queries/sample_real_100_query.json').read_text(encoding='utf8'))
    profile = UserProfile(text=query['query_text'])
    labels = read_labels(BASE / 'eval/labels/real_100_labels.example.csv', posts, kind='real', allow_subset=True)
    posts = [p for p in posts if p.post_id in labels]
    return posts, profile, labels


def test_dataset_contract():
    jobs, profile, labels = inputs()
    assert len(jobs) == 100
    assert set(labels.values()) == {0,1,2}
    assert {p.post_id for p in jobs} == set(labels)


def test_metrics_and_all_mock_pipelines():
    jobs, profile, labels = inputs()
    for method in METHODS:
        m = Metrics()
        ranked = run_pipeline(method, jobs, profile, m, MockLLMClient(m), MockEmbeddingClient(m),
                              k=10, candidate_count=40)
        assert len(ranked) <= 10
        assert len({x.post_id for x in ranked}) == len(ranked)
        assert [x.rank for x in ranked] == list(range(1, len(ranked)+1))
        stats = m.totals()
        assert stats['elapsed_seconds'] >= 0
        scores = evaluate(ranked, labels, 'synthetic')
        assert 0.0 <= scores['recall@5'] <= 1.0
        assert 0.0 <= scores['recall@10'] <= 1.0
        if method == 'baseline-bm25':
            assert stats['llm_calls'] == 0
        if method == 'baseline-embedding':
            assert stats['embedding_calls'] > 0
        if method.startswith('structured-'):
            assert 'sem_profile_extract' in m.rows


def test_metrics_known_values():
    ranked = [RankedJob(post_id=str(p), job_id=str(p), role='X', company=None,
                        url=None, score=100.0, rank=i+1, reason='')
              for i, p in enumerate([2,1,4,3])]
    labels = {'1': 2, '2': 2, '3': 0, '4': 0}
    assert recall_at_k(ranked, labels, 1) == 0.5
    assert recall_at_k(ranked, labels, 2) == 1.0
    assert ndcg_at_k(ranked, labels, 2) == pytest.approx(1.0)


def test_bm25_empty():
    jobs = [JobPost(post_id='1',content=''), JobPost(post_id='2',content='')]
    assert [x[1] for x in bm25_scores(jobs, 'python')] == [0, 0]
