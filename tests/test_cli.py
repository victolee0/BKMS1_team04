import csv
import json
from pathlib import Path
from jobsem.cli import main

BASE = Path(__file__).resolve().parents[1]


def test_cli_writes_results(tmp_path):
    destination = tmp_path / 'exp'
    code = main([
        '--dataset', str(BASE / 'data/raw/postings.jsonl'),
        '--query', str(BASE / 'eval/queries/sample_real_100_query.json'),
        '--labels', str(BASE / 'eval/labels/real_100_labels.example.csv'),
        '--eval-kind', 'real',
        '--methods', 'baseline-bm25', 'structured-pointwise',
        '--backend', 'mock',
        '--out', str(destination),
    ])
    assert code == 0
    destination = next(destination.iterdir())
    summary = json.loads((destination / 'summary.json').read_text(encoding='utf8'))
    assert len(summary['results']) == 2
    assert summary['errors'] == []
    assert (destination / 'rankings/structured-pointwise.json').exists()
    trace = json.loads((destination / 'intermediates/structured-pointwise.json').read_text(encoding='utf8'))
    assert set(trace) >= {'sem_profile_extract', 'sem_job_filter', 'ranking_pointwise', 'top_k'}
    decisions = trace['sem_job_filter_decisions']['decisions']
    assert decisions
    assert all({'post_id', 'job_id', 'eligibility', 'kept', 'reason'} <= d.keys() for d in decisions)
    with (destination / 'stages.csv').open(encoding='utf-8-sig', newline='') as fp:
        table = list(csv.DictReader(fp))
    assert any(r['stage'] == 'sem_job_filter' for r in table)
    assert any(r['stage'] == 'sem_profile_extract' for r in table)


def test_cli_inline_profile_all_methods(tmp_path):
    destination = tmp_path / 'inline'
    assert main([
        '--dataset', str(BASE / 'data/raw/postings.jsonl'),
        '--profile-text', 'I have 3 years experience and prefer computer vision. I need remote work from South Korea.',
        '--labels', str(BASE / 'eval/labels/real_100_labels.example.csv'),
        '--methods', 'all', '--backend', 'mock', '--out', str(destination),
    ]) == 0
    destination = next(destination.iterdir())
    summary = json.loads((destination / 'summary.json').read_text(encoding='utf8'))
    assert summary['errors'] == []
    original = json.loads((destination / 'intermediates/original-pointwise.json').read_text(encoding='utf8'))
    assert 'sem_profile_extract' not in original
    extracted = json.loads((destination / 'intermediates/extract-filter-pointwise.json').read_text(encoding='utf8'))
    assert 'sem_profile_extract' in extracted


def test_cli_rejects_blank_profile(tmp_path):
    import pytest
    with pytest.raises(SystemExit) as exc:
        main(['--dataset', str(BASE / 'data/raw/postings.jsonl'),
              '--profile-text', '  \n', '--labels', str(BASE / 'eval/labels/real_100_labels.example.csv'),
              '--out', str(tmp_path / 'empty')])
    assert exc.value.code == 2
    assert not (tmp_path / 'empty').exists()
