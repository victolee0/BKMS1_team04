import csv
import json
from pathlib import Path
from jobsem.cli import main

BASE = Path(__file__).resolve().parents[1]


def test_cli_writes_results(tmp_path):
    destination = tmp_path / 'exp'
    code = main([
        '--dataset', str(BASE / 'data/raw/postings.jsonl'),
        '--query', str(BASE / 'data/eval/queries.json'),
        '--labels', str(BASE / 'data/eval/real_labels.csv'),
        '--eval-kind', 'real',
        '--methods', 'baseline-bm25', 'structured-pointwise',
        '--backend', 'mock',
        '--out', str(destination),
    ])
    assert code == 0
    destination = next(destination.iterdir())
    summary = json.loads((destination / 'summary.json').read_text(encoding='utf8'))
    assert summary['config']['concurrency'] == 5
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
        '--labels', str(BASE / 'data/eval/real_labels.csv'),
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
              '--profile-text', '  \n', '--labels', str(BASE / 'data/eval/real_labels.csv'),
              '--out', str(tmp_path / 'empty')])
    assert exc.value.code == 2
    assert not (tmp_path / 'empty').exists()


def test_run_directory_kst_names_and_collisions(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from concurrent.futures import ThreadPoolExecutor
    import jobsem.cli as cli
    class FixedClock:
        @classmethod
        def now(cls, tz):
            return datetime(2026, 12, 3, 18, 2, 3, tzinfo=timezone.utc).astimezone(tz)
    monkeypatch.setattr(cli, 'datetime', FixedClock)
    root = tmp_path / 'runs'
    with ThreadPoolExecutor(max_workers=5) as pool:
        paths = list(pool.map(lambda _: cli.create_run_directory(root, ['extract-filter-pointwise']), range(5)))
    base = '261204030203_extract-filter-pointwise'
    assert {p.name for p in paths} == {base, *(f'{base}_{i:02d}' for i in range(1, 5))}
    assert all(p.is_dir() for p in paths)
    assert cli.create_run_directory(root, ['original-pointwise', 'baseline-bm25']).name == '261204030203_multi'
