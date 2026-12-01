import csv
import json
from pathlib import Path

import pytest

from jobsem.cli import main
from jobsem.database import load_json_posts
from jobsem.evaluation import read_labels

BASE = Path(__file__).resolve().parents[1]
QUERY = BASE / 'eval/queries/sample_real_100_query.json'
DATASET = BASE / 'data/raw/postings.jsonl'
LABELS = BASE / 'eval/labels/real_100_labels.example.csv'


def test_csv_selects_real_100():
    posts = load_json_posts(DATASET)
    labels = read_labels(LABELS, posts, 'real', allow_subset=True)
    assert len(labels) == 100
    assert len(posts) > 100
    assert set(labels).issubset({p.post_id for p in posts})


@pytest.mark.parametrize('rows', [
    [('missing', '2')], [('49922584', '2.0')], [('49922584', '')],
    [('49922584', '0'), ('49922584', '1')],
])
def test_bad_csv(tmp_path, rows):
    path = tmp_path / 'bad.csv'
    with path.open('w', newline='', encoding='utf8') as fp:
        writer = csv.writer(fp)
        writer.writerow(['post_id', 'score'])
        writer.writerows(rows)
    with pytest.raises(ValueError):
        read_labels(path, load_json_posts(DATASET), 'demo', allow_subset=True)


def test_repeat_runs_preserve_outputs_and_sample(tmp_path):
    args = ['--dataset', str(DATASET), '--query', str(QUERY), '--eval-kind', 'real',
            '--backend', 'mock', '--methods', 'extract-filter-pointwise',
            '--sample-size', '3', '--seed', '42', '--out', str(tmp_path)]
    assert main(args) == 0
    first = next(tmp_path.iterdir())
    before = {p.relative_to(first): p.read_bytes() for p in first.rglob('*') if p.is_file()}
    assert main(args) == 0
    runs = list(tmp_path.iterdir())
    assert len(runs) == 2
    assert all((first / p).read_bytes() == data for p, data in before.items())
    snapshots = [json.loads((run / 'inputs.json').read_text(encoding='utf8')) for run in runs]
    assert snapshots[0] == snapshots[1]
    assert len(snapshots[0]['posts']) == 3
    for run in runs:
        summary = json.loads((run / 'summary.json').read_text(encoding='utf8'))
        assert summary['run_type'] == 'smoke'
        assert summary['config']['n_labeled'] == 100
        assert summary['results'][0]['n_input'] == 3
        assert 'ndcg@10' not in summary['results'][0]


def test_full_evaluation_subset(tmp_path):
    assert main(['--dataset', str(DATASET), '--query', str(QUERY), '--eval-kind', 'real',
                 '--backend', 'mock', '--methods', 'baseline-bm25', '--out', str(tmp_path)]) == 0
    summary = json.loads(next(tmp_path.glob('*/summary.json')).read_text(encoding='utf8'))
    assert summary['results'][0]['n_input'] == 100
    assert 'ndcg@10' in summary['results'][0]


def test_query_only_enters_profile_extract(tmp_path, monkeypatch):
    from jobsem.llm import MockLLMClient
    payloads = []
    original = MockLLMClient.generate
    def record(self, stage, system, payload, response_model):
        payloads.append((stage, payload))
        return original(self, stage, system, payload, response_model)
    monkeypatch.setattr(MockLLMClient, 'generate', record)
    assert main(['--dataset', str(DATASET), '--query', str(QUERY), '--eval-kind', 'real',
                 '--backend', 'mock', '--methods', 'extract-filter-pointwise', '--sample-size', '3',
                 '--out', str(tmp_path)]) == 0
    query = json.loads(QUERY.read_text(encoding='utf8'))
    assert payloads[0] == ('sem_profile_extract', {'text': query['query_text']})
    for _, payload in payloads:
        assert not {'score', 'header', 'labels', 'note'} & payload.keys()


def test_one_post_per_score_reproducible(tmp_path):
    args = ['--dataset', str(DATASET), '--query', str(QUERY), '--eval-kind', 'real',
            '--backend', 'mock', '--methods', 'extract-filter-pointwise',
            '--sample-per-score', '--sample-scores', '0', '1', '2', '--seed', '42', '--out', str(tmp_path)]
    assert main(args) == 0
    assert main(args) == 0
    snapshots = [json.loads(p.read_text(encoding='utf8')) for p in tmp_path.glob('*/inputs.json')]
    assert len(snapshots) == 2
    assert snapshots[0] == snapshots[1]
    assert list(snapshots[0]['labels'].values()) == [0, 1, 2]
    assert len(snapshots[0]['posts']) == 3
    for path in tmp_path.glob('*/summary.json'):
        summary = json.loads(path.read_text(encoding='utf8'))
        assert summary['config']['sample_per_score'] is True
        assert summary['config']['sample_size'] == 3
        assert summary['run_type'] == 'smoke'
        assert 'ndcg@10' not in summary['results'][0]


def test_per_score_missing_group(tmp_path, capsys):
    labels = tmp_path / 'labels.csv'
    with LABELS.open(encoding='utf-8-sig', newline='') as fp:
        rows = list(csv.DictReader(fp))
    with labels.open('w', encoding='utf8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=['post_id', 'score'])
        writer.writeheader()
        writer.writerows({'post_id': row['post_id'], 'score': '0'} for row in rows)
    with pytest.raises(SystemExit) as exc:
        main(['--dataset', str(DATASET), '--query', str(QUERY), '--labels', str(labels),
              '--backend', 'mock', '--sample-per-score', '--out', str(tmp_path / 'out')])
    assert exc.value.code == 2
    assert 'no posts with score [1, 2, 3]' in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()


def test_per_score_rejects_incompatible_sample_size():
    with pytest.raises(SystemExit) as exc:
        main(['--dataset', str(DATASET), '--query', str(QUERY),
              '--sample-per-score', '--sample-size', '3', '--backend', 'mock'])
    assert exc.value.code == 2


def test_remote_query_metadata_and_grade_validation():
    from jobsem.schemas import EvaluationQuery
    query = EvaluationQuery.model_validate_json(QUERY.read_text(encoding='utf8'))
    assert query.max_score == 3
    assert query.profile['preferred']['fully_remote'] is True
    assert 'Preferred:' in query.query_text
    assert (QUERY.parent / query.candidate_post_ids_file).is_file()
    with pytest.raises(ValueError):
        EvaluationQuery.model_validate(query.model_dump() | {'grading': {'0': 'bad', '3': 'good'}})


def test_four_grade_csv_sampling_and_metrics(tmp_path):
    from jobsem.evaluation import ndcg_at_k, recall_at_k
    from jobsem.schemas import RankedJob
    posts = load_json_posts(DATASET)[:4]
    labels_path = tmp_path / 'labels.csv'
    with labels_path.open('w', encoding='utf8', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['post_id', 'score'])
        writer.writerows((post.post_id, score) for score, post in enumerate(posts))
    labels = read_labels(labels_path, posts, 'demo', max_score=3)
    ranked = [RankedJob(post_id=posts[i].post_id, job_id=f'{posts[i].post_id}:0',
                        role='Engineer', company=None, url=None, score=90, rank=j+1, reason='')
              for j, i in enumerate([3, 2, 1, 0])]
    assert ndcg_at_k(ranked, labels, 10) == pytest.approx(1)
    assert recall_at_k(ranked, labels, 1, relevant_score=3) == 1
    assert recall_at_k(ranked[1:], labels, 10, relevant_score=3) == 0
    args = ['--dataset', str(DATASET), '--query', str(QUERY), '--labels', str(labels_path),
            '--backend', 'mock', '--methods', 'baseline-bm25', '--out', str(tmp_path / 'out')]
    assert main(args + ['--sample-per-score']) == 0
    snapshot = json.loads(next((tmp_path / 'out').glob('*/inputs.json')).read_text(encoding='utf8'))
    assert list(snapshot['labels'].values()) == [0, 1, 2, 3]
    assert main(args) == 0
    summaries = [json.loads(p.read_text(encoding='utf8')) for p in (tmp_path / 'out').glob('*/summary.json')]
    full = next(s for s in summaries if s['run_type'] == 'evaluation')
    assert full['config']['recall_relevant_score'] == 3
    assert 'ndcg@10' in full['results'][0]
    assert 'recall@10' in full['results'][0]



def test_default_scale_without_grading(tmp_path):
    from jobsem.schemas import EvaluationQuery, JobPost
    query = EvaluationQuery(query_id='q', query_text='AI role', candidate_post_ids_file='labels.csv')
    assert query.max_score == 3
    path = tmp_path / 'labels.csv'
    path.write_text('post_id,score\np,3\n', encoding='utf8')
    assert read_labels(path, [JobPost(post_id='p', text='AI')], 'demo') == {'p': 3}
