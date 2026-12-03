"""Bounded concurrency, stable output, accounting and progress regression tests."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import sleep

import pytest

from jobsem.metrics import Metrics
from jobsem.llm import CallBudget, MockLLMClient
from jobsem.pipelines import run_pipeline
from jobsem.schemas import JobPost


def test_concurrent_map_bound_order_and_progress(capsys):
    metrics = Metrics(concurrency=5, progress=True, method='test')
    barrier = Barrier(5)
    lock = Lock()
    active = peak = 0
    def work(i):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        if i < 5:
            barrier.wait(timeout=5)
        sleep((10 - i) * .002)
        metrics.usage('stage', 2, 3)
        with lock:
            active -= 1
        return i
    assert list(metrics.map('stage', work, range(10))) == list(range(10))
    assert peak == 5
    assert metrics.totals()['llm_calls'] == 10
    assert metrics.totals()['input_tokens'] == 20
    assert metrics.totals()['output_tokens'] == 30
    assert '10/10' in capsys.readouterr().err


def test_thread_safe_budget():
    budget = CallBudget(max_calls=7)
    def reserve(_):
        try:
            budget.reserve()
            return True
        except RuntimeError:
            return False
    with ThreadPoolExecutor(max_workers=20) as pool:
        assert sum(pool.map(reserve, range(200))) == 7
    assert budget.used == 7


def test_failure_drains_successes_and_stops_new_work():
    metrics = Metrics(concurrency=3)
    barrier = Barrier(3)
    called = []
    def work(i):
        called.append(i)
        barrier.wait(timeout=5)
        if i == 0:
            raise RuntimeError('failed')
        sleep(.03)
        return i
    results = []
    with pytest.raises(RuntimeError, match='failed'):
        for result in metrics.map('test', work, range(10)):
            results.append(result)
    assert sorted(called) == [0, 1, 2]
    assert results == [1, 2]


@pytest.mark.parametrize('method', ['extract-filter-pointwise', 'original-pointwise', 'baseline-single'])
def test_parallel_pipeline_matches_sequential(method):
    jobs = [JobPost(post_id=str(i), text='Machine learning. Remote: worldwide.') for i in range(12)]
    results = []
    traces = []
    for concurrency in [1, 5]:
        metrics = Metrics(concurrency=concurrency)
        results.append(run_pipeline(method, jobs, 'I prefer machine learning.', metrics, MockLLMClient(metrics)))
        traces.append(metrics.intermediates)
    assert results[0] == results[1]
    assert traces[0] == traces[1]


def test_cli_concurrency_validation():
    from jobsem.cli import main
    with pytest.raises(SystemExit) as exc:
        main(['--dataset', 'unused', '--profile-text', 'AI', '--concurrency', '0'])
    assert exc.value.code == 2


def test_semantic_filter_requests_actually_overlap():
    from jobsem.operators import SemJobFilter
    barrier = Barrier(5)
    metrics = Metrics(concurrency=5)
    class BarrierLLM(MockLLMClient):
        def generate(self, *args):
            barrier.wait(timeout=5)
            return super().generate(*args)
    jobs = [JobPost(post_id=str(i), text='Machine learning') for i in range(5)]
    result = SemJobFilter(BarrierLLM(metrics), metrics).run(jobs, [])
    assert [job.post_id for job in result] == [str(i) for i in range(5)]
    assert metrics.totals()['llm_calls'] == 5


def test_embedding_batches_preserve_input_order():
    from types import SimpleNamespace
    from jobsem.llm import EmbeddingClient
    metrics = Metrics(concurrency=3)
    barrier = Barrier(3)
    def create(model, input):
        barrier.wait(timeout=5)
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=len(input)),
                               data=[SimpleNamespace(index=i, embedding=[float(text)])
                                     for i, text in reversed(list(enumerate(input)))])
    embedder = EmbeddingClient.__new__(EmbeddingClient)
    embedder.client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    embedder.model = 'test'
    embedder.metrics = metrics
    assert embedder.embed('embedding', list(map(str, range(6))), batch_size=2) == [[float(i)] for i in range(6)]
    assert metrics.totals()['embedding_calls'] == 3
    assert metrics.totals()['input_tokens'] == 6


@pytest.mark.parametrize('concurrency', [1, 5])
@pytest.mark.parametrize('total,expected', [(4, [0, 4]), (20, [0, 10, 20]), (23, [0, 10, 20, 23])])
def test_progress_every_ten_and_final(concurrency, total, expected, capsys):
    import re
    metrics = Metrics(concurrency=concurrency, progress=True)
    assert list(metrics.map('stage', lambda x: x, range(total))) == list(range(total))
    counts = [int(x) for x in re.findall(r': (\d+)/', capsys.readouterr().err)]
    assert counts == expected
