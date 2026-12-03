"""Sample one post per score (0/1/2/3) and run the real extraction pipeline."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jobsem.cli import main


if __name__ == '__main__':
    raise SystemExit(main([
        '--dataset', str(ROOT / 'data/eval/real_postings.jsonl'),
        '--query', str(ROOT / 'data/eval/queries.json'),
        '--query-id', 'US_AI_engineer',
        '--labels', str(ROOT / 'data/eval/real_labels.csv'),
        '--eval-kind', 'real',
        '--backend', 'openai',
        '--methods', 'extract-no-filter-pointwise',
        '--sample-per-score', '--seed', '42',
        '--out', str(ROOT / 'results/smoke'),
        *sys.argv[1:],
    ]))
