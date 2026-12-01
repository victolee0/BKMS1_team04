"""여러 결과 폴더의 summary.json을 읽고 비용·정확도 비교표로 합침."""
import argparse
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('result_dirs', nargs='+')
parser.add_argument('--out', default='results/comparison.csv')
args = parser.parse_args()
rows = []
for d in args.result_dirs:
    file = Path(d) / 'summary.json'
    result = json.loads(file.read_text(encoding='utf8'))
    for row in result['results']:
        rows.append({'experiment': str(d), **row})
if not rows:
    parser.error('비교할 성공 결과가 없습니다')
columns = list(dict.fromkeys(key for row in rows for key in row))
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with Path(args.out).open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(f"{r['experiment']:28s} {r['method']:37s} recall@5={r.get('recall@5', '-')}, "
          f"recall@10={r.get('recall@10', '-')}, nDCG@10={r.get('ndcg@10', '-')}, "
          f"LLM calls={r['llm_calls']}, tokens={r['input_tokens']+r['output_tokens']}, "
          f"seconds={r['elapsed_seconds']:.2f}")
print('비교표 저장:', args.out)
