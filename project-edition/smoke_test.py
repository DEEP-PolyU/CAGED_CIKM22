"""Small CPU-only end-to-end check. No downloads or private data."""
import csv
from pathlib import Path
from random import Random
import math
import subprocess
import sys
import tempfile


def main():
    from dataset import Graph, fraction_count
    assert fraction_count(100, 0.29) == 29
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for split, indices in [('train', range(9)), ('valid', range(9, 11)), ('test', range(11, 13))]:
            (root / f'{split}.txt').write_text(''.join(
                f'e{i%7}\tr{i%3}\te{(i+1)%7}\n' for i in indices), encoding='utf-8')
        common = [sys.executable, str(Path(__file__).with_name('main.py')), '--device', 'cpu',
                  '--data-path', str(root), '--batch-size', '5', '--seed', '18']
        subprocess.run(common + ['--mode', 'train', '--epochs', '1', '--neighbors', '2',
                       '--layers', '1', '--dim', '5', '--hidden', '4', '--anomaly-ratio', '0.24'],
                       cwd=root, check=True)
        subprocess.run(common + ['--mode', 'test'], cwd=root, check=True)
        with (root / 'results/WN18RR.tsv').open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        assert len(rows) == 16 and sum(int(row['injected']) for row in rows) == 3
        assert len({(r['head'], r['relation'], r['tail']) for r in rows}) == 16
        scores = [float(row['score']) for row in rows]
        assert all(map(math.isfinite, scores)) and scores == sorted(scores, reverse=True)
        checkpoint = root / 'checkpoints/WN18RR.pt'
        before = checkpoint.read_bytes()
        bad = subprocess.run(common + ['--mode', 'test', '--output', str(checkpoint)],
                             cwd=root, capture_output=True, text=True)
        assert bad.returncode and 'overwrite' in bad.stderr and checkpoint.read_bytes() == before

        # Random retries can miss the single valid corruption in this graph.
        (root / 'train.txt').write_text(''.join(
            f'e{h}\tr\te{t}\n' for h in range(8) for t in range(8) if (h, t) != (7, 7)),
            encoding='utf-8')
        for split in ('valid', 'test'):
            (root / f'{split}.txt').write_text('', encoding='utf-8')
        graph = Graph(root, 0, 1)
        assert graph.corrupt(None, Random(4)) == (7, 0, 7)
    print('OK: trained, reloaded and ranked every triple, including the final one-item batch.')


if __name__ == '__main__':
    main()
