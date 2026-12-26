"""Train or rank triples using the contrastive CAGED objective."""
import argparse
import csv
import math
from pathlib import Path
from random import Random

import torch
from dataset import Graph, fraction_count
from model import BiLSTM_Attention


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--mode', choices=['train', 'test'], required=True)
    p.add_argument('--dataset', '-ds', default='WN18RR', help='directory name under data/')
    p.add_argument('--data-path', '--data_path', type=Path, help='directory with train, valid and test TXT files')
    p.add_argument('--checkpoint', type=Path, help='model path, defaults to checkpoints/<dataset>.pt')
    p.add_argument('--output', type=Path, help='ranked TSV path, defaults to results/<dataset>.tsv')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', '--max_epoch', type=int, default=6)
    p.add_argument('--batch-size', '--batch_size', type=int, default=256)
    p.add_argument('--dim', '--embedding_dim', type=int, default=100)
    p.add_argument('--hidden', '--BiLSTM_hidden_size', type=int, default=100)
    p.add_argument('--layers', '--BiLSTM_num_layers', type=int, default=2)
    p.add_argument('--neighbors', '--num_neighbor', type=int, default=39)
    p.add_argument('--alpha', type=float, default=0.2, help='negative slope of attention LeakyReLU')
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--lr', '--learning_rate', type=float, default=0.003)
    p.add_argument('--margin', '--gama', type=float, default=0.5)
    p.add_argument('--lam', type=float, default=0.1, help='weight of cross-view distance')
    p.add_argument('--mu', type=float, default=0.005, help='attention gate threshold')
    p.add_argument('--anomaly-ratio', '--anomaly_ratio', type=float, default=0.05,
                   help='extra simulated errors per input triple. Use 0 for ranking only')
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.dim, a.hidden, a.layers, a.neighbors) < 1:
        p.error('Model sizes, neighbors, batch size and epochs must be positive')
    if not 0 <= a.anomaly_ratio <= 1 or not 0 <= a.dropout < 1:
        p.error('Check anomaly ratio [0,1] and dropout [0,1)')
    if not all(map(math.isfinite, (a.alpha, a.lr, a.margin, a.lam))):
        p.error('Use finite values for alpha, learning rate, margin and lam')
    if not (a.lr > 0 and a.margin >= 0 and a.lam >= 0 and 0 <= a.mu < 1):
        p.error('Check learning rate, margin, lam and mu')
    if a.device == 'auto':
        a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable. Use --device cpu')
    a.data_path = a.data_path or Path('data') / a.dataset
    a.checkpoint = a.checkpoint or Path('checkpoints') / (a.dataset + '.pt')
    a.output = a.output or Path('results') / (a.dataset + '.tsv')
    sources = [a.data_path / f'{part}.txt' for part in ('train', 'valid', 'test')]
    target = a.checkpoint if a.mode == 'train' else a.output
    if a.mode == 'test':
        sources.append(a.checkpoint)
    if any(target.resolve() == src.resolve() or
           (target.exists() and src.exists() and target.samefile(src)) for src in sources):
        p.error(f'{target} would overwrite an input file')
    return a


def train(model, graph, config, a):
    """The ranking objective uses unlabeled observed triples and their corruptions."""
    rng = Random(a.seed + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    n = len(graph.rows)
    model.train()
    examples = list(range(n))
    for epoch in range(a.epochs):
        values = graph.tensor(True, rng, a.device)
        rows = values.cpu().tolist()
        rng.shuffle(examples)
        running = 0.0
        for start in range(0, n, a.batch_size):
            ids = examples[start:start + a.batch_size]
            views = graph.views(ids + [n+i for i in ids], rows, a.neighbors, rng, a.device)
            pos, neg = model(values, views).chunk(2)
            loss = torch.relu(a.margin + pos - neg).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(ids)
        print(f'Epoch {epoch+1}/{a.epochs}, margin loss {running/n:.6f}', flush=True)
        a.checkpoint.parent.mkdir(exist_ok=True, parents=True)
        torch.save(dict(model=model.state_dict(), config=config, digest=graph.digest,
                        seed=a.seed, ratio=a.anomaly_ratio, neighbors=a.neighbors), a.checkpoint)


@torch.inference_mode()
def rank(model, graph, a):
    model.eval()
    rng = Random(a.seed + 2)
    values = graph.tensor(False, rng, a.device)
    scores = []
    for start in range(0, len(graph.rows), a.batch_size):
        ids = range(start, min(start + a.batch_size, len(graph.rows)))
        views = graph.views(ids, graph.rows, a.neighbors, rng, a.device)
        scores.extend(model(values, views).cpu().tolist())
    if not all(map(math.isfinite, scores)):
        raise FloatingPointError('Non-finite scores')
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open('w', encoding='utf-8', newline='') as f:
        out = csv.writer(f, delimiter='\t', lineterminator='\n')
        out.writerow(['rank', 'head', 'relation', 'tail', 'score', 'injected'])
        for rank_id, i in enumerate(order, 1):
            h, r, t = graph.rows[i]
            out.writerow([rank_id, graph.ent_names[h], graph.rel_names[r], graph.ent_names[t],
                          scores[i], graph.labels[i]])
    print(f'Ranked {len(order)} triples in {a.output}')
    if graph.n_errors:
        for fraction in (0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45):
            k = fraction_count(graph.original, fraction)
            if k:
                hits = sum(graph.labels[i] for i in order[:k])
                print(f'Top {fraction:.1%} (k={k}), precision {hits/k:.6f}, recall {hits/graph.n_errors:.6f}')


def main():
    a = options()
    config = {k: getattr(a, k) for k in ('dim', 'hidden', 'layers', 'dropout', 'alpha', 'mu', 'lam')}
    checkpoint = None
    if a.mode == 'test':
        checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
        if 'model' in checkpoint:
            config = checkpoint['config']
            a.seed, a.anomaly_ratio = checkpoint['seed'], checkpoint['ratio']
            a.neighbors = checkpoint['neighbors']
        else:
            print('Reading legacy state dict. Match the original vocabulary and hyperparameters.')
    torch.manual_seed(a.seed)
    graph = Graph(a.data_path, a.anomaly_ratio, a.seed)
    print(f'{a.device}: {graph.original} input triples and {graph.n_errors} synthetic errors')
    model = BiLSTM_Attention(graph.sizes[0], graph.sizes[1], **config).to(a.device)
    if a.mode == 'train':
        train(model, graph, config, a)
    else:
        if 'model' in checkpoint and checkpoint['digest'] != graph.digest:
            raise ValueError('Data or order changed since training. Use the same input files.')
        model.load_state_dict(checkpoint.get('model', checkpoint))
        rank(model, graph, a)


if __name__ == '__main__':
    main()
