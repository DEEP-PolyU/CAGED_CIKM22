"""Read text triples and prepare a transductive error detection benchmark."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import islice, product
from math import prod
from pathlib import Path
from random import Random

import torch


def fraction_count(total, fraction):
    """Floor a decimal rate times N exactly, e.g. 29% of 100 is 29."""
    return int(Fraction(str(fraction)) * total)


class Graph:
    def __init__(self, directory, ratio, seed):
        self.entities, self.relations = {}, {}
        data = []
        digest = sha256()
        for split in ('train', 'valid', 'test'):
            file = Path(directory) / (split + '.txt')
            digest.update(split.encode())
            with file.open(encoding='utf-8-sig') as lines:
                for number, line in enumerate(lines, 1):
                    if not line.strip():
                        continue
                    fields = line.rstrip('\r\n').split('\t')
                    if len(fields) != 3 or not all(fields):
                        raise ValueError(f'{file}:{number}: expected head<TAB>relation<TAB>tail')
                    h, r, t = fields
                    digest.update(('\t'.join(fields)+'\n').encode())
                    data.append((self.entities.setdefault(h, len(self.entities)),
                                 self.relations.setdefault(r, len(self.relations)),
                                 self.entities.setdefault(t, len(self.entities))))
        self.digest = digest.hexdigest()
        self.original = len(data)
        if not data:
            raise ValueError('No triples found')
        self.ent_names, self.rel_names = list(self.entities), list(self.relations)
        self.sizes = (len(self.entities), len(self.relations), len(self.entities))
        self.seen = set(data)
        self.n_errors = fraction_count(self.original, ratio)
        rng = Random(seed)
        injected = []
        # As in the original benchmark, half change a single field, half are random.
        for index in rng.sample(range(len(data)), self.n_errors // 2):
            new = self.corrupt(data[index], rng)
            self.seen.add(new)
            injected.append(new)
        while len(injected) < self.n_errors:
            new = self.corrupt(None, rng)
            self.seen.add(new)
            injected.append(new)
        observed = [(tr, 0) for tr in data] + [(tr, 1) for tr in injected]
        rng.shuffle(observed)
        self.rows, self.labels = zip(*observed)
        self.adj = defaultdict(list)
        # Build on the *observed* graph. Labels never enter sampling or training.
        for idx, (h, _, t) in enumerate(self.rows):
            self.adj[h].append(idx)
            if t != h:
                self.adj[t].append(idx)

    def corrupt(self, tr, rng):
        """Draw a false triple. Bound retries even on a dense or degenerate graph."""
        for _ in range(256):
            if tr is None:
                candidate = tuple(rng.randrange(n) for n in self.sizes)
            else:
                col = rng.randrange(3)
                candidate = tr[:col] + (rng.randrange(self.sizes[col]),) + tr[col+1:]
            if candidate not in self.seen:
                return candidate
        if tr is not None:
            return self.corrupt(None, rng)
        # A retry limit alone can miss the last free triple on a dense graph.
        remaining = prod(self.sizes) - len(self.seen)
        if not remaining:
            raise ValueError('No negative samples found. Check graph density and anomaly ratio.')
        available = (x for x in product(*(range(size) for size in self.sizes))
                     if x not in self.seen)
        return next(islice(available, rng.randrange(remaining), None))

    def tensor(self, train, rng, device):
        triples = list(self.rows)
        if train:
            triples.extend(self.corrupt(tr, rng) for tr in self.rows)
        return torch.tensor(triples, device=device, dtype=torch.long)

    def views(self, indices, triples, k, rng, device):
        result = []
        for i in indices:
            h, _, t = triples[i]
            for entity in (h, t):
                pool = self.adj[entity]
                neighbors = rng.sample(pool, k) if len(pool) >= k else rng.choices(pool, k=k)
                result.append([i, *neighbors])
        return torch.tensor(result, device=device, dtype=torch.long).reshape(len(indices), 2, k+1)
