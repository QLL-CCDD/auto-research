"""Recover the exact checkpoint and compressed raw trajectories from the queue JSON."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path


def decode(record):
    return base64.b64decode(record['base64'], validate=True)


def check(payload, expected, name):
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f'{name} checksum mismatch')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('measurements', type=Path)
    options = parser.parse_args()
    path = options.measurements
    result = json.loads(path.read_bytes())
    traces = decode(result['traces'])
    raw = gzip.decompress(traces)
    check(raw, result['traces']['sha256_uncompressed'], 'traces')
    episodes = json.loads(raw)
    counts = {arm: sum(row['complete'] for row in rows) for arm, rows in episodes.items()}
    if counts != result['complete_episodes']:
        raise ValueError('episode counts disagree with the raw trajectories')
    if episodes:
        probe_seeds = result['protocol']['probe_seeds']
        for arm, rows in episodes.items():
            if [row['seed'] for row in rows] != probe_seeds:
                raise ValueError(f'{arm} differs from the signed paired partition')
    checkpoint = result.get('checkpoint')
    if checkpoint:
        weights = decode(checkpoint)
        check(weights, checkpoint['sha256'], 'checkpoint')
        if any(value != checkpoint['sha256'] for value in result['checkpoint_loaded'].values()):
            raise ValueError('an arm loaded a different checkpoint')
        path.with_name('frozen_model.pt').write_bytes(weights)
    path.with_name('raw_trajectories.json.gz').write_bytes(traces)
    small = {key: value for key, value in result.items() if key not in ('checkpoint', 'traces')}
    if checkpoint:
        small['checkpoint_sha256'] = checkpoint['sha256']
    path.with_name('measurements_index.json').write_text(json.dumps(small, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'partial_or_complete': counts, 'checkpoint_present': bool(checkpoint)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
