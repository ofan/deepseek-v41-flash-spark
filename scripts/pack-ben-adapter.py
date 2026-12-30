#!/usr/bin/env python3
"""Partition spellbreak/DeepSeek-V4.1-Flash-1214-uncensored afcf9059 for Wave 5 TP4.
Input: lora/adapter_model.safetensors and the same revision's LICENSE. No network.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

SOURCE = '41862813448db45d6afe147f33b876193bbd94648941799e82bb0c640263ac00'
LICENSE = 'f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040'
PARTS = (
    '6b7a4173e550e49006a3de90b2c880651d9d9552d649fa005e18bcee84a9fe72',
    '5d5161725dd5fb7a13f236911d3f82195ddaf10509e95ea6f1104e43d2ef5fec',
    '9e5125c6cf5aacdb32b3ccb839aa90a357b7e8729e89c7ae6bfaec6a0149ed9f',
    '9d3d4e09649ca051539b0ac8ee90cfd3366344a929f55a56debf95b1f5a348b1',
)


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'wrong revision or damaged file: {path.name}')
    return data


def shard(raw, rank):
    size, = struct.unpack_from('<Q', raw)
    data = memoryview(raw)[8 + size:]
    meta = dict(format='pt', adapter_sha256=SOURCE, tp='4', rank=str(rank),
                scale='1', purpose='stock-to-bf16-merge-only')
    index = {'__metadata__': meta}
    payload = bytearray()
    for key, spec in json.loads(raw[8:8 + size]).items():
        rows, cols = spec['shape']
        start, end = spec['data_offsets']
        value = data[start:end]
        offset = len(payload)
        if '.wo_b.' in key and '.lora_A.' in key:
            # Column split. A quarter-row occupies exactly `cols` bytes in float32.
            for i in range(rows):
                j = (4 * i + rank) * cols
                payload.extend(value[j:j + cols])
            cols //= 4
        elif '.wo_b.' not in key and '.lora_B.' in key:
            rows //= 4
            length = rows * cols * 4
            payload.extend(value[rank * length:(rank + 1) * length])
        else:
            payload.extend(value)
        index[key] = dict(shape=[rows, cols], dtype='F32', data_offsets=[offset, len(payload)])
    header = json.dumps(index, separators=(',', ':')).encode()
    header += b' ' * (-len(header) % 8)
    return struct.pack('<Q', len(header)) + header + payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('adapter', 'license', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raw = checked(args.adapter, SOURCE)
    notice = checked(args.license, LICENSE)
    args.output.mkdir(mode=0o700, exist_ok=False)
    (args.output / 'LICENSE').write_bytes(notice)
    for rank, expected in enumerate(PARTS):
        path = args.output / f'rank{rank}.safetensors'
        with path.open('xb') as dest:
            dest.write(shard(raw, rank))
        checked(path, expected)
        print(path.name, expected)


if __name__ == '__main__':
    main()
