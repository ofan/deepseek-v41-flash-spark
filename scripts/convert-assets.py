#!/usr/bin/env python3
"""Plan by default. Convert a pre-obtained pinned checkpoint; never download one."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT/'scripts'))
from source_tree import verify_source

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def verify_1214(ck, pin):
    for name, expected in pin['metadata_sha256'].items():
        if sha(ck / name) != expected:
            raise ValueError('Wrong Flash 1214 metadata: ' + name)
    # Hash the 48 publisher SHA-256 hex strings in shard order, with no separators.
    hashes = ''.join(sha(ck / f'model-{i:05d}-of-00048.safetensors') for i in range(1, 49))
    if hashlib.sha256(hashes.encode('ascii')).hexdigest() != pin['shard_hashes_sha256']:
        raise ValueError('Flash 1214 checkpoint shard mismatch')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--checkpoint-revision', required=True)
    p.add_argument('--source', type=Path, default=ROOT / 'work/source/engine')
    p.add_argument('--build', type=Path, default=ROOT / 'work/compiled/engine')
    p.add_argument('--output', type=Path, default=ROOT / 'bundle/model')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--reuse', action='store_true',help='Verify existing receipted text assets without rewriting ranks/Engram')
    a = p.parse_args()
    lock = json.loads((ROOT / 'sources.lock.json').read_text())
    current = a.checkpoint_revision == lock['flash_1214']['model_revision']
    if current:
        lock.update(lock['flash_1214'])
    if a.checkpoint_revision != lock['model_revision']:
        p.error('Checkpoint revision is not pinned')
    ck, build, out = a.checkpoint.resolve(), a.build.resolve(), a.output.resolve()
    commands = []
    for rank in range(4):
        commands += [
            [str(build/'weights/dsw_convert'), '--ckpt', str(ck), '--rank', str(rank), '--out', str(out/f'rank{rank}.dsw')],
            [str(build/'weights/dsw_verify'), '--ckpt', str(ck), '--file', str(out/f'rank{rank}.dsw'), '--threads', '4'],
            [str(build/'engram/engram_pack'), str(ck), str(out), str(rank)],
        ]
    commands += [['python3', str(a.source.resolve()/lock['source_directory']/'engine/engram/py/make_hashmap_stdlib.py'), str(ck), str(out/'engram_hashmap.bin')]]
    if current:
        commands.append([sys.executable, str(ROOT/'scripts/prepare-vision.py'), '--checkpoint', str(ck),
                         '--checkpoint-revision', a.checkpoint_revision, '--source', str(a.source.resolve()),
                         '--output', str(out), '--execute'])
    if a.reuse:
        commands=[c for c in commands if Path(c[0]).name=='dsw_verify']
    if not a.execute:
        print(json.dumps({'mode':'plan-only', 'commands':commands}, indent=2))
        return
    head = verify_source(a.source)
    if head != lock['engine_commit']:p.error('Wrong pinned converter source')
    prior=None
    if a.reuse:
        if not (out/'asset-hashes.json').is_file():p.error('Reuse requires the original authentic conversion receipt')
        prior=json.loads((out/'asset-hashes.json').read_text())
        if (prior.get('model'),prior.get('revision'))!=(lock['model_repository'],lock['model_revision']):p.error('Wrong reused checkpoint provenance')
        if current and prior.get('sha256', {}).get('vision.safetensors') != lock['vision_pack_sha256']:
            p.error('Reuse requires the matching Flash 1214 vision pack')
        if prior.get('all_conversion_commands_exit_zero') is not True:p.error('Original conversion was incomplete')
        for name,expected in prior.get('sha256',{}).items():
            if Path(name).name!=name:p.error('Unsafe original asset name')
            if sha(out/name)!=expected:p.error('Reused asset no longer matches its original receipt')
    elif out.exists():
        p.error('Refusing to overwrite an existing output directory')
    if current:
        verify_1214(ck, lock)
    for f in ('config.json', 'tokenizer.json'):
        if not (ck/f).is_file():
            p.error('Required checkpoint metadata is absent')
    if not a.reuse:out.mkdir(parents=True)
    logs = ROOT / 'work/conversion-logs'
    logs.mkdir(parents=True, exist_ok=True)
    for i, command in enumerate(commands):
        with (logs/f'{"reuse" if a.reuse else "convert"}-step-{i:02d}.log').open('wb') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    for name in (() if a.reuse else ('config.json','tokenizer.json','tokenizer_config.json','generation_config.json','special_tokens_map.json')):
        if (ck/name).is_file():
            shutil.copyfile(ck/name, out/name)
    hashes = {f.name: sha(f) for f in sorted(out.iterdir()) if f.is_file() and f.name!='asset-hashes.json'}
    receipt = {'model':lock['model_repository'], 'revision':lock['model_revision'], 'engine_commit':head,
               'all_conversion_commands_exit_zero':True, 'all_verification_commands_exit_zero':True,
               'verification_engine_commit':head, 'sha256':hashes}
    if prior:
        receipt.update(engine_commit=prior['engine_commit'],
                       conversion_engine_commit=prior.get('conversion_engine_commit',prior['engine_commit']),
                       prior_receipt_sha256=sha(out/'asset-hashes.json'))
    (out/'asset-hashes.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print('All four ranks verified; '+('reused text/Engram bytes unchanged.' if a.reuse else 'conversion and Engram materialization complete.')+' See work/conversion-logs.')

if __name__ == '__main__':
    main()
