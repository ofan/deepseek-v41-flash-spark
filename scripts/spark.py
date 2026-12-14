#!/usr/bin/env python3
"""Pull or launch the pinned public image on one prepared, idle Spark."""
import argparse
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys

BASE = Path('/srv/pico')
LOCK = json.loads((Path(__file__).resolve().parents[1] / 'sources.lock.json').read_text())
IMAGE = f"{LOCK['target_image']}@{LOCK['candidate_manifest_digest']}"
FLEET = '/etc/pico/fleet.conf'


def docker(*args, timeout=None):
    return subprocess.run(['docker', *args], check=True, text=True, stdout=subprocess.PIPE,
                          timeout=timeout).stdout.strip()


def local_rank():
    fields = {}
    for line in (BASE / 'fleet.conf').read_text().splitlines():
        line = line.partition('#')[0].strip()
        if not line:
            continue
        key, _, value = line.partition('=')
        if not key or key in fields or not value or 'REPLACE_' in value:
            raise SystemExit('STOP: incomplete or duplicate field in fleet.conf')
        fields[key] = value
    hosts = [fields.get(f'RANK{n}_HOSTNAME') for n in range(4)]
    host = socket.gethostname()
    if not all(hosts) or len(set(hosts)) != 4 or host not in hosts:
        raise SystemExit('STOP: need four distinct hostnames including this Spark in fleet.conf')
    return str(hosts.index(host))


def check_install(rank):
    names = docker('ps', '-a', '--format', '{{.Names}}').splitlines()
    if {'pico', 'pico-ring-check'}.intersection(names):
        raise SystemExit('STOP: inspect the existing pico or pico-ring-check container first')
    model, spill = BASE / 'model', BASE / 'spill'
    required = {f'rank{rank}.dsw', f'engram-l1-r{rank}of4.bin', f'engram-l14-r{rank}of4.bin',
                'engram_hashmap.bin', 'tokenizer.json', 'config.json'}
    listed = set()
    for line in (model / 'SHA256SUMS').read_text().splitlines():
        _, _, name = line.partition('  ')
        if not name or Path(name).name != name or name in listed:
            raise SystemExit('STOP: invalid or duplicate filename in SHA256SUMS')
        listed.add(name)
    for name in required:
        if name not in listed or not (model / name).is_file() or not (model / name).stat().st_size:
            raise SystemExit(f'STOP: missing {name} or its checksum; complete setup step 5')
    if not (BASE / 'tools/ring_test').is_file():
        raise SystemExit('STOP: missing ring_test; complete setup step 5')
    if model.stat().st_dev != spill.stat().st_dev or any(spill.iterdir()):
        raise SystemExit('STOP: first install only; see setup step 6 for separate disks or saved sessions')
    if shutil.disk_usage(spill).free < 192 * 2**30:
        raise SystemExit('STOP: need at least 192 GiB free for saved sessions and the disk guard')


def pull(rank):
    subprocess.run(['sha256sum', '--check', '--strict', 'SHA256SUMS'], cwd=BASE / 'model', check=True)
    subprocess.run(['docker', 'pull', '--platform', 'linux/arm64', IMAGE], check=True)
    if docker('image', 'inspect', IMAGE, '--format', '{{.Architecture}}') != 'arm64':
        raise SystemExit('STOP: expected an ARM64 image')
    gpu = docker('run', '--rm', '--pull=never', '--gpus', 'all', '--entrypoint', 'nvidia-smi',
                 IMAGE, '--query-gpu=name', '--format=csv,noheader')
    if gpu != 'NVIDIA GB10':
        raise SystemExit('STOP: expected one NVIDIA GB10 inside the container')
    check_install(rank)  # Recheck free space after the image has been unpacked.
    (BASE / 'image.ref').write_text(IMAGE + '\n')
    (BASE / 'rank').write_text(rank + '\n')
    print(f'Rank {rank}: pull verified. Wait for all four Sparks before running.')


def run(rank, steering):
    if (BASE / 'image.ref').read_text().strip() != IMAGE or (BASE / 'rank').read_text().strip() != rank:
        raise SystemExit('STOP: image or rank changed; repeat the pull step')
    common = ['--pull=never', '--network', 'host', '--gpus', 'all', '--device', '/dev/infiniband',
              '--ulimit', 'memlock=-1:-1', '--cap-add', 'IPC_LOCK',
              '--mount', f'type=bind,src={BASE}/fleet.conf,dst={FLEET},readonly']
    print(f'Rank {rank}: checking the ring. Start this command on all four Sparks within 120 seconds.')
    result = docker('run', '--rm', '--name', 'pico-ring-check', *common,
                    '--mount', f'type=bind,src={BASE}/tools/ring_test,dst=/opt/check/ring_test,readonly',
                    '--entrypoint', '/opt/check/ring_test', IMAGE, '--fleet', FLEET, '--rank', rank,
                    'correct', timeout=300)
    print(result)
    if not any(line.startswith(f'rank {rank}: passed;') for line in result.splitlines()):
        raise SystemExit('STOP: missing ring pass for this rank')
    if input(f'All four ranks passed? Type run to launch with steering={steering}: ') != 'run':
        raise SystemExit('Stopped before launch.')
    if local_rank() != rank:
        raise SystemExit('STOP: rank changed during ring check')
    container = docker('run', '-d', '--name', 'pico', *common,
                       '--mount', f'type=bind,src={BASE}/model,dst=/opt/package/model,readonly',
                       '--mount', f'type=bind,src={BASE}/spill,dst=/var/lib/pico',
                       '--tmpfs', '/run/pico:rw,nosuid,nodev,size=64m',
                       IMAGE, '--rank', rank, '--fleet', FLEET, '--steering', steering)
    print(f'Rank {rank}: started {container[:12]}. Check docker logs pico and test the API on rank 0.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('pull', help='verify local weights, pull the locked image and check GPU access')
    launch = commands.add_parser('run', help='test the ring, then confirm launch on each Spark')
    launch.add_argument('--steering', choices=('glp39', 'off'), default=LOCK['public_steering_default'])
    args = parser.parse_args()
    rank = local_rank()
    check_install(rank)
    if args.action == 'pull':
        pull(rank)
    else:
        run(rank, args.steering)


if __name__ == '__main__':
    try:
        main()
    except subprocess.TimeoutExpired:
        sys.exit('STOP: ring check timed out; inspect pico-ring-check on every node (setup step 7)')
    except (OSError, subprocess.CalledProcessError, EOFError) as error:
        sys.exit(f'STOP: {error}')
