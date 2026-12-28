#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Check the standalone source export without a macOS SDK or Mesa checkout."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CODE = set('.c .cc .cpp .cxx .h .hh .hpp .hxx .m .mm .inc .inl .rs .swift .S .metal .ll '
           '.vert .frag .comp .py .sh .patch .tbd .orig .build .toml .yml'.split())
SPDX = re.compile(rb'SPDX-License-Identifier:\s*([A-Za-z0-9.-]+)')
INCLUDE = re.compile(rb'^\s*#\s*(?:include|import)\s*["<]((?:\.\.?/|package/|scanout/)[^">]+)[">]', re.M)
UUID = re.compile(rb'(?i)\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b')
EMAIL = re.compile(rb'[\w+.-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+')
# The short email-like byte sequences in these two GIFs occur inside LZW
# image data. Any change to either file restores the full byte scan.
REVIEWED_GIFS = {
    '6a562732e18b81c734590b08bc60819b42815b71c2bf5e2a7d07f0c9b83097aa',  # r5u6-g2-mission-control.gif
    '90cf4ff4b4824d8891f606859be92b8354ddcb93793c0b67588378f3d5dd21b3',  # r5u6-g4-stk-race.gif
}
SCANOUT_ROOT = Path('tooling/metal/nam-ssbo-range/source/build/c179-frontend-inputs/piano/tooling/metal/turnip-a830')


def coverage(path, data, files):
    if match := SPDX.search(data[:4096]):
        identifier = match[1].decode()
        if identifier == 'GPL-2.0-or-later' or Path('LICENSES', identifier + '.txt') in files:
            return 'SPDX'
        return 'missing'
    # Keep historical snapshots and their patch hashes intact.
    for directory in path.parents:
        if directory == Path('.'):
            break
        for name in ('LICENSE', 'MIT-LICENSE', 'UPSTREAM'):
            notice = directory / name
            if notice in files and re.search(rb'(?i)licen[cs]e', (ROOT / notice).read_bytes()):
                return 'component'
    return 'missing'


def main():
    names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    files = {Path(name) for name in names if name}
    errors = []
    licences = Counter()
    includes = 0
    if b'GPL-2.0-or-later' not in (ROOT / 'LICENSE').read_bytes():
        errors.append('project licence')
    notice = (ROOT / 'NOTICE').read_text()
    pins = {Path('prebuilt/mac/metallib') / name: digest for digest, name in
            (row.split() for row in (ROOT / 'tooling/release/metallib.sha256').read_text().splitlines())}
    if not pins or {p for p in files if p.is_relative_to('prebuilt')} != set(pins) | {Path('prebuilt/mac/README.md')}:
        errors.append('unexpected prebuilt inventory')
    for path in sorted(files):
        data = (ROOT / path).read_bytes()
        if path.name == 'UPSTREAM' and str(path.parent) not in notice:
            errors.append(f'missing component in NOTICE: {path}')
        if path.suffix in CODE:
            kind = coverage(path, data, files)
            licences[kind] += 1
            if kind == 'missing':
                errors.append(f'check licence coverage: {path}')
        media = path.parent == Path('docs/media') and path.suffix in ('.jpg', '.gif')
        reviewed = media and hashlib.sha256(data).hexdigest() in REVIEWED_GIFS
        if (EMAIL.search(data) and not reviewed) or UUID.search(data):
            errors.append(f'contact or identifier in {path}')
        if path in pins:
            if not data.startswith(b'MTLB') or hashlib.sha256(data).hexdigest() != pins[path]:
                errors.append(f'shader digest or format: {path}')
        elif b'\0' in data:
            sums = path.with_name('SHA256SUMS')
            record = f'{hashlib.sha256(data).hexdigest()}  {path.name}'
            # The same checksum rule covers the scrubbed captures and AIR fixtures.
            if ((path.suffix != '.air' and not media) or sums not in files or
                    record not in (ROOT / sums).read_text().splitlines()):
                errors.append(f'unverified binary: {path}')
        if path.name in ('c178.json', 'c179.json', 'bridge-manifest.json'):
            for patch in json.loads(data)['patches']:
                target = path.parent / patch['path']
                if target not in files or hashlib.sha256((ROOT / target).read_bytes()).hexdigest() != patch['sha256']:
                    errors.append(f'bridge patch digest: {target}')
        for match in INCLUDE.finditer(data):
            name = match[1].decode()
            if name.startswith('package/'):
                base = Path('.')
            elif name.startswith('scanout/'):
                base = SCANOUT_ROOT
            elif path.suffix == '.py' and name == '../abi/NativeAdrenoABI.h':
                # C++ test fragment compiled with the A830 include directory.
                base = Path('package/PianoA830/adreno830')
            else:
                base = path.parent
            target = (ROOT / base / name).resolve()
            if not target.is_relative_to(ROOT) or target.relative_to(ROOT) not in files:
                errors.append(f'unresolved relative include: {path}')
            includes += 1
    print(f'{len(files)} files, {licences.total()} sources {dict(licences)}, '
          f'{includes} relative includes, {len(pins)} shaders, {len(errors)} errors')
    if errors:
        raise SystemExit('\n'.join(errors))


if __name__ == '__main__':
    main()
