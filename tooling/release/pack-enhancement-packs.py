#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Build the standalone DirectMetal arm64e pack."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'tooling/build/support'))
import guard  # noqa: E402

SHADERS = REPO / 'prebuilt/mac/metallib'
PINS = HERE / 'metallib.sha256'
BUILD = b'/build'
NAME = re.compile(r'[A-Za-z0-9._-]+')
SHA = re.compile(r'[0-9a-f]{64}')
PACK_ABI = {'directmetal': 'a830_user_client'}


class Bad(Exception):
    """The package must not be installed: the message is for the person at the tablet."""


def file_sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def neutral(data):
    """DATA with a build computer's home folder as /build, at the same length: every offset of a Mach-O stays."""
    def place(match):
        return match[0] if match[1].decode() in guard.HOME_OK else BUILD.ljust(len(match[0]), b'/')
    return guard.HOME.sub(place, data)


def metal_bundle(abi):
    return f'NativeAdrenoMetal{abi if abi > 5 else ""}.bundle'


def pack_filename(name, version, archive_format='tar.gz'):
    if name not in PACK_ABI or not isinstance(version, str) or not NAME.fullmatch(version) or not version.strip('.'):
        raise Bad('bad pack name or version')
    if archive_format not in ('tar.gz', 'tar.zst'):
        raise Bad('bad pack archive format')
    return f'{name}-{version}-arm64e.{archive_format}'


def check_pack(manifest, name, running=None):
    """Return the expected archive name. Match the interface the selected pack uses, independent of the OS build."""
    if name not in PACK_ABI or not isinstance(manifest, dict) or manifest.get('name') != name:
        raise Bad(f'expected a {name} manifest')
    if manifest.get('arch') != 'arm64e':
        raise Bad(f'{name}: architecture mismatch, expected arm64e')
    filename = pack_filename(name, manifest.get('version'), manifest.get('archive_format', 'tar.gz'))
    key = PACK_ABI[name]
    requirements = manifest.get('abi_requirements')
    abi = requirements.get(key) if isinstance(requirements, dict) else None
    if type(abi) is not int or abi <= 0:
        raise Bad(f'{name}: missing or invalid ABI requirement {key}')
    if running is not None and running.get(key) != abi:
        raise Bad(f'{name}: kernel ABI mismatch for {key}: needs {abi}, running {running.get(key, "unknown")}')
    bundle = metal_bundle(abi)
    required = {f'{bundle}/Contents/Info.plist', f'{bundle}/Contents/MacOS/NativeAdrenoMetal',
                f'{bundle}/Contents/MacOS/libpiano_a830_direct.dylib', f'{bundle}/Contents/MacOS/libpiano_a830_compiler.dylib'}
    prefixes = (f'{bundle}/Contents/', 'metallib/')
    seen = set()
    try:
        if not SHA.fullmatch(manifest['pack_sha256']) or not isinstance(manifest['files'], list):
            raise Bad(f'{name}: invalid pack SHA-256 or files')
        for row in manifest['files']:
            path = row['path']
            if (not isinstance(path, str) or any(not re.fullmatch(r'[A-Za-z0-9._+@-]+', p) or p in ('.', '..') for p in path.split('/'))
                    or not (path in required or path.startswith(prefixes)) or path.casefold() in seen):
                raise Bad(f'{name}: unsafe or duplicate file path {path!r}')
            if type(row['size']) is not int or row['size'] < 0 or not SHA.fullmatch(row['sha256']):
                raise Bad(f'{name}: invalid size or SHA-256 for {path}')
            seen.add(path.casefold())
    except (KeyError, TypeError) as error:
        raise Bad(f'{name}: malformed pack manifest: {error}') from None
    if missing := required - {row['path'] for row in manifest['files']}:
        raise Bad(f'{name}: missing {sorted(missing)[0]}')
    if not any(p.startswith('metallib/') and p.endswith('.metallib') for p in seen):
        raise Bad('directmetal: missing shaders')
    return filename


def write_archive(items, dest):
    # Match the updater's deterministic member order, modes and ownership without external zstd.
    with dest.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w') as tar:
            for relative, path, mode in items:
                info = tarfile.TarInfo(relative)
                info.uname = info.gname = 'root'
                info.mode = mode
                info.size = path.stat().st_size
                with path.open('rb') as stream:
                    tar.addfile(info, stream)


def tree(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f'expected a directory: {folder}')
    for path in sorted(folder.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'symlink in pack input: {path}')
        if not path.is_dir() and path.name != '.DS_Store':
            yield f'{folder.name}/{path.relative_to(folder).as_posix()}', path


def metal_files(bundle, shaders, pins=PINS):
    yield from tree(bundle)
    # Keep these separate from the signed bundle. A build can replace individual checked-in shaders.
    checked = {name: digest for digest, name in (line.split() for line in pins.read_text().splitlines())}
    files = {name: SHADERS / name for name in checked}
    if shaders:
        if not shaders.is_dir():
            raise ValueError(f'no shader directory {shaders}')
        files.update({p.name: p for p in shaders.glob('*.metallib')})
    for name, path in sorted(files.items()):
        if path.parent == SHADERS and file_sha(path) != checked[name]:
            raise ValueError(f'{name}: prebuilt shader SHA-256 mismatch')
        yield f'metallib/{name}', path


def build(dist, name, version, abi, files):
    archive = pack_filename(name, version)
    manifest = f'{name}.manifest.json'
    gate = guard.Guard()
    items, rows = [], []
    with tempfile.TemporaryDirectory(dir=dist) as tmp:
        work = Path(tmp)
        for relative, source in sorted(files):
            if source.is_symlink() or not source.is_file():
                raise ValueError(f'{relative}: expected a regular build product')
            if source.name.startswith('fastrpc_shell_') or source.name in ('libc++.so.1', 'libc++abi.so.1'):
                raise ValueError(f'{relative}: vendor DSP runtime must stay on the tablet')
            if source.suffix.lower() in ('.gguf', '.safetensors'):
                raise ValueError(f'{relative}: keep model weights outside the tools directory')
            original = source.read_bytes()
            data = neutral(original)
            if issues := gate.member(relative, data):
                raise ValueError('compliance gate failed: ' + ', '.join(issues))
            if data != original and (any(guard.slices(original)) or '/Contents/' in relative):
                raise ValueError(f'{relative}: remove home paths before signing the Mach-O')
            if '/MacOS/' in relative:
                markers = re.findall(rb'piano-a830-uc-abi=(\d+)', data)
                if any(int(marker) != abi for marker in markers):
                    raise ValueError(f'{relative}: A830 ABI mismatch')
            clean = work / str(len(items))
            clean.write_bytes(data)
            executable = source.stat().st_mode & 0o111 or '/MacOS/' in relative
            items.append((relative, clean, 0o755 if executable else 0o644))
            rows.append(dict(path=relative, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
        write_archive(items, work / archive)
        meta = dict(name=name, version=version, arch='arm64e', archive_format='tar.gz',
                    abi_requirements={PACK_ABI[name]: abi},
                    files=rows, pack_sha256=file_sha(work / archive))
        check_pack(meta, name)
        body = (json.dumps(meta, indent=2, sort_keys=True) + '\n').encode()
        if issues := gate.member(manifest, body):
            raise ValueError('compliance gate failed: ' + ', '.join(issues))
        (work / manifest).write_bytes(body)
        for product in (archive, manifest):
            (work / product).replace(dist / product)
            print(product)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dist', type=Path, required=True)
    parser.add_argument('--version', default=(REPO / 'VERSION').read_text().strip())
    parser.add_argument('--metal', required=True, type=Path, help='signed NativeAdrenoMetal*.bundle')
    parser.add_argument('--shaders', type=Path, help='built .metallib overrides')
    args = parser.parse_args()
    args.dist.mkdir(parents=True, exist_ok=True)
    plugin = runpy.run_path(str(REPO / 'tooling/k27/plugin-name.py'))
    abi, selector, _, _ = plugin['definition'](REPO / 'package/PianoA830/adreno830/NativeAdrenoABI.h')
    if args.metal.name != selector + '.bundle':
        parser.error(f'A830 ABI {abi} needs {selector}.bundle')
    build(args.dist, 'directmetal', args.version, abi, metal_files(args.metal, args.shaders))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, Bad, tarfile.TarError, subprocess.CalledProcessError) as error:
        sys.exit(f'pack-enhancement-packs.py: {error}')
