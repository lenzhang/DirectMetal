#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Source tree digest and input checks used by the Metal bridge and plugin linker.

Extracted from the k27 input and build helpers. Retain their command and
module interfaces so archived bridge recipes can use the same tree pins.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

SHA256 = re.compile(r'[0-9a-f]{64}')
inputs = sys.modules[__name__]


def sha256(path):
    if not path.is_file():
        raise ValueError(f'missing regular file: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def check_file(path, expected, size=None):
    if not isinstance(expected, str) or not SHA256.fullmatch(expected):
        raise ValueError(f'{path}: expected a lowercase SHA-256 digest')
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f'{path}: SHA-256 {actual} differs from the pin {expected}')
    if size is not None and path.stat().st_size != size:
        raise ValueError(f'{path}: size differs from the pinned {size} bytes')
    return actual


def read_json(path):
    return json.loads(path.read_bytes())


def relative_path(value):
    path = Path(value)
    if not path.parts or path.is_absolute() or '..' in path.parts or value != path.as_posix():
        raise ValueError(f'expected a normalized build-root-relative path: {value}')
    return path


def snapshot(root, paths, *, recipes=False):
    entries = {}

    def visit(path):
        key = path.relative_to(root).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            if not path.resolve().is_relative_to(root):
                raise ValueError(f'{path}: symlink escapes the build root')
            entries[key] = {'target': os.readlink(path)}
        elif stat.S_ISDIR(mode):
            if not recipes:
                entries[key] = {'directory': True}
            for child in sorted(path.iterdir()):
                if child.name != '.git':
                    visit(child)
        elif stat.S_ISREG(mode):
            if not recipes or path.suffix == '.json':
                entries[key] = {'sha256': sha256(path), 'executable': bool(mode & 0o111)}
        else:
            raise ValueError(f'{path}: unsupported file type')

    for item in paths:
        path = root / relative_path(item)
        if path.parent.resolve() != path.parent or '.git' in path.relative_to(root).parts:
            raise ValueError(f'{path}: use product paths with real parent directories and exclude Git metadata')
        visit(path)
    if not any('sha256' in entry for entry in entries.values()):
        raise ValueError(f'no regular files in product paths: {paths}')
    return entries


def tree_digest(path, products=None):
    if products is None:
        products = [p.name for p in sorted(path.iterdir()) if p.name != '.git']
    entries = inputs.snapshot(path, products)
    for name, entry in entries.items():
        if 'target' in entry:
            resolved = (path / name).resolve().relative_to(path).as_posix()
            if resolved not in entries:
                raise ValueError(f'{path / name}: symlink target is outside the verified header tree')
            entry['resolved'] = resolved
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hash-tree', type=Path, required=True)
    print(tree_digest(parser.parse_args().hash_tree.resolve()))
