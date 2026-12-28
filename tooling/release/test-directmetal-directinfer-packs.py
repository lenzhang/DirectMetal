#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Exercise the real release commands with synthetic programs and the in-tree shaders."""
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
PACK = HERE / 'pack-enhancement-packs.py'
REPO = HERE.parents[1]
BUNDLE = 'NativeAdrenoMetal6.bundle'
sys.path.insert(0, str(REPO / 'tooling/build/support'))
import guard  # noqa: E402


def signed(identifier, platform):
    """A program whose ad hoc signature says IDENTIFIER, and PLATFORM: Apple's own have one."""
    directory = bytearray(44) + identifier + b'\0'
    struct.pack_into('>II', directory, 0, guard.CS_DIRECTORY, len(directory))
    struct.pack_into('>I', directory, 20, 44)
    directory[38] = platform
    blob = struct.pack('>5I', 0xfade0cc0, 20 + len(directory), 1, 0, 20) + directory
    return struct.pack('<8I', 0xfeedfacf, 0x0100000c, 0, 2, 1, 16, 0, 0) + struct.pack('<4I', 0x1d, 16, 48, len(blob)) + blob


def products(root):
    metal = root / BUNDLE
    for name in ('NativeAdrenoMetal', 'libpiano_a830_direct.dylib', 'libpiano_a830_compiler.dylib'):
        path = metal / 'Contents/MacOS' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'piano-a830-uc-abi=6\0' + name.encode())
    (metal / 'Contents/Info.plist').write_bytes(b'<plist/>')
    return metal


class Packs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dist = self.root / 'dist'
        self.metal = products(self.root / 'inputs')

    def pack(self, *args, error=None, env=None):
        result = subprocess.run([sys.executable, '-B', PACK, '--dist', self.dist, '--version', '2.1', *args],
                                capture_output=True, text=True, env=env)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse(list(self.dist.glob('*')))
        else:
            self.assertEqual(result.returncode, 0, result.stderr)

    def members(self, name, abi):
        meta = json.loads((self.dist / f'{name}.manifest.json').read_text())
        self.assertEqual((meta['name'], meta['version'], meta['arch'], meta['abi_requirements']), (name, '2.1', 'arm64e', abi))
        archive = self.dist / f'{name}-2.1-arm64e.tar.zst'
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), meta['pack_sha256'])
        data = subprocess.check_output(['zstd', '-dc', archive])
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            files = {entry.name: tar.extractfile(entry).read() for entry in tar}
        self.assertEqual(meta['files'], [dict(path=p, size=len(b), sha256=hashlib.sha256(b).hexdigest()) for p, b in sorted(files.items())])
        return files

    def test_independent_reproducible_products(self):
        self.pack('--metal', self.metal)
        self.assertEqual(len(list(self.dist.iterdir())), 2)
        metal = self.members('directmetal', {'a830_user_client': 6})
        self.assertEqual({p: b for p, b in metal.items() if p.startswith('metallib/')},
                         {f'metallib/{p.name}': p.read_bytes() for p in (REPO / 'prebuilt/mac/metallib').glob('*.metallib')})
        self.assertIn(f'{BUNDLE}/Contents/MacOS/libpiano_a830_compiler.dylib', metal)
        before = {p: p.read_bytes() for p in self.dist.iterdir()}
        for path in (self.root / 'inputs').rglob('*'):
            os.utime(path, (1, 1))
        self.pack('--metal', self.metal)
        self.assertEqual(before, {p: p.read_bytes() for p in self.dist.iterdir()})

    def test_guard(self):
        for data, failure in ((signed(b'com.apple.tool', 1), 'platform binary'),
                              (b'/boot_images/boot/QcomPkg/Drivers', 'UEFI drivers'),
                              (b'mail test' + b'@' + b'mail.example.dev', 'e-mail address')):
            with self.subTest(failure):
                (self.metal / 'Contents/MacOS/NativeAdrenoMetal').write_bytes(data)
                self.pack('--metal', self.metal, error=failure)

    def test_incomplete_or_wrong_plugin(self):
        compiler = self.metal / 'Contents/MacOS/libpiano_a830_compiler.dylib'
        compiler.write_bytes(b'piano-a830-uc-abi=7')
        self.pack('--metal', self.metal, error='ABI mismatch')
        compiler.unlink()
        self.pack('--metal', self.metal, error=compiler.name)

    def test_missing_zstd(self):
        self.pack('--metal', self.metal, env={**os.environ, 'PATH': ''}, error='zstd is required')

    def test_build_overrides_one_shader(self):
        built = self.root / 'shaders'
        built.mkdir()
        (built / 'vector_add.metallib').write_bytes(b'latest')
        self.pack('--metal', self.metal, '--shaders', built)
        metal = self.members('directmetal', {'a830_user_client': 6})
        self.assertEqual(metal['metallib/vector_add.metallib'], b'latest')
        self.assertIn('metallib/gpu_bvh.metallib', metal)

    def test_refuse_symlink_and_vendor_runtime(self):
        stray = self.metal / 'Contents/fastrpc_shell_unsigned_3'
        stray.write_bytes(b'vendor')
        self.pack('--metal', self.metal, error='vendor DSP runtime')
        stray.unlink()
        stray.symlink_to('Info.plist')
        self.pack('--metal', self.metal, error='symlink')

    def test_release_version_and_name(self):
        subprocess.run([sys.executable, '-B', PACK, '--dist', self.dist, '--metal', self.metal], check=True)
        version = (REPO / 'VERSION').read_text().strip()
        self.assertEqual({p.name for p in self.dist.iterdir()},
                         {f'directmetal-{version}-arm64e.tar.zst', 'directmetal.manifest.json'})

    def test_signed_files_are_never_rewritten(self):
        (self.metal / 'Contents/Info.plist').write_bytes(b'/home/' + b'packbuilder/input')
        self.pack('--metal', self.metal, error='remove home paths before signing')

    def test_shader_pin_failure(self):
        module = runpy.run_path(str(PACK))
        pins = self.root / 'pins'
        pins.write_text('0' * 64 + '  gpu_bvh.metallib\n')
        with self.assertRaisesRegex(ValueError, 'shader SHA-256 mismatch'):
            list(module['metal_files'](self.metal, None, pins))


if __name__ == '__main__':
    unittest.main()
