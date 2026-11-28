#!/usr/bin/env python3
"""Python-side tests for the `python` feature (src/python.rs).

Builds the crate as a Python extension for the interpreter running this script
(`cargo rustc --lib --crate-type cdylib --features python`, PYO3_PYTHON = this
interpreter), imports it as `libasp`, checks that every name the module registers is
exported, checks the 2D DCT against the orthonormal DCT-II written out below
(not computed by the crate), the inverse, the mask run-length round trip and
the packet round trip. Needs numpy.

The extension is built in the debug profile on purpose: debug assertions make
pyo3 abort on a misaligned pyclass (contents aligned above CPython's 16 bytes),
which a release build would run as silent undefined behaviour (src/python.rs
also asserts the alignment of every pyclass at compile time).

Usage: python3 scripts/test_python_bindings.py
Exit 1 when the build fails, when a test fails or when no test ran.
"""

from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULE = None  # set by load_module()


def build_extension() -> pathlib.Path:
    env = dict(os.environ)
    env["PYO3_PYTHON"] = sys.executable
    target_dir = pathlib.Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))
    cmd = ["cargo", "rustc", "--lib", "--crate-type", "cdylib", "--features", "python"]
    profile = "debug"
    if sys.platform == "darwin":
        # the interpreter provides the Python symbols at import time; maturin passes the same
        # two arguments (a dependency's build script cannot add link arguments to this cdylib)
        cmd += ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
    print("+", " ".join(cmd), f"(PYO3_PYTHON={sys.executable})", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    out = target_dir / profile
    for name in ("liblibasp.so", "liblibasp.dylib", "libasp.dll"):
        if (out / name).is_file():
            return out / name
    raise SystemExit(f"no extension library found in {out}")


def load_module(lib: pathlib.Path, workdir: pathlib.Path):
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    dest = workdir / f"libasp{suffix}"
    shutil.copyfile(lib, dest)
    spec = importlib.util.spec_from_file_location("libasp", dest)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {dest}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import math

import numpy as np

EXPORTED = [
    "estimate_motion", "estimate_motion_numpy", "MotionEstimator", "extract_colors", "extract_colors_with_weights",
    "dct_2d", "idct_2d", "encode_sparse_dct", "decode_sparse_dct", "DctTransform", "detect_roi",
    "create_i_packet", "create_d_packet", "create_d_packet_numpy", "parse_packet",
    "rle_encode_mask_numpy", "rle_decode_mask_numpy", "estimate_hybrid_savings",
    "HybridTransmitter", "HybridReceiver", "version",
]


def dct2_reference(block: list[float], n: int) -> list[float]:
    """Orthonormal 2D DCT-II: X[v][u] = (2/n) c(u) c(v) sum_y sum_x x[y][x] cos((2x+1)u pi/2n) cos((2y+1)v pi/2n)."""
    out = []
    for v in range(n):
        for u in range(n):
            cu = 1 / math.sqrt(2) if u == 0 else 1.0
            cv = 1 / math.sqrt(2) if v == 0 else 1.0
            s = 0.0
            for y in range(n):
                for x in range(n):
                    s += block[y * n + x] * math.cos((2 * x + 1) * u * math.pi / (2 * n)) * math.cos(
                        (2 * y + 1) * v * math.pi / (2 * n)
                    )
            out.append(2 / n * cu * cv * s)
    return out


BLOCK = [float((x * 7 + y * 3) % 11 - 5) for y in range(8) for x in range(8)]


class ExportTests(unittest.TestCase):
    def test_every_registered_name_is_exported(self):
        self.assertEqual([n for n in EXPORTED if not hasattr(MODULE, n)], [])

    def test_version_is_the_package_version(self):
        text = (ROOT / "Cargo.toml").read_text()
        pkg = text[text.index("[package]"):]
        want = pkg.split('version = "', 1)[1].split('"', 1)[0]
        self.assertEqual(MODULE.version(), want)


class DctTests(unittest.TestCase):
    def test_forward_matches_the_orthonormal_dct2(self):
        for n in (4, 8):
            block = BLOCK[: n * n] if n == 8 else [float(i % 5 - 2) for i in range(16)]
            got = MODULE.dct_2d(block, n).tolist()
            for g, r in zip(got, dct2_reference(block, n)):
                self.assertAlmostEqual(g, r, delta=1e-9)

    def test_constant_block_has_only_a_dc_term(self):
        got = MODULE.dct_2d([3.0] * 64, 8).tolist()
        self.assertAlmostEqual(got[0], 3.0 * 8, delta=1e-9)
        self.assertTrue(all(abs(v) < 1e-9 for v in got[1:]))

    def test_inverse_round_trip(self):
        back = MODULE.idct_2d(MODULE.dct_2d(BLOCK, 8).tolist(), 8).tolist()
        for b, x in zip(back, BLOCK):
            self.assertAlmostEqual(b, x, delta=1e-9)

    def test_wrong_length_raises(self):
        with self.assertRaises(ValueError):
            MODULE.dct_2d([0.0] * 63, 8)
        with self.assertRaises(ValueError):
            MODULE.idct_2d([0.0] * 10, 8)


class MaskTests(unittest.TestCase):
    def test_rle_round_trip(self):
        h, w = 5, 7
        mask = np.array([[(x + y) % 3 == 0 for x in range(w)] for y in range(h)], dtype=np.uint8)
        rle = MODULE.rle_encode_mask_numpy(mask, w, h)
        back = MODULE.rle_decode_mask_numpy(bytes(rle), w, h)
        self.assertEqual(back.shape, (h, w))
        self.assertEqual(back.tolist(), mask.tolist())


class PacketTests(unittest.TestCase):
    def test_i_packet_parses_back(self):
        pkt = MODULE.create_i_packet(42, 640, 480, 30.0)
        kind, seq, _size = MODULE.parse_packet(bytes(pkt))
        self.assertEqual((kind, seq), ("I", 42))

    def test_garbage_is_refused(self):
        with self.assertRaises(ValueError):
            MODULE.parse_packet(b"\x00\x01\x02")


def main() -> int:
    global MODULE
    print(f"python {sys.version.split()[0]} ({sys.executable})", flush=True)
    lib = build_extension()
    with tempfile.TemporaryDirectory() as tmp:
        MODULE = load_module(lib, pathlib.Path(tmp))
        suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun == 0:
        print("no test ran", file=sys.stderr)
        return 1
    print(f"python bindings: {result.testsRun} tests, {len(result.failures)} failures, {len(result.errors)} errors")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
