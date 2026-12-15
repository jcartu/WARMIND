#!/usr/bin/env python3
"""Convert a local `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` checkout to WARMIND-1214 in place.

Only the 132 public tensors that `jcartu/WARMIND-1214` changes (`layers.4..36.{attn.wo_b,
ffn.shared_experts.w2}.{weight,scale}`, 1,775,136,000 bytes) are fetched with HTTP Range requests.
Each one is repacked exactly like oMLX v0.8.5 (`omlx/patches/deepseek_v41/convert.py`,
`repack_weight`):

  * F8_E4M3 weight [rows, cols]  -> MLX U32 [rows, cols / 4] (same little-endian bytes)
  * F8_E8M0 scale  [rows/32, c]  -> MLX U8  [rows, c] (`repeat_interleave(32, axis=0)`)

The tensors keep their byte sizes, so every safetensors header (including
`__metadata__: {"format": "mlx"}`) stays untouched. Each of the 33 affected shards is cloned
(APFS `clonefile`, Linux `FICLONE`, or a plain copy), patched, fsynced, verified against the
pinned SHA256SUMS file next to this script, and only then renamed over the original. A failed
check leaves the original shard untouched.

`--target stock` runs the same path against unmodified `deepseek-ai/DeepSeek-V4.1-Flash-1214`
and restores the published mlx-community bytes. `--verify-only` just hashes the 33 shards.

Python 3.9+ standard library only (macOS `/usr/bin/python3` works). Set `HF_TOKEN` to raise
Hugging Face rate limits and `HF_ENDPOINT` to use a mirror.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import errno
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SOURCES = {
    "warmind": ("jcartu/WARMIND-1214", "f81568021b2cd6e576e8c0ae3995c8958df59f08"),
    "stock": ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "8108c1f477ea07125394e8be834696f6f9b13cfe"),
}
# Both sources share this 48-shard index; its digest is listed in jcartu/WARMIND-1214 SHA256SUMS.
INDEX_SOURCE = SOURCES["warmind"]
CHECKSUM_DIR = Path(__file__).resolve().parent / "checksums"
CHECKSUM_FILES = {
    "warmind": CHECKSUM_DIR / "WARMIND-1214-MLX-oQ4e-ngram-mtp.SHA256SUMS",
    "stock": CHECKSUM_DIR / "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp.SHA256SUMS",
}
EDITED_KEY = re.compile(r"^layers\.(\d+)\.(attn\.wo_b|ffn\.shared_experts\.w2)\.(weight|scale)$")
EDITED_LAYERS = range(4, 37)
EXPECTED_TENSORS = 132
EXPECTED_SHARDS = 33
SCALE_BLOCK_ROWS = 32
MLX_METADATA = {"format": "mlx"}
HASH_CHUNK = 16 << 20
FETCH_ATTEMPTS = 4
USER_AGENT = "warmind-convert-mlx-1214/1"


class ConversionError(RuntimeError):
    pass


def log(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------------------
# HTTP Range access to Hugging Face
# ---------------------------------------------------------------------------


class _StripAuthOnHostChange(urllib.request.HTTPRedirectHandler):
    """Drop the bearer token when Hugging Face redirects to its storage CDN."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


class Hub:
    def __init__(self, endpoint: str, token: str | None) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.token = token
        self.opener = urllib.request.build_opener(_StripAuthOnHostChange())

    def url(self, repo: str, revision: str, filename: str) -> str:
        return f"{self.endpoint}/{repo}/resolve/{revision}/{filename}"

    def _get(self, url: str, byte_range: tuple[int, int] | None) -> bytes:
        headers = {"User-Agent": USER_AGENT}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if byte_range is not None:
            headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1] - 1}"
        last_error: Exception | None = None
        for attempt in range(FETCH_ATTEMPTS):
            try:
                with self.opener.open(urllib.request.Request(url, headers=headers), timeout=120) as resp:
                    if byte_range is not None and resp.status != 206:
                        raise ConversionError(f"{url}: server ignored the Range request (HTTP {resp.status})")
                    data = resp.read()
                if byte_range is not None and len(data) != byte_range[1] - byte_range[0]:
                    raise OSError(f"short read {len(data)} of {byte_range[1] - byte_range[0]} bytes")
                return data
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 404):
                    raise ConversionError(f"{url}: HTTP {exc.code}") from exc
                last_error = exc
            except (OSError, urllib.error.URLError) as exc:
                last_error = exc
            time.sleep(2 ** attempt)
        raise ConversionError(f"{url}: {last_error}")

    def file(self, repo: str, revision: str, filename: str) -> bytes:
        return self._get(self.url(repo, revision, filename), None)

    def range(self, repo: str, revision: str, filename: str, start: int, end: int) -> bytes:
        return self._get(self.url(repo, revision, filename), (start, end))

    def safetensors_header(self, repo: str, revision: str, filename: str) -> tuple[int, dict]:
        (length,) = struct.unpack("<Q", self.range(repo, revision, filename, 0, 8))
        return 8 + length, json.loads(self.range(repo, revision, filename, 8, 8 + length))


# ---------------------------------------------------------------------------
# Local safetensors helpers
# ---------------------------------------------------------------------------


def read_local_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        return 8 + length, json.loads(f.read(length))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    buf = bytearray(HASH_CHUNK)
    view = memoryview(buf)
    with open(path, "rb", buffering=0) as f:
        while True:
            n = f.readinto(buf)
            if not n:
                return digest.hexdigest()
            digest.update(view[:n])


def parse_sha256sums(text: str) -> dict[str, str]:
    sums = {}
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.lstrip("*").strip()] = digest.lower()
    return sums


def mlx_key(source_key: str) -> str:
    if source_key.endswith(".scale"):
        source_key = source_key[: -len(".scale")] + ".scales"
    return "language_model." + source_key


def repeat_interleave_rows(raw: bytes, rows: int, cols: int, repeats: int) -> bytes:
    """`numpy.repeat(x.reshape(rows, cols), repeats, axis=0).tobytes()` for a U8 matrix."""
    return b"".join(raw[r * cols:(r + 1) * cols] * repeats for r in range(rows))


def to_mlx(raw: bytes, source: dict, target: dict, name: str) -> bytes:
    """Repack one source tensor into the dtype/shape the local MLX header declares."""
    rows, cols = source["shape"]
    if source["dtype"] == "F8_E4M3":
        if target["dtype"] != "U32" or target["shape"] != [rows, cols // 4] or cols % 4:
            raise ConversionError(f"{name}: local MLX tensor is {target['dtype']}{target['shape']}, expected U32[{rows}, {cols // 4}]")
        return raw
    if source["dtype"] == "F8_E8M0":
        if target["dtype"] != "U8" or target["shape"] != [rows * SCALE_BLOCK_ROWS, cols]:
            raise ConversionError(f"{name}: local MLX tensor is {target['dtype']}{target['shape']}, expected U8[{rows * SCALE_BLOCK_ROWS}, {cols}]")
        if 255 in raw:
            raise ConversionError(f"{name}: NaN E8M0 scale in source")
        return repeat_interleave_rows(raw, rows, cols, SCALE_BLOCK_ROWS)
    raise ConversionError(f"{name}: unexpected source dtype {source['dtype']}")


# ---------------------------------------------------------------------------
# Copy-on-write clone + atomic replace
# ---------------------------------------------------------------------------

_FICLONE = 0x40049409


def clone_or_copy(src: Path, dst: Path) -> str:
    if sys.platform == "darwin":
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        if libc.clonefile(os.fsencode(src), os.fsencode(dst), ctypes.c_uint32(0)) == 0:
            return "clonefile"
        err = ctypes.get_errno()
        if err not in (errno.ENOTSUP, errno.EXDEV, errno.EINVAL):
            raise OSError(err, os.strerror(err), str(dst))
    elif sys.platform.startswith("linux"):
        import fcntl

        with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
            try:
                fcntl.ioctl(fdst.fileno(), _FICLONE, fsrc.fileno())
                return "reflink"
            except OSError as exc:
                if exc.errno not in (errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL, errno.ENOTTY):
                    raise
    shutil.copyfile(src, dst)
    return "copy"


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


class Plan:
    def __init__(self, model_dir: Path, target: str, hub: Hub) -> None:
        self.model_dir = model_dir
        self.target = target
        self.expected = parse_sha256sums(CHECKSUM_FILES[target].read_text())
        self.other = parse_sha256sums(CHECKSUM_FILES["stock" if target == "warmind" else "warmind"].read_text())
        self.hub = hub
        if len(self.expected) != EXPECTED_SHARDS or set(self.expected) != set(self.other):
            raise ConversionError(f"{CHECKSUM_DIR}: checksum files must list the same {EXPECTED_SHARDS} shards")
        self._check_local_layout()

    def _check_local_layout(self) -> None:
        index_path = self.model_dir / "model.safetensors.index.json"
        config_path = self.model_dir / "config.json"
        if not index_path.is_file() or not config_path.is_file():
            raise ConversionError(f"{self.model_dir}: missing config.json or model.safetensors.index.json")
        config = json.loads(config_path.read_text())
        if config.get("model_type") != "deepseek_v41" or "omlx_deepseek_v41" not in config:
            raise ConversionError(f"{self.model_dir}: not an oMLX-converted deepseek_v41 checkpoint")
        self.local_map = json.loads(index_path.read_text())["weight_map"]
        missing = [s for s in self.expected if not (self.model_dir / s).is_file()]
        if missing:
            raise ConversionError(f"{self.model_dir}: missing shards {', '.join(missing)}")

    def load_sources(self) -> None:
        repo, revision = INDEX_SOURCE
        sums = parse_sha256sums(self.hub.file(repo, revision, "SHA256SUMS").decode())
        index_bytes = self.hub.file(repo, revision, "model.safetensors.index.json")
        if hashlib.sha256(index_bytes).hexdigest() != sums.get("model.safetensors.index.json"):
            raise ConversionError(f"{repo}@{revision[:8]}: model.safetensors.index.json does not match SHA256SUMS")
        weight_map = json.loads(index_bytes)["weight_map"]
        keys = sorted(
            k for k in weight_map if (m := EDITED_KEY.match(k)) and int(m.group(1)) in EDITED_LAYERS
        )
        if len(keys) != EXPECTED_TENSORS:
            raise ConversionError(f"expected {EXPECTED_TENSORS} edited tensors, index lists {len(keys)}")
        self.by_shard: dict[str, list[str]] = {}
        for key in keys:
            shard = self.local_map.get(mlx_key(key))
            if shard not in self.expected:
                raise ConversionError(f"{mlx_key(key)}: local index maps it to {shard}, not a pinned shard")
            self.by_shard.setdefault(shard, []).append(key)
        if len(self.by_shard) != EXPECTED_SHARDS:
            raise ConversionError(f"expected {EXPECTED_SHARDS} affected shards, found {len(self.by_shard)}")
        self.source_files = {key: weight_map[key] for key in keys}
        self._headers: dict[str, tuple[int, dict]] = {}
        self._header_lock = threading.Lock()

    def source_header(self, filename: str) -> tuple[int, dict]:
        with self._header_lock:
            if filename not in self._headers:
                repo, revision = SOURCES[self.target]
                self._headers[filename] = self.hub.safetensors_header(repo, revision, filename)
            return self._headers[filename]

    def fetch(self, key: str) -> tuple[bytes, dict]:
        repo, revision = SOURCES[self.target]
        filename = self.source_files[key]
        start, header = self.source_header(filename)
        meta = header[key]
        a, b = meta["data_offsets"]
        return self.hub.range(repo, revision, filename, start + a, start + b), meta


# ---------------------------------------------------------------------------
# Per-shard work
# ---------------------------------------------------------------------------


def convert_shard(plan: Plan, shard: str) -> tuple[str, str, int]:
    path = plan.model_dir / shard
    start, header = read_local_header(path)
    if header.get("__metadata__") != MLX_METADATA:
        raise ConversionError(f"{shard}: __metadata__ is {header.get('__metadata__')}, expected {MLX_METADATA}")

    patches = []
    fetched = 0
    for key in plan.by_shard[shard]:
        raw, source = plan.fetch(key)
        fetched += len(raw)
        target = header[mlx_key(key)]
        data = to_mlx(raw, source, target, key)
        a, b = target["data_offsets"]
        if len(data) != b - a:
            raise ConversionError(f"{key}: {len(data)} bytes do not fit the {b - a}-byte MLX slot")
        patches.append((start + a, data))

    with open(path, "rb") as f:
        current = []
        for offset, data in patches:
            f.seek(offset)
            current.append(f.read(len(data)) == data)
    if all(current):
        digest = sha256_file(path)
        if digest != plan.expected[shard]:
            raise ConversionError(f"{shard}: tensors already match {plan.target} but the shard SHA-256 {digest} is not the pinned one")
        return shard, "already", fetched

    tmp = path.with_name(f".{shard}.warmind-tmp")
    if tmp.exists():
        tmp.unlink()
    method = clone_or_copy(path.resolve(), tmp)
    try:
        fd = os.open(tmp, os.O_WRONLY)
        try:
            for offset, data in patches:
                if os.pwrite(fd, data, offset) != len(data):
                    raise ConversionError(f"{shard}: short write")
            os.fsync(fd)
        finally:
            os.close(fd)
        if read_local_header(tmp)[1] != header:
            raise ConversionError(f"{shard}: safetensors header changed while patching")
        digest = sha256_file(tmp)
        if digest != plan.expected[shard]:
            if sha256_file(path) in (plan.expected[shard], plan.other[shard]):
                cause = "the local shard is intact, so the fetched tensors were corrupt; rerun"
            else:
                cause = "the local shard is not the pinned mlx-community revision; re-download it"
            raise ConversionError(
                f"{shard}: patched SHA-256 {digest} does not match {CHECKSUM_FILES[plan.target].name}; "
                f"original left untouched ({cause})"
            )
        os.replace(tmp, path)
        fsync_dir(path.parent)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return shard, method, fetched


def verify_shard(model_dir: Path, shard: str, sums: dict[str, dict[str, str]]) -> tuple[str, str]:
    digest = sha256_file(model_dir / shard)
    for label, table in sums.items():
        if table[shard] == digest:
            return shard, label
    return shard, "unknown"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def run_verify(model_dir: Path, jobs: int) -> int:
    sums = {label: parse_sha256sums(path.read_text()) for label, path in CHECKSUM_FILES.items()}
    shards = sorted(sums["warmind"])
    missing = [s for s in shards if not (model_dir / s).is_file()]
    if missing:
        raise ConversionError(f"{model_dir}: missing shards {', '.join(missing)}")
    counts: dict[str, int] = {}
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for shard, label in pool.map(lambda s: verify_shard(model_dir, s, sums), shards):
            counts[label] = counts.get(label, 0) + 1
            if label == "unknown":
                log(f"  {shard}: matches neither checksum file")
    summary = ", ".join(f"{label}={n}" for label, n in sorted(counts.items()))
    if counts.get("warmind") == len(shards):
        log(f"VERIFY PASS: all {len(shards)} shards are WARMIND-1214 ({summary})")
        return 0
    if counts.get("stock") == len(shards):
        log(f"VERIFY PASS: all {len(shards)} shards are stock DeepSeek-V4.1-Flash-1214 ({summary})")
        return 0
    log(f"VERIFY FAIL: mixed or unknown shards ({summary})")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir", type=Path, help="local DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp folder")
    parser.add_argument("--target", choices=("warmind", "stock"), default="warmind", help="tensors to install (default: warmind)")
    parser.add_argument("--verify-only", action="store_true", help="hash the 33 shards and report stock / warmind / unknown")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="shards processed in parallel")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    model_dir = args.model_dir.expanduser()

    try:
        if args.verify_only:
            return run_verify(model_dir, args.jobs)
        hub = Hub(os.environ.get("HF_ENDPOINT") or "https://huggingface.co", os.environ.get("HF_TOKEN") or None)
        t0 = time.monotonic()
        plan = Plan(model_dir, args.target, hub)
        plan.load_sources()
        repo, revision = SOURCES[args.target]
        log(f"Source {repo}@{revision[:8]}: {EXPECTED_TENSORS} tensors in {EXPECTED_SHARDS} shards; index verified against SHA256SUMS")
        total = 0
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            futures = [pool.submit(convert_shard, plan, shard) for shard in sorted(plan.by_shard)]
            for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                shard, method, nbytes = future.result()
                total += nbytes
                log(f"  [{done:2d}/{EXPECTED_SHARDS}] {shard}: {method}, SHA-256 OK")
        log(
            f"DONE: {EXPECTED_SHARDS} shards are {args.target} ({total:,} bytes fetched, "
            f"{time.monotonic() - t0:.1f} s); verified against {CHECKSUM_FILES[args.target].name}"
        )
        return 0
    except ConversionError as exc:
        log(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
