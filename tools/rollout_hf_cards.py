#!/usr/bin/env python3
"""Fail-closed two-phase rollout of upgraded `README.md` + `assets/*.png` across live
`jcartu/WARMIND*` Hugging Face repositories while preserving `sha256sum -c SHA256SUMS` 100%.

Dependencies:
  Python 3.10+, `huggingface_hub`, and `PyYAML` (`pip install huggingface_hub pyyaml`).

Safety invariants:
  1. `plan_all()` preflights EVERY target repository before ANY commit is sent:
     - Resolves immutable 40-char `head = info.sha`, downloads `README.md` (`force_download=True`)
       directly from `revision=head`, and renders via `render_cards.upgrade_live_hf_card_text`
       (which verifies `<!-- warmind-header-sha256: ... -->` on re-runs and aborts if manual
       warnings/edits were added to the header region).
     - Requires `SHA256SUMS` in `info.siblings` and downloads it (`force_download=True`,
       `newline=""`) at `revision=head`; every network/429/5xx error propagates nonzero.
     - Parses strictly LF-delimited GNU `sha256sum` records (`split("\\n")`, NEVER universal
       `.splitlines()` so Unicode `U+2028`/`U+2029` inside filenames are never split!), rejects
       `\\r`, tab separators, backslash-escaped lines, empty/comment-only manifests, and
       conflicting duplicate normalized paths, and preserves untouched `raw_name` verbatim.
  2. `commit_all()` executes per-repository atomic commits pinned to `parent_commit=head`
     only after `plan_all()` succeeds across 100% of selected repositories.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import re
import sys
import yaml

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
import render_cards as rc

# Strict LF-only GNU non-escaped record: 64 hex + space + (' ' or '*') + filename (no \r or \n)
SHA_LINE_RE = re.compile(r"^([0-9a-fA-F]{64}) ([ *])([^\r\n]+)$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_rel(raw_name: str) -> str:
    if not raw_name or not raw_name.strip() or "\x00" in raw_name or "\r" in raw_name or "\n" in raw_name:
        raise ValueError(f"Invalid filename in SHA256SUMS: {raw_name!r}")
    norm = raw_name
    while norm.startswith("./"):
        norm = norm[2:]
    p = PurePosixPath(norm)
    if p.is_absolute() or ".." in p.parts or not norm:
        raise ValueError(f"Unsafe path in SHA256SUMS: {raw_name!r}")
    return str(p)


def reconcile_sha256sums(raw_sums: str, new_files: dict[str, bytes]) -> tuple[str, str | None]:
    if "\r" in raw_sums:
        raise ValueError("CR character found in SHA256SUMS; expected LF-delimited GNU format")
    comments: list[str] = []
    # Map canonical_path -> (digest, mode_char, verbatim_raw_name)
    entries: dict[str, tuple[str, str, str]] = {}
    records = raw_sums.split("\n")
    if records and records[-1] == "":
        records = records[:-1]
    for ln in records:
        if ln == "":
            continue
        if ln.startswith("#"):
            comments.append(ln)
            continue
        if ln.startswith("\\"):
            raise ValueError(f"Unsupported backslash-escaped GNU sha256sum line: {ln!r}")
        m = SHA_LINE_RE.match(ln)
        if not m:
            raise ValueError(f"Malformed GNU sha256sum line: {ln!r}")
        dig, mode_ch, raw_name = m.group(1).lower(), m.group(2), m.group(3)
        canonical = validate_rel(raw_name)
        if canonical in entries and entries[canonical][0] != dig:
            raise ValueError(f"Conflicting duplicate path in SHA256SUMS for {canonical!r}")
        entries[canonical] = (dig, mode_ch, raw_name)

    if not entries:
        raise ValueError("SHA256SUMS contains 0 file digest entries")

    normalized_new = {validate_rel(k): v for k, v in new_files.items()}
    tracked_overlap = set(entries.keys()) & set(normalized_new.keys())
    if not tracked_overlap:
        return "present-untracked", None

    for rel, content in normalized_new.items():
        if rel in entries:
            _, prev_mode, prev_raw = entries[rel]
            entries[rel] = (sha256_bytes(content), prev_mode, prev_raw)
        else:
            entries[rel] = (sha256_bytes(content), " ", rel)

    out_lines = list(comments)
    out_lines.extend(
        f"{dig} {mode_ch}{verbatim_name}"
        for _, (dig, mode_ch, verbatim_name) in sorted(entries.items(), key=lambda kv: kv[0])
    )
    return "updated", "\n".join(out_lines) + "\n"


def read_text_lf(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as f:
        return f.read()


def plan_all(
    api: HfApi,
    reg: dict,
    brand_dir: Path,
    charts_dir: Path,
    targets: list[tuple[str, str]],
    dry_run: bool,
) -> list[tuple[str, str, str, list[CommitOperationAdd]]]:
    plans: list[tuple[str, str, str, list[CommitOperationAdd]]] = []
    for fam_key, repo_id in targets:
        info = api.model_info(repo_id)
        head = info.sha
        if not head or len(head) != 40:
            raise RuntimeError(f"Could not resolve 40-char HEAD SHA for {repo_id}: {head!r}")

        readme_local = Path(hf_hub_download(repo_id=repo_id, filename="README.md", revision=head, force_download=True))
        card_text = rc.upgrade_live_hf_card_text(read_text_lf(readme_local), fam_key, repo_id)
        card_bytes = card_text.encode("utf-8")

        fam = reg["families"][fam_key]
        asset_names = [fam["hero_asset"], *fam["charts"]]
        if fam_key == "deepseek_1017":
            asset_names.append("warmind-duo-architecture.png")

        new_files: dict[str, bytes] = {"README.md": card_bytes}
        for aname in asset_names:
            src = (brand_dir / aname) if (brand_dir / aname).is_file() else (charts_dir / aname)
            if not src.is_file():
                raise RuntimeError(f"Missing asset {aname} for {repo_id}")
            new_files[f"assets/{aname}"] = src.read_bytes()

        has_sums = any(s.rfilename == "SHA256SUMS" for s in (info.siblings or []))
        if not has_sums:
            raise RuntimeError(f"Repository {repo_id} has no SHA256SUMS at {head}, but card quickstart requires SHA256SUMS!")

        sums_local = Path(hf_hub_download(repo_id=repo_id, filename="SHA256SUMS", revision=head, force_download=True))
        raw_sums = read_text_lf(sums_local)
        sums_state, updated_sums = reconcile_sha256sums(raw_sums, new_files)

        ops = [
            CommitOperationAdd(path_in_repo=rel, path_or_fileobj=data)
            for rel, data in sorted(new_files.items())
        ]
        if updated_sums is not None:
            ops.append(CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=updated_sums.encode("utf-8")))

        plans.append((repo_id, head, sums_state, ops))
        if dry_run:
            print(f"[DRY-RUN] {repo_id:56s} | head={head[:10]} | ops={len(ops)} | SHA256SUMS={sums_state}")
    return plans


def commit_all(
    api: HfApi,
    plans: list[tuple[str, str, str, list[CommitOperationAdd]]],
    message: str,
) -> None:
    for repo_id, head, sums_state, ops in plans:
        res = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=ops,
            commit_message=message,
            parent_commit=head,
        )
        print(f"[PUSHED]  {repo_id:56s} | parent={head[:10]} -> {res.oid[:10]} | SHA256SUMS={sums_state}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-phase fail-closed rollout of WARMIND HF cards + SHA256SUMS.")
    ap.add_argument("--dry-run", action="store_true", help="Run Phase 1 preflight across all targets without committing")
    ap.add_argument("--repo", action="append", default=[], help="Optional specific repo_id(s) to update")
    ap.add_argument("--message", default="Update model card visual telemetry header, artifact table & links", help="Commit message")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    reg = yaml.safe_load((root / "models" / "registry.yaml").read_text())
    brand_dir = root / "assets" / "brand"
    charts_dir = root / "assets" / "charts"
    api = HfApi()

    all_live = {
        art["id"]: fam_key
        for fam_key, fam in reg["families"].items()
        for art in fam["artifacts"]
        if art.get("status") == "live" and art.get("managed_card", False)
    }
    if args.repo:
        unknown = [r for r in args.repo if r not in all_live]
        if unknown:
            raise ValueError(f"Unknown or non-live --repo value(s): {unknown}")
        targets = [(all_live[r], r) for r in args.repo]
    else:
        targets = [(fam_key, r) for r, fam_key in all_live.items()]

    if not targets:
        raise RuntimeError("0 live target repositories selected")

    plans = plan_all(api, reg, brand_dir, charts_dir, targets, dry_run=args.dry_run)
    if not args.dry_run:
        commit_all(api, plans, args.message)


if __name__ == "__main__":
    main()
