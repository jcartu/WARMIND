#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify WARMIND-1214 DUO CSF v3.5 publisher identity and first-token parity.

Python 3.10+. Run with --core-dir DIR for offline checks, --base-url URL for
live checks, or both. Only Flare verifies the package signature. Without an
expected digest, SHA-256 is recorded, not authenticated. Only gate D compares
against a separate stock server. Use fresh caches for the repeatable probes.

To reproduce the companion manifest root (`calibration_manifest_commitment.json`),
hash the compact, key-sorted UTF-8 JSON object `{"corpora": sorted_corpora}`
where `sorted_corpora` is the published `corpora` list sorted by `label`
(no trailing newline). Each corpus uses `sha256(canonical_json(sorted_normalized_prompts))`.
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

PUBLISHER_FP = "52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_core(args):
    model = args.core_dir / "model.safetensors"
    publisher = args.core_dir / "publisher.json"
    digest = hashlib.sha256()
    with model.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    sha = digest.hexdigest()
    if args.expected_sha256 is not None:
        require(sha == args.expected_sha256, "Core SHA-256 mismatch")

    keys = json.loads(publisher.read_bytes())
    if isinstance(keys, dict):
        keys = [keys]
    # Do not give inspect a keyring containing an additional, unpinned signer.
    require(isinstance(keys, list) and len(keys) == 1, "Expected one publisher key")
    entry = keys[0]
    require(entry["namespace"] == args.expected_namespace, "Publisher namespace mismatch")
    raw = entry["public_key"]
    require(isinstance(raw, list) and len(raw) == 32 and all(type(b) is int for b in raw),
            "Expected 32 Ed25519 public key bytes")
    key = bytes(raw)
    fingerprint = hashlib.sha256(key).hexdigest()
    require(fingerprint == args.expected_key_fp, "Publisher fingerprint mismatch")
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ModuleNotFoundError as error:
        if error.name != "cryptography":
            raise
        parsed = "skipped_no_cryptography"
    else:
        Ed25519PublicKey.from_public_bytes(key)
        parsed = "parsed"

    inspect = "skipped_no_binary"
    binary = shutil.which(args.flare_bin)
    if binary:
        cmd = [binary, "inspect", str(model), "--publisher-keys", str(publisher), "--json"]
        if args.deployment:
            cmd.extend(["--deployment", args.deployment])
        result = subprocess.run(
            cmd,
            capture_output=True, check=True, timeout=300,
        )
        report = json.loads(result.stdout)
        core = report.get("core", report)
        require(core.get("signatures_verified") is True,
                "Flare did not verify the signature")
        pub = core.get("publisher") or {}
        require(pub.get("fingerprint") == args.expected_key_fp,
                "Flare inspect publisher fingerprint mismatch")
        require(pub.get("namespace") == args.expected_namespace,
                "Flare inspect publisher namespace mismatch")
        inspect = "verified"
    return {"sha256": sha, "sha256_checked": args.expected_sha256 is not None,
            "namespace": entry["namespace"], "key_fingerprint": fingerprint,
            "ed25519": parsed, "flare_inspect": inspect}


ZERO = {"steering_scale": 0.0, "atlas_stir_scale": 0.0, "atlas_stir_tool": 0.0}
ACTIVE = {**ZERO, "steering_scale": 1.0}
PROMPTS = (
    "Compute 83 times 17 minus 29. Reply with the integer.",
    "In Python, what is list(range(7, 1, -2))?",
    "Write SQL to count distinct cities in a table called stations.",
    "Which HTTP status code means Not Modified?",
    "Give one JSON object with a boolean field named visible set to false.",
    "Write decimal 173 as eight binary digits.",
    "State the worst-case time complexity of binary search on a sorted array.",
    "Name the Linux signal sent by kill by default.",
)


def api(base, route, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(base.rstrip("/") + "/v1/" + route, data,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "Expected finite number")
    return value


def select_model(base, name, *, stock=False):
    models = api(base, "models")["data"]
    choices = [m for m in models if name is None or m["id"] == name]
    require(len(choices) == 1, "Model missing or ambiguous; specify a unique served model")
    model = choices[0]
    require(isinstance(model["id"], str) and model["id"], "Invalid model ID")
    info = {"model": model["id"]}
    if stock:
        return info
    info["core_parameters"] = "not_advertised"
    for source in (model, model.get("flare", {}), model.get("metadata", {})):
        if "core_parameters" not in source:
            continue
        params = source["core_parameters"]
        if isinstance(params, list):
            by_name = {p["name"]: p for p in params}
            require(len(by_name) == len(params), "Duplicate parameter declaration")
            params = by_name
        require(isinstance(params, dict) and "steering_scale" in params,
                "Missing steering_scale declaration")
        checked = {}
        for key in ZERO.keys() & params.keys():
            spec = params[key]
            default = spec["default"] if isinstance(spec, dict) else spec
            require(number(default) == 0, f"Nonzero default for {key}")
            checked[key] = default
        info["core_parameters"] = checked
    return info


def chat(base, model, prompt, params):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "seed": 1214, "max_tokens": 16,
            "logprobs": True, "top_logprobs": 5}
    if params is not None:
        body["core_parameters"] = params
    return api(base, "chat/completions", body)


def top_three(response):
    entries = response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    require(isinstance(entries, list) and len(entries) >= 3, "Missing first-token top three")
    pairs = [(p["token"], number(p["logprob"])) for p in entries[:3]]
    require(all(isinstance(t, str) for t, _ in pairs), "Invalid candidate token")
    return pairs


def battery(base, model, params):
    return [top_three(chat(base, model, prompt, params)) for prompt in PROMPTS]


def compare(left, right, tol=0.0):
    same = True
    maximum = distance = 0.0
    for before, after in zip(left, right, strict=True):
        total = 0.0
        for (a, x), (b, y) in zip(before, after, strict=True):
            same &= a == b
            delta = abs(x - y)
            maximum = max(maximum, delta)
            total += delta
        distance = max(distance, number(total))
    # Tolerance never relaxes exact identity or the per-prompt L1 requirement.
    passed = same and maximum <= tol and distance == 0.0
    return {"status": "PASS" if passed else "FAIL", "prompts": len(left),
            "max_abs_delta_logprob": maximum, "top3_dist": distance, "same_top3": same}


def cache_isolation(base, model):
    counts = []
    for tag, warm, cross in (("north", ACTIVE, ZERO), ("south", ZERO, ACTIVE)):
        # Independent first words prevent a previous direction's legitimate hit.
        prefix = tag + " " + " ".join(str(i) for i in range(1152))
        for mode, suffix in ((warm, " first"), (cross, " next")):
            reply = chat(base, model, prefix + suffix, mode)
            require(reply["choices"][0], "Missing cache probe reply")
            usage = reply.get("usage") or {}
            if "prompt_tokens" in usage:
                require(number(usage["prompt_tokens"]) >= 1024, "Cache probe too short")
            details = usage.get("prompt_tokens_details") or {}
            count = details.get("cached_tokens")
            if "cached_tokens" in details:
                require(type(count) is int and count >= 0, "Invalid cached token count")
            counts.append(count)
    if all(n is None for n in counts):
        return {"status": "SKIP", "reason": "cached_tokens not reported"}
    require(None not in counts, "Incomplete cache telemetry")
    return {"status": "PASS" if counts[1] == counts[3] == 0 else "FAIL",
            "active_to_zero_cached_tokens": counts[1], "zero_to_active_cached_tokens": counts[3]}


def live(args, gates):
    base = args.base_url
    gates["server"] = {"status": "PASS", **select_model(base, args.model)}
    model = gates["server"]["model"]
    gates["A_omitted_vs_zero"] = {"status": "FAIL"}
    omitted = battery(base, model, None)
    baseline = battery(base, model, ZERO)
    gates["A_omitted_vs_zero"] = compare(omitted, baseline, args.tol)
    gates["B_round_trip"] = {"status": "FAIL"}
    top_three(chat(base, model, PROMPTS[0], ACTIVE))
    gates["B_round_trip"] = compare(baseline, battery(base, model, ZERO))
    gates["C_cache"] = {"status": "FAIL"}
    gates["C_cache"] = cache_isolation(base, model)
    if args.stock_base_url:
        gates["D_stock"] = {"status": "FAIL"}
        stock = select_model(args.stock_base_url, args.stock_model, stock=True)
        other = battery(args.stock_base_url, stock["model"], None)
        gates["D_stock"] = {**stock, **compare(baseline, other)}


def digest_arg(text):
    if not re.fullmatch(r"[a-fA-F0-9]{64}", text):
        raise argparse.ArgumentTypeError("expected 64 hex digits")
    return text.lower()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-dir", type=Path)
    parser.add_argument("--expected-sha256", type=digest_arg)
    parser.add_argument("--expected-key-fp", type=digest_arg, default=PUBLISHER_FP)
    parser.add_argument("--expected-namespace", default="jcartu")
    parser.add_argument("--flare-bin", default="flare")
    parser.add_argument("--deployment", default="gb202-tp4",
                        help="Deployment name passed to `flare inspect --deployment` (empty string to omit)")
    parser.add_argument("--base-url", help="Server root (default http://127.0.0.1:8000 without --core-dir)")
    parser.add_argument("--model")
    parser.add_argument("--stock-base-url")
    parser.add_argument("--stock-model")
    parser.add_argument("--tol", type=float, default=0.0,
                        help="Gate A maximum delta limit; top-three L1 must still be zero")
    parser.add_argument("--out", type=Path, help="Write a JSON receipt")
    args = parser.parse_args(argv)
    if not math.isfinite(args.tol) or args.tol < 0:
        parser.error("--tol must be finite and nonnegative")
    if args.expected_sha256 and not args.core_dir:
        parser.error("--expected-sha256 requires --core-dir")
    if args.stock_model and not args.stock_base_url:
        parser.error("--stock-model requires --stock-base-url")
    if args.base_url is None and not args.core_dir:
        args.base_url = "http://127.0.0.1:8000"
    if not args.base_url and (args.model or args.stock_base_url or not args.core_dir):
        parser.error("supply --base-url for live checks")

    gates = {}
    try:
        if args.core_dir:
            gates["core"] = {"status": "FAIL"}
            gates["core"] = {"status": "PASS", **check_core(args)}
        if args.base_url:
            gates["server"] = {"status": "FAIL"}
            live(args, gates)
    except (OSError, HTTPException, subprocess.SubprocessError, ImportError,
            ValueError, TypeError, LookupError, AttributeError, OverflowError) as error:
        gates[next(reversed(gates))]["error"] = f"{type(error).__name__}: {error}"

    passed = all(row["status"] != "FAIL" for row in gates.values())
    print(f"{'Check':22} Result  Details")
    for name, row in gates.items():
        details = " ".join(f"{key}={value}" for key, value in row.items() if key != "status")
        print(f"{name:22} {row['status']:7} {details}")
    print("Overall:", "PASS" if passed else "FAIL")
    if args.out:
        receipt = {"passed": passed, "tol": args.tol, "gates": gates}
        try:
            args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        except OSError as error:
            print(f"Receipt write failed: {error}", file=sys.stderr)
            return 1
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
