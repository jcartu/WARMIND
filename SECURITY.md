# Security Policy & Cryptographic Verification

This document defines the artifact trust model, cryptographic verification procedures, deployment security boundaries, and private vulnerability disclosure process for the `WARMIND` ecosystem (`jcartu/WARMIND` and published `jcartu/WARMIND-*` Hugging Face artifacts).

---

## 1. Artifact Authenticity vs Transfer Integrity

WARMIND separates **cryptographic authenticity** (proving who built and signed a compiled inference core) from **transfer integrity** (proving downloaded files were not corrupted in transit).

| Layer | Mechanism | What It Proves | How to Verify |
| --- | --- | --- | --- |
| **Publisher Authenticity (Mandatory for `.flare` cores)** | Ed25519 signature envelope verified against `publisher.json` | The core manifest, compiled CUDA graphs, and weight payload descriptors were signed by the WARMIND production signing key (`development: false`) and have not been altered since signing. | `flare inspect <core-dir> --verify-weights` (or `flare run <repo-or-dir>`) |
| **Transfer Integrity** | `SHA256SUMS` manifest | Listed downloaded files match their published SHA-256 digests (`tools/verify.py` additionally enforces root path confinement, rejects symlinks outside root, and rejects empty manifests; GNU `sha256sum -c` verifies listed entries only). | `python3 tools/verify.py --pkg-dir <dir>` (recommended) or `sha256sum -c SHA256SUMS` |

`SHA256SUMS` downloaded from the same mirror as the files checks corruption, not publisher identity. Always verify the Ed25519 publisher fingerprint before running any compiled `.flare` core.

---

## 2. Canonical Production Signing Key

All current production-signed WARMIND Flare cores are signed by the following production publisher identity (`publisher.json`):

```text
Name:        LocalInferenceLab
Namespace:   jcartu
Development: false
Fingerprint: 52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8
```

### Offline Verification Commands

```bash
# 1. Inspect cryptographic signatures, publisher fingerprint, deployments, and core_id
flare inspect /path/to/downloaded-core --verify-weights

# 2. Verify SHA256SUMS transfer integrity (when present)
python3 tools/verify.py --pkg-dir /path/to/downloaded-core

# 3. Verify live default-path top-3 logprob parity and KV prefix-cache isolation on a running DUO core
#    (full-tensor/base-weight verification is documented separately in METHODOLOGY.md)
python3 receipts/v35/verify_0ulp_stock_parity.py --base-url http://127.0.0.1:8000
```

### Pinned Flagship Cryptographic Provenance

| Release | Hugging Face Repository | Core ID / `model.safetensors` SHA-256 | Signing Fingerprint |
| --- | --- | --- | --- |
| **WARMIND-1214 DUO CSF v4.0** (`5x` `LCM=12`) | `jcartu/WARMIND-1214-DUO-FLARE-gb202` | Multi-deployment `LCM=12` bundle (verify per-deployment `core_id` via `flare inspect`)<br>`model.safetensors`: `8a6bc11140d860da754c7dde2ed117a3c5bc447a26073e738c59964c283db2e7` | `52bdd3a8...cc3bdb8` |
| **WARMIND-GLM-5.4-DUO v3.0 Flagship** | `jcartu/WARMIND-GLM-5.4-DUO-FLARE-gb202` | `core_id`: `89278cb0d491311e3181e2da9a0af4fccb6a4677f1192c0e7e4f0b61721d28c1`<br>`model.safetensors`: `c7979f41519e1acf722d55a25aca968afdb5080ab58596389cba9e20734ea3e1` | `52bdd3a8...cc3bdb8` |
| **WARMIND-GLM-5.4-DUO v3.0 Rocket** | `jcartu/WARMIND-GLM-5.4-DUO-Rocket-FLARE-gb202` | `core_id`: `77258d553d48e32ae6d6b3170845bfc50e0fe75a2375596ef037f322e4c390be`<br>`model.safetensors`: `dbfd3678c04eb1a10fb91c8cf6482b17169cc7f37948e810b30f5f6e94a119c4` | `52bdd3a8...cc3bdb8` |

---

## 3. Local Serving & Proxy Security Model

All serving helpers in `serve/` are engineered for **trusted local-loopback or private-network deployment** in front of a resident Flare or oMLX server:

- **Loopback-by-default binding:** `serve/warmind-proxy`, `serve/warmind_gateway.py`, `serve/scale_proxy.py`, and `serve/compose/docker-compose.yml` bind exclusively to `127.0.0.1` by default.
- **Memory safety & request bounds:**
  - `serve/warmind-proxy` enforces `#![forbid(unsafe_code)]`, rejects upstream userinfo/fragments/non-HTTP schemes, strips RFC 9110 hop-by-hop headers (including `Connection`-listed tokens), enforces bounded request bodies (64 MiB default), and applies explicit header/body read timeouts.
  - `serve/scale_proxy.py` rejects `Transfer-Encoding` (preventing CL/TE framing ambiguity), rejects multiple or non-numeric `Content-Length` headers, rejects truncated client bodies (`len(body) != Content-Length`), and enforces a 64 MiB body ceiling.
  - `serve/warmind_gateway.py` enforces a 64 MiB `client_max_size`, strips hop-by-hop headers, supports file-backed upstream API keys (`--upstream-api-key-file`), and handles `SIGTERM` for graceful container shutdown.
- **Container pinning:** `serve/Dockerfile` and `serve/compose/docker-compose.yml` pin base and service container images by immutable SHA-256 digest, run `warmind-gateway` as non-root UID `10001`, and expose loopback healthchecks.
- **Redirect credential isolation:** `tools/convert_mlx_1214_to_warmind.py` strips `Authorization` headers whenever Hugging Face redirects requests to external CDN hosts.

### Explicit Deployment Non-Goals

- **Do not expose unauthenticated ports to the public internet.** `warmind-proxy`, `scale_proxy.py`, and `warmind-gateway` do not terminate TLS or manage multi-tenant user accounts. For shared or remote access, place them behind an authenticating TLS reverse proxy (or private WireGuard/Tailscale mesh) and enable Flare's native bearer authentication on admin routes (`/v1/sleep`, `/v1/cache/capacity`).
- **Do not run unverified third-party compiled cores.** A `.flare` core contains compiled device kernels; treat unsigned cores or cores signed by unrecognized keys as untrusted executables.

---

## 4. Key Rotation & Revocation

If a production signing key is ever rotated or revoked:

1. A signed revocation and key-rotation notice will be published in this file and pinned in the repository's GitHub Releases and Hugging Face hub README.
2. Newly published cores will carry the new `publisher.json` fingerprint; existing untouched cores remain identifiable by their immutable `core_id` and Hugging Face commit SHA.
3. Operators should reject cores whose `publisher.json` fingerprint does not match the current canonical table above (or a previously documented historical fingerprint for pinned revisions such as `@v3.5` or `@v2.0`).

---

## 5. Supported Surfaces

| Surface | Status | Scope |
| --- | --- | --- |
| `serve/warmind-proxy/` (Rust) | Actively maintained | Request parsing, header stripping, body bounds, timeout handling, HTTP/SSE forwarding |
| `serve/warmind_gateway.py` & `serve/scale_proxy.py` | Actively maintained | HTTP/SSE proxying, routing isolation, container packaging (`serve/Dockerfile`, `serve/compose/`) |
| `serve/omlx_warmind_duo.py` & `tools/` | Actively maintained | Local integrity verification, safe path confinement, Hugging Face redirect handling |
| Active signed cores (`v3.5`, `v4.0`, `GLM-5.4 v3.0`) | Actively maintained | Cryptographic signing provenance, KV prefix-cache isolation across `core_parameters` |
| Historical pinned tags (`@v1.0`, `@v2.0`, legacy `v0.4.4` patches) | Archived / read-only | Preserved strictly for reproducibility |

---

## 6. Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities, credential exposures, or prefix-cache cross-request isolation defects.

1. Use **GitHub Private Vulnerability Reporting** (`Security` -> `Advisories` -> `Report a vulnerability` on [`jcartu/WARMIND`](https://github.com/jcartu/WARMIND/security/advisories/new)).
2. Include the affected file/component or core `core_id`, exact reproduction steps, runtime version (`flare --version`), and observed impact.
3. Target acknowledgment is within **48 hours**. Valid reports receive coordinated remediation and credit (unless anonymity is requested).
