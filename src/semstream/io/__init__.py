"""I/O helpers: JSONL, SHA-256 hashing, and run manifests."""

from semstream.io.hashing import canonical_json, sha256_bytes, sha256_file, sha256_json
from semstream.io.jsonl import append_jsonl, read_jsonl, write_jsonl_atomic
from semstream.io.manifest import RunManifest, build_run_manifest

__all__ = [
    "RunManifest",
    "append_jsonl",
    "build_run_manifest",
    "canonical_json",
    "read_jsonl",
    "sha256_bytes",
    "sha256_file",
    "sha256_json",
    "write_jsonl_atomic",
]
