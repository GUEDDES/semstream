"""GPU integration tests for E05 free and constrained decoding.

Skipped automatically when no CUDA GPU is available or when `-m "not gpu"` is passed.
Verifies:
  1. Determinism: two identical runs of FreeDecoder and ConstrainedDecoder("llguidance")
     produce identical output hashes.
  2. Soundness in generation: 100% of complete constrained outputs conform to E02 pySHACL
     across multiple shapes (`product` and `dataset`) and match the compiled check schema.
  3. VRAM budget: peak allocated VRAM stays strictly under 6.0 GB.
"""

from __future__ import annotations

from pathlib import Path

import jsonschema
import pytest

from semstream.compile.shacl2schema import compile_shape
from semstream.generate.decode import ConstrainedDecoder, FreeDecoder
from semstream.generate.model import LoadedSLM
from semstream.io.hashing import sha256_json
from semstream.rdf.validate import ShaclValidator
from semstream.types import Record

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def loaded_slm() -> LoadedSLM:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    slm = LoadedSLM(
        "unsloth/Phi-4-mini-instruct-bnb-4bit",
        load_in_4bit=True,
        max_input_tokens=1024,
    )
    torch.cuda.reset_peak_memory_stats(0)
    yield slm
    slm.unload()


def _sample_records() -> list[Record]:
    return [
        Record(
            entity_id="gpu-prod-1",
            source="wdc",
            schema_fingerprint="wdc",
            target_class="Product",
            shape_id="product",
            payload={
                "title": "Logitech MX Master 3S Wireless Mouse",
                "brand": "Logitech",
                "price": "99.99 USD",
                "sku": "LOG-MX3S-BLK",
                "category": "Computer Accessories",
            },
            day=1,
            phase=1,
        ),
        Record(
            entity_id="gpu-prod-2",
            source="wdc",
            schema_fingerprint="wdc",
            target_class="Product",
            shape_id="product",
            payload={
                "title": "Samsung 990 PRO 2TB NVMe SSD",
                "manufacturer": "Samsung",
                "cost": 169.50,
                "currency": "EUR",
                "part_number": "MZ-V9P2T0BW",
            },
            day=1,
            phase=1,
        ),
        Record(
            entity_id="gpu-ds-1",
            source="datacite",
            schema_fingerprint="datacite",
            target_class="Dataset",
            shape_id="dataset",
            payload={
                "doi": "10.5281/zenodo.1000001",
                "title": "Daily Sea Surface Temperature Measurements 2024",
                "description": "Global gridded daily sea surface temperatures.",
                "publisher": "Marine Data Archive",
                "publicationYear": "2024",
                "creators": [{"name": "Alice Martin"}],
                "license": "https://creativecommons.org/licenses/by/4.0/",
            },
            day=1,
            phase=1,
        ),
        Record(
            entity_id="gpu-ds-2",
            source="datacite",
            schema_fingerprint="datacite",
            target_class="Dataset",
            shape_id="dataset",
            payload={
                "doi": "10.5281/zenodo.1000002",
                "title": "Urban Air Quality Sensor Benchmark",
                "publisher": "OpenEnv Lab",
                "date": "2025-03-15",
                "authors": [{"name": "Bob Chen"}],
                "keywords": ["air-quality", "sensors"],
            },
            day=1,
            phase=1,
        ),
    ]


def test_determinism_and_e02_conformance_on_gpu(loaded_slm: LoadedSLM) -> None:
    validator = ShaclValidator(SHAPES_DIR, CONTEXT_PATH)
    records = _sample_records()

    free = FreeDecoder(loaded_slm, shapes_dir=SHAPES_DIR, batch_size=4, max_new_tokens=256)
    f1 = free.generate(records)
    f2 = free.generate(records)
    assert sha256_json([g.raw_text for g in f1]) == sha256_json([g.raw_text for g in f2])

    llg = ConstrainedDecoder(
        loaded_slm,
        shapes_dir=SHAPES_DIR,
        backend_name="llguidance",
        batch_size=4,
        max_new_tokens=256,
    )
    c1 = llg.generate(records)
    c2 = llg.generate(records)
    assert sha256_json([g.raw_text for g in c1]) == sha256_json([g.raw_text for g in c2])

    # Every complete constrained output MUST satisfy both check-schema and E02 pySHACL
    check_vals = {
        sid: jsonschema.Draft202012Validator(
            compile_shape(sid, profile="check", shapes_dir=SHAPES_DIR)
        )
        for sid in ("product", "dataset")
    }
    complete_count = 0
    for rec, gen in zip(records, c1):
        if gen.parse_ok:
            complete_count += 1
            assert gen.jsonld is not None
            assert check_vals[rec.shape_id].is_valid(gen.jsonld), (
                f"Check schema rejected {rec.entity_id}: {gen.jsonld}"
            )
            res = validator.validate(gen.jsonld, rec.shape_id)
            assert res.conforms, f"E02 pySHACL rejected {rec.entity_id}: {res.violations}"
        else:
            assert gen.truncated is True

    import torch

    assert complete_count == len(records)
    peak_gb = torch.cuda.max_memory_allocated(0) / 1e9
    assert peak_gb < 6.0, f"Peak VRAM {peak_gb:.3f} GB exceeded 6.0 GB budget"
