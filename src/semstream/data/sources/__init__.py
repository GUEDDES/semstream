"""Public API connectors with rate limiting, resume, and timestamped raw caching (E06)."""

from semstream.data.sources.datacite import fetch_datacite
from semstream.data.sources.huggingface import fetch_huggingface
from semstream.data.sources.lever import fetch_lever
from semstream.data.sources.wdc import fetch_wdc
from semstream.data.sources.zenodo import fetch_zenodo

FETCHERS = {
    "datacite": fetch_datacite,
    "zenodo": fetch_zenodo,
    "huggingface": fetch_huggingface,
    "lever": fetch_lever,
    "wdc": fetch_wdc,
}

__all__ = [
    "FETCHERS",
    "fetch_datacite",
    "fetch_huggingface",
    "fetch_lever",
    "fetch_wdc",
    "fetch_zenodo",
]
