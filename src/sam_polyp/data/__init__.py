"""Data loading, manifest verification, and leak-free splits."""

from sam_polyp.data.dataset import PolypSplitDataset
from sam_polyp.data.downloader import (
    compute_sha256,
    download_from_huggingface,
    extract_canonical_dataset,
    verify_zip_checksums,
)
from sam_polyp.data.manifest import (
    compute_dhash64,
    generate_leak_free_splits,
    inspect_archives_to_manifest,
)

__all__ = [
    "PolypSplitDataset",
    "compute_dhash64",
    "compute_sha256",
    "download_from_huggingface",
    "extract_canonical_dataset",
    "generate_leak_free_splits",
    "inspect_archives_to_manifest",
    "verify_zip_checksums",
]
