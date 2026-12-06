"""CLI entry point for downloading, auditing, extracting, and verifying polyp datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sam_polyp.data.downloader import (
    download_from_huggingface,
    extract_canonical_dataset,
    verify_zip_checksums,
)
from sam_polyp.data.manifest import generate_leak_free_splits, inspect_archives_to_manifest
from sam_polyp.utils.config import load_config


def write_checksums_file(
    zip_sha256: dict[str, str],
    split_sha256: dict[str, str],
    out_path: str | Path,
) -> None:
    """Write deterministic LF SHA256 checksum manifest covering archives and split CSV files."""
    lines: list[str] = ["# Dataset archive SHA256 checksums"]
    for name in sorted(zip_sha256):
        lines.append(f"{zip_sha256[name]}  archives/{name}")
    lines.append("")
    lines.append("# Versioned split CSV SHA256 checksums")
    for name in sorted(split_sha256):
        lines.append(f"{split_sha256[name]}  splits/{name}")
    Path(out_path).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit SAM-Polyp datasets.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to datasets YAML config.")
    parser.add_argument("--source", choices=["hf", "local"], default="local", help="Download from HF Hub or read local zips.")
    parser.add_argument("--zip-dir", required=True, help="Directory holding (or receiving) raw dataset zips.")
    parser.add_argument("--out-dir", default=None, help="If set, extract canonical `<out-dir>/<dataset>/{images,masks}`.")
    parser.add_argument("--splits-dir", default="splits", help="Directory for generated split CSVs and audit reports.")
    parser.add_argument("--build-splits", action="store_true", help="Recompute master manifest, duplicate audit, and split CSVs.")
    parser.add_argument("--hf-token", default=None, help="Optional Hugging Face access token.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    expected_sha = {info["archive"]: info["sha256"] for info in cfg["datasets"].values()}
    zip_dir = Path(args.zip_dir)

    if args.source == "hf":
        download_from_huggingface(
            repo_id=cfg["huggingface_repo"],
            target_zip_dir=zip_dir,
            filenames=list(expected_sha.keys()),
            token=args.hf_token,
        )

    verified_zips = verify_zip_checksums(zip_dir, expected_sha)
    print(f"Verified SHA256 checksums for {len(verified_zips)} archives.")

    if args.build_splits:
        master_df, audit = inspect_archives_to_manifest(zip_dir, cfg)
        splits_dir = Path(args.splits_dir)
        splits_dir.mkdir(parents=True, exist_ok=True)
        (splits_dir / "duplicate_audit_report.json").write_bytes(
            (json.dumps(audit, indent=2) + "\n").encode("utf-8")
        )
        split_summary = generate_leak_free_splits(master_df, splits_dir, cfg)
        write_checksums_file(
            verified_zips,
            split_summary["split_csv_sha256"],
            splits_dir / "checksums.sha256",
        )
        print("Split generation complete:")
        print(json.dumps({k: v for k, v in split_summary.items() if k != "split_csv_sha256"}, indent=2))

    if args.out_dir is not None:
        thresh = int(cfg["preprocessing"]["mask_binarize_threshold"])
        for ds_key, info in cfg["datasets"].items():
            stats = extract_canonical_dataset(
                zip_path=zip_dir / info["archive"],
                dataset_name=ds_key,
                out_dir=args.out_dir,
                mask_binarize_threshold=thresh,
            )
            print("Extracted:", stats)


if __name__ == "__main__":
    main()
