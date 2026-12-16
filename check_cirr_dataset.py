#!/usr/bin/env python
"""
Check whether the local CIRR dataset matches the paths and JSON schema
expected by CLIP4Cir's src/data_utils.py.

Save this file in the CLIP4Cir project root, next to the src/ folder.
Run:
    python check_cirr_dataset.py

Optional deeper image decoding check:
    python check_cirr_dataset.py --verify-images
"""

import argparse
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "cirr_dataset"
SPLITS = ("train", "val", "test1")


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing JSON file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Open and verify every mapped image; this can take longer.",
    )
    args = parser.parse_args()

    print("=" * 68)
    print("CLIP4Cir / CIRR dataset check")
    print(f"Project root: {ROOT}")
    print(f"Dataset root: {DATASET}")
    print("=" * 68)

    if not DATASET.is_dir():
        raise SystemExit(f"[FAIL] Dataset directory not found: {DATASET}")

    total_mapped = 0
    total_missing = 0
    total_referenced = 0
    all_errors = []

    for split in SPLITS:
        print(f"\n--- Split: {split} ---")
        caption_path = DATASET / "cirr" / "captions" / f"cap.rc2.{split}.json"
        mapping_path = DATASET / "cirr" / "image_splits" / f"split.rc2.{split}.json"

        try:
            triplets = load_json(caption_path)
            name_to_relpath = load_json(mapping_path)
        except Exception as exc:
            all_errors.append(f"{split}: cannot load JSON: {exc}")
            print(f"[FAIL] {exc}")
            continue

        if not isinstance(triplets, list):
            all_errors.append(f"{split}: captions JSON is not a list")
            print("[FAIL] captions JSON should contain a list")
            continue

        if not isinstance(name_to_relpath, dict):
            all_errors.append(f"{split}: image_splits JSON is not a dictionary")
            print("[FAIL] image_splits JSON should contain a dictionary")
            continue

        print(f"Caption records: {len(triplets):,}")
        print(f"Image path mappings: {len(name_to_relpath):,}")

        # Collect image identifiers used by the dataset records.
        referenced_names = set()
        malformed_records = 0

        for index, item in enumerate(triplets):
            if not isinstance(item, dict):
                malformed_records += 1
                continue

            for field in ("reference",):
                value = item.get(field)
                if isinstance(value, str):
                    referenced_names.add(value)
                else:
                    malformed_records += 1

            if split in ("train", "val"):
                value = item.get("target_hard")
                if isinstance(value, str):
                    referenced_names.add(value)
                else:
                    malformed_records += 1

            # The validation/test code uses img_set.members.
            if split in ("val", "test1"):
                members = item.get("img_set", {}).get("members", [])
                if isinstance(members, list):
                    referenced_names.update(x for x in members if isinstance(x, str))
                else:
                    malformed_records += 1

            if split == "test1" and not isinstance(item.get("pairid"), (str, int)):
                malformed_records += 1

        total_referenced += len(referenced_names)
        print(f"Unique image IDs referenced by captions: {len(referenced_names):,}")

        missing_keys = sorted(referenced_names - set(name_to_relpath.keys()))
        if missing_keys:
            message = (
                f"{split}: {len(missing_keys)} caption image IDs are absent "
                f"from image_splits; examples: {missing_keys[:5]}"
            )
            all_errors.append(message)
            print(f"[FAIL] {message}")
        else:
            print("[OK] All caption image IDs have image_splits entries.")

        if malformed_records:
            message = f"{split}: {malformed_records} missing/malformed required fields"
            all_errors.append(message)
            print(f"[WARN] {message}")

        # Check every image path listed in image_splits, not only caption references.
        missing_paths = []
        bad_images = []
        checked_images = 0

        for image_id, relative_path in name_to_relpath.items():
            if not isinstance(relative_path, str):
                missing_paths.append((image_id, repr(relative_path)))
                continue

            image_path = (DATASET / relative_path).resolve()

            # Prevent malformed paths from escaping cirr_dataset.
            try:
                image_path.relative_to(DATASET.resolve())
            except ValueError:
                missing_paths.append((image_id, relative_path))
                continue

            if not image_path.is_file():
                missing_paths.append((image_id, relative_path))
                continue

            checked_images += 1

            if args.verify_images:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except Exception as exc:
                    bad_images.append((image_id, relative_path, str(exc)))

        total_mapped += len(name_to_relpath)
        total_missing += len(missing_paths)

        print(f"Existing image files: {checked_images:,}/{len(name_to_relpath):,}")

        if missing_paths:
            message = (
                f"{split}: {len(missing_paths)} mapped image paths do not exist; "
                f"examples: {missing_paths[:5]}"
            )
            all_errors.append(message)
            print(f"[FAIL] {message}")
        else:
            print("[OK] All mapped image paths exist.")

        if args.verify_images:
            if bad_images:
                message = f"{split}: {len(bad_images)} images failed PIL verification"
                all_errors.append(message)
                print(f"[FAIL] {message}; examples: {bad_images[:3]}")
            else:
                print("[OK] All mapped images passed PIL verification.")

    print("\n" + "=" * 68)
    print("SUMMARY")
    print(f"Total image path mappings: {total_mapped:,}")
    print(f"Unique caption-referenced image IDs: {total_referenced:,}")
    print(f"Missing mapped image files: {total_missing:,}")

    if all_errors:
        print(f"Result: CHECK FAILED / WARNINGS ({len(all_errors)} issue(s))")
        for error in all_errors:
            print(f" - {error}")
        raise SystemExit(1)

    print("Result: BASIC DATASET CHECK PASSED")
    print("Note: This checks JSON structure, referenced IDs, and mapped file existence.")
    print("It does not prove that the dataset is identical to the original release.")
    print("=" * 68)


if __name__ == "__main__":
    main()
