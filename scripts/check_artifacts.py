#!/usr/bin/env python3
"""Verifikasi kelengkapan dataset besar & bobot model eksternal berdasarkan artifacts_manifest.json."""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Cek kelengkapan artefak eksternal CIS_Pekalongan.")
    parser.add_argument(
        "--tier",
        choices=["operational", "full"],
        default="operational",
        help="Tier yang diperiksa: 'operational' (inferensi harian) atau 'full' (termasuk retraining).",
    )
    args = parser.parse_args()

    cis_root = Path(__file__).resolve().parent.parent
    manifest_path = cis_root / "artifacts_manifest.json"
    if not manifest_path.is_file():
        print(f"[ERROR] Manifest tidak ditemukan: {manifest_path}", file=sys.stderr)
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed_tiers = {"operational"} if args.tier == "operational" else {"operational", "training"}

    print(f"=== Verifikasi Artefak Eksternal CIS_Pekalongan (tier={args.tier}) ===")
    print(f"Root: {cis_root}\n")

    ok_count = 0
    missing_count = 0

    for item in manifest.get("artifacts", []):
        if item.get("tier") not in allowed_tiers:
            continue
        rel_path = item["path"]
        target_dir = cis_root / rel_path
        patterns = item.get("expected_patterns", ["*"])

        matched_files = 0
        if target_dir.is_dir():
            for pat in patterns:
                matched_files += sum(
                    1 for p in target_dir.rglob(pat) if p.is_file() or p.is_symlink()
                )

        status = "OK     " if matched_files > 0 else "MISSING"
        if matched_files > 0:
            ok_count += 1
        else:
            missing_count += 1

        print(
            f"[{status}] ({item['tier']:<11}) {rel_path} "
            f"| found={matched_files} | est={item.get('approx_size', '-')}"
        )

    print(f"\nRingkasan: {ok_count} tersedia, {missing_count} belum diunduh.")
    if missing_count > 0:
        print(
            "\nUntuk mengunduh artefak yang belum tersedia:\n"
            f"  bash scripts/sync_artifacts.sh pull --tier {args.tier}\n"
            "Lihat panduan lengkap di DATA_AND_MODELS.md."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
