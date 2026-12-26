#!/usr/bin/env python3
"""Pre-push security, credential, and large-file audit for CIS_Pekalongan GitHub repo."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_FILENAMES = {
    ".env",
    ".cdsapirc",
    ".ecmwfapirc",
    ".netrc",
    ".copernicusmarine-credentials",
}
FORBIDDEN_EXTS = {
    ".pem", ".key", ".p12", ".pfx",
    ".pth", ".pt", ".pkl", ".joblib", ".onnx",
    ".nc", ".nc4", ".grib", ".grib2", ".h5", ".hdf5", ".tif", ".tiff",
}
ALLOW_REL_FILES = {
    "S2S-PKLG/S2S_System/S2S_Operational/Predict/Shared/Dataset/_DATA_TOPO.parquet",
}
TEXT_EXTS = {
    ".py", ".sh", ".bash", ".md", ".txt", ".cron", ".json",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".ipynb", ".example",
}

SECRET_PATTERNS = [
    ("edh_personal_access_token", re.compile(r"edh_pat_[A-Za-z0-9_\-]{10,}")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("personal_rclone_remote", re.compile(r"adwar:|File AS in pi mail", re.I)),
    (
        "hardcoded_credential_assignment",
        re.compile(
            r"(?:CDS_API_KEY|API_DATAHUB|MARINE_KEY|WUNDERGROUND_API_KEY|WUNDERGROUND_FORECAST_API_KEY)\s*=\s*['\"]([A-Za-z0-9_\-:.]{16,})['\"]"
        ),
    ),
]

PLACEHOLDER_HINTS = ("<", ">", "example", "anda", "your_", "placeholder", "xxxx", "00000000", "dummy")


def get_files_to_scan(root: Path, staged_only: bool) -> list[Path]:
    if staged_only:
        res = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        return [root / line.strip() for line in res.stdout.splitlines() if line.strip()]

    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for fn in filenames:
            files.append(Path(dirpath) / fn)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit keamanan & batas ukuran file repo GitHub CIS_Pekalongan.")
    parser.add_argument("--staged-only", action="store_true", help="Hanya periksa file yang sedang di-stage git.")
    parser.add_argument("--max-mb", type=float, default=50.0, help="Batas maksimum ukuran file dalam MB (default: 50).")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Check nested .git directories
    if not args.staged_only:
        for dirpath, dirnames, _ in os.walk(root):
            rel = Path(dirpath).relative_to(root)
            if ".git" in dirnames and str(rel) != ".":
                errors.append(f"[NESTED_GIT] {rel / '.git'}")
                dirnames.remove(".git")
            elif str(rel) == "." and ".git" in dirnames:
                dirnames.remove(".git")

    # 2. Inspect files
    files = get_files_to_scan(root, args.staged_only)
    max_bytes = int(args.max_mb * 1024 * 1024)

    for fp in files:
        if not fp.exists() and not fp.is_symlink():
            continue
        rel = fp.relative_to(root).as_posix()

        if fp.is_symlink() and not fp.exists():
            errors.append(f"[BROKEN_SYMLINK] {rel}")
            continue

        fname = fp.name
        ext = fp.suffix.lower()

        # Forbidden credential files
        if (
            fname in FORBIDDEN_FILENAMES
            or (fname.startswith(".env") and not fname.endswith(".example"))
            or (fname.startswith(".cdsapirc") and not fname.endswith(".example"))
        ):
            errors.append(f"[CREDENTIAL_FILE] {rel}")
            continue

        # Forbidden heavy data/model extensions
        if ext in FORBIDDEN_EXTS and rel not in ALLOW_REL_FILES:
            errors.append(f"[FORBIDDEN_BINARY] {rel}")

        # Size limit
        try:
            sz = fp.stat().st_size
        except OSError:
            continue
        if sz >= max_bytes:
            errors.append(f"[TOO_LARGE] {rel} ({sz / 1024 / 1024:.2f} MB >= {args.max_mb} MB)")
        elif sz >= 10 * 1024 * 1024:
            warnings.append(f"[LARGE_FILE] {rel} ({sz / 1024 / 1024:.2f} MB)")

        # Content secret scan
        if (ext in TEXT_EXTS or fname.endswith(".example")) and sz <= 3 * 1024 * 1024:
            if rel == "scripts/audit_repo_security.py":
                continue
            try:
                content = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for pname, pat in SECRET_PATTERNS:
                for m in pat.finditer(content):
                    val = m.group(0)
                    if any(h in val.lower() for h in PLACEHOLDER_HINTS):
                        continue
                    errors.append(f"[SECRET_PATTERN:{pname}] {rel}")
                    break

    print(f"=== CIS_Pekalongan Repo Security Audit ({len(files)} files checked) ===")
    if warnings:
        print(f"\nWarnings ({len(warnings)}):")
        for w in warnings:
            print(f"  {w}")
    if errors:
        print(f"\nERRORS FOUND ({len(errors)}):")
        for e in errors:
            print(f"  {e}")
        return 1

    print("\n[PASS] Tidak ditemukan kredensial bocor, nested .git, broken symlink, maupun file raksasa!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
