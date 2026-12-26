"""Environment variable loader utility for S2S System.

This module searches for and parses `.env` files upwards (from local subsystem
directory up to `S2S_System/.env` and root `CIS_Pekalongan/.env`) to populate
`os.environ` without requiring external third-party dependencies.
"""

import os
from pathlib import Path
from typing import Optional


def load_dotenv(env_path: Optional[Path] = None) -> bool:
    """Load environment variables from .env files into os.environ.

    Existing values in os.environ are never overwritten; nearer .env files
    take precedence over parent/root .env files.
    """
    if env_path and Path(env_path).exists():
        candidate_paths = [Path(env_path)]
    else:
        current = Path(__file__).resolve()
        candidate_paths = [p / ".env" for p in current.parents[:7]]
        cwd_env = Path.cwd() / ".env"
        if cwd_env not in candidate_paths:
            candidate_paths.append(cwd_env)

    loaded_any = False
    for p in candidate_paths:
        if p.exists() and p.is_file():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            key, val = line.split("=", 1)
                            key = key.strip()
                            val = val.strip().strip("'\"")
                            if key and key not in os.environ:
                                os.environ[key] = val
                loaded_any = True
            except Exception:
                pass
    return loaded_any


# Auto-load environment variables upon module import
load_dotenv()
