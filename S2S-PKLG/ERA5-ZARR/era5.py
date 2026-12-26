import os
from pathlib import Path
import xarray as xr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ENV_CANDIDATES = (
    _SCRIPT_DIR / ".env",
    _SCRIPT_DIR.parent / "S2S_System" / ".env",
    _SCRIPT_DIR.parents[1] / ".env",
)

try:
    from dotenv import load_dotenv
    for _env_path in _ENV_CANDIDATES:
        if _env_path.exists():
            load_dotenv(_env_path, override=False)
except ImportError:
    for _env_path in _ENV_CANDIDATES:
        if _env_path.exists():
            for _line in _env_path.read_text(encoding="utf-8").splitlines():
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _v = _line.split("=", 1)
                    os.environ.setdefault(_k.strip(), _v.strip().strip("'\""))

API_DATAHUB = os.getenv("API_DATAHUB", "").strip()
EDH_BASE_URL = os.getenv(
    "EDH_BASE_URL",
    "https://data.earthdatahub.destine.eu/era5/era5-single-levels-atmosphere-v0.zarr",
).strip()

if not API_DATAHUB:
    raise ValueError("API_DATAHUB belum dikonfigurasi. Isi API_DATAHUB pada berkas .env.")

_edh_url_no_scheme = EDH_BASE_URL.replace("https://", "", 1).replace("http://", "", 1)

xr.open_dataset(
    f"https://edh:{API_DATAHUB}@{_edh_url_no_scheme}",
    chunks={},
    engine="zarr",
)
