"""
CLI Utility: Apply Best Tmax Correction Model
---------------------------------------------
Skrip mandiri untuk memuat model terbaik dari 'best_model_tmax/'
dan melakukan inferensi suhu maksimum terkoreksi pada dataset stasiun atau grid Pekalongan.
"""

import os
import sys
import pickle
import argparse
import polars as pl
from pathlib import Path

try:
    from .model_config import (
        BEST_MODEL_DIR,
        DEFAULT_DATA_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_TMAX_CORRECTED_PATH,
        TmaxPredictorWrapper,
        load_tabular_data,
        resolve_file_path
    )
except (ImportError, ValueError):
    from model_config import (
        BEST_MODEL_DIR,
        DEFAULT_DATA_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_TMAX_CORRECTED_PATH,
        TmaxPredictorWrapper,
        load_tabular_data,
        resolve_file_path
    )


def apply_model(
    input_path: str,
    output_path: str,
    model_dir: str = BEST_MODEL_DIR,
    target_column: str = "mswx_tmax_corrected"
):
    inp_p = resolve_file_path(input_path)
    if not os.path.exists(inp_p):
        raise FileNotFoundError(f"Input file tidak ditemukan: {input_path}")

    # Cari model pkl
    model_file = os.path.join(model_dir, "Ensemble_Tmax_Correction_Model.pkl")
    if not os.path.exists(model_file):
        cand = [os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith(".pkl")]
        if cand:
            model_file = cand[0]
        else:
            raise FileNotFoundError(f"Model pickle tidak ditemukan di: {model_dir}")

    print(f"[*] Memuat model dari: {model_file}")
    with open(model_file, "rb") as f:
        wrapper: TmaxPredictorWrapper = pickle.load(f)

    print(f"[*] Memuat input data: {inp_p}")
    df = load_tabular_data(inp_p)

    print(f"[*] Menjalankan inferensi model pada {len(df)} baris data...")
    preds = wrapper.predict(df)

    df_out = df.with_columns(
        pl.Series(target_column, preds).cast(pl.Float64)
    )

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix == ".parquet" or not out_p.suffix:
        df_out.write_parquet(out_p.with_suffix(".parquet"), compression="zstd")
    if out_p.suffix == ".csv":
        df_out.write_csv(out_p)

    print(f"[✓] Inferensi selesai! Output tersimpan di: {output_path} ({len(df_out)} baris)")
    return df_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply Best Tmax Bias Correction Model")
    parser.add_argument("--input", type=str, required=True, help="Path ke input dataset (CSV/Parquet)")
    parser.add_argument("--output", type=str, required=True, help="Path ke output dataset (CSV/Parquet)")
    parser.add_argument("--model-dir", type=str, default=BEST_MODEL_DIR, help="Direktori best model")
    parser.add_argument("--target-col", type=str, default="mswx_tmax_corrected", help="Nama kolom output")

    args = parser.parse_args()
    apply_model(
        input_path=args.input,
        output_path=args.output,
        model_dir=args.model_dir,
        target_column=args.target_col
    )
