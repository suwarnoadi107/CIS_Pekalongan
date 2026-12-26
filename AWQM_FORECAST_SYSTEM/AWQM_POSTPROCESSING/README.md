# AWQM_POSTPROCESSING (Forecast Subsystem)

Sub-sistem koreksi bias pasca-prediksi (post-processing) untuk ramalan 10-hari ($t+1 \dots t+10$).

## Komponen
1. `OUTPUT_FIRST_MODEL/`:
   - `generate_first_model_output.py`: Menghasilkan prediksi historis raw model untuk 10 lead times.
   - `align_first_model_output.py`: Menyelaraskan waktu verifikasi target $T+h$ hari.
2. `MODEL_CORRECTION/`:
   - `train_correction_models.py`: Pelatihan pendekatan Direct ($y = \text{actual}$).
3. `MODEL_CORRECTION_ERROR_APPROACH/`:
   - `train_error_approach_models.py`: Pelatihan pendekatan Error/Residual ($e = \text{actual} - \text{predicted}$).
4. `compare_correction_approaches.py`:
   - Turnamen head-to-head granular (Direct vs Error vs Champion vs Passthrough).
   - Otomatis men-deploy model pemenang ke `AWQM_FORECAST/CORRECTION_MODEL/`.
5. `version_manager.py`:
   - Backup otomatis model aktif ke archive dan deployment metadata versi baru.
