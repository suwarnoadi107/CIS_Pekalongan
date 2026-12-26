"""
Error handler module for AWQM_FORECAST.
Catches pipeline exceptions, logs detailed diagnostics, and ensures operational continuity.
"""

import os
import sys
import logging
import traceback
from datetime import datetime

logger = logging.getLogger("AWQM_Forecast_ErrorHandler")

def handle_pipeline_error(
    exception: Exception,
    pipeline_step: str = "Forecast Execution",
    station: str = "Unknown",
    variable: str = "Unknown"
):
    """
    Handle errors gracefully, log full traceback and return summary.
    """
    err_msg = str(exception)
    tb_str = traceback.format_exc()

    logger.error(f"[PIPELINE ERROR] Step: {pipeline_step} | Station: {station} | Var: {variable}")
    logger.error(f"Message: {err_msg}")
    logger.error(tb_str)

    print(f"\n❌ [ERROR] {pipeline_step} failed for {station} - {variable}: {err_msg}")
    return {
        "status": "ERROR",
        "step": pipeline_step,
        "station": station,
        "variable": variable,
        "error": err_msg,
        "timestamp": datetime.now().isoformat()
    }
