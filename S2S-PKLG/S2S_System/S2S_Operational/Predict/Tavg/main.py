"""Main execution script for the S2S (Subseasonal-to-Seasonal) System pipeline.

This module orchestrates the complete workflow:
1. Performs network bandwidth test.
2. Runs S2S data pulling module.
3. Runs spatial downscaling module.
4. Generates S2S product statistics and probabilities.
"""

from datetime import datetime
import speedtest
import logging

from GCM_S2S_Pulling import run_pulling
from GCM_S2S_Downscale import run_downscale
from GCM_S2S_Product import create_s2s_product
from housekeeping import OperationalHousekeeper


def check_bandwidth():
    """Check internet download speed, upload speed, and ping latencies using Speedtest.

    Returns:
        tuple: (download_speed, upload_speed, ping)
            - download_speed (float or None): Download speed in Mbps.
            - upload_speed (float or None): Upload speed in Mbps.
            - ping (float or None): Ping latency in milliseconds.
            Returns (None, None, None) if an error occurs during testing.
    """
    try:
        print("Checking internet speed...")
        st = speedtest.Speedtest()

        st.get_best_server()

        download_speed = st.download() / 1_000_000  # Mbps
        upload_speed = st.upload() / 1_000_000  # Mbps
        ping = st.results.ping

        print(f"[Bandwidth] Download: {download_speed:.2f} Mbps")
        print(f"[Bandwidth] Upload  : {upload_speed:.2f} Mbps")
        print(f"[Bandwidth] Ping    : {ping:.2f} ms")

        return download_speed, upload_speed, ping

    except Exception as e:
        print(f"[Bandwidth] Error: {e}")
        return None, None, None

def main():
    """Execute the end-to-end S2S pipeline sequence with pre-check and housekeeping."""
    timenow = datetime.now()
    housekeeper = OperationalHousekeeper(log_retention_days=30, min_free_percent=15.0)

    # 1. Pre-flight System Check & Operational Housekeeping (Applied at the Start)
    print("\n--- [1/4] Pre-flight System Check & Operational Housekeeping ---")
    hk_summary = housekeeper.run_all()
    print(f"[*] {hk_summary['disk_status']['message']}")
    if not hk_summary["disk_status"]["is_healthy"]:
        print("[!] WARNING: Low disk space detected prior to data ingestion.")
    print(f"[*] Cleaned Expired Logs: {hk_summary['deleted_logs_count']} file(s)")
    print(f"[*] Cleaned Temporary & Orphan Artifacts: {hk_summary['deleted_temps_count']} file(s)")
    print(f"[*] Memory Reclaimed: GC run, CUDA VRAM cleared: {hk_summary['memory_status']['cuda_cleaned']}")

    try:
        import sys
        from pathlib import Path
        _root = Path(__file__).resolve().parent.parent
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))
        from cache_cleaner import clean_pre_execution_cache
        clean_pre_execution_cache(verbose=True, clean_cuda=True)
    except Exception:
        pass

    # 2. Bandwidth test
    print("\n--- [2/4] Network Bandwidth Assessment ---")
    download, upload, ping = check_bandwidth()
    if download is not None and download < 5:
        print("Warning: the network rate is slow.")

    try:
        # 3. Main Operational Pipeline Execution
        print("\n--- [3/4] Running Operational Pipeline ---")
        run_pulling(timenow=timenow)
        run_downscale(timenow=timenow)
        create_s2s_product(timenow=timenow)
        print("[+] Operational pipeline completed successfully!")

    finally:
        # 4. Post-run Final Cleanup & Memory Reclamation
        print("\n--- [4/4] Post-run Memory Reclamation & Cache Cleanup ---")
        post_summary = housekeeper.clean_memory()
        print(f"[*] Memory Finalized: GC collected, CUDA VRAM cleared: {post_summary['cuda_cleaned']}")


if __name__ == "__main__":
    main()

