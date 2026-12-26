"""GCM S2S Product subpackage initialization.

This subpackage contains modules for generating post-processed probability products,
ensemble mean and standard deviation statistics, spatial point extraction to CSV, and retention cleanup.
"""

from .run_s2s_product import create_s2s_product

__all__ = [ "create_s2s_product" ]