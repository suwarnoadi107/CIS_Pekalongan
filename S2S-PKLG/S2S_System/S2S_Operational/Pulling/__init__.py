"""GCM S2S Pulling subpackage initialization.

This subpackage manages CDS API connections for downloading raw GRIB S2S forecast data,
preprocessing GRIB files into NetCDF format, concatenating ensemble members, and purging raw files.
"""

from .run_pulling import run_pulling

__all__ = [ "run_pulling" ]