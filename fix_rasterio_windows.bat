@echo off
REM Run this ONLY if rasterio failed to install via windows_setup_and_run.bat
echo Fixing rasterio on Windows using pre-built wheels...
call .venv312\Scripts\activate.bat
pip uninstall rasterio -y
pip install rasterio --find-links https://github.com/cgohlke/geospatial-wheels/releases/tag/v2024.2.18
echo Done. Now run windows_setup_and_run.bat again.
pause
