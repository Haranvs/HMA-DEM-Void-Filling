@echo off
REM ============================================================
REM  IIT Jammu Void Fill — Windows One-Click Setup and Run
REM  Run this file by double-clicking it OR from Command Prompt
REM ============================================================

echo.
echo ============================================================
echo  IIT Jammu DEM Void Fill — Windows Setup
echo ============================================================
echo.

REM ── Check Python ────────────────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found.
    echo Please install Python 3.12 from https://www.python.org/downloads/
    echo Make sure to tick "Add Python to PATH" during installation.
    pause
    exit /b 1
)
echo Python found:
python --version

REM ── Create folder structure ─────────────────────────────────
if not exist "icesat2_468" mkdir icesat2_468
if not exist "data_s2_tile468" mkdir data_s2_tile468

REM ── Create virtual environment if needed ────────────────────
if not exist ".venv312\Scripts\activate.bat" (
    echo.
    echo Creating Python virtual environment...
    python -m venv .venv312
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo Virtual environment created.
)

REM ── Activate virtual environment ────────────────────────────
call .venv312\Scripts\activate.bat
echo Virtual environment activated.

REM ── Install/upgrade packages ────────────────────────────────
echo.
echo Installing required Python packages (first run takes 5-10 min)...
echo.

pip install --upgrade pip --quiet

REM Try rasterio normally first
pip install rasterio --quiet
if errorlevel 1 (
    echo Normal rasterio install failed — trying pre-built Windows wheel...
    pip install rasterio --find-links https://github.com/cgohlke/geospatial-wheels/releases/tag/v2024.2.18 --quiet
)

pip install scipy scikit-learn h5py pandas numpy requests --quiet
pip install earthaccess pystac-client planetary-computer --quiet

echo.
echo All packages installed.

REM ── Set API keys ────────────────────────────────────────────
echo.
echo ============================================================
echo  CREDENTIALS SETUP
echo ============================================================
echo.
echo You need:
echo   1. NASA Earthdata account (free) for HMA DEM + ICESat-2 download
echo      Sign up: https://urs.earthdata.nasa.gov/users/new
echo.
echo   2. OpenTopography key (already set below — uses demo key if blank)
echo      Your key: df54f0105307e5912413b484f7099780
echo.

REM Set OpenTopography key
set OPENTOPO_KEY=df54f0105307e5912413b484f7099780

REM Check if Earthdata credentials are already set
if "%EARTHDATA_USERNAME%"=="" (
    echo Enter your NASA Earthdata username:
    set /p EARTHDATA_USERNAME="> "
)
if "%EARTHDATA_PASSWORD%"=="" (
    echo Enter your NASA Earthdata password:
    set /p EARTHDATA_PASSWORD="> "
)

echo.
echo Using Earthdata username: %EARTHDATA_USERNAME%
echo.

REM ── Check script file ───────────────────────────────────────
if not exist "tile468_jammu_void_fill.py" (
    echo ERROR: tile468_jammu_void_fill.py not found in this folder.
    echo Please copy tile468_jammu_void_fill.py into:
    echo   %CD%
    echo Then run this batch file again.
    pause
    exit /b 1
)

REM ── Run the void fill script ────────────────────────────────
echo ============================================================
echo  Starting void fill pipeline...
echo  This will download ~1.5 GB of data then run for ~20 min.
echo  Do NOT close this window.
echo ============================================================
echo.

python tile468_jammu_void_fill.py

echo.
if errorlevel 1 (
    echo.
    echo ERROR: Script failed. See error messages above.
    echo Common fixes:
    echo   - Wrong Earthdata password: re-run and enter correct credentials
    echo   - No internet: connect to internet and re-run
    echo   - rasterio install error: run the pip command in fix_rasterio.bat
) else (
    echo ============================================================
    echo  DONE! Output files created:
    echo    tile468_DSF_ALOS.tif
    echo    tile468_GBM15_ALOS.tif
    echo    tile468_GBM20_ALOS.tif
    echo ============================================================
)
echo.
pause
