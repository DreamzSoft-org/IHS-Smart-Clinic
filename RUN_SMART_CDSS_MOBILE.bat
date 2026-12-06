@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title SMART Clinic - Mobile / LAN

rem ------------------------------------------------------------------
rem Starts the SAME portal as RUN_SMART_CDSS.bat, but bound to all
rem network interfaces so a phone or tablet on the same Wi-Fi can open
rem it. The normal launcher stays local-only for safety.
rem
rem Run RUN_SMART_CDSS.bat once first so the .venv and packages exist.
rem ------------------------------------------------------------------

set "SMART_PORT=8503"
set "PYTHON=%CD%\.venv\Scripts\python.exe"
set "SMART_APP=%CD%\app_patient_diagnostics_fixed.py"
set "SMART_URL=http://127.0.0.1:%SMART_PORT%"

if not exist "%PYTHON%" goto :no_venv
if not exist "%SMART_APP%" goto :no_app

set "LAN_IP="
for /f "delims=" %%I in ('powershell -NoProfile -Command "$c = Get-NetIPConfiguration -ErrorAction SilentlyContinue; $a = $c.Where({ $_.IPv4DefaultGateway -ne $null -and $_.IPv4Address -ne $null }); $a[0].IPv4Address.IPAddress"') do set "LAN_IP=%%I"

echo ============================================================
echo                SMART CLINIC - MOBILE MODE
echo ============================================================
echo.
echo This computer / desktop browser:
echo   %SMART_URL%
if defined LAN_IP (
    echo.
    echo Phone or tablet on the same Wi-Fi:
    echo   http://%LAN_IP%:%SMART_PORT%
) else (
    echo.
    echo Could not detect a LAN address. Run ipconfig and use the
    echo IPv4 address of this PC with port %SMART_PORT%.
)
echo.
echo If Windows Firewall asks, allow Python on private networks.
echo Press Ctrl+C in this window to stop the server.
echo.

start "" "%SMART_URL%"
"%PYTHON%" -m streamlit run "%SMART_APP%" --server.address 0.0.0.0 --server.port %SMART_PORT% --server.headless true --browser.gatherUsageStats false
exit /b 0

:no_venv
echo ERROR: The local Python environment was not found.
echo Run RUN_SMART_CDSS.bat once to create it, then run this file.
pause
exit /b 1

:no_app
echo ERROR: Main application file is missing:
echo   %SMART_APP%
pause
exit /b 1
