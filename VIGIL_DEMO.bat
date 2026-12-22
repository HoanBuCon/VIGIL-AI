@echo off
:: =====================================================================
::  VIGIL AI - start the whole system for a demo (double-click).
::
::  Starts VIGIL Hub (website + VIGIL Classroom + VIGIL One analysis)
::  and the VIGIL One candidate app, through start_vigil.bat / vigil.py,
::  on the clean demo database data\vigil_demo.db (scripts\seed_demo.py).
::  Before that it checks: code branch, AC power, ffmpeg, a free port.
::
::  Options are passed through, e.g.:
::      VIGIL_DEMO.bat --sim       VIGIL One without a webcam (simulated)
::      VIGIL_DEMO.bat --hub-only  only the website (no candidate app)
::      VIGIL_DEMO.bat --reset     rebuild the clean demo database first
::                                 (the old one is kept as a backup in data\)
::  Stop everything: Ctrl+C in this window.
:: =====================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title VIGIL AI - DEMO

:: --reset is ours; every other option goes to vigil.py
set "RESET="
set "ARGS="
:next_arg
if "%~1"=="" goto args_done
if /i "%~1"=="--reset" (set "RESET=1") else (set ARGS=!ARGS! %1)
shift
goto next_arg
:args_done
echo.
echo  ================================================
echo     VIGIL AI - KHOI DONG HE THONG DEMO
echo     VIGIL Classroom + VIGIL One + Hub
echo  ================================================
echo.

:: ---- 1. Code version: the demo should run the DEV branch (newest tested code)
set "BRANCH="
set "COMMIT="
for /f "delims=" %%b in ('git rev-parse --abbrev-ref HEAD 2^>nul') do set "BRANCH=%%b"
for /f "delims=" %%c in ('git log -1 "--format=%%h %%cd" --date^=short 2^>nul') do set "COMMIT=%%c"
if defined BRANCH (
    echo  [1/4] Ma nguon: nhanh !BRANCH!, commit !COMMIT!
    if /i not "!BRANCH!"=="DEV" (
        echo        CANH BAO: dang khong o nhanh DEV ^(ban moi nhat da kiem thu^).
        echo        Chuyen nhanh: git checkout DEV
    )
) else (
    echo  [1/4] Ma nguon: khong doc duoc git ^(bo qua^)
)

:: ---- 2. AC power: on battery the GPU slows down several times
set "ONBATTERY="
for /f %%s in ('powershell -NoProfile -Command "$b = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue; if ($b -and $b.BatteryStatus -eq 1) { 'BATTERY' }"') do set "ONBATTERY=%%s"
if defined ONBATTERY (
    echo  [2/4] Nguon dien: DANG CHAY PIN - hay cam sac, GPU se cham hon nhieu lan.
) else (
    echo  [2/4] Nguon dien: OK
)

:: ---- 3. ffmpeg: needed to play incident clips in the browser
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo  [3/4] ffmpeg: KHONG TIM THAY - clip su co co the khong phat duoc tren web.
) else (
    echo  [3/4] ffmpeg: OK
)

:: ---- 4. Port: 8000, unless another program ^(not VIGIL^) holds it
set "PORT=8000"
set "PORT_ARG="
echo !ARGS! | findstr /i /c:"--port" >nul && set "PORT_ARG=1"
if not defined PORT_ARG (
    netstat -ano | findstr /r /c:":8000 .*LISTENING" >nul
    if not errorlevel 1 (
        curl -s -m 2 http://127.0.0.1:8000/health 2>nul | findstr /c:"build" >nul
        if errorlevel 1 set "PORT=8001"
    )
    echo  [4/4] Cong web: !PORT!
) else (
    echo  [4/4] Cong web: theo tuy chon --port
)

echo.
if defined RESET (
    echo  Dung lai database demo sach ^(ban cu duoc giu lam backup^) ...
    set "PY=venv\Scripts\python.exe"
    if not exist "!PY!" set "PY=.venv\Scripts\python.exe"
    "!PY!" scripts\seed_demo.py --fresh
    if errorlevel 1 (
        echo  Khong dung lai duoc database demo.
        pause
        exit /b 1
    )
    echo.
)

echo  Huong dan demo:
echo   - Website giam thi : http://localhost:!PORT!/  ^(tu mo trinh duyet^)
echo   - Classroom Live   : trang /demo, chon phong CLASSROOM-01 / 02 / 03
echo   - VIGIL One        : cua so app thi sinh, ma vao thi DTC + ma thi sinh + PIN ^(xem scripts\seed_demo.py^)
echo   - Dung he thong    : Ctrl+C trong cua so nay
echo.

if defined PORT_ARG (
    call "%~dp0start_vigil.bat" --demo !ARGS!
) else (
    call "%~dp0start_vigil.bat" --demo --port !PORT! !ARGS!
)
endlocal & exit /b %ERRORLEVEL%
