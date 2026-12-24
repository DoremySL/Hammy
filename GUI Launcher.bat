@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

echo ============================================================
echo  Hammy - GUI Launcher
echo ============================================================
echo.

set "ROOT=%~dp0"
set "APP=!ROOT!gui_app\app.py"

if not exist "!ROOT!_workspace\temp" mkdir "!ROOT!_workspace\temp"
set "TMP=!ROOT!_workspace\temp"
set "TEMP=!ROOT!_workspace\temp"

if exist "!APP!" goto :find_python
echo [ERROR] GUI entry not found: !APP!
pause
exit /b 1

:find_python
set "PY_CMD="

if exist "!ROOT!python\pythonw.exe" (
    set "PY_CMD=!ROOT!python\pythonw.exe"
    echo [INFO] Using portable pythonw: !PY_CMD!
    goto :check_python
)
if exist "!ROOT!python\python.exe" (
    set "PY_CMD=!ROOT!python\python.exe"
    echo [WARN] pythonw.exe not found, using python.exe: !PY_CMD!
    goto :check_python
)

echo [INFO] Portable python not found, searching system PATH...
for %%N in (pythonw python python3) do (
    if not defined PY_CMD (
        for /f "delims=" %%I in ('where %%N 2^>nul') do (
            if not defined PY_CMD (
                "%%I" -c "import sys" >nul 2>nul && set "PY_CMD=%%I"
            )
        )
    )
)
if not defined PY_CMD goto :no_python

:check_python
"!PY_CMD!" -c "import sys" >nul 2>nul
if errorlevel 1 goto :bad_python
echo [INFO] Python ready: !PY_CMD!
goto :run

:no_python
echo [ERROR] Python not found.
echo        Please install Python 3.11+ or place a portable python
echo        at !ROOT!python\python.exe
echo.
pause
exit /b 1

:bad_python
echo [ERROR] Python interpreter is not usable: !PY_CMD!
echo        It may be the Microsoft Store stub. Install a real Python,
echo        or place a portable python at !ROOT!python\python.exe
echo.
pause
exit /b 1

:run
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set "PYTHONNET_RUNTIME="

set "READY_FLAG=%TEMP%\hammy_gui_ready.flag"
set "CRASH_LOG=%TEMP%\hammy_gui_crash.log"
if exist "!READY_FLAG!" del /q "!READY_FLAG!" >nul 2>nul
if exist "!CRASH_LOG!" move /y "!CRASH_LOG!" "%TEMP%\hammy_gui_crash.prev.log" >nul 2>nul

echo Starting GUI, please wait...
echo.
rem No /min: its minimize state propagates to the GUI main window
start "" "!PY_CMD!" "!APP!"

set /a WAITED=0
:wait_ready
if exist "!READY_FLAG!" goto :ready
if exist "!CRASH_LOG!" goto :crashed
timeout /t 1 /nobreak >nul
set /a WAITED+=1
if !WAITED! lss 60 goto :wait_ready
echo [WARN] GUI did not signal ready within 60s.
echo If no window appeared, check crash log: !CRASH_LOG!
timeout /t 8 >nul
exit /b 1

:crashed
echo [ERROR] GUI crashed during startup. See crash log: !CRASH_LOG!
pause
exit /b 1

:ready
echo GUI started.
exit /b 0
