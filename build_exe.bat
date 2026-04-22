@echo off
setlocal

REM Build PhotoCollage.exe
REM Run this once; output will be in dist\PhotoCollage.exeR

cd /d "%~dp0"

where py >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python launcher ^("py"^) was not found.
    echo Install Python from https://www.python.org/ and enable "Add python.exe to PATH".
    goto :fail
)

echo [1/3] skipped.. 
echo [2/3] Building .exe...
py -m PyInstaller ^
    --onefile ^
    --windowed ^
    --name PhotoCollage ^
    collage.py
if errorlevel 1 goto :fail

echo [3/3] Done.
echo Executable: dist\PhotoCollage.exe
goto :end

:fail
echo.
echo Build failed. See errors above.

:end
pause
endlocal
