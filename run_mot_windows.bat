@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================
echo  DataSam - MOT gt editor
echo ============================================
echo.

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat

:ask_sequence
echo.
echo Sequence folder = the folder containing img1\ and gt\gt.txt
echo (you can drag and drop it into this window)
echo Leave empty and press Enter to quit.
echo.
set "SEQ_PATH="
set /p SEQ_PATH="MOT sequence folder: "
if not defined SEQ_PATH goto end
set SEQ_PATH=!SEQ_PATH:"=!
if "!SEQ_PATH!"=="" goto end

if not exist "!SEQ_PATH!\img1" (
    echo.
    echo [ERROR] No img1 folder in: !SEQ_PATH!
    goto ask_sequence
)

python main.py --mot "!SEQ_PATH!"

echo.
echo --------------------------------------------
echo  Sequence closed: !SEQ_PATH!
echo  ^(all edits are already saved in its gt.txt^)
echo --------------------------------------------
goto ask_sequence

:end
echo.
echo Bye.
endlocal
