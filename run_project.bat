@echo off
REM CyberShield AI - Windows helper.
REM Usage: run_project.bat [setup|check|eda|baseline|train|evaluate|all|app|test]
setlocal
cd /d "%~dp0"
set CMD=%1
if "%CMD%"=="" set CMD=help

if /I "%CMD%"=="setup" (
    python -m venv .venv || goto :err
    call .venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt || goto :err
    echo Setup complete. Put train.csv in data\raw\ then run: run_project.bat check
    goto :eof
)
if not exist .venv\Scripts\activate (
    echo Virtual environment not found. Run: run_project.bat setup
    exit /b 1
)
call .venv\Scripts\activate

if /I "%CMD%"=="check"    ( python -m src.data_loader & goto :eof )
if /I "%CMD%"=="eda"      ( python -m src.eda & goto :eof )
if /I "%CMD%"=="baseline" ( python -m src.baseline_model & goto :eof )
if /I "%CMD%"=="train"    ( python -m src.train %2 %3 %4 %5 & goto :eof )
if /I "%CMD%"=="evaluate" ( python -m src.evaluate & goto :eof )
if /I "%CMD%"=="app"      ( streamlit run app/streamlit_app.py & goto :eof )
if /I "%CMD%"=="test"     ( python -m pytest -q & goto :eof )
if /I "%CMD%"=="all" (
    python -m src.data_loader || goto :err
    python -m src.eda || goto :err
    python -m src.train || goto :err
    python -m src.baseline_model || goto :err
    python -m src.evaluate || goto :err
    echo Pipeline complete. Launch the dashboard with: run_project.bat app
    goto :eof
)

echo Usage: run_project.bat [setup^|check^|eda^|baseline^|train^|evaluate^|all^|app^|test]
echo   train accepts options, e.g.: run_project.bat train --sample 20000 --epochs 3
goto :eof
:err
echo Failed. See messages above.
exit /b 1
