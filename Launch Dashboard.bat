@echo off
REM Launches the Inference Economics Simulator dashboard (React/Vite) at http://localhost:5173
cd /d "%~dp0"
where npm >nul 2>nul || (echo Node.js/npm not found. Install Node.js 18+ first. & pause & exit /b 1)
if exist ".venv\Scripts\python.exe" (
    echo Refreshing dashboard data from data\*.csv ...
    ".venv\Scripts\python.exe" -m inference_econ.run >nul || echo Warning: data refresh failed; using last exported data.
)
cd web
if not exist "node_modules" (
    echo First run: installing web dependencies ...
    call npm install
)
echo Starting Inference Economics Simulator. Close this window or press Ctrl+C to stop.
call npm run dev -- --host 127.0.0.1 --port 5173 --open
pause
