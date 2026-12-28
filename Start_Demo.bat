@echo off
rem Starts the head CT bleed demo. The first run installs what it needs (internet, several minutes).
rem Later runs need no internet. Keep this window open while presenting; close it to stop the app.
cd /d "%~dp0"
set GRADIO_ANALYTICS_ENABLED=False
set HF_HUB_OFFLINE=1
set PYTHONUTF8=1
if exist venv\installed.txt goto run
echo First run: installing. This takes several minutes, please wait.
if exist venv\Scripts\python.exe goto install
py -3 -m venv venv 2>nul
if exist venv\Scripts\python.exe goto install
python -m venv venv
if not exist venv\Scripts\python.exe goto nopython
:install
venv\Scripts\python -m pip install -r requirements-demo.txt
if errorlevel 1 goto failed
echo ok> venv\installed.txt
:run
echo Starting. The app opens in your browser in about half a minute.
venv\Scripts\python app\app.py --run runs\tuned_bilstm_s0 --scans demo_scans --open
pause
exit /b
:nopython
echo Python was not found. Install Python 3.13 from python.org, tick "Add python.exe to PATH", then run this again.
pause
exit /b 1
:failed
echo The install failed. Check the internet connection and run this again.
pause
exit /b 1
