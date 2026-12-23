@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python -m pip install -r requirements.txt
if errorlevel 1 goto fail
if not exist reports\demo.joblib .venv\Scripts\python core.py
if errorlevel 1 goto fail
.venv\Scripts\python -m streamlit run app.py
:fail
pause
