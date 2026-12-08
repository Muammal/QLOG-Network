@echo off
rem Starts QLOG Network Lab. Works from any folder, in PowerShell (.\run.bat) or by double-click.
rem "python -m streamlit" is used because the "streamlit" command is often not on PATH on Windows.
cd /d "%~dp0"
python -m streamlit run app.py %*
