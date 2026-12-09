@echo off
title DOC Parser - Web Application
echo ========================================================
echo   Starting DOC Parser Web Application (Streamlit)
echo ========================================================
cd /d "%~dp0\2-pdf extractor"
echo Starting server...
".venv312\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
pause
