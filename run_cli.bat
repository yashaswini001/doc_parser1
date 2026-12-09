@echo off
title DOC Parser - Terminal CLI
echo ========================================================
echo   Starting DOC Parser CLI
echo ========================================================
cd /d "%~dp0\2-pdf extractor"
".venv312\Scripts\python.exe" main.py
pause
