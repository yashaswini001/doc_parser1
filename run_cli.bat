#turn off commnad display
@echo off
title DOC Parser - Terminal CLI
#echo displays text in the terminal window  
echo ========================================================
echo   Starting DOC Parser CLI
echo ========================================================
cd /d "%~dp0\2-pdf extractor"
".venv312\Scripts\python.exe" main.py
pause
