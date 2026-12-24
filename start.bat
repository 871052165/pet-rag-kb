@echo off
setlocal
cd /d "%~dp0"
set PYTHONPATH=%CD%
python -m pet_rag.web_ui %*
endlocal
