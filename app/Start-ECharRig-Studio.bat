@echo off
rem E's Char Rig Studio launcher (Windows): find Python, start local app.
setlocal
cd /d "%~dp0.."
where py >nul 2>nul && (py -3 app\server.py & goto :eof)
where python >nul 2>nul && (python app\server.py & goto :eof)
where python3 >nul 2>nul && (python3 app\server.py & goto :eof)
echo Python was not found. Install Python 3.9+ from https://www.python.org/downloads/
echo then run:  py -3 -m pip install -r requirements.txt
pause
