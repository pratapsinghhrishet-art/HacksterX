@echo off
cd /d "%~dp0"

if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate.bat

echo Installing dependencies (this can take a while the first time)...
python -m pip install --upgrade pip --quiet
pip install torch transformers accelerate bitsandbytes fastapi uvicorn pydantic --quiet

echo Starting HacksterX server...
start "" http://localhost:7860
python server.py

pause
