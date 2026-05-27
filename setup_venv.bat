@echo off
REM Check if the virtual environment folder exists
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
) else (
    echo Virtual environment already exists.
)

REM Activate the virtual environment
call venv\Scripts\activate.bat

REM Install the requirements from the file
pip install -r requirements.txt

echo.
echo Installation complete. Press any key to exit.
pause
