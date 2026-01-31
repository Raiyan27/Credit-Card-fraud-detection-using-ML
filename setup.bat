@echo off
echo ============================================
echo Credit Card Fraud Detection - Setup
echo ============================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

echo [1/4] Checking Python installation...
python --version
echo.

echo [2/4] Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies
    pause
    exit /b 1
)
echo.

echo [3/4] Checking for dataset...
if not exist "creditcard.csv" (
    echo [WARNING] creditcard.csv not found!
    echo Please download it from: https://www.kaggle.com/mlg-ulb/creditcardfraud
    echo Place the file in the project directory and run this script again.
    pause
    exit /b 1
)
echo Dataset found!
echo.

echo [4/4] Setup complete!
echo.
echo ============================================
echo Next Steps:
echo ============================================
echo 1. Open Jupyter Notebook:
echo    jupyter notebook Credit_Card_Fraud_Detection_Improved.ipynb
echo.
echo 2. Run all cells to train the model
echo.
echo 3. Generate visualizations:
echo    python save_visualizations.py
echo.
echo ============================================
pause
