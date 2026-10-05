@echo off
chcp 65001 >nul
title "Polars-Statsmodels Quick ML Pipeline - Enterprise MSP Practice"
color 0B

echo ===============================================================================
echo   POLARS-STATSMODELS QUICK ML PIPELINE (GP-028) -- Enterprise MSP Practice
echo   Causal and Survival Lifecycle Analytics, Kaplan-Meier and Cox Hazard Model
echo ===============================================================================
echo.

py -3 --version >nul 2>&1
if %errorlevel% equ 0 (
    set PY_CMD=py -3
) else (
    set PY_CMD=python
)

echo [*] Python Interpreter: %PY_CMD%
echo.

echo [1/4] Generating synthetic dataset (50,000 contracts with right-censoring)...
%PY_CMD% src\data_generator.py --records 50000 --output data\raw_dataset.parquet
if %errorlevel% neq 0 (
    echo [ERROR] Data generation failed.
    pause
    exit /b 1
)

echo.
echo [2/4] Executing Core Survival Engine (Kaplan-Meier, Log-Rank and Cox Hazards)...
%PY_CMD% src\core_engine.py
if %errorlevel% neq 0 (
    echo [ERROR] Core engine failed.
    pause
    exit /b 1
)

echo.
echo [3/4] Running Pytest Verification Suite...
%PY_CMD% -m pytest tests\test_suite.py -v --tb=short
if %errorlevel% neq 0 (
    echo [ERROR] Pytest suite failed.
    pause
    exit /b 1
)

echo.
echo [4/4] Running Latency Benchmarks (30 iterations)...
%PY_CMD% tests\benchmark.py
if %errorlevel% neq 0 (
    echo [ERROR] Benchmarks failed.
    pause
    exit /b 1
)

echo.
echo ===============================================================================
echo   [SUCCESS] Enterprise MSP Practice SURVIVAL ANALYTICS DEMO COMPLETED (100%% GREEN STATE)
echo   * Parquet Dataset: data\raw_dataset.parquet
echo   * Power BI Curves: data\survival_curves_by_contract.csv
echo   * Hazard Ratios: data\hazard_ratios_summary.csv
echo   * Risk Scoring: data\contract_risk_scoring.parquet
echo ===============================================================================
echo.
pause
