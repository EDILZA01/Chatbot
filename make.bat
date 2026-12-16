@echo off
setlocal EnableDelayedExpansion

set VENV=.venv
set PY=%VENV%\Scripts\python.exe
set PIP=%VENV%\Scripts\pip.exe

if "%~1"=="" goto :help
if /I "%~1"=="install" goto :install
if /I "%~1"=="test" goto :test
if /I "%~1"=="lint" goto :lint
if /I "%~1"=="format" goto :format
if /I "%~1"=="run" goto :run
if /I "%~1"=="eval" goto :eval
echo Comando desconocido: %~1
goto :help

:install
if not exist "%PY%" (
    echo [make] Creando entorno virtual en %VENV%...
    python -m venv %VENV%
    if errorlevel 1 exit /b 1
)
echo [make] Actualizando pip e instalando dependencias fijas...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
"%PIP%" install -r requirements.txt
if errorlevel 1 exit /b 1
"%PIP%" install --no-deps --no-build-isolation -e .
if errorlevel 1 exit /b 1
echo [make] Descargando y verificando modelos locales...
"%PY%" scripts\descargar_modelos.py
if errorlevel 1 exit /b 1
echo [make] Instalacion completada con exito.
exit /b 0

:test
if not exist "%PY%" (
    echo Error: Entorno virtual no encontrado. Ejecute primero: make install
    exit /b 1
)
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
echo [make] Verificando estilo con ruff...
"%PY%" -m ruff check app src scripts tests
if errorlevel 1 exit /b 1
echo [make] Verificando formato con black...
for %%D in (app src scripts tests) do (
    for /r "%%D" %%F in (*.py) do (
        "%PY%" -m black --quiet --check "%%F"
        if errorlevel 1 exit /b 1
    )
)
echo [make] Ejecutando suite de pruebas con pytest (modo offline)...
"%PY%" -m pytest
if errorlevel 1 exit /b 1
exit /b 0

:lint
"%PY%" -m ruff check app src scripts tests
if errorlevel 1 exit /b 1
for %%D in (app src scripts tests) do (
    for /r "%%D" %%F in (*.py) do (
        "%PY%" -m black --quiet --check "%%F"
        if errorlevel 1 exit /b 1
    )
)
exit /b 0

:format
"%PY%" -m ruff check --fix app src scripts tests
for %%D in (app src scripts tests) do (
    for /r "%%D" %%F in (*.py) do (
        "%PY%" -m black --quiet "%%F"
        if errorlevel 1 exit /b 1
    )
)
exit /b 0

:run
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
exit /b %ERRORLEVEL%

:eval
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
"%PY%" scripts\evaluar.py
exit /b %ERRORLEVEL%

:help
echo Uso: make [install ^| test ^| lint ^| format ^| run ^| eval]
exit /b 1
