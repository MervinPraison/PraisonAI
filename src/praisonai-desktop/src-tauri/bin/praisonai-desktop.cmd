@echo off
setlocal EnableExtensions
set "NoDefaultCurrentDirectoryInExePath=1"

set "BIN_DIR=%~dp0"
for %%I in ("%BIN_DIR%..") do set "APP_DIR=%%~fI"

set "PRAISONAI_DESKTOP_VERSION=0.1.0"
if exist "%APP_DIR%\engine\desktop_version.txt" for /f "usebackq tokens=1" %%V in ("%APP_DIR%\engine\desktop_version.txt") do set "PRAISONAI_DESKTOP_VERSION=%%V"

if "%~1"=="" goto :launch_gui

set "WANTS_VERSION=0"
set "WANTS_JSON=0"
set "WANTS_OPEN=0"
set "WANTS_HELP=0"
set "ONLY_VERSION_FLAGS=1"
set "CLI_HOME="
call :inspect_args %*

if "%WANTS_VERSION%"=="1" if "%ONLY_VERSION_FLAGS%"=="1" goto :print_version
if "%WANTS_OPEN%"=="1" goto :do_open

set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONSTARTUP="
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY="
if defined PRAISONAI_PYTHON goto :check_env_python
goto :check_cli_home_python

:check_env_python
if exist "%PRAISONAI_PYTHON%" goto :use_env_python
echo error: PRAISONAI_PYTHON is set to "%PRAISONAI_PYTHON%" but no file is there.>&2
exit /b 1

:use_env_python
set "PY=%PRAISONAI_PYTHON%"
goto :run_cli

:check_cli_home_python
if not defined CLI_HOME goto :check_home_env_python
if exist "%CLI_HOME%\venv\Scripts\python.exe" set "PY=%CLI_HOME%\venv\Scripts\python.exe"
if defined PY goto :run_cli

:check_home_env_python
if not defined PRAISONAI_DESKTOP_HOME goto :check_appdata_python
if exist "%PRAISONAI_DESKTOP_HOME%\venv\Scripts\python.exe" set "PY=%PRAISONAI_DESKTOP_HOME%\venv\Scripts\python.exe"
if defined PY goto :run_cli

:check_appdata_python
if exist "%APPDATA%\PraisonAI\venv\Scripts\python.exe" set "PY=%APPDATA%\PraisonAI\venv\Scripts\python.exe"
if defined PY goto :run_cli

for /f "delims=" %%P in ('where python 2^>nul') do call :try_system_python "%%P"
if defined PY goto :run_cli

echo error: No usable Python found for PraisonAI Desktop CLI.>&2
echo hint: Launch PraisonAI Desktop once to finish Python provisioning, or set PRAISONAI_PYTHON.>&2
exit /b 1

:try_system_python
if defined PY goto :eof
set "CAND=%~1"
if not defined CAND goto :eof
if /I not "%CAND:\Microsoft\WindowsApps\=%"=="%CAND%" goto :eof
"%CAND%" -c "import sys" >nul 2>nul
if errorlevel 1 goto :eof
set "PY=%CAND%"
goto :eof

:run_cli
"%PY%" "%APP_DIR%\engine\cli.py" %*
exit /b %ERRORLEVEL%

:print_version
if "%WANTS_JSON%"=="1" goto :print_version_json
echo praisonai-desktop %PRAISONAI_DESKTOP_VERSION%
exit /b 0

:print_version_json
echo {"name":"praisonai-desktop","version":"%PRAISONAI_DESKTOP_VERSION%"}
exit /b 0

:do_open
if "%WANTS_HELP%"=="1" goto :open_help
if defined CLI_HOME set "PRAISONAI_DESKTOP_HOME=%CLI_HOME%"
goto :launch_gui

:launch_gui
if not exist "%APP_DIR%\praisonai-desktop.exe" goto :missing_gui
start "" "%APP_DIR%\praisonai-desktop.exe"
exit /b 0

:missing_gui
echo error: PraisonAI Desktop executable not found at "%APP_DIR%\praisonai-desktop.exe".>&2
exit /b 1

:open_help
echo usage: praisonai-desktop open
echo.
echo Launch or focus the PraisonAI Desktop window.
exit /b 0

:inspect_args
setlocal EnableDelayedExpansion
set "SCAN_HOME_ONLY=0"

:inspect_loop
set "RAW=%1"
if not defined RAW goto :inspect_done
set "ARG=%~1"
if "!ARG!"=="--" goto :inspect_done
if "!SCAN_HOME_ONLY!"=="1" goto :scan_home_arg
if "!ARG!"=="--version" goto :arg_version
if "!ARG!"=="-V" goto :arg_version
if "!ARG!"=="--json" goto :arg_json
if /I "!ARG!"=="--format" goto :arg_format
if /I "!ARG!"=="--format=json" goto :arg_format_json
if /I "!ARG!"=="--format=text" goto :arg_format_text
if "!ARG!"=="--home" goto :arg_home
if "!ARG!"=="--port" goto :arg_skip_val
if "!ARG!"=="--timeout" goto :arg_skip_val
if /I "!ARG!"=="--help" goto :arg_help
if /I "!ARG!"=="-h" goto :arg_help
if /I "!ARG!"=="open" goto :arg_open
if /I "!ARG:~0,7!"=="--home=" goto :arg_home_eq
if /I "!ARG:~0,7!"=="--port=" goto :arg_next
if /I "!ARG:~0,10!"=="--timeout=" goto :arg_next
rem Hit a non-open subcommand (e.g. engine, api, chat, computer): stop checking
rem version/open flags, but keep scanning safely for trailing --home until --.
set "ONLY_VERSION_FLAGS=0"
set "SCAN_HOME_ONLY=1"
goto :arg_next

:scan_home_arg
if "!ARG!"=="--home" goto :arg_home
if /I "!ARG:~0,7!"=="--home=" goto :arg_home_eq
goto :arg_next

:arg_version
set "WANTS_VERSION=1"
goto :arg_next

:arg_json
set "WANTS_JSON=1"
goto :arg_next

:arg_format
set "NEXT_RAW=%2"
if not defined NEXT_RAW goto :arg_next
set "NEXT_ARG=%~2"
if /I "!NEXT_ARG!"=="json" set "WANTS_JSON=1"
if /I "!NEXT_ARG!"=="text" set "WANTS_JSON=0"
if /I not "!NEXT_ARG!"=="json" if /I not "!NEXT_ARG!"=="text" set "ONLY_VERSION_FLAGS=0"
shift
goto :arg_next

:arg_format_json
set "WANTS_JSON=1"
goto :arg_next

:arg_format_text
set "WANTS_JSON=0"
goto :arg_next

:arg_home
set "NEXT_RAW=%2"
if not defined NEXT_RAW goto :arg_next
set "CLI_HOME=%~2"
shift
goto :arg_next

:arg_home_eq
set "CLI_HOME=!ARG:~7!"
goto :arg_next

:arg_skip_val
set "NEXT_RAW=%2"
if defined NEXT_RAW shift
goto :arg_next

:arg_help
set "WANTS_HELP=1"
set "ONLY_VERSION_FLAGS=0"
goto :arg_next

:arg_open
if "!WANTS_VERSION!"=="0" if "!WANTS_OPEN!"=="0" if "!ONLY_VERSION_FLAGS!"=="1" (
    set "WANTS_OPEN=1"
    set "ONLY_VERSION_FLAGS=0"
    goto :arg_next
)
set "ONLY_VERSION_FLAGS=0"
set "SCAN_HOME_ONLY=1"
goto :arg_next

:arg_next
shift
goto :inspect_loop

:inspect_done
if defined CLI_HOME (
    for /f "delims=" %%H in ("!CLI_HOME!") do (
        endlocal
        set "WANTS_VERSION=%WANTS_VERSION%"
        set "WANTS_JSON=%WANTS_JSON%"
        set "WANTS_OPEN=%WANTS_OPEN%"
        set "WANTS_HELP=%WANTS_HELP%"
        set "ONLY_VERSION_FLAGS=%ONLY_VERSION_FLAGS%"
        set "CLI_HOME=%%H"
        goto :eof
    )
)
endlocal & (
    set "WANTS_VERSION=%WANTS_VERSION%"
    set "WANTS_JSON=%WANTS_JSON%"
    set "WANTS_OPEN=%WANTS_OPEN%"
    set "WANTS_HELP=%WANTS_HELP%"
    set "ONLY_VERSION_FLAGS=%ONLY_VERSION_FLAGS%"
)
goto :eof
