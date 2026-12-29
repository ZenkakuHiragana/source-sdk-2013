@echo off
setlocal
rem Run from an x64 Native Tools prompt. Pass the destination directory.
if "%~1"=="" exit /b 2
if not exist "%~1\." exit /b 2
if defined PI_SCRATCHPAD set "TEMP=%PI_SCRATCHPAD%"
set "OBJ=%TEMP%\vbuild-%RANDOM%-%RANDOM%.obj"
cl /nologo /std:c++17 /EHsc /utf-8 /O2 /W4 /MT "%~dp0vbuild.cpp" /Fo"%OBJ%" /Fe"%~f1\vbuild.exe"
set "rc=%errorlevel%"
if exist "%OBJ%" del "%OBJ%"
exit /b %rc%
