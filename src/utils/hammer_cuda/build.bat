@echo off
setlocal
rem Run from an x64 MSVC developer prompt. Arguments: output folder, optional SM.
if "%~1"=="" (
  echo Usage: build.bat OUTPUT_DIRECTORY [sm_75]
  exit /b 2
)
if not exist "%~1\" mkdir "%~1"
if not exist "%~1\" exit /b 1
set "ARCH=%~2"
if not defined ARCH set "ARCH=sm_75"
pushd "%~1" || exit /b 1
nvcc -std=c++17 -arch=%ARCH% --fmad=false -O3 --shared "%~dp0flow.cu" "%~dp0gather.cu" "%~dp0sky.cu" "%~dp0leaf.cu" -o hammer_cuda.dll
set RESULT=%ERRORLEVEL%
popd
exit /b %RESULT%
