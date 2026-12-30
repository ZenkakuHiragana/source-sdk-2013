@echo off
setlocal
rem Invoke nvcc with the supported v143 compiler, without changing the
rem toolchain CMake cached for the regular C++ objects.
if not defined VNAV_NVCC_HOST set "VNAV_NVCC_HOST=14.44"
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "DEV=%%i"
if not defined DEV (echo Visual Studio C++ tools not found. & exit /b 1)
call "%DEV%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=%VNAV_NVCC_HOST% || exit /b 1
%*
exit /b %errorlevel%
