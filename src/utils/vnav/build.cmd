@echo off
setlocal
if "%~1"=="" (
  echo Usage: build.cmd WORKSPACE [sdk or cuda]
  exit /b 2
)
if not "%~2"=="" if /i not "%~2"=="sdk" if /i not "%~2"=="cuda" (
  echo Usage: build.cmd WORKSPACE [sdk or cuda]
  exit /b 2
)
set "SDK=OFF"
if not "%~2"=="" set "SDK=ON"
set "GPU=OFF"
if /i "%~2"=="cuda" (
  set "GPU=ON"
)
set "OUT=%~f1\build"
if defined PI_SCRATCHPAD (
  set "TEMP=%PI_SCRATCHPAD%"
  set "TMP=%PI_SCRATCHPAD%"
)
if not defined VSCMD_VER (
  for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%i\VC\Auxiliary\Build\vcvars64.bat"
)
if not defined VSCMD_VER (echo MSVC x64 tools not found. & exit /b 1)
cmake -S "%~dp0." -B "%OUT%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DVNAV_CUDA=%GPU% -DVNAV_SDK=%SDK% || exit /b 1
if not "%~2"=="" (
  cmake --build "%OUT%" --parallel 2 --target vnav vnav_ref || exit /b 1
) else (
  cmake --build "%OUT%" --parallel 2 || exit /b 1
)
