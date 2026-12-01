@echo off
rem ==========================================================================
rem  Builds the project on Windows 10/11.
rem
rem    bin\cu_smallpt.exe   CUDA renderer   (needs NVIDIA GPU + CUDA Toolkit)
rem    bin\smallpt_cpu.exe  CPU/OpenMP baseline
rem
rem  Requirements:
rem    * CUDA Toolkit 11.1 or newer (nvcc)
rem    * Visual Studio 2019/2022 (Community or "Build Tools") with the
rem      "Desktop development with C++" workload (provides cl.exe)
rem
rem  Usage:  build.bat            (GPUs: Turing sm_75 + Ampere sm_86 + PTX)
rem          build.bat sm_89      (also add one extra architecture)
rem ==========================================================================
setlocal
cd /d "%~dp0"

rem ---- 1. locate nvcc ------------------------------------------------------
set "NVCC=nvcc"
where nvcc >nul 2>nul
if not errorlevel 1 goto have_nvcc
if not defined CUDA_PATH goto no_nvcc
if not exist "%CUDA_PATH%\bin\nvcc.exe" goto no_nvcc
set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
goto have_nvcc
:no_nvcc
echo [ERROR] nvcc was not found. Install the CUDA Toolkit from
echo         https://developer.nvidia.com/cuda-downloads and open a new terminal.
goto fail
:have_nvcc
echo [build] nvcc: %NVCC%

rem ---- 2. make sure the MSVC compiler (cl.exe) is available ------------------
where cl >nul 2>nul
if not errorlevel 1 goto have_cl
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vs
set "VSINSTALL="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL goto no_vs
if not exist "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" goto no_vs
echo [build] setting up MSVC from "%VSINSTALL%"
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>nul
if errorlevel 1 goto no_vs
goto have_cl
:no_vs
echo [ERROR] The Microsoft C++ compiler (cl.exe) was not found.
echo         Install "Build Tools for Visual Studio 2022" with the
echo         "Desktop development with C++" workload:
echo         https://visualstudio.microsoft.com/visual-cpp-build-tools/
echo         (or run this script from the "x64 Native Tools Command Prompt").
goto fail
:have_cl

if not exist bin mkdir bin

rem ---- 3. CUDA renderer -------------------------------------------------------
set "ARCH=-gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86"
set "EXTRA_SM=%~1"
if not defined EXTRA_SM goto arch_done
set "EXTRA_CC=%EXTRA_SM:sm_=%"
set "ARCH=%ARCH% -gencode arch=compute_%EXTRA_CC%,code=sm_%EXTRA_CC%"
:arch_done
set "NVFLAGS=-O3 -std=c++14 %ARCH% -Xcompiler /O2,/EHsc,/wd4819 -o bin\cu_smallpt.exe smallpt\main.cu"

echo [build] compiling CUDA renderer ...
"%NVCC%" %NVFLAGS%
if not errorlevel 1 goto cuda_ok
echo [build] retrying with -allow-unsupported-compiler (newer Visual Studio than this CUDA version knows) ...
"%NVCC%" -allow-unsupported-compiler %NVFLAGS%
if not errorlevel 1 goto cuda_ok
echo [build] retrying for sm_75 only (older CUDA toolkit without sm_86) ...
"%NVCC%" -O3 -std=c++14 -arch=sm_75 -Xcompiler /O2,/EHsc -o bin\cu_smallpt.exe smallpt\main.cu
if errorlevel 1 goto cuda_fail
:cuda_ok
echo [build] OK  bin\cu_smallpt.exe
goto cpu
:cuda_fail
echo [ERROR] CUDA build failed - see the messages above.
goto fail

rem ---- 4. CPU baseline ----------------------------------------------------------
:cpu
echo [build] compiling CPU baseline (OpenMP) ...
cl /nologo /O2 /openmp /EHsc /wd4819 /Fobin\ smallpt\smallpt.cpp /Fe:bin\smallpt_cpu.exe
if errorlevel 1 goto cpu_fail
del /q bin\*.obj >nul 2>nul
echo [build] OK  bin\smallpt_cpu.exe

rem ---- 5. quick smoke test ------------------------------------------------------
echo.
echo [build] GPU check:
bin\cu_smallpt.exe --info
echo.
echo Done. Next steps:
echo   run_demo.bat                                   - start the web demo
echo   bin\cu_smallpt.exe 1100 smallpt\input.txt --ref smallpt\result_25k.ppm
endlocal
exit /b 0

:cpu_fail
echo [ERROR] CPU build failed - see the messages above.
:fail
endlocal
exit /b 1
