@echo off
setlocal EnableExtensions

cd /d "%~dp0\.."
set "ROOT=%CD%"
set "PACKAGING=%ROOT%\packaging"
set "VENV=%ROOT%\.venv-build-windows"
set "PY=%VENV%\Scripts\python.exe"
set "DIST=%ROOT%\dist_installer"
set "WORK=%ROOT%\build_installer_cuda"
set "RELEASE=%ROOT%\release"
set "REDIST_DIR=%PACKAGING%\redist"
set "VCREDIST=%REDIST_DIR%\vc_redist.x64.exe"

if not exist "%ROOT%\astro_stacker_app.py" goto :missing
if not exist "%ROOT%\fast_engine\engine.py" goto :missing
if not exist "%ROOT%\AstroStacker_intro.png" goto :missing
if not exist "%ROOT%\models\drunet_color.onnx" goto :missing
if not exist "%ROOT%\models\drunet_gray.onnx" goto :missing
if not exist "%ROOT%\models\cosmic_clarity_stellar.onnx" goto :missing
if not exist "%ROOT%\catalogs\messier_ngc.csv" goto :missing
if not exist "%ROOT%\catalogs\OPENNGC_ATTRIBUTION.txt" goto :missing
if not exist "%ROOT%\MANUAL_EN.html" goto :missing
if not exist "%ROOT%\MANUAL_CZ.html" goto :missing
if not exist "%ROOT%\AS_Stacker_PI_Plugin\AS_Stacker_PI.js" goto :missing
if not exist "%ROOT%\AS_Stacker_PI_Plugin\astro_stacker_cli.py" goto :missing
if not exist "%ROOT%\AS_Stacker_PI_Plugin\astro_stacker_app.py" goto :missing
if not exist "%ROOT%\AS_Stacker_PI_Plugin\MANUAL_EN.html" goto :missing
if not exist "%ROOT%\AS_Stacker_PI_Plugin\MANUAL_CZ.html" goto :missing

copy /Y "%ROOT%\astro_stacker_app.py" "%ROOT%\AS_Stacker_PI_Plugin\astro_stacker_app.py" >nul
if errorlevel 1 goto :failed
copy /Y "%ROOT%\astro_stacker_cli.py" "%ROOT%\AS_Stacker_PI_Plugin\astro_stacker_cli.py" >nul
if errorlevel 1 goto :failed

set "PYLAUNCHER="
where py >nul 2>nul
if not errorlevel 1 py -3.12 --version >nul 2>nul
if not errorlevel 1 set "PYLAUNCHER=py -3.12"
if "%PYLAUNCHER%"=="" where python >nul 2>nul
if "%PYLAUNCHER%"=="" if not errorlevel 1 set "PYLAUNCHER=python"
if "%PYLAUNCHER%"=="" goto :python_missing

if not exist "%PY%" %PYLAUNCHER% -m venv "%VENV%"
if not exist "%PY%" goto :failed
"%PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :failed
"%PY%" -m pip install --upgrade -r "%PACKAGING%\requirements-base.txt"
if errorlevel 1 goto :failed
"%PY%" -m pip uninstall -y onnxruntime
if errorlevel 1 goto :failed
"%PY%" -m pip install --upgrade -r "%PACKAGING%\requirements-windows-cuda.txt"
if errorlevel 1 goto :failed
"%PY%" -c "import cupy; print('CuPy build version:', cupy.__version__)"
if errorlevel 1 goto :failed
"%PY%" -c "import onnxruntime as ort; print('ONNX Runtime providers:', ort.get_available_providers())"
if errorlevel 1 echo WARNING: ONNX Runtime provider check failed; continuing with the CUDA build.
"%PY%" "%PACKAGING%\make_icons.py"
if errorlevel 1 goto :failed

if not exist "%REDIST_DIR%" mkdir "%REDIST_DIR%"
if not exist "%VCREDIST%" powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing 'https://aka.ms/vc14/vc_redist.x64.exe' -OutFile '%VCREDIST%'"
for %%F in ("%VCREDIST%") do if %%~zF LSS 1000000 goto :failed
if exist "%DIST%" rmdir /s /q "%DIST%"
if exist "%WORK%" rmdir /s /q "%WORK%"
if not exist "%RELEASE%" mkdir "%RELEASE%"

echo Building CUDA application...
"%PY%" -m PyInstaller --noconfirm --clean --distpath "%DIST%" --workpath "%WORK%" "%PACKAGING%\AstroStacker-Windows-CUDA.spec"
if errorlevel 1 goto :failed
if not exist "%DIST%\AstroStacker_CUDA\AstroStacker.exe" goto :failed
call :verify_cuda "%DIST%\AstroStacker_CUDA"
if errorlevel 1 goto :failed
"%VENV%\Scripts\pyi-archive_viewer.exe" --recursive --brief "%DIST%\AstroStacker_CUDA\AstroStacker.exe" > "%WORK%\cuda_archive_modules.txt"
if errorlevel 1 goto :failed
findstr /C:" numba.core" "%WORK%\cuda_archive_modules.txt" >nul
if errorlevel 1 goto :numba_missing
findstr /C:" fast_engine.engine" "%WORK%\cuda_archive_modules.txt" >nul
if errorlevel 1 goto :fast_engine_missing
where /r "%DIST%\AstroStacker_CUDA" scipy\spatial\*.pyd >nul 2>nul
if errorlevel 1 goto :failed

call :find_inno
if "%ISCC%"=="" goto :inno_missing
if exist "%RELEASE%\AstroStacker33_Fast_CUDA_Setup.exe" del /q "%RELEASE%\AstroStacker33_Fast_CUDA_Setup.exe"
set "INNO_LOG=%WORK%\inno_cuda.log"
if exist "%INNO_LOG%" del /q "%INNO_LOG%"
pushd "%PACKAGING%"
"%ISCC%" /O"%INNO_LOG%" "AstroStacker-CUDA.iss"
set "INNO_RESULT=%ERRORLEVEL%"
popd
if not "%INNO_RESULT%"=="0" (
  if exist "%INNO_LOG%" type "%INNO_LOG%"
  goto :failed
)
if not exist "%RELEASE%\AstroStacker33_Fast_CUDA_Setup.exe" goto :failed

echo CUDA installer created:
echo   %RELEASE%\AstroStacker33_Fast_CUDA_Setup.exe
pause
exit /b 0

:verify_cuda
set "PAYLOAD_ROOT=%~1"
where /r "%PAYLOAD_ROOT%" drunet_color.onnx >nul 2>nul
if errorlevel 1 exit /b 1
where /r "%PAYLOAD_ROOT%" drunet_gray.onnx >nul 2>nul
if errorlevel 1 exit /b 1
where /r "%PAYLOAD_ROOT%" cosmic_clarity_stellar.onnx >nul 2>nul
if errorlevel 1 exit /b 1
where /r "%PAYLOAD_ROOT%" nvrtc*.dll >nul 2>nul
if errorlevel 1 exit /b 1
where /r "%PAYLOAD_ROOT%" cudart*.dll >nul 2>nul
if errorlevel 1 exit /b 1
where /r "%PAYLOAD_ROOT%" cublas*.dll >nul 2>nul
if errorlevel 1 exit /b 1
where /r "%PAYLOAD_ROOT%" nvJitLink*.dll >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:find_inno
set "ISCC="
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if "%ISCC%"=="" where ISCC.exe >nul 2>nul
if "%ISCC%"=="" if not errorlevel 1 set "ISCC=ISCC.exe"
exit /b 0

:missing
echo ERROR: A required source file is missing.
pause
exit /b 1
:numba_missing
echo ERROR: Numba modules are missing from the frozen executable archive.
echo See %WORK%\cuda_archive_modules.txt
pause
exit /b 1
:fast_engine_missing
echo ERROR: Fast Engine modules are missing from the frozen executable archive.
echo See %WORK%\cuda_archive_modules.txt
pause
exit /b 1
:python_missing
echo ERROR: Python 3.12 was not found.
pause
exit /b 1
:inno_missing
echo ERROR: Inno Setup 6 was not found.
echo Install it with: winget install --id JRSoftware.InnoSetup -e
pause
exit /b 1
:failed
echo ERROR: CUDA installer build failed.
echo Check the messages above or build_installer_cuda\inno_cuda.log.
pause
exit /b 1
