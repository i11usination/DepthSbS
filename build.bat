@echo off
rem Builds the portable folder (DepthSbS.exe + AudioSbS.exe) and zip: dist\DepthSbS\ and dist\DepthSbS.zip
rem Needs: Python 3.13 and models\model.onnx (Depth Anything V2 Small, ONNX).
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  python -m venv venv || exit /b 1
  venv\Scripts\python.exe -m pip install -r requirements-build.txt || exit /b 1
)
if not exist models\model.onnx (
  echo models\model.onnx is missing & exit /b 1
)
venv\Scripts\python.exe -m PyInstaller --noconfirm --clean DepthSbS.spec || exit /b 1
xcopy /y /i models\model.onnx dist\DepthSbS\models\ >nul
xcopy /y /i models\LICENSE.txt dist\DepthSbS\models\ >nul
copy /y README.md dist\DepthSbS\README.md >nul
copy /y docs\DepthSbS_guide.pdf "dist\DepthSbS\DepthSbS guide.pdf" >nul
copy /y docs\AudioSbS_guide.pdf "dist\DepthSbS\AudioSbS guide.pdf" >nul
powershell -NoProfile -Command "Compress-Archive -Force -Path dist\DepthSbS -DestinationPath dist\DepthSbS.zip"
echo Done: dist\DepthSbS.zip
