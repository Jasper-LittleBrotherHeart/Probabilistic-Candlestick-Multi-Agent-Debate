@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================================
echo   《金融科技与人工智能》期末项目 · 第 23 组 — 一键即时验证与推理演示
echo   成员：宋昱君、邓淞译、张云帆、吴浩宇、章毓
echo ============================================================================

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" quickstart.py %*
) else (
    python quickstart.py %*
)
echo.
pause
