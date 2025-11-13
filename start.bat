@echo off
chcp 65001 >nul 2>&1
echo ===================================
echo     Medical QA System Launcher
echo     医疗问答系统启动脚本
echo ===================================
echo.

REM 保存并切换到脚本所在目录
set "SCRIPT_DIR=%~dp0"
echo 脚本目录: %SCRIPT_DIR%
cd /d "%SCRIPT_DIR%"
echo 当前目录: %CD%
echo.

REM Activate conda environment
echo [1] Activating milvus environment / 激活milvus环境...
call conda activate milvus
if errorlevel 1 (
    echo [ERROR] Failed to activate milvus environment!
    echo [错误] 无法激活milvus环境！
    pause
    exit /b 1
)
echo ✓ Environment activated / 环境已激活
echo.

REM Check files exist
echo [2] Checking files / 检查文件...
if not exist "medical_qa_api.py" (
    echo [ERROR] medical_qa_api.py not found in: %CD%
    pause
    exit /b 1
)
echo ✓ medical_qa_api.py found

if not exist "index.html" (
    echo [ERROR] index.html not found in: %CD%
    echo Please create index.html in: %CD%
    pause
    exit /b 1
)
echo ✓ index.html found
echo.

REM Check Python version
echo [3] Checking Python version / 检查Python版本...
python --version
echo.

REM Start API service
echo [4] Starting API service / 启动API服务...
echo API will run in: %SCRIPT_DIR%
start "Medical QA API" cmd /k "cd /d %SCRIPT_DIR% && conda activate milvus && python medical_qa_api.py"
echo Waiting for API to start / 等待API启动...
timeout /t 8 /nobreak >nul
echo.

REM Check API health with retry
echo [5] Checking API health / 检查API健康状态...
set retry=0
:retry_health_check
curl -s http://localhost:5000/health >nul 2>&1
if errorlevel 1 (
    set /a retry+=1
    if %retry% LSS 5 (
        echo    Retrying... / 重试中... (%retry%/5)
        timeout /t 2 /nobreak >nul
        goto :retry_health_check
    )
    echo [WARNING] API may not be running
    echo [警告] API可能未正常运行
) else (
    echo ✓ API is healthy / API运行正常
)
echo.

REM Start Web server in the same directory
echo [6] Starting Web server / 启动Web服务器...
echo Web server will run in: %SCRIPT_DIR%
echo Files in directory:
dir /b "%SCRIPT_DIR%index.html" 2>nul
start "Medical QA Web" cmd /k "cd /d %SCRIPT_DIR% && conda activate milvus && echo Current directory: %CD% && dir index.html && python -m http.server 8080"
timeout /t 3 /nobreak >nul
echo.

echo ===================================
echo   System startup complete!
echo   系统启动完成！
echo ===================================
echo.
echo 📍 Service URLs / 服务地址:
echo    API:          http://localhost:5000
echo    API Health:   http://localhost:5000/health
echo    Web:          http://localhost:8080
echo    index.html:   http://localhost:8080/index.html
echo.
echo 📂 Working Directory / 工作目录:
echo    %SCRIPT_DIR%
echo.
echo 🧪 Test / 测试:
echo    1. Open: http://localhost:8080/index.html
echo    2. Or:   http://localhost:8080
echo.
pause

REM Open browser
start http://localhost:8080/index.html
echo.
echo Services are running. Press Ctrl+C in each window to stop.
echo 服务正在运行。在各窗口按 Ctrl+C 停止服务。
pause
```

### 步骤4: 测试访问

运行脚本后，手动测试：

#### 方法1: 浏览器直接访问
```
http://localhost:8080/index.html