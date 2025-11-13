@echo off
chcp 65001 >nul

echo ========================================
echo   Espresso Sentence Embeddings (ESE)
echo      Windows Training Script Pro
echo ========================================
echo.

:: -------------------------------
:: 激活环境
:: -------------------------------
echo [INFO] Activating conda environment: milvus ...
call conda activate milvus
if errorlevel 1 (
    echo [ERROR] Failed to activate conda env "milvus".
    pause
    exit /b 1
)
echo ✓ Environment activated.
echo.

:: -------------------------------
:: 自动检查 angle_emb 依赖
:: -------------------------------
echo [INFO] Checking Python package: angle_emb ...
python -c "import angle_emb" 2>nul
if errorlevel 1 (
    echo [WARNING] angle_emb NOT installed. Installing now...
    pip install angle-emb
)
echo ✓ angle_emb available.
echo.

:: -------------------------------
:: 设置训练参数
:: -------------------------------
set MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
set TRAIN_DATA=SeanLee97/nli_for_simcse
set SAVE_DIR=%cd%\ckpts\minilm-ese
set MAX_STEPS=5000
set LEARNING_RATE=2e-5
set BATCH_SIZE=32
set USE_FP16=0

echo [INFO] Training Configuration:
echo   Model: %MODEL_NAME%
echo   Train: %TRAIN_DATA%
echo   Save To: %SAVE_DIR%
echo   Max Steps: %MAX_STEPS%
echo.

:: -------------------------------
:: 创建目录
:: -------------------------------
if not exist "%SAVE_DIR%" (
    echo [INFO] Creating directory %SAVE_DIR%
    mkdir "%SAVE_DIR%"
)
echo ✓ Save directory ready.
echo.

:: -------------------------------
:: 检查 PyTorch 版本（兼容 Windows）
:: -------------------------------
echo [INFO] Checking PyTorch ...
python -c "import torch; print('PyTorch:', torch.__version__)" 2>nul
if errorlevel 1 (
    echo [ERROR] PyTorch is not installed!
    pause
    exit /b 1
)
echo.

:: -------------------------------
:: 检查 GPU（Windows 兼容版）
:: -------------------------------
echo [INFO] Detecting GPU ...
python -c "import torch; import sys; sys.exit(0 if torch.cuda.is_available() else 1)" 
if %errorlevel% equ 0 (
    echo ✓ GPU detected!
    python -c "import torch; print('GPU:', torch.cuda.get_device_name(0))"
    set USE_FP16=1
    set BATCH_SIZE=64
) else (
    echo [WARNING] No GPU detected. CPU mode only.
    set USE_FP16=0
    set BATCH_SIZE=16
)
echo.

echo Final batch size: %BATCH_SIZE%
echo FP16: %USE_FP16%
echo.

echo Training will start in 3 seconds...
timeout /t 3 >nul

echo ========================================
echo              TRAINING START
echo ========================================

:: -------------------------------
:: 调用 angle_trainer.py 启动训练
:: -------------------------------
python "%cd%\angle_trainer_fixed.py" ^
  --model_name_or_path %MODEL_NAME% ^
  --train_name_or_path %TRAIN_DATA% ^
  --save_dir "%SAVE_DIR%" ^
  --max_steps %MAX_STEPS% ^
  --batch_size %BATCH_SIZE% ^
  --learning_rate %LEARNING_RATE% ^
  --warmup_steps 500 ^
  --logging_steps 100 ^
  --save_steps 1000 ^
  --eval_steps 1000 ^
  --maxlen 128 ^
  --pooling_strategy cls ^
  --gradient_accumulation_steps 2 ^
  --fp16 %USE_FP16% ^
  --workers 4 ^
  --save_total_limit 2 ^
  --ibn_w 10.0 ^
  --angle_w 1.0 ^
  --cosine_w 0.0 ^
  --angle_tau 20.0 ^
  --ibn_tau 20.0 ^
  --apply_ese 1 ^
  --ese_compression_size 128 ^
  --ese_kl_temperature 1.0

if errorlevel 1 (
    echo.
    echo ========================================
    echo [ERROR] Training FAILED!
    echo ========================================
    pause
    exit /b 1
)

echo.
echo ========================================
echo        TRAINING COMPLETED ✅
echo Model saved to:
echo   %SAVE_DIR%
echo ========================================

pause
