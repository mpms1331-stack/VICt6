@echo off
setlocal EnableExtensions DisableDelayedExpansion
title VIctory Iris Xe 720p Edition 0.3.0 - Galaxy Book 4 / Xe-LP Launcher

set "saved_cfg=%~dp0.victory-game-dir.txt"
if not defined VICTORY_GAME_DIR if exist "%saved_cfg%" (
  set /p "VICTORY_GAME_DIR="<"%saved_cfg%"
)

if defined VICTORY_GAME_DIR call :clean_game_dir
if not defined VICTORY_GAME_DIR call :autodetect_game_dir
if defined VICTORY_GAME_DIR if not exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" call :autodetect_game_dir

:ask_game_dir
if defined VICTORY_GAME_DIR if exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" goto :have_game_dir
echo.
echo [VIctory Iris Xe 720p] Could not find game_scarlett_master.exe automatically.
echo Drag and drop your Xbox dump folder here - or paste the path - and press Enter:
echo   Example: D:\Games\MyDump
echo.
set "user_dir="
set /p "user_dir=Game folder path: "
if not defined user_dir (
  echo [ERROR] No folder entered. 1>&2
  pause
  exit /b 2
)
set "VICTORY_GAME_DIR=%user_dir%"
call :clean_game_dir
if not exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" (
  echo.
  echo [ERROR] game_scarlett_master.exe was not found in:
  echo   "%VICTORY_GAME_DIR%"
  echo Please check the folder and try again.
  set "VICTORY_GAME_DIR="
  goto :ask_game_dir
)
>"%saved_cfg%" echo %VICTORY_GAME_DIR%
echo [VIctory Iris Xe 720p] Saved game folder path for future launches.

:have_game_dir
echo [VIctory Iris Xe 720p] Game folder: "%VICTORY_GAME_DIR%"

set "runner=%~dp0target\release\victory.exe"
if not exist "%runner%" set "runner=%~dp0victory.exe"
if not exist "%runner%" goto :missing_runner
goto :have_runner

:missing_runner
echo.
echo [VIctory Iris Xe 720p] Built binary not found at "%~dp0target\release\victory.exe".
where cargo >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Rust cargo was not found in PATH. 1>&2
  echo Install Rust + MSVC C++ Build Tools, then run: cargo build --release --locked -p victory 1>&2
  pause
  exit /b 2
)
echo [VIctory Iris Xe 720p] Building victory.exe automatically with: cargo build --release --locked -p victory
pushd "%~dp0"
cargo build --release --locked -p victory
set "build_rc=%errorlevel%"
popd
if not "%build_rc%"=="0" (
  echo [ERROR] Build failed with exit code %build_rc%. 1>&2
  pause
  exit /b %build_rc%
)
set "runner=%~dp0target\release\victory.exe"
if not exist "%runner%" (
  echo [ERROR] Build finished but victory.exe was not found at "%runner%". 1>&2
  pause
  exit /b 2
)

:have_runner
if not defined VICTORY_CACHE_DIR set "VICTORY_CACHE_DIR=%LOCALAPPDATA%\VIctory\cache-iris-xe"
if not exist "%VICTORY_CACHE_DIR%" (
  echo [VIctory Iris Xe 720p] Shader cache at "%VICTORY_CACHE_DIR%" will be created on first run.
  echo [VIctory Iris Xe 720p] Tip: precompile shaders ahead of time with:
  echo   "%runner%" shaders "%VICTORY_GAME_DIR%"
)

rem --- Forced 720p Internal Rendering + Aspect-Preserving 1080p Presentation ---
if not defined VICTORY_FORCE_720P set "VICTORY_FORCE_720P=1"
if not defined VICTORY_RENDER_WIDTH set "VICTORY_RENDER_WIDTH=1280"
if not defined VICTORY_RENDER_HEIGHT set "VICTORY_RENDER_HEIGHT=720"
if not defined VICTORY_OUTPUT_WIDTH set "VICTORY_OUTPUT_WIDTH=1920"
if not defined VICTORY_OUTPUT_HEIGHT set "VICTORY_OUTPUT_HEIGHT=1080"
if not defined VICTORY_SCALE_FILTER set "VICTORY_SCALE_FILTER=linear"

rem --- Intel Iris Xe (Xe-LP / 16 GB UMA) Compatibility & Mesh Emulation ---
if not defined VICTORY_MESH_EMUL set "VICTORY_MESH_EMUL=auto"
if not defined VICTORY_MESH_RING_MB set "VICTORY_MESH_RING_MB=32"
if not defined VICTORY_UMA_OPTIMIZATION set "VICTORY_UMA_OPTIMIZATION=1"
if not defined VICTORY_INPLACE set "VICTORY_INPLACE=0"
if not defined VICTORY_MAX_GPU_MEMORY_MB set "VICTORY_MAX_GPU_MEMORY_MB=5120"
if not defined VICTORY_GPU_DIAGNOSTICS set "VICTORY_GPU_DIAGNOSTICS=1"

rem --- Texture & Shared UMA Budget Guard (16 GB Total System RAM) ---
if not defined VICTORY_TEXTURE_MAX_DIM set "VICTORY_TEXTURE_MAX_DIM=512"
if not defined VICTORY_TEXTURE_MAX_DIM_AUX set "VICTORY_TEXTURE_MAX_DIM_AUX=256"
if not defined VICTORY_TEXTURE_PRESSURE_CAP set "VICTORY_TEXTURE_PRESSURE_CAP=1"
if not defined VICTORY_CARD_BUFFERS_MB set "VICTORY_CARD_BUFFERS_MB=384"
if not defined VICTORY_WINDOW_KB set "VICTORY_WINDOW_KB=512"
if not defined VICTORY_WINDOW_TAILS set "VICTORY_WINDOW_TAILS=1"
if not defined VICTORY_WINDOW_IDLE_MS set "VICTORY_WINDOW_IDLE_MS=1500"
if not defined VICTORY_SEND_SPARE_MB set "VICTORY_SEND_SPARE_MB=32"
if not defined VICTORY_POOL_BLOCK_MB set "VICTORY_POOL_BLOCK_MB=4"
if not defined VICTORY_POOL_MAX_KB set "VICTORY_POOL_MAX_KB=512"
if not defined VICTORY_SNAPSHOT_POOL_MB set "VICTORY_SNAPSHOT_POOL_MB=128"
if not defined VICTORY_EXACT_TRIM set "VICTORY_EXACT_TRIM=1"
if not defined VICTORY_DSTORAGE_RAM_ACCOUNTING set "VICTORY_DSTORAGE_RAM_ACCOUNTING=1"
if not defined VICTORY_SCRATCH_SPARE_MB set "VICTORY_SCRATCH_SPARE_MB=32"
if not defined VICTORY_POOL_IDLE_BLOCKS set "VICTORY_POOL_IDLE_BLOCKS=2"
if not defined VICTORY_STAGING_SPARES set "VICTORY_STAGING_SPARES=2"
if not defined VICTORY_STAGING_PACK set "VICTORY_STAGING_PACK=1"
if not defined VICTORY_TILE_IDLE_RELEASE set "VICTORY_TILE_IDLE_RELEASE=1"
if not defined VICTORY_LEVELS_ON_DEMAND set "VICTORY_LEVELS_ON_DEMAND=0"
if not defined VICTORY_JOIN_COPIES set "VICTORY_JOIN_COPIES=1"
if not defined VICTORY_JOIN_BARRIERS set "VICTORY_JOIN_BARRIERS=1"
if not defined VICTORY_MAX_ANISO set "VICTORY_MAX_ANISO=4"
if not defined VICTORY_PANEL set "VICTORY_PANEL=1"
if not defined VICTORY_VRAM_STATS set "VICTORY_VRAM_STATS=1"
if not defined VICTORY_SHADOW_LIFT set "VICTORY_SHADOW_LIFT=0.6"
if not defined VICTORY_SHARPEN set "VICTORY_SHARPEN=0.5"
if not defined VICTORY_LOG if not defined RUST_LOG set "VICTORY_LOG=info"

echo [VIctory Iris Xe 720p] Profile: render=%VICTORY_RENDER_WIDTH%x%VICTORY_RENDER_HEIGHT% output=%VICTORY_OUTPUT_WIDTH%x%VICTORY_OUTPUT_HEIGHT% filter=%VICTORY_SCALE_FILTER%
echo [VIctory Iris Xe 720p] Launching "%runner%" ...
"%runner%" run "%VICTORY_GAME_DIR%\game_scarlett_master.exe" --console series-s --execute
set "run_rc=%errorlevel%"
if not "%run_rc%"=="0" (
  echo.
  echo [VIctory Iris Xe 720p] Exited with code %run_rc%.
  echo [VIctory Iris Xe 720p] Check victory-gpu-diag.log and crashes.log for DRED / 0x887A0005 details.
  pause
)
exit /b %run_rc%

:clean_game_dir
set "VICTORY_GAME_DIR=%VICTORY_GAME_DIR:"=%"
:clean_game_dir_loop
if not defined VICTORY_GAME_DIR goto :eof
if "%VICTORY_GAME_DIR:~-1%"==" " (
  set "VICTORY_GAME_DIR=%VICTORY_GAME_DIR:~0,-1%"
  goto :clean_game_dir_loop
)
if "%VICTORY_GAME_DIR:~-1%"=="\" (
  set "VICTORY_GAME_DIR=%VICTORY_GAME_DIR:~0,-1%"
  goto :clean_game_dir_loop
)
goto :eof

:autodetect_game_dir
for %%D in ("%~dp0." "%~dp0.." "%~dp0..\GTA6.Xbox.v1.0.2.1" "%~dp0..\GTA6-Game" "%~dp0..\GTA6-Game\GTA6.Xbox.v1.0.2.1") do (
  if exist "%%~fD\game_scarlett_master.exe" (
    set "VICTORY_GAME_DIR=%%~fD"
    goto :eof
  )
)
for /d %%D in ("%~dp0..\GTA6*" "%~dp0..\GTA6-Game\GTA6*") do (
  if exist "%%~fD\game_scarlett_master.exe" (
    set "VICTORY_GAME_DIR=%%~fD"
    goto :eof
  )
)
goto :eof
