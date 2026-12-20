@echo off
setlocal
set "TEMP=D:\AI-Workspace\08_Cache_Temp\AI_Workbench"
set "TMP=D:\AI-Workspace\08_Cache_Temp\AI_Workbench"
set "OLLAMA_MODELS=D:\AI_Hub\models\ollama"
set "OLLAMA_MAX_LOADED_MODELS=1"
set "OLLAMA_KEEP_ALIVE=5m"
set "OLLAMA_FLASH_ATTENTION=1"
set "OLLAMA_KV_CACHE_TYPE=q8_0"

start "" "D:\AI-Workspace\12_Repositories\AI_Workbench\.venv\Scripts\pythonw.exe" "D:\AI-Workspace\12_Repositories\AI_Workbench\main.py"
endlocal
