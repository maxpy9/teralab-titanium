@echo off
cd /d "%~dp0"
where ollama >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
  echo Installa Ollama da https://ollama.com/download prima di continuare.
  pause
  exit /b 1
)
echo Creazione modello locale teralab-titanium in Ollama...
ollama create teralab-titanium -f Modelfile
echo Pronto! Avvia la chat con: ollama run teralab-titanium
pause
