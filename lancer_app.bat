@echo off
REM Lance l'assistant Regard 360 : double-cliquer sur ce fichier.
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERREUR] Environnement .venv introuvable. Voir la section Installation du README.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"

REM Ollama doit repondre pour les embeddings et la discussion
curl -s -o nul http://localhost:11434/api/tags
if errorlevel 1 (
    echo Demarrage d'Ollama...
    start "Ollama" /min ollama serve
    timeout /t 5 /nobreak >nul
)

echo Ouverture de l'assistant dans le navigateur. Fermer cette fenetre pour arreter.
streamlit run app.py
pause
