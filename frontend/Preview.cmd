@echo off
cd /d "%~dp0"
set "PATH=%ProgramFiles%\nodejs;%PATH%"
call npm.cmd exec -- vite preview --host 127.0.0.1 --port 4173 --strictPort --open
