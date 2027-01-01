@echo off
setlocal
python "%~dp0stratamoe" %*
exit /b %ERRORLEVEL%
