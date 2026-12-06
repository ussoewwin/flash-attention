@echo off
start "FA_Linux_Build" /min wsl.exe -d Ubuntu -u root -e bash /root/build_legacy.sh
exit /b 0
