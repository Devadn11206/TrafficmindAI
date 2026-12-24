@echo off
echo ===================================================
echo   TRAFFICMIND AI - Clean Shutdown
echo ===================================================

taskkill /FI "WINDOWTITLE eq TrafficMind-API*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq TrafficMind-Worker*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq TrafficMind-Frontend*" /T /F >nul 2>&1

echo Stopped TrafficMind-API, TrafficMind-Worker, and TrafficMind-Frontend windows.
