@echo off
echo J.A.R.V.I.S. Server start ho raha hai...
start /min python app.py
timeout /t 3 >nul
echo Browser launch kiya ja raha hai...
start http://127.0.0.1:5000
pause