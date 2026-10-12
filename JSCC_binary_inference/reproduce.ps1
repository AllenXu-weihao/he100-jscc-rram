$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Here
python -m pip install -r requirements.txt
python export_array_mapping.py
python run_inference.py --image .\input_digit5.png --channel AWGN --snr 19 --seed 20260719
