# Downloads ONNX face models and Microsoft ONNX Runtime DLL (v1.31.0 win-x64)
# required to run or build FaceGate completely offline.

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path "models" | Out-Null

Write-Host "1/4 Downloading YuNet face detector (MIT, 0.22 MB)..." -ForegroundColor Cyan
curl.exe -sSL -o "models\face_detection_yunet_2023mar.onnx" `
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"

Write-Host "2/4 Downloading SFace recognizer (Apache 2.0, 36.9 MB)..." -ForegroundColor Cyan
curl.exe -sSL -o "models\face_recognition_sface_2021dec.onnx" `
    "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"

Write-Host "3/4 Downloading EdgeFace-S recognizer (CC BY-NC-SA 4.0, 14.1 MB)..." -ForegroundColor Cyan
curl.exe -sSL -o "models\edgeface_s_gamma_05.onnx" `
    "https://huggingface.co/yakhyo/uniface-weights/resolve/main/edgeface_s_gamma_05.onnx"

Write-Host "4/4 Downloading Microsoft ONNX Runtime v1.31.0 (win-x64 CPU)..." -ForegroundColor Cyan
$zip = Join-Path $env:TEMP "ort_1_31_0.zip"
$dest = Join-Path $env:TEMP "ort_1_31_0"
curl.exe -sSL -o $zip `
    "https://github.com/microsoft/onnxruntime/releases/download/v1.31.0/onnxruntime-win-x64-1.31.0.zip"

if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
Expand-Archive -Path $zip -DestinationPath $dest -Force

$dll = Get-ChildItem $dest -Recurse -Filter "onnxruntime.dll" | Select-Object -First 1
Copy-Item $dll.FullName "onnxruntime.dll" -Force

$shared = Get-ChildItem $dest -Recurse -Filter "onnxruntime_providers_shared.dll" | Select-Object -First 1
if ($shared) { Copy-Item $shared.FullName "onnxruntime_providers_shared.dll" -Force }

Remove-Item $zip, $dest -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "`nDone! All offline runtime assets are ready." -ForegroundColor Green
Get-ChildItem "models\*.onnx", "*.dll" | Select-Object Name, @{N='SizeMB';E={[math]::Round($_.Length/1MB,2)}}
