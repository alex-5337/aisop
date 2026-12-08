# 构建 Windows 版 camera_viewer.exe（w64devkit + 静态 OpenCV + zbar）
$ErrorActionPreference = 'Stop'
$tool = 'C:\Users\alex\AppData\Local\w64devkit\w64devkit\bin'
$src = 'd:\diy\aisop'
$cv = 'C:\Users\alex\AppData\Local\cvbuild'
$cvsrc = 'C:\Users\alex\AppData\Local\cvsrc\opencv-4.12.0'
# ZBar 头文件放仓库内，避免临时目录被清理后构建悄悄退化成只认二维码
$zbar = "$src\third_party\zbar-win"

$env:PATH = "$tool;$env:PATH"
Set-Location $src

$cvInc = Get-ChildItem "$cvsrc\modules" -Directory | ForEach-Object { Join-Path $_.FullName 'include' } |
    Where-Object { Test-Path $_ } | ForEach-Object { "-I$_" }

& "$tool\g++.exe" -mwindows -std=c++17 -O2 -o "$src\output\windows\camera_viewer.exe" `
  src/camera_viewer.cpp src/camera_core.cpp src/ui_app.cpp src/platform_win32.cpp src/app_settings.cpp src/audit_log.cpp src/sha256.cpp src/license_codec.cpp src/license.cpp src/ocr_engine.cpp `
  third_party/imgui/imgui.cpp third_party/imgui/imgui_draw.cpp third_party/imgui/imgui_tables.cpp third_party/imgui/imgui_widgets.cpp `
  third_party/imgui/backends/imgui_impl_win32.cpp third_party/imgui/backends/imgui_impl_dx11.cpp `
  app.res `
  -Isrc -Ithird_party/imgui -Ithird_party/onnxruntime -I"$cv" @cvInc -I"$zbar\include" `
  -L"$cv\lib" -L"$cv\3rdparty\lib" `
  "$src\libzbar-0.dll" `
  -lopencv_world4120 -llibjpeg-turbo -llibpng -lzlib `
  -ld3d11 -ld3dcompiler -ldxgi -ldwmapi -lole32 -loleaut32 -luuid -lstrmiids `
  -lgdi32 -lcomdlg32 -lwinmm -lws2_32 -lshell32 -luser32 -lcomctl32 -ladvapi32 -lwinpthread `
  -static-libgcc -static-libstdc++

if ($LASTEXITCODE -ne 0) { throw "build failed: $LASTEXITCODE" }
Get-Item "$src\output\windows\camera_viewer.exe" | Select-Object FullName, Length, LastWriteTime

# 文字识别运行库与模型（PP-OCRv6 small）：dll 放 exe 同级，模型放 models 子目录
Copy-Item "$src\assets\ocr\onnxruntime.dll" "$src\output\windows\" -Force
Copy-Item "$src\assets\ocr\onnxruntime_providers_shared.dll" "$src\output\windows\" -Force
New-Item -ItemType Directory -Force -Path "$src\output\windows\models" | Out-Null
Copy-Item "$src\assets\ocr\models\*" "$src\output\windows\models\" -Force

# 注册机（只给内部发码用，不要随软件分发）：可视化版 keygen.exe + 命令行版 keygen_cli.exe
& "$tool\g++.exe" -mwindows -std=c++17 -O2 -o "$src\output\windows\keygen.exe" `
  tools/keygen_gui.cpp src/license_codec.cpp src/sha256.cpp `
  third_party/imgui/imgui.cpp third_party/imgui/imgui_draw.cpp third_party/imgui/imgui_tables.cpp third_party/imgui/imgui_widgets.cpp `
  third_party/imgui/backends/imgui_impl_win32.cpp third_party/imgui/backends/imgui_impl_dx11.cpp `
  -Isrc -Ithird_party/imgui `
  -ld3d11 -ld3dcompiler -ldxgi -ldwmapi -lgdi32 -lole32 -luuid -lshell32 -luser32 -lcomdlg32 `
  -static-libgcc -static-libstdc++
if ($LASTEXITCODE -ne 0) { throw "keygen gui build failed: $LASTEXITCODE" }
Get-Item "$src\output\windows\keygen.exe" | Select-Object FullName, Length, LastWriteTime

& "$tool\g++.exe" -std=c++17 -O2 -o "$src\output\windows\keygen_cli.exe" `
  tools/keygen.cpp src/license_codec.cpp src/sha256.cpp `
  -Isrc -static-libgcc -static-libstdc++
if ($LASTEXITCODE -ne 0) { throw "keygen cli build failed: $LASTEXITCODE" }
Get-Item "$src\output\windows\keygen_cli.exe" | Select-Object FullName, Length, LastWriteTime
