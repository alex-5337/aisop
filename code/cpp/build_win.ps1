# 构建 Windows 版产物（w64devkit + 静态 OpenCV + ZBar DLL）
# output/windows 按程序分子目录：viewer/（识别主程序）、trainer/（纯 Python 训练端）、keygen/（发码工具）
$ErrorActionPreference = 'Stop'
$tool = 'C:\Users\alex\AppData\Local\w64devkit\w64devkit\bin'
# C++ 工程根目录（本脚本所在目录 code\cpp）；仓库根再上两级
$src = $PSScriptRoot
$root = Split-Path (Split-Path $src -Parent) -Parent
$out = "$root\output\windows"
$outViewer = "$out\viewer"
$outTrainer = "$out\trainer"
$outKeygen = "$out\keygen"
$cv = 'C:\Users\alex\AppData\Local\cvbuild'
$cvsrc = 'C:\Users\alex\AppData\Local\cvsrc\opencv-4.12.0'
# ZBar 头文件放仓库内，避免临时目录被清理后构建悄悄退化成只认二维码
$zbar = "$src\third_party\zbar-win"

$env:PATH = "$tool;$env:PATH"
Set-Location $src

# output/ 不入库，干净检出后目录不存在，先建出来
New-Item -ItemType Directory -Force -Path $outViewer, $outTrainer, $outKeygen | Out-Null

# 图标资源每次从 app.rc 重新生成，不在仓库里留过期的 app.res
& "$tool\windres.exe" app.rc -O coff -o app.res
if ($LASTEXITCODE -ne 0) { throw "windres failed: $LASTEXITCODE" }

$cvInc = Get-ChildItem "$cvsrc\modules" -Directory | ForEach-Object { Join-Path $_.FullName 'include' } |
    Where-Object { Test-Path $_ } | ForEach-Object { "-I$_" }

& "$tool\g++.exe" -mwindows -std=c++17 -O2 -o "$outViewer\camera_viewer.exe" `
  src/camera_viewer.cpp src/camera_core.cpp src/ui_app.cpp src/platform_win32.cpp src/app_settings.cpp src/audit_log.cpp src/sha256.cpp src/license_codec.cpp src/license.cpp src/ocr_engine.cpp src/yolo_engine.cpp `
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
Get-Item "$outViewer\camera_viewer.exe" | Select-Object FullName, Length, LastWriteTime

# 文字识别运行库（onnxruntime）：dll 必须与 exe 同级；模型在 common\models，由 exe 向上查找定位
Copy-Item "$root\common\lib\onnxruntime.dll" "$outViewer\" -Force
Copy-Item "$root\common\lib\onnxruntime_providers_shared.dll" "$outViewer\" -Force
# 条码运行库与 exe 同级
Copy-Item "$src\libzbar-0.dll" "$outViewer\" -Force

# 训练端（纯 Python）：脚本 + 启动 bat，训练依赖 ultralytics 由本机 Python 环境提供
Copy-Item "$root\code\trainer\label_trainer.py", "$root\code\trainer\train_backend.py" "$outTrainer\" -Force
foreach ($pkg in @("ltcore", "trainer_ui")) {
    $outPkg = Join-Path $outTrainer $pkg
    if (Test-Path $outPkg) { Remove-Item $outPkg -Recurse -Force }
    Copy-Item (Join-Path "$root\code\trainer" $pkg) $outPkg -Recurse -Force
    Get-ChildItem $outPkg -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
}
Set-Content -Path "$outTrainer\启动训练器.bat" -Value "@echo off`r`nstart `"`" pythonw `"%~dp0label_trainer.py`"`r`n" -Encoding ASCII

# 注册机（只给内部发码用，不要随软件分发）：可视化版 keygen.exe + 命令行版 keygen_cli.exe
& "$tool\g++.exe" -mwindows -std=c++17 -O2 -o "$outKeygen\keygen.exe" `
  tools/keygen_gui.cpp src/license_codec.cpp src/sha256.cpp `
  third_party/imgui/imgui.cpp third_party/imgui/imgui_draw.cpp third_party/imgui/imgui_tables.cpp third_party/imgui/imgui_widgets.cpp `
  third_party/imgui/backends/imgui_impl_win32.cpp third_party/imgui/backends/imgui_impl_dx11.cpp `
  -Isrc -Ithird_party/imgui `
  -ld3d11 -ld3dcompiler -ldxgi -ldwmapi -lgdi32 -lole32 -loleaut32 -lshell32 -luser32 -lcomdlg32 `
  -static-libgcc -static-libstdc++
if ($LASTEXITCODE -ne 0) { throw "keygen gui build failed: $LASTEXITCODE" }
Get-Item "$outKeygen\keygen.exe" | Select-Object FullName, Length, LastWriteTime

& "$tool\g++.exe" -std=c++17 -O2 -o "$outKeygen\keygen_cli.exe" `
  tools/keygen.cpp src/license_codec.cpp src/sha256.cpp `
  -Isrc -static-libgcc -static-libstdc++
if ($LASTEXITCODE -ne 0) { throw "keygen cli build failed: $LASTEXITCODE" }
Get-Item "$outKeygen\keygen_cli.exe" | Select-Object FullName, Length, LastWriteTime
