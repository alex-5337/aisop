#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 AISOP Android APK（x86_64 + arm64-v8a）。

环境要求：
  JDK 17+ / Gradle 8.9 / Android SDK（platform 35、build-tools 35.0.0、
  NDK 27.2.12479018、CMake 3.22.1）。

可通过环境变量覆盖：
  JAVA_HOME、ANDROID_SDK_ROOT、GRADLE_BAT
默认值对应当前开发机，其他机器请设置环境变量。
"""

import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
APK = ROOT / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
# 产物统一落到仓库根的 output/android（ROOT 是 code/android，上两级即仓库根）
OUT = ROOT.parent.parent / "output" / "android" / "AisopScanner-debug.apk"

JAVA_HOME = os.environ.get("JAVA_HOME", r"D:\app\zulu21.48.17-ca-jdk21.0.10-win_x64")
SDK = (
    os.environ.get("ANDROID_SDK_ROOT")
    or os.environ.get("ANDROID_HOME")
    or r"D:\app\android-sdk"
)
GRADLE = os.environ.get("GRADLE_BAT", r"D:\app\android-deps\gradle-8.9\bin\gradle.bat")


def main() -> int:
    if not pathlib.Path(GRADLE).exists():
        print(f"找不到 Gradle: {GRADLE}\n请设置 GRADLE_BAT 环境变量。", file=sys.stderr)
        return 1
    if not pathlib.Path(JAVA_HOME).exists():
        print(f"找不到 JDK: {JAVA_HOME}\n请设置 JAVA_HOME 环境变量。", file=sys.stderr)
        return 1
    if not (pathlib.Path(SDK) / "platforms").exists():
        print(f"Android SDK 不完整: {SDK}\n请设置 ANDROID_SDK_ROOT 环境变量。", file=sys.stderr)
        return 1

    # local.properties 里 sdk.dir 使用 Java Properties 转义
    sdk_escaped = str(SDK).replace("\\", "\\\\").replace(":", "\\:")
    (ROOT / "local.properties").write_text(f"sdk.dir={sdk_escaped}\n", encoding="utf-8")

    env = os.environ.copy()
    env["JAVA_HOME"] = JAVA_HOME
    cmd = ["cmd", "/c", GRADLE, "-p", str(ROOT), ":app:assembleDebug", "--console=plain"]
    print("执行:", " ".join(cmd))
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        return proc.returncode

    if not APK.exists():
        print(f"构建结束但未找到 APK: {APK}", file=sys.stderr)
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(APK, OUT)
    print(f"\nAPK: {OUT}\n大小: {OUT.stat().st_size / 1024 / 1024:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())