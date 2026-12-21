// android_paths.h
// Android 平台路径与设备标识：由 JNI 启动时注入，供原生核心复用。
#pragma once

#include <string>

void SetAndroidBaseDir(const std::string& dir);
std::string AndroidBaseDir();

void SetAndroidDeviceId(const std::string& id);
std::string AndroidDeviceId();