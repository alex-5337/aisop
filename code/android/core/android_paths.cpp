// android_paths.cpp
// Android 平台注入的根目录与设备标识。
#include "android_paths.h"

#include <mutex>

namespace
{
std::mutex g_mutex;
std::string g_baseDir;
std::string g_deviceId = "unknown";
} // namespace

void SetAndroidBaseDir(const std::string& dir)
{
    std::lock_guard<std::mutex> lk(g_mutex);
    g_baseDir = dir;
}

std::string AndroidBaseDir()
{
    std::lock_guard<std::mutex> lk(g_mutex);
    return g_baseDir;
}

void SetAndroidDeviceId(const std::string& id)
{
    std::lock_guard<std::mutex> lk(g_mutex);
    g_deviceId = id.empty() ? "unknown" : id;
}

std::string AndroidDeviceId()
{
    std::lock_guard<std::mutex> lk(g_mutex);
    return g_deviceId;
}