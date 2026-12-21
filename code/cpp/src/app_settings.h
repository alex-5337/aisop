// app_settings.h
// 设置持久化：把开始页 / 检测页的所有配置写到 <运行根>/common/runtime/settings.ini，
// 下次启动自动恢复。
#pragma once

#include <string>

struct PersistedSettings
{
    bool valid = false;

    std::string deviceName; // 按名称记忆，设备索引在插拔后会变
    bool autoSelectUsb = true;
    std::string formatName; // MJPG / YUY2 ...
    int width = 1920;
    int height = 1080;
    double fps = 30.0;
    float zoom = 1.0f;
    bool focusAuto = true;
    int focusValue = 0;
    bool autoZoom = false;  // 自动变焦（按清晰度，仅硬件变焦可用）
    bool autoFocus = false; // 自动对焦（硬件优先、软件兜底）
    int debounceMs = 2000;
    bool ocrEnabled = true; // 是否启用文字识别（PP-OCRv6，独立识别项）
    bool ocrMultiScale = true; // 单帧多尺度放大识别（1x/2x/5x/10x 取最高置信度）
    int ocrIntervalMs = 1000;  // 文字识别采样间隔（毫秒）
    int ocrScalePercent = 100; // 文字识别采样缩放（100 = 待检区原图，>100 放大后再识别）
    bool yoloEnabled = false; // 是否启用目标检测（YOLO11n，独立识别项）
    int yoloConfPercent = 25; // 目标检测置信度阈值（百分比）
    // 启用的条码类型，逗号分隔的 zbar 符号名（如 CODE-128,QR-Code）；空 = 全部
    std::string symbologies;
};

// 运行时根目录：从 exe 目录向上查找含 common 的目录（兼容 output/windows/<app>/
// 子目录结构与旧发布包放法），找不到回退当前工作目录
std::string RuntimeRootDirectory();

// 配置目录：<运行根>/common/runtime
std::string SettingsDirectory();

// 模型目录：<运行根>/common/models（存放 OCR 模型与字典）
std::string ModelDirectory();

// ImGui 窗口布局文件：<运行根>/common/runtime/imgui.ini
// 返回的指针在进程内一直有效，可直接赋给 ImGuiIO::IniFilename
const char* ImGuiIniFilename();

// 读取 / 写入 settings.ini；读取失败（首次运行）时返回 false
bool LoadPersistedSettings(PersistedSettings& s);
bool SavePersistedSettings(const PersistedSettings& s);
