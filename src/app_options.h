// app_options.h
// 命令行选项，以及跨平台共享的少量声明。
#pragma once

#include "imgui.h"

#include <string>

struct Options
{
    bool list = false;
    bool noScan = false;
    std::string device;
    std::string input;
    std::string snapshot;
    int width = 1920;
    int height = 1080;
    int fps = 30;
    int seconds = 0;
    int debounceMs = 1500;
    bool autoStart = false;
};

// 平台层实现（platform_win32.cpp / platform_glfw.cpp）
int RunUi(const Options& o);

// 通用实现（camera_viewer.cpp）
void LoadUiFont(ImGuiIO& io, float uiScale);
void ConsoleOut(const char* fmt, ...);
void ConsoleErr(const char* fmt, ...);