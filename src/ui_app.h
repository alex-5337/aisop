// ui_app.h
// ImGui 界面：开始页（选设备 / 配置）+ 检测页（视频 + 识别记录），互相独立、可继续加页面。
#pragma once

#include "camera_core.h"

#include "imgui.h"

#include <string>
#include <vector>

// 视频纹理：由平台层（D3D11 / OpenGL）实现
struct VideoTexture
{
    virtual ~VideoTexture() {}
    virtual ImTextureID Upload(const cv::Mat& bgr) = 0;
};

// 检测页“识别记录”树里的一个任务（一次开始→结束）
struct TaskLog
{
    int id = 0;
    std::string stamp;
    std::string dir;
    std::vector<HistoryEntry> entries;
};

// 一次检测会话的落盘记录（captures/时间戳/）
struct RecordSession
{
    std::string dir;
    std::string name; // 目录名，例如 20261202_100329
    std::vector<std::string> snapshots;
    std::string video;
    long long videoBytes = 0;
};

struct AppState
{
    enum class Page
    {
        Start,
        Detect,
        Records
    };

    enum class RunState
    {
        Running,
        Paused,
        Stopped
    };

    Page page = Page::Start;
    RunState runState = RunState::Running;

    // 开始页配置
    std::vector<DeviceInfo> devices;
    int deviceSel = -1;
    int resolutionSel = 0; // 0:1920x1080 1:1280x720 2:640x480
    int fpsSel = 0;        // 0:30 1:20 2:15
    int formatSel = 0;     // 0:MJPG 1:YUYV
    bool autoSelectUsb = true;

    // 会话
    CameraSession session;
    int debounceMs = 1500;
    float zoom = 1.0f; // 数字变焦倍数

    // 录像与识别截图
    cv::VideoWriter recorder;
    cv::Size recordSize;
    std::string captureDir;
    std::string recordError;
    int recordFps = 30;
    int snapshotSeq = 0;

    // 检测页识别记录（按任务分组、可折叠）
    std::vector<TaskLog> taskLogs;
    int nextTaskId = 1;

    // 记录页
    std::vector<RecordSession> records;
    int recordSel = -1;
    int shotSel = -1;
    std::string previewPath;
    ImTextureID previewTex = 0;
    ImVec2 previewSize = ImVec2(0, 0);
    std::string startError;
    std::string notice;

    VideoTexture* texture = nullptr;
    ImTextureID videoTex = 0;
    ImVec2 videoSize = ImVec2(0, 0);
    bool requestQuit = false;
};

// 刷新设备列表（保留当前选择，若存在）
void RefreshDevices(AppState& app);

// 根据当前选择构造配置
CameraConfig BuildConfig(const AppState& app);

// 打开会话，成功返回 true
bool StartSession(AppState& app);

// 应用深色主题（初始化时调用一次）；uiScale 为 DPI 缩放系数（1.0 = 96 DPI）
void ApplyTheme(float uiScale = 1.0f);

// 绘制一帧 UI（平台层每帧调用），返回 false 表示请求退出
bool DrawApp(AppState& app);

// 用系统默认程序打开文件或文件夹（平台层实现）
void OpenPathExternal(const std::string& path);
