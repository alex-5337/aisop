// ui_app.h
// ImGui 界面：开始页（选设备 / 配置）+ 检测页（视频 + 识别记录），互相独立、可继续加页面。
#pragma once

#include "camera_core.h"
#include "license.h"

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
    std::string code;  // 任务编号（全局唯一）：毫秒级序列化时间戳，如 20261203235812123
    std::string stamp; // 目录时间戳，如 20261203_235812123
    std::string dir;
    std::vector<HistoryEntry> entries;
};

// 一次检测会话的落盘记录（output/captures/时间戳/）
struct RecordSession
{
    std::string dir;
    std::string name; // 目录名，例如 20261202_100329
    std::vector<std::string> snapshots;
    std::string video;
    long long videoBytes = 0;
};

// 录像写入器：MJPG 编码和写盘放到独立线程，主线程只投递一帧就走，
// 不再被编码耗时拖住画面刷新。队列有上限，满了就等一下，保证不丢帧。
// 分段、收尾、审计登记都在工作线程里做，审计模块本身是线程安全的。
class VideoRecorder
{
public:
    VideoRecorder() {}
    ~VideoRecorder();

    // 设定本次任务的保存目录和帧率；文件等第一帧到达时才创建
    void Begin(const std::string& dir, int fps);
    // 投递一帧（内部会拷贝，因为采集缓冲区下一帧就被覆盖）
    void Post(const cv::Mat& frame);
    // 排空队列、关闭文件、登记最后一段；可重复调用
    void End();

    bool Failed() const;      // 出错后不再接收新帧
    std::string Error() const;

private:
    void Run();
    void WriteFrame(const cv::Mat& frame);
    void CloseFile();
    std::string SegmentPath() const; // 只由工作线程调用

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<cv::Mat> queue_;
    std::thread worker_;
    std::string dir_;
    int fps_ = 30;
    bool stopping_ = false;
    bool failed_ = false;
    std::string error_;

    // 下面这些只有工作线程碰，不需要加锁
    cv::VideoWriter writer_;
    cv::Size size_;
    int segment_ = 0; // 0=session.avi，1=session_002.avi…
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
    // 当前设备实际支持的采集格式 / 变焦能力（由设备枚举得到）
    std::vector<CameraFormat> camFormats;
    int capsDeviceIndex = -1;
    ZoomCapability zoomCap;
    FocusCapability focusCap; // 当前设备的对焦能力（不支持时不显示对焦 UI）
    bool focusAuto = true;
    int focusValue = 0;
    int resolutionSel = 0;
    int fpsSel = 0;
    int formatSel = 0;
    bool autoSelectUsb = true;

    // 会话
    CameraSession session;
    int debounceMs = 2000; // 默认 2s：覆盖 1080p 单次漏检最长约 1.4s（实测）
    // 文字识别：和条码在同一帧上统一采样、合并成一条记录
    bool ocrEnabled = true;
    bool ocrMultiScale = true; // 单帧多尺度放大识别（取最高置信度的一票）
    int ocrIntervalMs = 1000;   // 识别采样间隔（毫秒）：同一帧同时跑条码 + 文字
    int ocrScalePercent = 100;  // 文字识别采样压缩比（100 = 待检区原图）
    // 目标检测：与文字识别平级的独立识别项，整帧检测
    bool yoloEnabled = false;
    int yoloConfPercent = 25; // 置信度阈值（百分比）
    // 启用的条码类型（zbar 符号名）；空 = 全部
    std::vector<std::string> symbologies;
    float zoom = 1.0f;     // 当前变焦倍数（范围由 zoomCap 决定）
    // 自动变焦 / 自动对焦：只用于持久化与初值，显示与开关一律读 session
    bool autoZoom = false;
    bool autoFocus = false;
    std::string autoHint; // 手动接管后的提示文案

    // 录像与识别截图
    VideoRecorder recorder;
    std::string captureDir;
    std::string recordError;
    int recordFps = 30;
    int snapshotSeq = 0;

    // 软件注册
    std::string machineCode;
    LicenseStatus license;
    bool licenseDialogOpen = false;
    char licenseInput[64] = {0};
    std::string licenseError;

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

// 退出时强制保存一次当前设置（common/runtime/settings.ini）
void SaveAppStateSettings(AppState& app);

// 应用深色主题（初始化时调用一次）；uiScale 为 DPI 缩放系数（1.0 = 96 DPI）
void ApplyTheme(float uiScale = 1.0f);

// 绘制一帧 UI（平台层每帧调用），返回 false 表示请求退出
bool DrawApp(AppState& app);

// 用系统默认程序打开文件或文件夹（平台层实现）
void OpenPathExternal(const std::string& path);
