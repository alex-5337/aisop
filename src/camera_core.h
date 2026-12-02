// camera_core.h
// 采集 + 识别 + 防抖 的核心逻辑，与 UI 解耦，供开始页 / 检测页 / 命令行模式共用。
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

// 可选依赖：zbar（一维码 + 二维码）与 OpenCV objdetect（二维码兜底）
#if defined(__has_include)
#  if __has_include(<opencv2/objdetect.hpp>)
#    include <opencv2/objdetect.hpp>
#    define HAS_CV_QR 1
#  endif
#  if __has_include(<zbar.h>)
#    include <zbar.h>
#    define HAS_ZBAR 1
#  endif
#endif
#ifdef NO_ZBAR
#  undef HAS_ZBAR
#endif
#ifdef HAS_ZBAR
// ZBar 0.23+ 把 C API 放进 namespace zbar，0.10 等旧版在全局命名空间
#  ifdef ZBAR_OLD_NS
#    define ZBAR_SCOPE
#  else
#    define ZBAR_SCOPE zbar::
#  endif
#endif

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// -----------------------------------------------------------------------------
// 设备
// -----------------------------------------------------------------------------
struct DeviceInfo
{
    int index;
    std::string name;
};

// Windows: DirectShow 枚举；Linux: 扫描 /dev/video*
std::vector<DeviceInfo> EnumerateDevices();

struct CameraConfig
{
    int width = 1920;
    int height = 1080;
    int fps = 30;
    bool mjpg = true;
};

// -----------------------------------------------------------------------------
// 识别结果
// -----------------------------------------------------------------------------
struct Detection
{
    std::string type;
    std::string data;
    std::vector<cv::Point2f> pts;
    bool fresh = true; // 本次是否属于需要上报的新码（防抖判定）
};

struct HistoryEntry
{
    std::string time;
    std::string type;
    std::string data;
    std::string snapshotPath; // 识别瞬间保存的截图（UI 层回填）
};

std::string NowTimeString();

// 条码 / 二维码识别器（ZBar 优先，缺 zbar.h 时退回 OpenCV QR）
class CodeScanner
{
public:
    CodeScanner();
    ~CodeScanner();

    bool HasZbar() const;
    bool HasQrFallback() const;
    void Scan(const cv::Mat& bgrOrGray, std::vector<Detection>& out);

private:
#ifdef HAS_ZBAR
    void ScanZbar(const cv::Mat& gray, std::vector<Detection>& out);
#endif
#ifdef HAS_CV_QR
    void ScanQr(const cv::Mat& bgr, std::vector<Detection>& out);
#endif

#ifdef HAS_ZBAR
    ZBAR_SCOPE zbar_image_scanner_t* zbar_ = nullptr;
#endif
#ifdef HAS_CV_QR
    cv::QRCodeDetector qr_;
#endif
};

// 防抖：同一个码持续停在画面里只上报一次，离开超过 resetMs 后再出现算新的一次
class Debouncer
{
public:
    void Update(std::vector<Detection>& results, int resetMs);

private:
    static long long GapMs(const std::chrono::steady_clock::time_point& now,
                           const std::chrono::steady_clock::time_point& then);
    std::map<std::string, std::chrono::steady_clock::time_point> lastSeen_;
};

// -----------------------------------------------------------------------------
// 采集会话
// -----------------------------------------------------------------------------
class CameraSession
{
public:
    CameraSession() {}
    ~CameraSession();

    bool Open(int index, const CameraConfig& cfg, std::string& err);
    // 用视频文件 / 图片代替摄像头（无界面测试用）
    bool OpenFile(const std::string& path, std::string& err);
    void Close();
    bool IsOpen() const { return opened_; }

    void SetDebounceMs(int ms) { debounceMs_ = ms; }
    int DebounceMs() const { return debounceMs_; }

    // 变焦：优先走摄像头硬件，设备不支持或设置失败时用中心裁剪的数字变焦
    void SetZoom(float zoom);
    float Zoom() const { return zoom_; }
    bool HardwareZoomSupported() const { return hwZoomSupported_; }
    bool HardwareZoomActive() const { return hwZoomActive_; }

    // 取一帧并驱动后台识别；返回 false 表示取流中断
    bool Poll(cv::Mat& frame);

    const std::vector<Detection>& Results() const { return results_; }
    const std::deque<HistoryEntry>& History() const { return history_; }
    // 取出自上次调用以来新上报的记录（用于终端打印 / 外部集成）
    std::vector<HistoryEntry> TakeNewEvents();
    // 给历史记录中倒数第 backIndex 条（0 = 最后一条）附加截图路径
    void AttachSnapshotPath(int backIndex, const std::string& path);

    double Fps() const { return fps_; }
    bool Lost() const { return lost_; }
    const std::string& Description() const { return desc_; }

private:
    void SubmitIfNeeded(const cv::Mat& frame);
    void CollectResults();
    void InitHardwareZoom(int index);
    void ReleaseHardwareZoom();

    cv::VideoCapture cap_;
    bool opened_ = false;
    int debounceMs_ = 1500;
    float zoom_ = 1.0f;

    // 硬件变焦状态（Windows: IAMCameraControl*，Linux: 无长持有句柄）
    bool hwZoomSupported_ = false;
    bool hwZoomActive_ = false;
    long hwZoomMin_ = 0;
    long hwZoomMax_ = 0;
    long hwZoomStep_ = 1;
    int hwZoomIndex_ = -1;
    void* hwZoomCtrl_ = nullptr;

    CodeScanner scanner_;
    struct ScanWorker;
    ScanWorker* worker_ = nullptr;

    Debouncer debouncer_;
    std::vector<Detection> results_;
    std::deque<HistoryEntry> history_;
    std::vector<HistoryEntry> newEvents_;
    bool hadDetection_ = false;
    bool lost_ = false;
    std::string desc_;

    long long frameNo_ = 0;
    int statFrames_ = 0;
    double fps_ = 0.0;
    std::chrono::steady_clock::time_point statTime_ = std::chrono::steady_clock::now();
};

// 打开摄像头（分辨率 / MJPG / FPS 必须在 open 时通过参数列表协商）
bool OpenCameraStream(cv::VideoCapture& cap, int index, const CameraConfig& cfg, std::string& err,
                      std::string* actualDesc = nullptr);
