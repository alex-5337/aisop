// camera_core.h
// 采集 + 识别 + 防抖 的核心逻辑，与 UI 解耦，供开始页 / 检测页 / 命令行模式共用。
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "ocr_engine.h"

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

// 摄像头实际支持的一种采集格式（FourCC + 分辨率 + 某个可用帧率）
struct CameraFormat
{
    int fourcc = 0; // 0 表示未知 / 默认（MJPG）
    std::string name; // 例如 MJPG / YUY2 / NV12
    int width = 0;
    int height = 0;
    double fps = 0.0; // 该组合下的一个可用帧率，0 表示未知
};

// 查询指定摄像头支持的采集格式；失败或驱动不支持时返回空
std::vector<CameraFormat> EnumerateCameraFormats(int deviceIndex);

// 变焦能力：硬件变焦优先，否则用数字（软件）变焦
struct ZoomCapability
{
    bool hardware = false;
    float min = 1.0f;
    float max = 4.0f;
    float step = 0.25f;
};

// 查询指定摄像头的变焦能力（含硬件变焦范围）
ZoomCapability QueryZoomCapability(int deviceIndex);

// 对焦能力：只有硬件暴露对焦控制时才处理（固定焦距设备不显示对焦 UI）
struct FocusCapability
{
    bool supported = false;     // 是否有对焦控制
    bool autoSupported = false; // 是否支持自动对焦
    bool currentAuto = false;   // 当前是否处于自动对焦
    int min = 0;
    int max = 0;
    int step = 1;
    int defaultValue = 0;
    int currentValue = 0;
};

// 查询指定摄像头的对焦能力
FocusCapability QueryFocusCapability(int deviceIndex);

// 自动变焦 / 自动对焦的运行状态（供界面显示）
struct AutoOpticsStatus
{
    bool zoomAuto = false;
    bool focusAuto = false;
    bool scanning = false;       // 是否正在扫描
    float sharpness = 0.0f;      // 最近一次清晰度
    float bestSharpness = 0.0f;  // 本轮最佳清晰度
    std::string text;            // 状态文案
};

struct CameraConfig
{
    int width = 1920;
    int height = 1080;
    int fps = 30;
    int fourcc = 0; // 0 表示默认 MJPG；否则使用指定 FourCC
};

// OCR 只识别画面中心的长条取景区域（金属条字符场景），
// 比例与检测页上画的取景条保持一致
constexpr float kOcrStripWidth = 0.90f;
constexpr float kOcrStripHeight = 0.18f;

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

// 支持的条码类型（zbar 符号名，顺序即设置页展示顺序）；默认全部启用
const std::vector<std::string>& AllBarcodeSymbologies();

// 条码 / 二维码识别器（ZBar 优先，缺 zbar.h 时退回 OpenCV QR）
class CodeScanner
{
public:
    CodeScanner();
    ~CodeScanner();

    bool HasZbar() const;
    bool HasQrFallback() const;
    // 一轮扫完 0° + 全部倾角（-90°~60°，15° 一档），命中即返回。
    void Scan(const cv::Mat& bgrOrGray, std::vector<Detection>& out);

    // 只识别指定的条码类型（zbar 符号名）；传空表示全部
    void SetSymbologies(const std::vector<std::string>& names);

private:
#ifdef HAS_CV_QR
    void ScanQr(const cv::Mat& bgr, std::vector<Detection>& out);
#endif

#ifdef HAS_ZBAR
    ZBAR_SCOPE zbar_image_scanner_t* zbar_ = nullptr;
#endif
    std::vector<std::string> symbologies_ = AllBarcodeSymbologies();
#ifdef HAS_CV_QR
    cv::QRCodeDetector qr_;
#endif
};

// 防抖：同一个码持续停在画面里只上报一次，离开超过 resetMs 后再出现算新的一次
class Debouncer
{
public:
    void Update(std::vector<Detection>& results, int resetMs);
    // 只记录“这些码还在画面里”，不上报（镜头调整期间用，避免结束后重复记录）
    void Touch(std::vector<Detection>& results);
    // 清空记录：新开一次采集/任务时调用，避免上一个任务的状态压住新结果
    void Reset() { lastSeen_.clear(); }

private:
    static long long GapMs(const std::chrono::steady_clock::time_point& now,
                           const std::chrono::steady_clock::time_point& then);

    struct SeenInfo
    {
        std::chrono::steady_clock::time_point lastSeen;    // 最后一次出现在结果里
        std::chrono::steady_clock::time_point absentSince; // 最近一次开始缺失的时间
        bool presentLast = false;                          // 上一次扫描结果里是否有它
    };
    std::map<std::string, SeenInfo> lastSeen_;
};

// 画面指纹：整幅画面按固定大小分块，每块去掉均值后存下来。
// 比对时逐块算归一化互相关，只看有纹理的块，取最差 10% 分位当差异。
// 不整幅缩小求平均：线缆只占画面很小一条，缩小后字符全糊掉，
// 差异被大片空白桌面稀释，换了工件也判成“相同”。
struct SceneRef
{
    cv::Size size;                 // 生成时画面的尺寸
    std::vector<double> norms;     // 每块的 L2 范数（判断这块有没有纹理）
    std::vector<cv::Mat> blocks;   // 有纹理的块（CV_32F，已去均值）；空白块留空
    bool empty() const { return norms.empty(); }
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
    // Android：摄像头由 CameraX 采集，帧通过 PushFrame 注入，不走 cv::VideoCapture
    bool OpenExternal(const std::string& desc);
    // 注入一帧已转正的 BGR 画面（会同步驱动识别流水线）
    bool PushFrame(const cv::Mat& bgr);
    // 用视频文件 / 图片代替摄像头（无界面测试用）
    bool OpenFile(const std::string& path, std::string& err);
    void Close();
    bool IsOpen() const { return opened_; }

    void SetDebounceMs(int ms) { debounceMs_ = ms; }
    int DebounceMs() const { return debounceMs_; }

    // 设置要识别的条码类型（在 Open 之前调用）
    void SetSymbologies(const std::vector<std::string>& names)
    {
        scanner_.SetSymbologies(names);
        manualScanner_.SetSymbologies(names);
    }

    // 统一识别：每 intervalMs 取一帧，同一帧上同时跑条码和文字（0 = 逐帧，不建议）
    void SetRecognitionInterval(int ms) { intervalMs_ = ms > 0 ? ms : 0; }
    // 文字识别配置（在 Open 之前调用）：模型目录
    void SetOcr(bool enabled, const std::string& modelDir);
    // 待识别区域开关（在 Open 之前调用）：true=只识别中心长条，false=整幅画面
    void SetRoiEnabled(bool on, float widthRatio = kOcrStripWidth,
                       float heightRatio = kOcrStripHeight)
    {
        roiEnabled_ = on;
        roiW_ = widthRatio < 0.1f ? 0.1f : (widthRatio > 1.0f ? 1.0f : widthRatio);
        roiH_ = heightRatio < 0.05f ? 0.05f : (heightRatio > 1.0f ? 1.0f : heightRatio);
    }
    // 条码识别开关（在 Open 之前调用）：false 时只跑文字识别
    void SetBarcodeEnabled(bool on) { barcodeEnabled_ = on; }
    // 动态识别区：下一次手动拍摄只识别该区域（归一化 0..1，w<=0 表示取消）。
    // 自动取景锁定后按铜线位置传入，取代固定中心长条，避免手动对齐。
    void SetCaptureRoi(float x, float y, float w, float h)
    {
        roiOnceValid_ = w > 0.0f && h > 0.0f;
        if (!roiOnceValid_) return;
        roiOnceX_ = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
        roiOnceY_ = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
        roiOnceW_ = w < 0.0f ? 0.0f : (w > 1.0f - roiOnceX_ ? 1.0f - roiOnceX_ : w);
        roiOnceH_ = h < 0.0f ? 0.0f : (h > 1.0f - roiOnceY_ ? 1.0f - roiOnceY_ : h);
    }
    // 文字识别状态：未启用 / 加载中 / 就绪 / 不可用原因
    std::string OcrStatus() const;
    // 识别进行中提示：是否正在跑文字识别
    bool OcrBusy() const;
    bool ScanBusy() const; // 后台条码 + 文字是否在忙
    // 最近一次文字识别的框（供截图标注）
    const std::vector<OcrLine>& OcrLines() const { return ocrLines_; }
    // 手动触发：下一帧立即做一次识别（不等采样节拍），结果强制上报一次
    void RequestManual() { manualRequest_ = true; }
    bool ManualBusy() const { return manualInFlight_; }
    // 照片确认模式：手动识别结果先挂起，用户确认后才写入历史（Android 拍照模式）
    void SetManualReview(bool on) { manualReview_ = on; }
    bool ManualReviewPending() const { return manualPending_; }
    bool ManualReviewDone() const { return manualReviewDone_; }
    // 开始新一次拍摄前清掉上一次的待确认状态与识别框
    void PrepareManualReview()
    {
        manualPending_ = false;
        manualReviewDone_ = false;
        pendingEntryValid_ = false;
        manualInFlight_ = false; // 允许立即再拍：旧识别任务会被新帧取代
        results_.clear();
        ocrLines_.clear();
    }
    void CommitManualReview();
    void DiscardManualReview();
    // 暂停时仍可抽取视频帧做手动识别，只是不自动采样
    void SetAnalysisPaused(bool paused) { analysisPaused_ = paused; }

    // 变焦：优先走摄像头硬件，设备不支持或设置失败时用中心裁剪的数字变焦
    void SetZoom(float zoom);
    float Zoom() const { return zoom_; }
    bool HardwareZoomSupported() const { return hwZoomSupported_; }
    bool HardwareZoomActive() const { return hwZoomActive_; }
    const ZoomCapability& ZoomCap() const { return zoomCap_; }

    // 对焦：只有设备支持时才生效（固定焦距设备调用无副作用）
    bool FocusSupported() const { return focusCap_.supported; }
    const FocusCapability& FocusCap() const { return focusCap_; }
    bool FocusAuto() const { return focusAuto_; }
    int FocusValue() const { return focusValue_; }
    void SetFocusAuto(bool autoMode);
    void SetFocus(int value); // 手动对焦

    // 自动变焦（按清晰度找最清晰的倍率，仅硬件变焦可用）与自动对焦（硬件优先、软件兜底）；
    // 手动调变焦 / 对焦会自动关掉对应开关
    void SetAutoZoom(bool on);
    bool AutoZoom() const { return autoZoom_; }
    void SetAutoFocus(bool on);
    bool AutoFocus() const { return autoFocus_; }
    AutoOpticsStatus AutoStatus() const { return autoStatus_; }
    bool AutoScanBusy() const { return autoScanBusy_; }

    // 取一帧并驱动后台识别；返回 false 表示取流中断
    bool Poll(cv::Mat& frame);

    const std::vector<Detection>& Results() const { return results_; }
    const std::deque<HistoryEntry>& History() const { return history_; }
    // 取出自上次调用以来新上报的记录（用于终端打印 / 外部集成）
    std::vector<HistoryEntry> TakeNewEvents();
    // 追加一条记录（UI 层写入文字识别等结果，与条码记录共用同一列表）
    void AppendHistoryEntry(const HistoryEntry& e);
    // 给历史记录中倒数第 backIndex 条（0 = 最后一条）附加截图路径
    void AttachSnapshotPath(int backIndex, const std::string& path);

    double Fps() const { return fps_; }
    bool Lost() const { return lost_; }
    const std::string& Description() const { return desc_; }

private:
    void SubmitIfNeeded(const cv::Mat& frame);
    void CollectResults();
    void InitCameraControls(int index);
    void ReleaseCameraControls();

    // 自动变焦 / 自动对焦：内部应用（不触发“手动接管”）、清晰度评估与扫描状态机
    bool ApplyZoom(float zoom);
    void ApplyFocusAuto(bool autoMode);
    void ApplyFocus(int value);
    void StepAutoOptics(const cv::Mat& frame);
    void ResetAutoOptics();
    void AbortAutoScan(); // 中止当前扫描，保持镜头当前值并进入锁定
    void RequestAutoRestart(bool immediate);
    void BeginPipeline();
    void BeginZoomCoarse();
    void BeginZoomFine();
    void BeginFocusStage();
    void BeginFocusCoarse();
    void BeginFocusFine(int round);
    void ApplyCandidate(float value);
    bool SampleCandidate(const cv::Mat& frame, double& score);
    void StepScan(const cv::Mat& frame);
    void StepHwFocus(const cv::Mat& frame);
    void StepMonitor(const cv::Mat& frame);
    void FinishRound();
    void DecideFocus();
    void EnterLocked();
    long long MinScanIntervalMs() const;
    static double SharpnessScore(const cv::Mat& frame, double* varImg);

    enum AutoPhase {
        kAutoIdle = 0,
        kAutoZoomCoarse,
        kAutoZoomFine,
        kAutoFocusHw,
        kAutoFocusCoarse,
        kAutoFocusFine,
        kAutoLocked
    };

    cv::VideoCapture cap_;
    bool opened_ = false;
    int debounceMs_ = 2000;
    float zoom_ = 1.0f;

    // 硬件控制状态（Windows: IAMCameraControl*，变焦 + 对焦共用；Linux 每次操作临时打开设备）
    bool hwZoomSupported_ = false;
    bool hwZoomActive_ = false;
    long hwZoomMin_ = 0;
    long hwZoomMax_ = 0;
    long hwZoomStep_ = 1;
    int hwZoomIndex_ = -1;
    void* hwCtrl_ = nullptr;
    ZoomCapability zoomCap_;   // 当前设备的变焦能力（硬件范围或数字变焦）
    FocusCapability focusCap_; // 当前设备的对焦能力
    bool focusAuto_ = false;
    int focusValue_ = 0;

    // 自动变焦 / 自动对焦运行状态
    bool autoZoom_ = false;
    bool autoFocus_ = false;
    bool autoScanBusy_ = false;
    bool autoRestart_ = false;      // 需要（重新）开始整条扫描流水线
    bool autoRestartNow_ = false;   // 用户开关触发的立即开始（不受最小间隔限制）
    bool autoNeedLockThumb_ = false; // 刚锁定：下一帧记录清晰度 / 画面基线
    SceneRef autoLockThumb_;         // 锁定时的画面指纹（判断是否换了目标）
    int autoRescanCount_ = 0;        // 已自动重扫次数（首次可早一些，之后拉长间隔）
    std::chrono::steady_clock::time_point autoLastRecordAt_; // 最近一次产生识别记录的时间
    AutoPhase autoPhase_ = kAutoIdle;
    int autoFineRound_ = 0;
    std::vector<float> autoCandidates_;      // 当前轮待测的候选值
    size_t autoRoundIndex_ = 0;
    std::vector<float> autoGroupValues_;     // 本阶段已测过的值
    std::vector<double> autoGroupScores_;    // 对应的清晰度
    std::vector<double> autoSamples_;        // 当前候选的采样缓冲
    std::vector<double> autoMonitorSamples_; // 锁定后的监控采样
    int autoWaitFrames_ = 0;
    int autoWaitMs_ = 250;
    std::chrono::steady_clock::time_point autoWaitStart_;
    double autoBest_ = -1.0;
    float autoBestValue_ = 0.0f;
    double autoHwScore_ = -1.0;
    bool autoHwMeasured_ = false;
    double autoBaseline_ = -1.0;
    double autoPrevBest_ = -1.0;
    int autoRescanFails_ = 0;
    int autoBackoff_ = 0;
    std::chrono::steady_clock::time_point autoLastScanEnd_;
    std::chrono::steady_clock::time_point autoMonitorAt_;
    std::chrono::steady_clock::time_point autoLowSince_;
    std::string autoFocusText_;
    std::string autoFailText_;   // 本轮扫描失败的原因（如无纹理、硬件变焦不可用）
    AutoOpticsStatus autoStatus_;

    CodeScanner scanner_;
    CodeScanner manualScanner_; // 手动识别专用（扫描器不是线程安全的，各用各的）
    struct ScanWorker;
    ScanWorker* worker_ = nullptr;
    ScanWorker* manualWorker_ = nullptr; // 手动识别独立线程：不受采样节拍和自动识别占用影响

    // 统一识别（条码 + 文字）
    int intervalMs_ = 0;
    bool ocrEnabled_ = false;
    bool roiEnabled_ = true;
    float roiW_ = kOcrStripWidth;
    float roiH_ = kOcrStripHeight;
    bool barcodeEnabled_ = true;
    // 一次性动态识别区（自动取景锁定后传入，下一次手动拍摄生效）
    bool roiOnceValid_ = false;
    float roiOnceX_ = 0.f;
    float roiOnceY_ = 0.f;
    float roiOnceW_ = 0.f;
    float roiOnceH_ = 0.f;
    std::string ocrModelDir_;
    std::chrono::steady_clock::time_point lastSubmit_;
    std::vector<OcrLine> ocrLines_;
    // 文字去抖：按整幅画面指纹判断——同一画面即使 OCR 文字有抖动也不重复记录
    SceneRef sceneThumb_;                // 上次记录时的画面指纹
    SceneRef autoThumb_;                 // 最近一次自动采样帧的指纹
    SceneRef manualThumb_;               // 最近一次手动采样帧的指纹
    std::chrono::steady_clock::time_point lastTextTime_;
    bool textAbsent_ = false; // 上次采样画面里完全没有文字

    Debouncer debouncer_;
    std::vector<Detection> results_;
    std::deque<HistoryEntry> history_;
    std::vector<HistoryEntry> newEvents_;
    bool hadDetection_ = false;
    bool lost_ = false;
    std::string desc_;

    long long frameNo_ = 0;
    bool manualRequest_ = false;  // 手动识别请求（界面线程置位，Poll 里消费）
    bool manualInFlight_ = false; // 手动识别已提交，等结果
    bool analysisPaused_ = false; // 暂停期间不做自动采样
    bool manualReview_ = false;       // 照片确认模式
    bool manualPending_ = false;      // 已识别，等待用户确认
    bool manualReviewDone_ = false;   // 本次手动识别已出结果（不论是否有内容）
    HistoryEntry pendingEntry_;       // 待确认的记录
    bool pendingEntryValid_ = false;
    int statFrames_ = 0;
    double fps_ = 0.0;
    std::chrono::steady_clock::time_point statTime_ = std::chrono::steady_clock::now();
};

// 打开摄像头（分辨率 / MJPG / FPS 必须在 open 时通过参数列表协商）
bool OpenCameraStream(cv::VideoCapture& cap, int index, const CameraConfig& cfg, std::string& err,
                      std::string* actualDesc = nullptr);
