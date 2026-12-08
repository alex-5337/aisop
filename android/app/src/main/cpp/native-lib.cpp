// native-lib.cpp
// Android JNI 桥：CameraX 帧注入 + 识别核心 + 截图/审计。
#include <jni.h>

#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "android_paths.h"
#include "app_settings.h"
#include "audit_log.h"
#include "camera_core.h"
#include "label_locator.h"
#include "license.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "AISOP", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "AISOP", __VA_ARGS__)

namespace
{
namespace fs = std::filesystem;

// 会话生命周期 + 帧处理：同一时刻只允许一个入口，避免关闭会话时还在处理帧
std::mutex g_lifeMtx;
// 供界面读取的快照
std::mutex g_stateMtx;

CameraSession g_session;

// 运行标志用原子量：暂停/结束等界面操作无需抢 g_lifeMtx，
// 避免分析线程正在处理帧（截图编码等）时阻塞主线程导致界面卡死
std::atomic<bool> g_open{false};
std::atomic<bool> g_running{false};
std::atomic<bool> g_paused{false};
std::atomic<bool> g_stopped{false};
std::atomic<bool> g_manualReq{false};

std::string g_taskCode;
std::string g_captureDir;
std::string g_recordError;
std::string g_deviceLabel;
CameraConfig g_cfg;

// 拍照模式：缓存最近一次注入的画面，供识别完成后“泵”出结果（不再连续处理视频流）
cv::Mat g_lastBgr;

int g_snapshotSeq = 0;

struct OverlayState
{
    std::vector<Detection> codes;
    std::vector<OcrLine> lines;
    double fps = 0.0;
    std::string ocrStatus;
    bool ocrBusy = false;
    bool scanBusy = false;
    bool manualBusy = false;
    bool reviewDone = false;
};
OverlayState g_overlay;
std::deque<HistoryEntry> g_history;
long long g_recordSeq = 0;

std::string JniToString(JNIEnv* env, jstring s)
{
    if (!s) return std::string();
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out = c ? c : "";
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

std::string JsonEscape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                out += buf;
            } else {
                out += (char)c;
            }
        }
    }
    return out;
}

std::string StampNow()
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tmBuf{};
    localtime_r(&t, &tmBuf);
    const long long msTotal =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const int ms = (int)(msTotal % 1000);
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d%03d", tmBuf.tm_year + 1900,
                  tmBuf.tm_mon + 1, tmBuf.tm_mday, tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec, ms);
    return std::string(buf);
}

std::string TaskCodeFromStamp(const std::string& stamp)
{
    std::string out;
    for (size_t i = 0; i < stamp.size(); ++i) {
        if (std::isdigit((unsigned char)stamp[i])) out.push_back(stamp[i]);
    }
    return out;
}

std::string AsciiFileTag(const std::string& text)
{
    std::string out;
    for (size_t i = 0; i < text.size() && out.size() < 40; ++i) {
        const unsigned char c = (unsigned char)text[i];
        if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            c == '-' || c == '_') {
            out.push_back((char)c);
        } else if (c == ' ' || c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
                   c == '"' || c == '<' || c == '>' || c == '|') {
            out.push_back('_');
        }
    }
    return out.empty() ? std::string("code") : out;
}

void AuditRecordEvent(const HistoryEntry& e, const std::string& snapshotPath)
{
    AuditRecord rec;
    rec.time = e.time;
    rec.type = e.type;
    rec.data = e.data;
    if (!snapshotPath.empty()) {
        const size_t slash = snapshotPath.find_last_of("/\\");
        rec.snapshot = slash == std::string::npos ? snapshotPath : snapshotPath.substr(slash + 1);
    }
    AuditTaskRecord(rec);
}

std::string SaveSnapshotLocked(const cv::Mat& frame, const HistoryEntry& event)
{
    if (g_captureDir.empty() || frame.empty()) return std::string();

    cv::Mat shot = frame.clone();
    const std::vector<Detection>& results = g_session.Results();
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].pts.empty()) continue;
        const cv::Rect box = cv::boundingRect(results[i].pts);
        if (results[i].pts.size() >= 3) {
            std::vector<cv::Point> poly;
            poly.reserve(results[i].pts.size());
            for (size_t k = 0; k < results[i].pts.size(); ++k) {
                poly.push_back(
                    cv::Point(cvRound(results[i].pts[k].x), cvRound(results[i].pts[k].y)));
            }
            cv::polylines(shot, std::vector<std::vector<cv::Point> >(1, poly), true,
                          cv::Scalar(0, 230, 90), 3, cv::LINE_AA);
        } else {
            cv::rectangle(shot, box, cv::Scalar(0, 230, 90), 3, cv::LINE_AA);
        }
        const std::string label = results[i].type + ": " + results[i].data;
        cv::putText(shot, label, cv::Point(box.x, std::max(24, box.y - 10)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 230, 90), 2, cv::LINE_AA);
    }

    const std::vector<OcrLine>& ocrLines = g_session.OcrLines();
    for (size_t i = 0; i < ocrLines.size(); ++i) {
        const std::vector<cv::Point2f>& pts = ocrLines[i].pts;
        if (pts.size() < 4) continue;
        std::vector<cv::Point> poly;
        poly.reserve(pts.size());
        for (size_t k = 0; k < pts.size(); ++k) {
            poly.push_back(cv::Point(cvRound(pts[k].x), cvRound(pts[k].y)));
        }
        cv::polylines(shot, std::vector<std::vector<cv::Point> >(1, poly), true,
                      cv::Scalar(0, 230, 90), 2, cv::LINE_AA);
    }

    ++g_snapshotSeq;
    char seq[16];
    std::snprintf(seq, sizeof(seq), "%03d", g_snapshotSeq);
    std::string fileTag;
    if (!event.data.empty() && event.data[0] == '{') {
        fileTag = (event.type == "文字") ? "text" : "rec";
    } else {
        fileTag = AsciiFileTag(event.type + "_" + event.data);
    }
    const std::string path = g_captureDir + "/snap_" + seq + "_" + fileTag + ".png";
    if (!cv::imwrite(path, shot)) return std::string();
    return path;
}

void PublishOverlayLocked()
{
    OverlayState o;
    o.codes = g_session.Results();
    o.lines = g_session.OcrLines();
    o.fps = g_session.Fps();
    o.ocrStatus = g_session.OcrStatus();
    o.ocrBusy = g_session.OcrBusy();
    o.scanBusy = g_session.ScanBusy();
    o.manualBusy = g_session.ManualBusy();
    o.reviewDone = g_session.ManualReviewDone();

    std::lock_guard<std::mutex> lk(g_stateMtx);
    g_overlay = std::move(o);
}

void PublishHistoryLocked()
{
    std::deque<HistoryEntry> copy = g_session.History();
    std::lock_guard<std::mutex> lk(g_stateMtx);
    g_history = std::move(copy);
}

// 取出识别事件：保存截图、写审计、刷新界面状态。调用方需持有 g_lifeMtx
void HandleEventsLocked(const cv::Mat& frame)
{
    const std::vector<HistoryEntry> events = g_session.TakeNewEvents();
    int validCount = 0;
    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].type != "INFO") ++validCount;
    }
    int validIndex = 0;
    long long newRecords = 0;
    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].type == "INFO") continue;
        const std::string path = SaveSnapshotLocked(frame, events[i]);
        if (!path.empty()) {
            g_session.AttachSnapshotPath(validCount - 1 - validIndex, path);
        } else {
            AuditEvent("错误", "识别截图保存失败：%s %s", events[i].type.c_str(),
                       events[i].data.c_str());
        }
        AuditRecordEvent(events[i], path);
        ++validIndex;
        ++newRecords;
    }
    if (newRecords > 0) {
        std::lock_guard<std::mutex> st(g_stateMtx);
        g_recordSeq += newRecords;
    }

    PublishOverlayLocked();
    PublishHistoryLocked();
}

std::string SettingsSummaryLocked(bool ocrEnabled, const std::string& symbologies)
{
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "设备=%s；分辨率=%dx%d；帧率=%d；文字识别=%s（单次原图识别）；码制=%s",
                  g_deviceLabel.c_str(), g_cfg.width, g_cfg.height, g_cfg.fps,
                  ocrEnabled ? "开" : "关", symbologies.c_str());
    return std::string(buf);
}

bool BeginCaptureLocked(bool ocrEnabled, const std::string& symbologies, std::string& err)
{
    std::error_code ec;
    const fs::path base = fs::path(AndroidBaseDir()) / "captures";
    fs::create_directories(base, ec);
    if (ec) {
        err = "无法创建保存目录：" + ec.message();
        return false;
    }

    std::string stamp;
    fs::path dir;
    const auto now = std::chrono::system_clock::now();
    for (int attempt = 0; attempt < 1000; ++attempt) {
        const auto tp = now + std::chrono::milliseconds(attempt);
        const std::time_t t = std::chrono::system_clock::to_time_t(tp);
        std::tm tmBuf{};
        localtime_r(&t, &tmBuf);
        const long long msTotal =
            std::chrono::duration_cast<std::chrono::milliseconds>(tp.time_since_epoch()).count();
        const int ms = (int)(msTotal % 1000);
        char buf[40];
        std::snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d%03d", tmBuf.tm_year + 1900,
                      tmBuf.tm_mon + 1, tmBuf.tm_mday, tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec,
                      ms);
        stamp = buf;
        dir = base / stamp;
        std::error_code existsEc;
        if (!fs::exists(dir, existsEc) && !existsEc) break;
    }
    fs::create_directories(dir, ec);
    if (ec) {
        err = "无法创建保存目录：" + ec.message();
        return false;
    }

    g_captureDir = dir.string();
    g_taskCode = TaskCodeFromStamp(stamp);
    g_snapshotSeq = 0;
    g_recordError.clear();

    AuditTaskBegin(g_taskCode, g_captureDir, g_deviceLabel, "CameraX", g_cfg.width, g_cfg.height,
                   (double)g_cfg.fps,
                   SettingsSummaryLocked(ocrEnabled, symbologies));
    AuditEvent("操作", "开始检测");
    return true;
}

std::string StateJsonLocked()
{
    OverlayState o;
    {
        std::lock_guard<std::mutex> lk(g_stateMtx);
        o = g_overlay;
    }
    std::string json = "{";
    char buf[128];
    std::snprintf(buf, sizeof(buf), "\"open\":%s,\"running\":%s,\"paused\":%s,\"stopped\":%s",
                  g_open ? "true" : "false", g_running ? "true" : "false",
                  g_paused ? "true" : "false", g_stopped ? "true" : "false");
    json += buf;
    std::snprintf(buf, sizeof(buf), ",\"fps\":%.1f", o.fps);
    json += buf;
    json += ",\"ocrStatus\":\"" + JsonEscape(o.ocrStatus) + "\"";
    json += std::string(",\"ocrBusy\":") + (o.ocrBusy ? "true" : "false");
    json += std::string(",\"scanBusy\":") + (o.scanBusy ? "true" : "false");
    json += std::string(",\"manualBusy\":") + (o.manualBusy ? "true" : "false");
    json += std::string(",\"reviewDone\":") + (o.reviewDone ? "true" : "false");
    json += ",\"taskCode\":\"" + JsonEscape(g_taskCode) + "\"";
    json += ",\"captureDir\":\"" + JsonEscape(g_captureDir) + "\"";
    json += ",\"recordError\":\"" + JsonEscape(g_recordError) + "\"";

    json += ",\"codes\":[";
    for (size_t i = 0; i < o.codes.size(); ++i) {
        if (i) json += ",";
        json += "{\"type\":\"" + JsonEscape(o.codes[i].type) + "\",\"data\":\"" +
                JsonEscape(o.codes[i].data) + "\"";
        json += std::string(",\"fresh\":") + (o.codes[i].fresh ? "true" : "false");
        json += ",\"pts\":[";
        for (size_t k = 0; k < o.codes[i].pts.size(); ++k) {
            if (k) json += ",";
            std::snprintf(buf, sizeof(buf), "[%.1f,%.1f]", o.codes[i].pts[k].x,
                          o.codes[i].pts[k].y);
            json += buf;
        }
        json += "]}";
    }
    json += "],\"ocr\":[";
    for (size_t i = 0; i < o.lines.size(); ++i) {
        if (i) json += ",";
        std::snprintf(buf, sizeof(buf), "\"score\":%.2f", o.lines[i].score);
        json += "{\"text\":\"" + JsonEscape(o.lines[i].text) + "\"," + buf;
        json += std::string(",\"fresh\":") + (o.lines[i].fresh ? "true" : "false");
        json += ",\"pts\":[";
        for (size_t k = 0; k < o.lines[i].pts.size(); ++k) {
            if (k) json += ",";
            std::snprintf(buf, sizeof(buf), "[%.1f,%.1f]", o.lines[i].pts[k].x,
                          o.lines[i].pts[k].y);
            json += buf;
        }
        json += "]}";
    }
    json += "]}";
    return json;
}

std::string HistoryJsonLocked()
{
    std::deque<HistoryEntry> hist;
    long long seq = 0;
    {
        std::lock_guard<std::mutex> lk(g_stateMtx);
        hist = g_history;
        seq = g_recordSeq;
    }
    std::string json = "{\"taskCode\":\"" + JsonEscape(g_taskCode) + "\",\"captureDir\":\"" +
                       JsonEscape(g_captureDir) + "\"";
    char buf[64];
    std::snprintf(buf, sizeof(buf), ",\"recordSeq\":%lld,\"entries\":[", seq);
    json += buf;
    for (size_t i = 0; i < hist.size(); ++i) {
        if (i) json += ",";
        json += "{\"time\":\"" + JsonEscape(hist[i].time) + "\",\"type\":\"" +
                JsonEscape(hist[i].type) + "\",\"data\":\"" + JsonEscape(hist[i].data) +
                "\",\"snapshot\":\"" + JsonEscape(hist[i].snapshotPath) + "\"}";
    }
    json += "]}";
    return json;
}

// 测试版暂时禁用注册机制；恢复正式版时改回 false
static constexpr bool kLicenseDisabled = true;

static LicenseStatus EffectiveLicense()
{
    LicenseStatus st = CheckLicense();
    if (kLicenseDisabled) {
        st.registered = true;
        st.expired = false;
        st.message = "测试版：注册机制已禁用";
    }
    return st;
}

std::string LicenseJsonLocked()
{
    const LicenseStatus st = EffectiveLicense();
    std::string json = "{\"machineCode\":\"" + JsonEscape(MachineCode()) + "\"";
    json += std::string(",\"licenseDisabled\":") + (kLicenseDisabled ? "true" : "false");
    json += std::string(",\"registered\":") + (st.registered ? "true" : "false");
    json += std::string(",\"expired\":") + (st.expired ? "true" : "false");
    char buf[64];
    std::snprintf(buf, sizeof(buf), ",\"daysLeft\":%d", st.daysLeft);
    json += buf;
    json += ",\"expiresAt\":\"" + JsonEscape(st.expiresAt) + "\"";
    json += ",\"message\":\"" + JsonEscape(st.message) + "\"}";
    return json;
}

std::string StartSessionLocked(int width, int height, int fps, const std::string& deviceLabel,
                               bool ocrEnabled, bool roiEnabled, float roiW, float roiH,
                               bool barcodeEnabled, const std::string& symbologiesCsv)
{
    if (g_open) {
        AuditTaskEnd("重新开始");
        g_session.Close();
        g_open = false;
    }

    const LicenseStatus lic = EffectiveLicense();
    if (!lic.registered) {
        const std::string msg = lic.expired ? "授权已过期，请重新注册" : "软件未注册，请先完成注册";
        AuditEvent("错误", "开始检测被拒绝：%s", msg.c_str());
        return "{\"ok\":false,\"error\":\"" + JsonEscape(msg) + "\"}";
    }

    g_cfg.width = width > 0 ? width : 1920;
    g_cfg.height = height > 0 ? height : 1080;
    g_cfg.fps = fps > 0 ? fps : 15;
    g_deviceLabel = deviceLabel.empty() ? "Android Camera" : deviceLabel;

    std::vector<std::string> syms;
    std::string cur;
    for (size_t i = 0; i <= symbologiesCsv.size(); ++i) {
        if (i == symbologiesCsv.size() || symbologiesCsv[i] == ',') {
            if (!cur.empty()) syms.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(symbologiesCsv[i]);
        }
    }

    g_session.SetSymbologies(syms);
    g_session.SetOcr(ocrEnabled, ModelDirectory());
    // 通用场景整幅识别；条码/线缆场景只识别中心长条区域
    g_session.SetRoiEnabled(roiEnabled, roiW, roiH);
    g_session.SetBarcodeEnabled(barcodeEnabled);
    // 拍照模式：手动识别的结果先给确认页，确认后才落记录
    g_session.SetManualReview(true);
    if (!g_session.OpenExternal(g_deviceLabel)) {
        return "{\"ok\":false,\"error\":\"初始化识别线程失败\"}";
    }

    std::string err;
    if (!BeginCaptureLocked(ocrEnabled, symbologiesCsv, err)) {
        g_session.Close();
        return "{\"ok\":false,\"error\":\"" + JsonEscape(err) + "\"}";
    }

    g_open = true;
    g_running = true;
    g_paused = false;
    g_stopped = false;
    g_manualReq = false;
    g_lastBgr.release();
    // 拍照模式：不做自动采样，只在手动拍摄时识别（手动识别不受该开关影响）
    g_session.SetAnalysisPaused(true);
    {
        std::lock_guard<std::mutex> lk(g_stateMtx);
        g_overlay = OverlayState();
        g_history.clear();
        g_recordSeq = 0;
    }

    std::string json = "{\"ok\":true,\"taskCode\":\"" + JsonEscape(g_taskCode) +
                       "\",\"captureDir\":\"" + JsonEscape(g_captureDir) + "\"}";
    LOGI("session started: %s", g_taskCode.c_str());
    return json;
}

void CloseSessionLocked()
{
    if (g_open) {
        AuditTaskEnd("返回设置");
        g_session.Close();
        g_open = false;
        g_running = false;
        g_paused = false;
        g_stopped = false;
        AuditEvent("操作", "返回设置，结束本段检测");
    }
    {
        std::lock_guard<std::mutex> lk(g_stateMtx);
        g_overlay = OverlayState();
    }
    g_manualReq = false;
    g_lastBgr.release();
}
} // namespace

extern "C" {

JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativeSetBaseDir(JNIEnv* env, jobject, jstring baseDir,
                                                     jstring deviceId)
{
    // 初始化审计/机器码涉及文件 IO，异常不能穿透 JNI 导致启动即崩溃
    try
    {
        const std::string dir = JniToString(env, baseDir);
        const std::string id = JniToString(env, deviceId);
        SetAndroidBaseDir(dir);
        SetAndroidDeviceId(id);
        AuditLogInit();
        LOGI("base dir: %s", dir.c_str());
        LOGI("machine code: %s", MachineCode().c_str());
    }
    catch (const std::exception& e)
    {
        LOGE("nativeSetBaseDir failed: %s", e.what());
    }
    catch (...)
    {
        LOGE("nativeSetBaseDir failed: unknown exception");
    }
}

JNIEXPORT jstring JNICALL
Java_com_aisop_scanner_NativeBridge_nativeStartSession(
    JNIEnv* env, jobject, jint width, jint height, jint fps, jstring deviceLabel,
    jboolean ocrEnabled, jboolean roiEnabled, jfloat roiW, jfloat roiH,
    jboolean barcodeEnabled, jstring symbologiesCsv)
{
    // 模型加载/内存分配可能失败，必须返回错误信息而不是让进程崩溃
    std::string json;
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        json = StartSessionLocked(width, height, fps, JniToString(env, deviceLabel),
                                  ocrEnabled != 0, roiEnabled != 0,
                                  (float)roiW, (float)roiH, barcodeEnabled != 0,
                                  JniToString(env, symbologiesCsv));
    }
    catch (const std::exception& e)
    {
        LOGE("nativeStartSession failed: %s", e.what());
        json = "{\"ok\":false,\"error\":\"识别会话启动失败：" + JsonEscape(e.what()) + "\"}";
    }
    catch (...)
    {
        LOGE("nativeStartSession failed: unknown exception");
        json = "{\"ok\":false,\"error\":\"识别会话启动失败：未知错误\"}";
    }
    return env->NewStringUTF(json.c_str());
}

namespace
{
// 把一帧 RGBA（含旋转）送入识别流水线；调用方保证内存有效
void PushRgbaFrame(const cv::Mat& rgba, int rotationDegrees)
{
    // 5K 帧的旋转/色彩转换/编码可能因内存不足抛异常，
    // 一旦异常穿过 JNI 边界进程会直接崩溃，这里必须兜底
    try
    {
        const auto t0 = std::chrono::steady_clock::now();
        cv::Mat upright;
        const int rot = ((rotationDegrees % 360) + 360) % 360;
        if (rot == 90) {
            cv::rotate(rgba, upright, cv::ROTATE_90_CLOCKWISE);
        } else if (rot == 180) {
            cv::rotate(rgba, upright, cv::ROTATE_180);
        } else if (rot == 270) {
            cv::rotate(rgba, upright, cv::ROTATE_90_COUNTERCLOCKWISE);
        } else {
            upright = rgba;
        }
        const auto t1 = std::chrono::steady_clock::now();
        cv::Mat bgr;
        cv::cvtColor(upright, bgr, cv::COLOR_RGBA2BGR);
        const auto t2 = std::chrono::steady_clock::now();

        std::unique_lock<std::mutex> lk(g_lifeMtx);
        const auto t3 = std::chrono::steady_clock::now();
        if (!g_open) return;
        if (g_manualReq.exchange(false)) g_session.RequestManual();
        g_session.SetAnalysisPaused(true); // 拍照模式：不自动采样
        g_session.PushFrame(bgr);
        g_lastBgr = bgr;
        HandleEventsLocked(bgr);
        const auto t4 = std::chrono::steady_clock::now();
        const auto ms = [](std::chrono::steady_clock::time_point a,
                           std::chrono::steady_clock::time_point b) {
            return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
        };
        LOGI("pushFrame %dx%d rot=%d rotate=%lldms cvt=%lldms waitLock=%lldms push=%lldms",
             rgba.cols, rgba.rows, rot, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4));
    }
    catch (const std::exception& e)
    {
        LOGE("PushRgbaFrame failed: %s", e.what());
    }
    catch (...)
    {
        LOGE("PushRgbaFrame failed: unknown exception");
    }
}
} // namespace

JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativePushFrame(JNIEnv* env, jobject, jbyteArray data, jint w,
                                                    jint h, jint rotationDegrees)
{
    if (!data || w <= 0 || h <= 0) return;
    const jsize len = env->GetArrayLength(data);
    if (len < (jsize)((jlong)w * h * 4)) return;

    jbyte* ptr = env->GetByteArrayElements(data, nullptr);
    if (!ptr) return;

    cv::Mat rgba(h, w, CV_8UC4, ptr);
    PushRgbaFrame(rgba, rotationDegrees);
    env->ReleaseByteArrayElements(data, ptr, JNI_ABORT);
}

// 直接缓冲区版本：5K 帧避免 JNI 再复制一份（约 78MB），降低卡顿/OOM 风险
JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativePushFrameDirect(JNIEnv* env, jobject, jobject buf, jint w,
                                                          jint h, jint rotationDegrees)
{
    if (!buf || w <= 0 || h <= 0) return;
    void* ptr = env->GetDirectBufferAddress(buf);
    if (!ptr) return;
    const jlong cap = env->GetDirectBufferCapacity(buf);
    if (cap < (jlong)w * h * 4) return;

    cv::Mat rgba(h, w, CV_8UC4, ptr);
    PushRgbaFrame(rgba, rotationDegrees);
}

// 自动取景定位：低分辨率帧上找铜线本体（纯 CV，无模型）。
// 与识别会话完全解耦：不持 g_lifeMtx（历史 ANR 教训），定位器无共享状态；
// 专用 try_lock 防止并发定位，忙时立即返回，不阻塞分析线程。
JNIEXPORT jstring JNICALL
Java_com_aisop_scanner_NativeBridge_nativeLocateFrame(JNIEnv* env, jobject, jobject buf, jint w,
                                                      jint h)
{
    std::string json;
    try
    {
        if (!buf || w <= 0 || h <= 0) {
            return env->NewStringUTF("{\"ok\":false,\"error\":\"bad frame\"}");
        }
        void* ptr = env->GetDirectBufferAddress(buf);
        const jlong cap = env->GetDirectBufferCapacity(buf);
        if (!ptr || cap < (jlong)w * h * 4) {
            return env->NewStringUTF("{\"ok\":false,\"error\":\"bad buffer\"}");
        }
        if (!g_open) {
            return env->NewStringUTF("{\"ok\":false,\"closed\":true}");
        }
        static std::mutex locateMtx;
        std::unique_lock<std::mutex> lk(locateMtx, std::try_to_lock);
        if (!lk.owns_lock()) {
            return env->NewStringUTF("{\"ok\":false,\"busy\":true}");
        }
        const auto t0 = std::chrono::steady_clock::now();
        cv::Mat rgba(h, w, CV_8UC4, ptr);
        cv::Mat bgr;
        cv::cvtColor(rgba, bgr, cv::COLOR_RGBA2BGR);
        AimCandidate c;
        LocateCopperWire(bgr, c);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        char out[320];
        std::snprintf(out, sizeof(out),
                      "{\"ok\":true,\"found\":%s,\"cx\":%.4f,\"cy\":%.4f,"
                      "\"w\":%.4f,\"h\":%.4f,\"angle\":%.2f,\"sharp\":%.4f,"
                      "\"area\":%d,\"ms\":%lld}",
                      c.found ? "true" : "false", c.cx, c.cy, c.w, c.h,
                      c.angleDeg, c.sharp, c.areaPx, (long long)ms);
        json = out;
    }
    catch (const std::exception& e)
    {
        LOGE("nativeLocateFrame failed: %s", e.what());
        json = "{\"ok\":false,\"error\":\"定位失败\"}";
    }
    catch (...)
    {
        LOGE("nativeLocateFrame failed: unknown exception");
        json = "{\"ok\":false,\"error\":\"定位失败\"}";
    }
    return env->NewStringUTF(json.c_str());
}

// 大模型识别前的图像增强：灰度化 + 局部对比 + 轻度反锐化。
// 识别是异步的：拍完后用缓存画面继续驱动流水线，把结果取出来（只处理一次，不重新识别）
JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativePump(JNIEnv*, jobject)
{
    // 同 PushRgbaFrame：识别/编码异常不允许穿透 JNI 造成进程崩溃
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        if (!g_open || g_lastBgr.empty()) return;
        // 已请求新拍摄但新帧还没到：不要用上一张缓存帧把请求消费掉
        if (g_manualReq) return;
        g_session.PushFrame(g_lastBgr);
        HandleEventsLocked(g_lastBgr);
    }
    catch (const std::exception& e)
    {
        LOGE("nativePump failed: %s", e.what());
    }
    catch (...)
    {
        LOGE("nativePump failed: unknown exception");
    }
}

JNIEXPORT jstring JNICALL
Java_com_aisop_scanner_NativeBridge_nativeStateJson(JNIEnv* env, jobject)
{
    // 状态查询每 200ms 一次，异常时返回空对象让界面沿用默认状态即可
    std::string json;
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        json = StateJsonLocked();
    }
    catch (const std::exception& e)
    {
        LOGE("nativeStateJson failed: %s", e.what());
        json = "{}";
    }
    catch (...)
    {
        LOGE("nativeStateJson failed: unknown exception");
        json = "{}";
    }
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_aisop_scanner_NativeBridge_nativeHistoryJson(JNIEnv* env, jobject)
{
    std::string json;
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        json = HistoryJsonLocked();
    }
    catch (const std::exception& e)
    {
        LOGE("nativeHistoryJson failed: %s", e.what());
        json = "{}";
    }
    catch (...)
    {
        LOGE("nativeHistoryJson failed: unknown exception");
        json = "{}";
    }
    return env->NewStringUTF(json.c_str());
}

// 动态识别区：下一次手动拍摄只识别该区域（归一化坐标，w<=0 取消）。
// 帧处理期间会话锁可能被长时间持有，这里短等重试，超时按固定长条回退。
JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativeSetCaptureRoi(JNIEnv*, jobject, jfloat x, jfloat y,
                                                        jfloat w, jfloat h)
{
    try
    {
        for (int i = 0; i < 24; ++i)
        {
            std::unique_lock<std::mutex> lk(g_lifeMtx, std::try_to_lock);
            if (lk.owns_lock())
            {
                if (!g_open) return;
                g_session.SetCaptureRoi(x, y, w, h);
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        LOGE("nativeSetCaptureRoi skipped: session busy");
    }
    catch (const std::exception& e)
    {
        LOGE("nativeSetCaptureRoi failed: %s", e.what());
    }
    catch (...)
    {
        LOGE("nativeSetCaptureRoi failed: unknown exception");
    }
}

JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativeRequestManual(JNIEnv*, jobject)
{
    // 新一次拍摄：清掉上次的识别框和确认状态，再请求识别
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        if (!g_open) return;
        g_session.PrepareManualReview();
        g_manualReq = true;
    }
    catch (const std::exception& e)
    {
        LOGE("nativeRequestManual failed: %s", e.what());
    }
    catch (...)
    {
        LOGE("nativeRequestManual failed: unknown exception");
    }
}

// 确认保存：把本次识别结果写入历史，并立即保存截图 / 审计
JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativeCommitReview(JNIEnv*, jobject)
{
    // 截图 PNG 编码可能因内存不足失败，不能让“确认保存”把应用搞崩
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        if (!g_open) return;
        g_session.CommitManualReview();
        HandleEventsLocked(g_lastBgr);
    }
    catch (const std::exception& e)
    {
        LOGE("nativeCommitReview failed: %s", e.what());
    }
    catch (...)
    {
        LOGE("nativeCommitReview failed: unknown exception");
    }
}

// 重拍 / 取消：丢弃本次识别结果
JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativeDiscardReview(JNIEnv*, jobject)
{
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        if (!g_open) return;
        g_session.DiscardManualReview();
        PublishOverlayLocked();
        PublishHistoryLocked();
    }
    catch (const std::exception& e)
    {
        LOGE("nativeDiscardReview failed: %s", e.what());
    }
    catch (...)
    {
        LOGE("nativeDiscardReview failed: unknown exception");
    }
}

JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativeCloseSession(JNIEnv*, jobject)
{
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        CloseSessionLocked();
    }
    catch (const std::exception& e)
    {
        LOGE("nativeCloseSession failed: %s", e.what());
    }
    catch (...)
    {
        LOGE("nativeCloseSession failed: unknown exception");
    }
}

JNIEXPORT jstring JNICALL
Java_com_aisop_scanner_NativeBridge_nativeLicenseJson(JNIEnv* env, jobject)
{
    std::string json;
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        json = LicenseJsonLocked();
    }
    catch (const std::exception& e)
    {
        LOGE("nativeLicenseJson failed: %s", e.what());
        json = "{\"message\":\"授权状态读取失败\"}";
    }
    catch (...)
    {
        LOGE("nativeLicenseJson failed: unknown exception");
        json = "{\"message\":\"授权状态读取失败\"}";
    }
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_aisop_scanner_NativeBridge_nativeActivate(JNIEnv* env, jobject, jstring code)
{
    std::string json;
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        const std::string text = JniToString(env, code);
        std::string err;
        if (!ActivateLicense(text, err)) {
            AuditEvent("错误", "软件注册失败：%s", err.c_str());
            json = "{\"ok\":false,\"error\":\"" + JsonEscape(err) + "\"}";
        } else {
            const LicenseStatus st = CheckLicense();
            AuditEvent("操作", "软件注册成功：%s", st.message.c_str());
            json = "{\"ok\":true,\"message\":\"" + JsonEscape(st.message) + "\",\"license\":" +
                   LicenseJsonLocked() + "}";
        }
    }
    catch (const std::exception& e)
    {
        LOGE("nativeActivate failed: %s", e.what());
        json = "{\"ok\":false,\"error\":\"注册失败：" + JsonEscape(e.what()) + "\"}";
    }
    catch (...)
    {
        LOGE("nativeActivate failed: unknown exception");
        json = "{\"ok\":false,\"error\":\"注册失败：未知错误\"}";
    }
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT void JNICALL
Java_com_aisop_scanner_NativeBridge_nativeShutdown(JNIEnv*, jobject)
{
    try
    {
        std::lock_guard<std::mutex> lk(g_lifeMtx);
        CloseSessionLocked();
        AuditLogShutdown();
    }
    catch (const std::exception& e)
    {
        LOGE("nativeShutdown failed: %s", e.what());
    }
    catch (...)
    {
        LOGE("nativeShutdown failed: unknown exception");
    }
}

} // extern "C"