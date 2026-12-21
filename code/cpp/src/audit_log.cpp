// audit_log.cpp
// 审计日志实现：只追加、按天切分、保留 180 天；
// 每个检测任务生成 session.json 清单，结束时附 SHA-256 并置只读。
#include "audit_log.h"

#include "app_settings.h"
#include "sha256.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace
{
// -----------------------------------------------------------------------------
// 基础工具
// -----------------------------------------------------------------------------
std::mutex g_mutex;
bool g_inited = false;
bool g_hooksInstalled = false;

fs::path LogsDirectory()
{
    return fs::path(SettingsDirectory()) / "logs";
}

void LocalNow(std::tm& tmBuf, int& ms)
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    ms = (int)(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() %
               1000);
    if (ms < 0) ms += 1000;
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
}

std::string DateStamp()
{
    std::tm tmBuf{};
    int ms = 0;
    LocalNow(tmBuf, ms);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d", tmBuf.tm_year + 1900, tmBuf.tm_mon + 1,
                  tmBuf.tm_mday);
    return std::string(buf);
}

#ifdef _WIN32
std::string WideToUtf8(const wchar_t* w)
{
    if (!w || !*w) return std::string();
    const int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return std::string();
    std::string s((size_t)(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], len, nullptr, nullptr);
    return s;
}
#endif

std::string JsonEscape(const std::string& s)
{
    std::string o;
    o.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                o += buf;
            } else {
                o += (char)c;
            }
        }
    }
    return o;
}

std::string BaseName(const std::string& path)
{
    const size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? path : path.substr(p + 1);
}

// -----------------------------------------------------------------------------
// 任务状态
// -----------------------------------------------------------------------------
struct StoredRecord
{
    AuditRecord record;
    std::string loggedAt; // 写入审计的完整时间
};

struct TaskState
{
    bool active = false;
    std::string code;
    std::string dir;
    std::string device;
    std::string format;
    std::string settings;
    int width = 0;
    int height = 0;
    double fps = 0.0;
    std::string startedAt;
    std::string endedAt;
    std::string status;
    std::vector<StoredRecord> records;
    std::vector<std::pair<std::string, long long> > videos;
    bool dirty = false;
    std::chrono::steady_clock::time_point lastWrite;
};

TaskState g_task;

// -----------------------------------------------------------------------------
// 日志写入
// -----------------------------------------------------------------------------
void AppendLineLocked(const std::string& line)
{
    const fs::path dir = LogsDirectory();
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return;
    std::ofstream out(dir / ("audit_" + DateStamp() + ".log"),
                      std::ios::binary | std::ios::app);
    if (!out) return;
    out << line << "\n";
}

// 崩溃钩子专用：不抢锁，直接追加，保证异常路径也能留下记录
void AppendCrashLine(const char* kind, const char* detail)
{
    std::error_code ec;
    const fs::path dir = LogsDirectory();
    fs::create_directories(dir, ec);
    std::ofstream out(dir / ("audit_" + DateStamp() + ".log"),
                      std::ios::binary | std::ios::app);
    if (!out) return;
    out << AuditTimestamp() << " | " << kind << " | " << detail << "\n";
    out.flush();
}

void OnTerminate()
{
    AppendCrashLine("崩溃", "std::terminate：未捕获异常导致进程终止");
    std::_Exit(3);
}

#ifdef _WIN32
LONG WINAPI OnUnhandled(EXCEPTION_POINTERS* info)
{
    const unsigned long code = (info && info->ExceptionRecord)
                                   ? (unsigned long)info->ExceptionRecord->ExceptionCode
                                   : 0ul;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "未处理异常，异常代码 0x%08lX", code);
    AppendCrashLine("崩溃", buf);
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif

// 清理超过 180 天的 audit_/scan_ 日志
void CleanupOldLogsLocked()
{
    std::error_code ec;
    const fs::path dir = LogsDirectory();
    if (!fs::is_directory(dir, ec)) return;

    const std::time_t cutoff = std::time(nullptr) - (std::time_t)180 * 24 * 60 * 60;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        const bool audit = name.rfind("audit_", 0) == 0;
        const bool scan = name.rfind("scan_", 0) == 0;
        if (!audit && !scan) continue;
        const size_t pos = audit ? 6 : 5;
        if (name.size() < pos + 8) continue;
        const std::string digits = name.substr(pos, 8);
        bool allDigits = true;
        for (size_t i = 0; i < digits.size(); ++i) {
            if (digits[i] < '0' || digits[i] > '9') allDigits = false;
        }
        if (!allDigits) continue;
        std::tm tmBuf{};
        tmBuf.tm_year = std::atoi(digits.substr(0, 4).c_str()) - 1900;
        tmBuf.tm_mon = std::atoi(digits.substr(4, 2).c_str()) - 1;
        tmBuf.tm_mday = std::atoi(digits.substr(6, 2).c_str());
        tmBuf.tm_hour = 12;
        const std::time_t t = std::mktime(&tmBuf);
        if (t > 0 && t < cutoff) fs::remove(entry.path(), ec);
    }
}

void InitLocked()
{
    if (g_inited) return;
    g_inited = true;

    std::error_code ec;
    fs::create_directories(LogsDirectory(), ec);
    CleanupOldLogsLocked();

    if (!g_hooksInstalled) {
        g_hooksInstalled = true;
        std::set_terminate(OnTerminate);
#ifdef _WIN32
        SetUnhandledExceptionFilter(OnUnhandled);
#endif
    }
}

std::string BuildManifestLocked()
{
    std::ostringstream o;
    o << "{\n";
    o << "  \"app\": \"AISOP camera_viewer\",\n";
    o << "  \"taskCode\": \"" << JsonEscape(g_task.code) << "\",\n";
    o << "  \"operator\": \"" << JsonEscape(AuditOperatorName()) << "\",\n";
    o << "  \"machine\": \"" << JsonEscape(AuditMachineName()) << "\",\n";
    o << "  \"device\": \"" << JsonEscape(g_task.device) << "\",\n";
    o << "  \"format\": \"" << JsonEscape(g_task.format) << "\",\n";
    o << "  \"width\": " << g_task.width << ",\n";
    o << "  \"height\": " << g_task.height << ",\n";
    o << "  \"fps\": " << g_task.fps << ",\n";
    o << "  \"settings\": \"" << JsonEscape(g_task.settings) << "\",\n";
    o << "  \"startedAt\": \"" << JsonEscape(g_task.startedAt) << "\",\n";
    o << "  \"endedAt\": \"" << JsonEscape(g_task.endedAt) << "\",\n";
    o << "  \"status\": \"" << JsonEscape(g_task.status) << "\",\n";

    o << "  \"videos\": [";
    for (size_t i = 0; i < g_task.videos.size(); ++i) {
        if (i) o << ",";
        o << "\n    {\"file\": \"" << JsonEscape(g_task.videos[i].first)
          << "\", \"bytes\": " << g_task.videos[i].second << "}";
    }
    o << (g_task.videos.empty() ? "],\n" : "\n  ],\n");

    o << "  \"records\": [";
    for (size_t i = 0; i < g_task.records.size(); ++i) {
        const StoredRecord& r = g_task.records[i];
        if (i) o << ",";
        o << "\n    {\"loggedAt\": \"" << JsonEscape(r.loggedAt) << "\", \"time\": \""
          << JsonEscape(r.record.time) << "\", \"type\": \"" << JsonEscape(r.record.type)
          << "\", \"data\": \"" << JsonEscape(r.record.data) << "\", \"snapshot\": \""
          << JsonEscape(r.record.snapshot) << "\"}";
    }
    o << (g_task.records.empty() ? "]\n" : "\n  ]\n");
    o << "}\n";
    return o.str();
}

void WriteManifestLocked(bool finalVersion)
{
    if (g_task.dir.empty()) return;

    const fs::path path = fs::path(g_task.dir) / "session.json";
    const fs::path tmp = fs::path(g_task.dir) / "session.json.tmp";

#ifdef _WIN32
    SetFileAttributesW(path.wstring().c_str(), FILE_ATTRIBUTE_NORMAL);
#endif

    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return;
        out << BuildManifestLocked();
        if (!out.good()) return;
    }

    std::error_code ec;
    fs::remove(path, ec);
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return;
    }

    if (finalVersion) {
        const std::string hash = Sha256FileHex(path);
        if (!hash.empty()) {
            const fs::path hashPath = fs::path(g_task.dir) / "session.json.sha256";
#ifdef _WIN32
            SetFileAttributesW(hashPath.wstring().c_str(), FILE_ATTRIBUTE_NORMAL);
#endif
            std::ofstream out(hashPath, std::ios::binary | std::ios::trunc);
            if (out) out << hash << "  session.json\n";
#ifdef _WIN32
            SetFileAttributesW(hashPath.wstring().c_str(), FILE_ATTRIBUTE_READONLY);
            SetFileAttributesW(path.wstring().c_str(), FILE_ATTRIBUTE_READONLY);
#endif
        }
    }
}

void FlushManifestIfNeededLocked(bool force)
{
    if (!g_task.dirty || g_task.dir.empty()) return;
    const auto now = std::chrono::steady_clock::now();
    const long long ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - g_task.lastWrite).count();
    if (!force && ms < 3000) return;
    WriteManifestLocked(false);
    g_task.dirty = false;
    g_task.lastWrite = now;
}
} // namespace

// -----------------------------------------------------------------------------
// 公共接口
// -----------------------------------------------------------------------------
std::string AuditTimestamp()
{
    std::tm tmBuf{};
    int ms = 0;
    LocalNow(tmBuf, ms);
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d.%03d", tmBuf.tm_year + 1900,
                  tmBuf.tm_mon + 1, tmBuf.tm_mday, tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec, ms);
    return std::string(buf);
}

std::string AuditOperatorName()
{
#ifdef _WIN32
    wchar_t buf[256];
    DWORD n = (DWORD)(sizeof(buf) / sizeof(buf[0]));
    if (GetUserNameW(buf, &n)) return WideToUtf8(buf);
    return std::string("unknown");
#else
    const char* u = std::getenv("USER");
    return u && *u ? std::string(u) : std::string("unknown");
#endif
}

std::string AuditMachineName()
{
#ifdef _WIN32
    wchar_t buf[256];
    DWORD n = (DWORD)(sizeof(buf) / sizeof(buf[0]));
    if (GetComputerNameW(buf, &n)) return WideToUtf8(buf);
    return std::string("unknown");
#else
    char buf[256];
    if (gethostname(buf, sizeof(buf)) == 0) {
        buf[sizeof(buf) - 1] = '\0';
        return std::string(buf);
    }
    return std::string("unknown");
#endif
}

void AuditLogInit()
{
    std::lock_guard<std::mutex> lk(g_mutex);
    InitLocked();
}

void AuditLogShutdown()
{
    if (AuditTaskActive()) AuditTaskEnd("程序退出");
}

void AuditEvent(const char* kind, const char* fmt, ...)
{
    char msg[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    std::lock_guard<std::mutex> lk(g_mutex);
    InitLocked();
    std::string line = AuditTimestamp();
    line += " | ";
    line += kind ? kind : "事件";
    line += " | ";
    if (g_task.active) line += "[任务 " + g_task.code + "] ";
    line += msg;
    AppendLineLocked(line);
}

void AuditTaskBegin(const std::string& code, const std::string& dir, const std::string& device,
                    const std::string& format, int width, int height, double fps,
                    const std::string& settings)
{
    std::lock_guard<std::mutex> lk(g_mutex);
    InitLocked();

    g_task = TaskState();
    g_task.active = true;
    g_task.code = code;
    g_task.dir = dir;
    g_task.device = device;
    g_task.format = format;
    g_task.width = width;
    g_task.height = height;
    g_task.fps = fps;
    g_task.settings = settings;
    g_task.startedAt = AuditTimestamp();
    g_task.status = "进行中";
    g_task.lastWrite = std::chrono::steady_clock::now();
    WriteManifestLocked(false);

    std::ostringstream o;
    o << "任务 " << code << " 开始；设备 " << device << "；格式 " << format << "；分辨率 " << width
      << "x" << height << "；帧率 " << fps << "；操作人 " << AuditOperatorName() << "；机器 "
      << AuditMachineName();
    AppendLineLocked(AuditTimestamp() + " | 任务开始 | " + o.str());
}

void AuditTaskRecord(const AuditRecord& r)
{
    std::lock_guard<std::mutex> lk(g_mutex);
    if (!g_task.active) {
        // 任务已结束仍收到记录：只写事件，不污染清单
        std::ostringstream o;
        o << r.type << " " << r.data;
        AppendLineLocked(AuditTimestamp() + " | 识别 | " + o.str());
        return;
    }

    StoredRecord sr;
    sr.record = r;
    sr.loggedAt = AuditTimestamp();
    g_task.records.push_back(sr);
    g_task.dirty = true;

    std::ostringstream o;
    o << "[任务 " << g_task.code << "] " << r.type << " " << r.data;
    if (!r.snapshot.empty()) o << "；截图 " << r.snapshot;
    AppendLineLocked(AuditTimestamp() + " | 识别 | " + o.str());

    FlushManifestIfNeededLocked(false);
}

void AuditTaskVideo(const std::string& file, long long bytes)
{
    std::lock_guard<std::mutex> lk(g_mutex);
    if (!g_task.active) return;

    const std::string name = BaseName(file);
    bool replaced = false;
    for (size_t i = 0; i < g_task.videos.size(); ++i) {
        if (g_task.videos[i].first == name) {
            g_task.videos[i].second = bytes;
            replaced = true;
            break;
        }
    }
    if (!replaced) g_task.videos.push_back(std::make_pair(name, bytes));
    g_task.dirty = true;
    FlushManifestIfNeededLocked(false);
}

void AuditTaskEnd(const char* status)
{
    std::lock_guard<std::mutex> lk(g_mutex);
    if (!g_task.active) return;

    g_task.status = status ? status : "结束";
    g_task.endedAt = AuditTimestamp();
    g_task.dirty = true;
    WriteManifestLocked(true);

    std::ostringstream o;
    o << "任务 " << g_task.code << " " << g_task.status << "；识别记录 " << g_task.records.size()
      << " 条；录像 " << g_task.videos.size() << " 段";
    AppendLineLocked(AuditTimestamp() + " | 任务结束 | " + o.str());

    g_task.active = false;
}

bool AuditTaskActive()
{
    std::lock_guard<std::mutex> lk(g_mutex);
    return g_task.active;
}