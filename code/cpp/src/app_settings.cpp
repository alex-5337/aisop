// app_settings.cpp
// 极简 INI 读写，不引入第三方依赖。
#include "app_settings.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <system_error>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <unistd.h>
#endif

namespace
{
std::filesystem::path ExecutableDirectory()
{
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    if (n > 0) return std::filesystem::path(std::wstring(buf, n)).parent_path();
#else
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::filesystem::path(buf).parent_path();
    }
#endif
    std::error_code ec;
    return std::filesystem::current_path(ec);
}

// 运行时根目录：从 exe 目录逐级向上查找含 common 的目录（兼容 output/windows/<app>/
// 子目录结构，以及旧发布包 exe 与 common 同级/靠工作目录的放法）；找不到回退当前工作目录。
std::filesystem::path RuntimeRoot()
{
    std::error_code ec;
    std::filesystem::path dir = ExecutableDirectory();
    for (int i = 0; i < 5 && !dir.empty(); ++i) {
        if (std::filesystem::is_directory(dir / "common", ec) && !ec) return dir;
        const std::filesystem::path parent = dir.parent_path();
        if (parent == dir) break;
        dir = parent;
    }
    return std::filesystem::current_path(ec);
}

std::string Trim(const std::string& s)
{
    size_t b = 0;
    size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

bool ParseBool(const std::string& v)
{
    return v == "1" || v == "true" || v == "True" || v == "yes" || v == "on";
}
} // namespace

std::string RuntimeRootDirectory()
{
    return RuntimeRoot().string();
}

std::string SettingsDirectory()
{
    return (RuntimeRoot() / "common" / "runtime").string();
}

std::string ModelDirectory()
{
    return (RuntimeRoot() / "common" / "models").string();
}

const char* ImGuiIniFilename()
{
    // ImGui 只持有 const char*，用函数内静态量保证它活得和 ImGui 上下文一样久
    static const std::string path = [] {
        const std::filesystem::path dir = RuntimeRoot() / "common" / "runtime";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        return (dir / "imgui.ini").string();
    }();
    return path.c_str();
}

bool LoadPersistedSettings(PersistedSettings& s)
{
    std::error_code ec;
    const std::filesystem::path path =
        RuntimeRoot() / "common" / "runtime" / "settings.ini";
    if (!std::filesystem::exists(path, ec)) return false;

    std::ifstream in(path);
    if (!in) return false;

    std::map<std::string, std::string> kv;
    std::string line;
    while (std::getline(in, line)) {
        line = Trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';' || line[0] == '[') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        kv[Trim(line.substr(0, eq))] = Trim(line.substr(eq + 1));
    }

    PersistedSettings out;
    out.valid = true;
    if (kv.count("device")) out.deviceName = kv["device"];
    if (kv.count("autoSelectUsb")) out.autoSelectUsb = ParseBool(kv["autoSelectUsb"]);
    if (kv.count("format")) out.formatName = kv["format"];
    if (kv.count("width")) out.width = std::atoi(kv["width"].c_str());
    if (kv.count("height")) out.height = std::atoi(kv["height"].c_str());
    if (kv.count("fps")) out.fps = std::atof(kv["fps"].c_str());
    if (kv.count("zoom")) out.zoom = (float)std::atof(kv["zoom"].c_str());
    if (kv.count("focusAuto")) out.focusAuto = ParseBool(kv["focusAuto"]);
    if (kv.count("focusValue")) out.focusValue = std::atoi(kv["focusValue"].c_str());
    if (kv.count("autoZoom")) out.autoZoom = ParseBool(kv["autoZoom"]);
    if (kv.count("autoFocus")) out.autoFocus = ParseBool(kv["autoFocus"]);
    if (kv.count("debounceMs")) out.debounceMs = std::atoi(kv["debounceMs"].c_str());
    if (kv.count("ocrEnabled")) out.ocrEnabled = ParseBool(kv["ocrEnabled"]);
    if (kv.count("ocrMultiScale")) out.ocrMultiScale = ParseBool(kv["ocrMultiScale"]);
    if (kv.count("ocrIntervalMs")) out.ocrIntervalMs = std::atoi(kv["ocrIntervalMs"].c_str());
    if (kv.count("ocrScalePercent")) out.ocrScalePercent = std::atoi(kv["ocrScalePercent"].c_str());
    if (kv.count("yoloEnabled")) out.yoloEnabled = ParseBool(kv["yoloEnabled"]);
    if (kv.count("yoloConfPercent")) out.yoloConfPercent = std::atoi(kv["yoloConfPercent"].c_str());
    if (kv.count("symbologies")) out.symbologies = kv["symbologies"];

    // 基本合法性保护：损坏的配置不能把界面带进无效状态
    if (out.width <= 0 || out.height <= 0) {
        out.width = 1920;
        out.height = 1080;
    }
    if (out.fps <= 0.0 || out.fps > 1000.0) out.fps = 30.0;
    if (out.zoom < 1.0f || out.zoom > 20.0f) out.zoom = 1.0f;
    if (out.debounceMs < 100 || out.debounceMs > 12000) out.debounceMs = 2000;
    if (out.ocrIntervalMs < 200 || out.ocrIntervalMs > 10000) out.ocrIntervalMs = 1000;
    // 静默时间必须大于采样频率
    if (out.debounceMs <= out.ocrIntervalMs) {
        out.debounceMs = out.ocrIntervalMs + 500;
        if (out.debounceMs > 12000) out.debounceMs = 12000;
    }
    if (out.ocrScalePercent < 25 || out.ocrScalePercent > 200) out.ocrScalePercent = 100;
    if (out.yoloConfPercent < 5 || out.yoloConfPercent > 95) out.yoloConfPercent = 25;
    if (out.focusValue < 0) out.focusValue = 0;

    s = out;
    return true;
}

bool SavePersistedSettings(const PersistedSettings& s)
{
    std::error_code ec;
    const std::filesystem::path dir = RuntimeRoot() / "common" / "runtime";
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;

    std::ofstream out(dir / "settings.ini", std::ios::trunc);
    if (!out) return false;

    out << "# 视觉标准化管理系统 - 运行设置（自动保存）\n";
    out << "version=1\n";
    out << "device=" << s.deviceName << "\n";
    out << "autoSelectUsb=" << (s.autoSelectUsb ? 1 : 0) << "\n";
    out << "format=" << s.formatName << "\n";
    out << "width=" << s.width << "\n";
    out << "height=" << s.height << "\n";
    out << "fps=" << s.fps << "\n";
    out << "zoom=" << s.zoom << "\n";
    out << "focusAuto=" << (s.focusAuto ? 1 : 0) << "\n";
    out << "focusValue=" << s.focusValue << "\n";
    out << "autoZoom=" << (s.autoZoom ? 1 : 0) << "\n";
    out << "autoFocus=" << (s.autoFocus ? 1 : 0) << "\n";
    out << "debounceMs=" << s.debounceMs << "\n";
    out << "ocrEnabled=" << (s.ocrEnabled ? 1 : 0) << "\n";
    out << "ocrMultiScale=" << (s.ocrMultiScale ? 1 : 0) << "\n";
    out << "ocrIntervalMs=" << s.ocrIntervalMs << "\n";
    out << "ocrScalePercent=" << s.ocrScalePercent << "\n";
    out << "yoloEnabled=" << (s.yoloEnabled ? 1 : 0) << "\n";
    out << "yoloConfPercent=" << s.yoloConfPercent << "\n";
    out << "symbologies=" << s.symbologies << "\n";
    return out.good();
}
