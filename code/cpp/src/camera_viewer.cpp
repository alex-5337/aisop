// camera_viewer.cpp
// -----------------------------------------------------------------------------
// 视觉标准化管理系统：开始页（设备 / 参数）→ 检测页（视频 + 识别记录）
//
// UI 框架：Dear ImGui（third_party/imgui）。
//
// 源码结构:
//   src/camera_viewer.cpp   入口、命令行、无界面模式、字体
//   src/camera_core.*       采集 / 识别 / 防抖（与 UI 解耦）
//   src/ui_app.*            页面组件（开始页 / 检测页 / 记录页）
//   src/platform_win32.cpp  Windows 平台层（Win32 + Direct3D 11）
//   src/platform_glfw.cpp   Linux 平台层（GLFW + OpenGL3）
//   app.rc, app.ico         应用图标资源（与源码同级）
//
// 依赖:
//   Ubuntu 24.04（在 code/cpp 下执行，产物直接落到 output/ubuntu24）:
//     sudo apt install build-essential libopencv-dev libzbar-dev libglfw3-dev libgl1-mesa-dev
//     g++ -std=c++17 -O2 -pthread -o ../../output/ubuntu24/camera_viewer_linux
//         src/camera_viewer.cpp src/camera_core.cpp src/ui_app.cpp src/platform_glfw.cpp
//         src/app_settings.cpp src/audit_log.cpp src/sha256.cpp src/license_codec.cpp
//         src/license.cpp src/ocr_engine.cpp src/yolo_engine.cpp
//         third_party/imgui/imgui*.cpp third_party/imgui/backends/imgui_impl_glfw.cpp
//         third_party/imgui/backends/imgui_impl_opengl3.cpp
//         -Isrc -Ithird_party/imgui -Ithird_party/onnxruntime
//         $(pkg-config --cflags --libs opencv4 glfw3) -lzbar -lGL -ldl
//   Windows（MinGW-w64 + 静态 OpenCV + ZBar DLL）:
//     windres app.rc -O coff -o app.res
//     g++ -mwindows -std=c++17 -O2 -o camera_viewer.exe
//         src/camera_viewer.cpp src/camera_core.cpp src/ui_app.cpp src/platform_win32.cpp
//         third_party/imgui/imgui*.cpp third_party/imgui/backends/imgui_impl_{win32,dx11}.cpp
//         app.res -Isrc -Ithird_party/imgui <opencv/zbar include> <opencv staticlib / zbar lib>
//         -lopencv_world4120 -llibjpeg-turbo -llibpng -lzlib -lzbar
//         -ld3d11 -ld3dcompiler -ldxgi -ldwmapi -lole32 -loleaut32 -luuid -lstrmiids
//         -lgdi32 -lcomdlg32 -lwinmm -lws2_32 -lshell32 -luser32 -lcomctl32 -ladvapi32
//         -lwinpthread -static-libgcc -static-libstdc++
//     运行需要 libzbar-0.dll、libwinpthread-1.dll 与 exe 放在同一目录
//
// 命令行（无 UI 模式，便于自动化测试）:
//   camera_viewer --list
//   camera_viewer --snapshot out.png [--input file.jpg] [--device 1]
//   camera_viewer --input clip.mp4 --seconds 8 --debounce 300
// -----------------------------------------------------------------------------

#include "app_options.h"
#include "camera_core.h"
#include "ui_app.h"

#include "imgui.h"

#ifndef _WIN32
#  include "app_icon.h" // 内嵌窗口图标（64x64 RGBA）
#endif

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <objbase.h>
#  include <shellapi.h>
#endif

// -----------------------------------------------------------------------------
// 控制台输出（UTF-8 → 控制台代码页）
// GUI 子系统程序的 CRT stdout 可能未初始化，所以 Windows 下直接写 HANDLE。
// -----------------------------------------------------------------------------
#ifdef _WIN32
static HANDLE g_winOut = INVALID_HANDLE_VALUE;
static HANDLE g_winErr = INVALID_HANDLE_VALUE;
#endif

static void WriteUtf8(FILE* f, const char* text)
{
#ifdef _WIN32
    HANDLE h = (f == stderr) ? g_winErr : g_winOut;
    if (h != INVALID_HANDLE_VALUE && h != nullptr) {
        std::string out(text);
        if (GetFileType(h) == FILE_TYPE_CHAR) {
            const UINT cp = GetConsoleOutputCP();
            if (cp != 0 && cp != CP_UTF8) {
                wchar_t wbuf[4096];
                const int wn = MultiByteToWideChar(CP_UTF8, 0, text, -1, wbuf, 4096);
                if (wn > 0) {
                    char narrow[8192];
                    const int nn = WideCharToMultiByte(cp, 0, wbuf, -1, narrow,
                                                       (int)sizeof(narrow), nullptr, nullptr);
                    if (nn > 0) out.assign(narrow, narrow + nn - 1);
                }
            }
        }
        DWORD written = 0;
        WriteFile(h, out.data(), (DWORD)out.size(), &written, nullptr);
        return;
    }
#endif
    fputs(text, f);
    fflush(f);
}

void ConsoleOut(const char* fmt, ...)
{
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    WriteUtf8(stdout, buf);
}

void ConsoleErr(const char* fmt, ...)
{
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    WriteUtf8(stderr, buf);
}

// -----------------------------------------------------------------------------
// 用系统默认程序打开文件 / 文件夹
// -----------------------------------------------------------------------------
void OpenPathExternal(const std::string& path)
{
#ifdef _WIN32
    const int len = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (len <= 0) return;
    std::wstring wide((size_t)len, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wide[0], len);
    ShellExecuteW(nullptr, L"open", wide.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
    const std::string cmd = "xdg-open '" + path + "' >/dev/null 2>&1 &";
    const int rc = std::system(cmd.c_str());
    (void)rc;
#endif
}

// -----------------------------------------------------------------------------
// 命令行
// -----------------------------------------------------------------------------


static void Usage()
{
    ConsoleOut(
        "用法: camera_viewer [选项]\n"
        "  不带参数            打开图形界面（开始页 → 检测页）\n"
        "  --list              列出摄像头\n"
        "  --snapshot FILE     抓拍一张（无界面）\n"
        "  --input FILE        用视频/图片文件代替摄像头（无界面）\n"
        "  --device <名称|索引> 指定摄像头\n"
        "  --width/--height N  分辨率，默认 1920x1080\n"
        "  --fps N             默认 30\n"
        "  --seconds N         运行 N 秒后退出\n"
        "  --debounce MS       重复码防抖，默认 2000\n"
        "  --no-scan           关闭识别\n"
        "  -h, --help          帮助\n");
}

static bool NextArg(int argc, char** argv, int& i, std::string& out)
{
    if (i + 1 >= argc) {
        ConsoleErr("参数 %s 缺少取值\n", argv[i]);
        return false;
    }
    out = argv[++i];
    return true;
}

static bool ParseArgs(int argc, char** argv, Options& o)
{
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        std::string v;
        if (a == "-h" || a == "--help") {
            Usage();
            exit(0);
        } else if (a == "--list") {
            o.list = true;
        } else if (a == "--no-scan") {
            o.noScan = true;
        } else if (a == "--device") {
            if (!NextArg(argc, argv, i, o.device)) return false;
        } else if (a == "--input") {
            if (!NextArg(argc, argv, i, o.input)) return false;
        } else if (a == "--snapshot") {
            if (!NextArg(argc, argv, i, o.snapshot)) return false;
        } else if (a == "--width") {
            if (!NextArg(argc, argv, i, v)) return false;
            o.width = atoi(v.c_str());
        } else if (a == "--height") {
            if (!NextArg(argc, argv, i, v)) return false;
            o.height = atoi(v.c_str());
        } else if (a == "--fps") {
            if (!NextArg(argc, argv, i, v)) return false;
            o.fps = atoi(v.c_str());
        } else if (a == "--seconds") {
            if (!NextArg(argc, argv, i, v)) return false;
            o.seconds = atoi(v.c_str());
        } else if (a == "--debounce") {
            if (!NextArg(argc, argv, i, v)) return false;
            o.debounceMs = std::max(0, atoi(v.c_str()));
        } else if (a == "--autostart") {
            o.autoStart = true;
        } else {
            ConsoleErr("未知参数: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// 无界面模式（--list / --snapshot / --input / --seconds）
// -----------------------------------------------------------------------------
static int PickDeviceIndex(const std::vector<DeviceInfo>& devices, const std::string& want)
{
    if (devices.empty()) return -1;
    if (!want.empty()) {
        bool digits = !want.empty();
        for (size_t i = 0; i < want.size(); ++i) {
            if (want[i] < '0' || want[i] > '9') digits = false;
        }
        if (digits) return atoi(want.c_str());
        std::string needle;
        for (size_t i = 0; i < want.size(); ++i) {
            needle.push_back((char)tolower((unsigned char)want[i]));
        }
        for (size_t i = 0; i < devices.size(); ++i) {
            std::string name;
            for (size_t k = 0; k < devices[i].name.size(); ++k) {
                name.push_back((char)tolower((unsigned char)devices[i].name[k]));
            }
            if (name.find(needle) != std::string::npos) return devices[i].index;
        }
        return -1;
    }
    for (size_t i = 0; i < devices.size(); ++i) {
        std::string name;
        for (size_t k = 0; k < devices[i].name.size(); ++k) {
            name.push_back((char)tolower((unsigned char)devices[i].name[k]));
        }
        if (name.find("usb live camera") != std::string::npos) return devices[i].index;
    }
    for (size_t i = 0; i < devices.size(); ++i) {
        std::string name;
        for (size_t k = 0; k < devices[i].name.size(); ++k) {
            name.push_back((char)tolower((unsigned char)devices[i].name[k]));
        }
        if (name.find("usb") != std::string::npos) return devices[i].index;
    }
    return -1;
}

// 抓拍模式用：在画面上画细框（无 UI 时的简化标注）
static void DrawSimpleOverlay(cv::Mat& frame, const std::vector<Detection>& results)
{
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].pts.empty()) continue;
        cv::Rect box = cv::boundingRect(results[i].pts);
        if (results[i].pts.size() >= 3) {
            std::vector<cv::Point> poly;
            poly.reserve(results[i].pts.size());
            for (size_t k = 0; k < results[i].pts.size(); ++k) {
                poly.push_back(
                    cv::Point(cvRound(results[i].pts[k].x), cvRound(results[i].pts[k].y)));
            }
            cv::polylines(frame, std::vector<std::vector<cv::Point> >(1, poly), true,
                          cv::Scalar(0, 230, 90), 2, cv::LINE_AA);
        } else {
            if (box.height < 8) {
                box.y -= 4;
                box.height = std::max(8, box.height + 8);
            }
            cv::rectangle(frame, box, cv::Scalar(0, 230, 90), 2, cv::LINE_AA);
        }
        std::string label = results[i].type + ": " + results[i].data;
        cv::putText(frame, label, cv::Point(box.x, std::max(16, box.y - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 230, 90), 2, cv::LINE_AA);
    }
}

static int RunHeadless(const Options& o)
{
    CameraConfig cfg;
    cfg.width = o.width;
    cfg.height = o.height;
    cfg.fps = o.fps;

    CameraSession session;
    session.SetDebounceMs(o.debounceMs);

    if (!o.input.empty()) {
        std::string err;
        if (!session.OpenFile(o.input, err)) {
            ConsoleErr("%s\n", err.c_str());
            return 1;
        }
        ConsoleOut("[输入] %s\n", o.input.c_str());
    } else {
        std::string err;
        const int index = PickDeviceIndex(EnumerateDevices(), o.device);
        if (index < 0) {
            ConsoleErr("没有找到匹配的摄像头；用 --list 查看\n");
            return 1;
        }
        if (!session.Open(index, cfg, err)) {
            ConsoleErr("%s\n", err.c_str());
            return 1;
        }
        ConsoleOut("[相机] %s\n", session.Description().c_str());
    }

    if (!o.snapshot.empty()) {
        cv::Mat frame;
        bool ok = false;
        for (int i = 0; i < 30 && !ok; ++i) ok = session.Poll(frame);
        if (!ok) {
            ConsoleErr("取帧失败\n");
            return 1;
        }
        std::vector<Detection> results;
        if (!o.noScan) {
            CodeScanner scanner;
            scanner.Scan(frame, results);
            DrawSimpleOverlay(frame, results);
            for (size_t i = 0; i < results.size(); ++i) {
                ConsoleOut("[识别] %s: %s\n", results[i].type.c_str(), results[i].data.c_str());
            }
        }
        if (!cv::imwrite(o.snapshot, frame)) {
            ConsoleErr("写入失败: %s\n", o.snapshot.c_str());
            return 1;
        }
        ConsoleOut("[抓拍] 已保存 %s\n", o.snapshot.c_str());
        return 0;
    }

    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    cv::Mat frame;
    for (;;) {
        if (!session.Poll(frame)) break;
        std::vector<HistoryEntry> events = session.TakeNewEvents();
        for (size_t i = 0; i < events.size(); ++i) {
            if (events[i].type == "INFO") {
                ConsoleOut("[识别] %s\n", events[i].data.c_str());
            } else {
                ConsoleOut("[识别] %s: %s\n", events[i].type.c_str(), events[i].data.c_str());
            }
        }
        if (o.seconds > 0) {
            const double elapsed = std::chrono::duration_cast<std::chrono::duration<double> >(
                                       std::chrono::steady_clock::now() - start).count();
            if (elapsed >= (double)o.seconds) break;
        }
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 字体
// -----------------------------------------------------------------------------
void LoadUiFont(ImGuiIO& io, float uiScale)
{
    // 基准 18px，按系统 DPI 放大（150% 缩放 → 27px）
    const float fontSize = std::min(40.0f, std::max(14.0f, 18.0f * uiScale));
    const char* candidates[] = {
#ifdef _WIN32
        "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyh.ttf", "C:/Windows/Fonts/simhei.ttf",
#else
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
#endif
    };
    ImFontConfig cfg;
    cfg.OversampleH = 2;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        FILE* f = fopen(candidates[i], "rb");
        if (!f) continue;
        fclose(f);
        if (io.Fonts->AddFontFromFileTTF(candidates[i], fontSize, &cfg,
                                         io.Fonts->GetGlyphRangesChineseFull())) {
            return;
        }
    }
    io.Fonts->AddFontDefault();
}


#ifdef _WIN32

static int AppMain(int argc, char** argv)
{
    Options o;
    if (!ParseArgs(argc, argv, o)) return 2;

    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    int rc = 0;
    if (o.list) {
        std::vector<DeviceInfo> devices = EnumerateDevices();
        for (size_t i = 0; i < devices.size(); ++i) {
            ConsoleOut("[%d] %s\n", devices[i].index, devices[i].name.c_str());
        }
        if (devices.empty()) ConsoleOut("没有找到可用的视频采集设备\n");
        rc = devices.empty() ? 1 : 0;
    } else if (!o.input.empty() || !o.snapshot.empty() || o.seconds > 0) {
        rc = RunHeadless(o);
    } else {
        rc = RunUi(o);
    }
    CoUninitialize();
    return rc;
}

// GUI 子系统程序入口：不带参数时只开窗口；带参数（--list/--snapshot/...）时
// 附加到父控制台，保证命令行输出可见。
int WINAPI WinMain(HINSTANCE, HINSTANCE, LPSTR, int)
{
    int argc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> store;
    store.reserve((size_t)(argc > 0 ? argc : 1));
    for (int i = 0; i < argc; ++i) {
        const wchar_t* w = wargv[i];
        int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
        std::string s((size_t)(len > 0 ? len - 1 : 0), '\0');
        if (len > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], len, nullptr, nullptr);
        store.push_back(s);
    }
    if (wargv) LocalFree(wargv);

    std::vector<char*> argv;
    argv.reserve(store.size() + 1);
    for (size_t i = 0; i < store.size(); ++i) argv.push_back(const_cast<char*>(store[i].c_str()));
    argv.push_back(nullptr);

    const bool cli = store.size() > 1;
    if (cli) {
        // GUI 子系统默认没有可用的 std 流：优先复用父进程继承的管道/控制台句柄，
        // 都没有时再附加到父控制台或新开一个。
        HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
        const bool usable = hOut != nullptr && hOut != INVALID_HANDLE_VALUE &&
                            GetFileType(hOut) != FILE_TYPE_UNKNOWN;
        if (usable) {
            g_winOut = hOut;
            HANDLE hErr = GetStdHandle(STD_ERROR_HANDLE);
            g_winErr = (hErr != nullptr && hErr != INVALID_HANDLE_VALUE) ? hErr : hOut;
        } else {
            if (!AttachConsole(ATTACH_PARENT_PROCESS)) AllocConsole();
            g_winOut = CreateFileW(L"CONOUT$", GENERIC_WRITE, FILE_SHARE_WRITE, nullptr,
                                   OPEN_EXISTING, 0, nullptr);
            g_winErr = g_winOut;
        }
    }

    const int rc = AppMain((int)store.size(), argv.data());
    if (cli) FreeConsole();
    return rc;
}

#else

int main(int argc, char** argv)
{
    Options o;
    if (!ParseArgs(argc, argv, o)) return 2;
    if (o.list) {
        std::vector<DeviceInfo> devices = EnumerateDevices();
        for (size_t i = 0; i < devices.size(); ++i) {
            ConsoleOut("[%d] %s\n", devices[i].index, devices[i].name.c_str());
        }
        return devices.empty() ? 1 : 0;
    }
    if (!o.input.empty() || !o.snapshot.empty() || o.seconds > 0) return RunHeadless(o);
    return RunUi(o);
}

#endif