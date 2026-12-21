// YOLO11n 目标检测：letterbox 前处理 + [1, 4+nc, 8400] 输出解码 + NMS。
// 只在 Windows 下可用；dll 与模型缺失时 Load 返回失败，条码与文字识别不受影响。
#include "yolo_engine.h"
#include "app_settings.h"

// windows.h 必须先于 onnxruntime_c_api.h（后者用到 _stdcall 等 Win32 宏）
#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

// MinGW 的 windows.h 不一定定义 _stdcall，而 onnxruntime 头文件直接用它
#if defined(_WIN32) && !defined(_stdcall)
#  define _stdcall __stdcall
#endif

#include <onnxruntime_c_api.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace
{
const OrtApi* g_ort = nullptr;
#ifdef _WIN32
HMODULE g_ortModule = nullptr;
#endif

typedef const OrtApiBase*(ORT_API_CALL* OrtGetApiBaseFn)(void);

bool LoadOrt(std::string& err)
{
    if (g_ort) return true;
#ifndef _WIN32
    err = "目标检测暂只支持 Windows";
    return false;
#else
    // 与 OCR 同一套 dll 位置约定：<运行根>\common\lib，其次 exe 同级（发布包放法）
    wchar_t rootW[MAX_PATH * 2] = {0};
    MultiByteToWideChar(CP_UTF8, 0, RuntimeRootDirectory().c_str(), -1, rootW, MAX_PATH * 2);

    wchar_t exeW[MAX_PATH * 2] = {0};
    GetModuleFileNameW(nullptr, exeW, MAX_PATH * 2);
    std::wstring exeDir(exeW);
    const size_t slash = exeDir.find_last_of(L"\\/");
    if (slash != std::wstring::npos) exeDir.resize(slash);

    const std::wstring dirs[2] = {std::wstring(rootW) + L"\\common\\lib\\onnxruntime.dll",
                                  exeDir + L"\\onnxruntime.dll"};
    for (int i = 0; i < 2 && !g_ortModule; ++i) {
        g_ortModule = LoadLibraryW(dirs[i].c_str());
    }
    if (!g_ortModule) {
        err = "找不到 onnxruntime.dll（应放在 common\\lib 或程序目录）";
        return false;
    }
    const FARPROC sym = GetProcAddress(g_ortModule, "OrtGetApiBase");
    if (!sym) {
        err = "onnxruntime.dll 版本不匹配（缺少 OrtGetApiBase）";
        return false;
    }
    const OrtApiBase* apiBase = ((OrtGetApiBaseFn)sym)();
    g_ort = apiBase ? apiBase->GetApi(ORT_API_VERSION) : nullptr;
    if (!g_ort) {
        err = "onnxruntime.dll 版本过低";
        return false;
    }
    return true;
#endif
}

std::string TakeOrtError(OrtStatus* st)
{
    if (!st) return std::string();
    std::string msg = g_ort ? g_ort->GetErrorMessage(st) : "未知错误";
    if (g_ort) g_ort->ReleaseStatus(st);
    return msg;
}

void IgnoreStatus(OrtStatus* st)
{
    if (st && g_ort) g_ort->ReleaseStatus(st);
}

bool ReadFileBytes(const std::string& path, std::vector<char>& out)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size <= 0) return false;
    in.seekg(0, std::ios::beg);
    out.resize((size_t)size);
    in.read(out.data(), size);
    return in.good();
}

// classes.json 只取 "classes": ["A", "B", ...]，不引第三方 JSON 库
bool LoadClassNames(const std::string& path, std::vector<std::string>& names)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t key = s.find("\"classes\"");
    if (key == std::string::npos) return false;
    const size_t open = s.find('[', key);
    if (open == std::string::npos) return false;
    names.clear();
    for (size_t i = open + 1; i < s.size();) {
        while (i < s.size() && s[i] != '"' && s[i] != ']') ++i;
        if (i >= s.size() || s[i] == ']') break;
        ++i; // 跳过开引号
        std::string name;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;
            name += s[i++];
        }
        if (i >= s.size()) return false;
        ++i; // 跳过闭引号
        names.push_back(name);
    }
    return !names.empty();
}

float IoU(const cv::Rect2f& a, const cv::Rect2f& b)
{
    const float inter = (a & b).area();
    if (inter <= 0.0f) return 0.0f;
    const float uni = a.area() + b.area() - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}
} // namespace

// -----------------------------------------------------------------------------
// YoloEngine
// -----------------------------------------------------------------------------
YoloEngine::~YoloEngine()
{
    Close();
}

void YoloEngine::Close()
{
    if (!g_ort) {
        ready_ = false;
        return;
    }
    if (session_) g_ort->ReleaseSession((OrtSession*)session_);
    if (memInfo_) g_ort->ReleaseMemoryInfo((OrtMemoryInfo*)memInfo_);
    if (env_) g_ort->ReleaseEnv((OrtEnv*)env_);
    session_ = memInfo_ = env_ = nullptr;
    ready_ = false;
}

bool YoloEngine::Load(const std::string& modelDir, std::string& err)
{
    Close();
    if (!LoadOrt(err)) return false;

    std::vector<char> model;
    if (!ReadFileBytes(modelDir + "/best_opset17.onnx", model)) {
        err = "模型文件缺失（" + modelDir + " 下需要 best_opset17.onnx）";
        return false;
    }
    if (!LoadClassNames(modelDir + "/classes.json", names_)) {
        err = "类别表缺失或损坏（classes.json）";
        return false;
    }

    OrtStatus* st = g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "aisop-yolo", (OrtEnv**)&env_);
    if (st) {
        err = "初始化推理环境失败：" + TakeOrtError(st);
        return false;
    }

    OrtSessionOptions* so = nullptr;
    IgnoreStatus(g_ort->CreateSessionOptions(&so));
    IgnoreStatus(g_ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    const unsigned int hw = std::thread::hardware_concurrency();
    IgnoreStatus(g_ort->SetIntraOpNumThreads(so, (int)std::min<unsigned int>(hw ? hw : 2, 8)));

    st = g_ort->CreateSessionFromArray((OrtEnv*)env_, model.data(), model.size(), so,
                                       (OrtSession**)&session_);
    if (st) {
        err = "加载检测模型失败：" + TakeOrtError(st);
        g_ort->ReleaseSessionOptions(so);
        Close();
        return false;
    }

    OrtAllocator* alloc = nullptr;
    IgnoreStatus(g_ort->GetAllocatorWithDefaultOptions(&alloc));
    char* name = nullptr;
    IgnoreStatus(g_ort->SessionGetInputName((OrtSession*)session_, 0, alloc, &name));
    inName_ = name ? name : "";
    if (name) alloc->Free(alloc, name);
    name = nullptr;
    IgnoreStatus(g_ort->SessionGetOutputName((OrtSession*)session_, 0, alloc, &name));
    outName_ = name ? name : "";
    if (name) alloc->Free(alloc, name);

    // 输入尺寸以模型为准（导出时可能不是 640）
    OrtTypeInfo* typeInfo = nullptr;
    IgnoreStatus(g_ort->SessionGetInputTypeInfo((OrtSession*)session_, 0, &typeInfo));
    if (typeInfo) {
        const OrtTensorTypeAndShapeInfo* inInfo = nullptr;
        IgnoreStatus(g_ort->CastTypeInfoToTensorInfo(typeInfo, &inInfo));
        if (inInfo) {
            int64_t dims[4] = {0};
            size_t n = 0;
            IgnoreStatus(g_ort->GetDimensionsCount(inInfo, &n));
            if (n == 4) {
                IgnoreStatus(g_ort->GetDimensions(inInfo, dims, 4));
                if (dims[2] > 0 && dims[3] > 0) {
                    inputH_ = (int)dims[2];
                    inputW_ = (int)dims[3];
                }
            }
        }
        g_ort->ReleaseTypeInfo(typeInfo);
    }

    st = g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault,
                                    (OrtMemoryInfo**)&memInfo_);
    g_ort->ReleaseSessionOptions(so);
    if (st) {
        err = "初始化内存信息失败：" + TakeOrtError(st);
        Close();
        return false;
    }

    numClasses_ = (int)names_.size();
    ready_ = true;
    return true;
}

void YoloEngine::Detect(const cv::Mat& bgr, float confThres, std::vector<YoloBox>& out)
{
    out.clear();
    if (!ready_ || bgr.empty()) return;

    // ---- letterbox：等比缩放 + 灰边(114)，与 ultralytics 导出模型的前处理一致 ----
    // 采集帧可能是灰度或带 alpha，先统一成 3 通道
    cv::Mat src;
    if (bgr.channels() == 3) src = bgr;
    else if (bgr.channels() == 4) cv::cvtColor(bgr, src, cv::COLOR_BGRA2BGR);
    else if (bgr.channels() == 1) cv::cvtColor(bgr, src, cv::COLOR_GRAY2BGR);
    else return;

    const int srcW = src.cols;
    const int srcH = src.rows;
    const float r = std::min((float)inputW_ / (float)srcW, (float)inputH_ / (float)srcH);
    const int nw = std::max(1, (int)std::lround(srcW * r));
    const int nh = std::max(1, (int)std::lround(srcH * r));
    const int padX = (inputW_ - nw) / 2;
    const int padY = (inputH_ - nh) / 2;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    cv::Mat canvas(inputH_, inputW_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(padX, padY, nw, nh)));

    cv::Mat rgb;
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
    std::vector<cv::Mat> ch;
    cv::split(rgb, ch);
    std::vector<float> blob((size_t)3 * inputH_ * inputW_, 0.0f);
    for (int c = 0; c < 3; ++c) {
        cv::Mat f;
        ch[c].convertTo(f, CV_32F, 1.0 / 255.0);
        std::memcpy(blob.data() + (size_t)c * inputH_ * inputW_, f.ptr<float>(0),
                    sizeof(float) * (size_t)inputH_ * inputW_);
    }

    // ---- 推理 ----
    const int64_t shape[4] = {1, 3, inputH_, inputW_};
    OrtValue* in = nullptr;
    OrtValue* val = nullptr;
    OrtStatus* st = g_ort->CreateTensorWithDataAsOrtValue(
        (OrtMemoryInfo*)memInfo_, blob.data(), blob.size() * sizeof(float), shape, 4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in);
    if (st) {
        TakeOrtError(st);
        return;
    }
    const char* inNames[1] = {inName_.c_str()};
    const char* outNames[1] = {outName_.c_str()};
    st = g_ort->Run((OrtSession*)session_, nullptr, inNames, (const OrtValue* const*)&in, 1,
                    outNames, 1, &val);
    g_ort->ReleaseValue(in);
    if (st) {
        TakeOrtError(st);
        return;
    }

    // 输出 [1, 4+nc, N]：每列一个候选框，前 4 个是 letterbox 坐标系下的 cx,cy,w,h
    const float* raw = nullptr;
    size_t total = 0;
    OrtTensorTypeAndShapeInfo* info = nullptr;
    IgnoreStatus(g_ort->GetTensorTypeAndShape(val, &info));
    int64_t dims[3] = {0};
    if (info) {
        size_t dn = 0;
        IgnoreStatus(g_ort->GetDimensionsCount(info, &dn));
        if (dn == 3) IgnoreStatus(g_ort->GetDimensions(info, dims, 3));
        IgnoreStatus(g_ort->GetTensorShapeElementCount(info, &total));
        g_ort->ReleaseTensorTypeAndShapeInfo(info);
    }
    IgnoreStatus(g_ort->GetTensorMutableData(val, (void**)&raw));
    if (!raw || dims[1] != 4 + numClasses_ || dims[2] <= 0 ||
        (size_t)(dims[1] * dims[2]) > total) {
        if (val) g_ort->ReleaseValue(val);
        return;
    }
    const int stride = (int)dims[2];

    // ---- 解码 + 按类别 NMS ----
    std::vector<YoloBox> cand;
    for (int i = 0; i < stride; ++i) {
        int best = 0;
        float bestScore = raw[(size_t)4 * stride + i];
        for (int c = 1; c < numClasses_; ++c) {
            const float s = raw[(size_t)(4 + c) * stride + i];
            if (s > bestScore) {
                bestScore = s;
                best = c;
            }
        }
        if (bestScore < confThres) continue;
        const float cx = raw[(size_t)0 * stride + i];
        const float cy = raw[(size_t)1 * stride + i];
        const float bw = raw[(size_t)2 * stride + i];
        const float bh = raw[(size_t)3 * stride + i];
        YoloBox b;
        b.cls = best;
        b.name = names_[(size_t)best];
        b.score = bestScore;
        b.rect = cv::Rect2f((cx - bw * 0.5f - padX) / r, (cy - bh * 0.5f - padY) / r, bw / r, bh / r);
        cand.push_back(b);
    }
    g_ort->ReleaseValue(val);

    std::sort(cand.begin(), cand.end(),
              [](const YoloBox& a, const YoloBox& b) { return a.score > b.score; });
    std::vector<bool> dropped(cand.size(), false);
    for (size_t i = 0; i < cand.size(); ++i) {
        if (dropped[i]) continue;
        out.push_back(cand[i]);
        for (size_t j = i + 1; j < cand.size(); ++j) {
            if (dropped[j] || cand[j].cls != cand[i].cls) continue;
            if (IoU(cand[i].rect, cand[j].rect) > 0.45f) dropped[j] = true;
        }
    }
}
