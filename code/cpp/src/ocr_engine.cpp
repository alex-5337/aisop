// ocr_engine.cpp
// PP-OCRv6（small）文字识别：DB 检测 + CTC 识别，推理走 ONNX Runtime C API。
// 只在 Windows 下可用；dll 与模型缺失时 Load 返回失败，条码识别不受影响。
#include "ocr_engine.h"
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
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <thread>
#include <utility>

// -----------------------------------------------------------------------------
// 小工具
// -----------------------------------------------------------------------------
static std::string LocalTimeString()
{
    const std::time_t t = std::time(nullptr);
    std::tm tmBuf{};
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec);
    return std::string(buf);
}

static bool ReadFileBytes(const std::string& path, std::vector<char>& out)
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

// 字典文件：一行一个字符；识别模型的输出比字典多一类（末尾是空格）
static bool LoadCharset(const std::string& path, std::vector<std::string>& charset)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    charset.clear();
    charset.push_back("blank");
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        charset.push_back(line);
    }
    if (charset.size() < 100) return false;
    charset.push_back(" ");
    return true;
}

// -----------------------------------------------------------------------------
// ONNX Runtime 动态加载（MinGW 无法直接链接 MSVC 的 .lib）
// -----------------------------------------------------------------------------
static const OrtApi* g_ort = nullptr;
#ifdef _WIN32
static HMODULE g_ortModule = nullptr;
#endif

typedef const OrtApiBase*(ORT_API_CALL* OrtGetApiBaseFn)(void);

static bool LoadOrt(const std::string& modelDir, std::string& err)
{
    if (g_ort) return true;
#ifndef _WIN32
    err = "文字识别暂只支持 Windows";
    return false;
#else
    // dll 位置约定：<运行根>\common\lib（仓库布局）；找不到再用 exe 同级（发布包放法）
    wchar_t base[MAX_PATH * 2] = {0};
    MultiByteToWideChar(CP_UTF8, 0, modelDir.c_str(), -1, base, MAX_PATH * 2);

    wchar_t rootW[MAX_PATH * 2] = {0};
    MultiByteToWideChar(CP_UTF8, 0, RuntimeRootDirectory().c_str(), -1, rootW, MAX_PATH * 2);

    wchar_t exeW[MAX_PATH * 2] = {0};
    GetModuleFileNameW(nullptr, exeW, MAX_PATH * 2);
    std::wstring exeDir(exeW);
    const size_t slash = exeDir.find_last_of(L"\\/");
    if (slash != std::wstring::npos) exeDir.resize(slash);

    const std::wstring dirs[3] = {std::wstring(base) + L"\\onnxruntime.dll",
                                  std::wstring(rootW) + L"\\common\\lib\\onnxruntime.dll",
                                  exeDir + L"\\onnxruntime.dll"};
    for (int i = 0; i < 3 && !g_ortModule; ++i) {
        g_ortModule = LoadLibraryW(dirs[i].c_str());
    }
    if (!g_ortModule) {
        err = "找不到 onnxruntime.dll（应放在程序目录）";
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

// 把 OrtStatus 转成可读错误并释放
static std::string TakeOrtError(OrtStatus* st)
{
    if (!st) return std::string();
    std::string msg = g_ort ? g_ort->GetErrorMessage(st) : "未知错误";
    if (g_ort) g_ort->ReleaseStatus(st);
    return msg;
}

// 不关心成败的调用：只释放状态对象，避免泄漏
static void IgnoreStatus(OrtStatus* st)
{
    if (st && g_ort) g_ort->ReleaseStatus(st);
}

// -----------------------------------------------------------------------------
// 检测后处理（DB）
// -----------------------------------------------------------------------------
static void OrderBox(std::vector<cv::Point2f>& pts)
{
    // 排成 左上 / 右上 / 右下 / 左下，保证透视裁剪方向正确
    std::sort(pts.begin(), pts.end(),
              [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });
    int i1, i4, i2, i3;
    if (pts[1].y > pts[0].y) {
        i1 = 0;
        i4 = 1;
    } else {
        i1 = 1;
        i4 = 0;
    }
    if (pts[3].y > pts[2].y) {
        i2 = 2;
        i3 = 3;
    } else {
        i2 = 3;
        i3 = 2;
    }
    const std::vector<cv::Point2f> ordered = {pts[i1], pts[i2], pts[i3], pts[i4]};
    pts = ordered;
}

static float BoxScoreFast(const cv::Mat& prob, const std::vector<cv::Point2f>& box)
{
    const int w = prob.cols;
    const int h = prob.rows;
    float minX = box[0].x, maxX = box[0].x, minY = box[0].y, maxY = box[0].y;
    for (size_t i = 1; i < box.size(); ++i) {
        minX = std::min(minX, box[i].x);
        maxX = std::max(maxX, box[i].x);
        minY = std::min(minY, box[i].y);
        maxY = std::max(maxY, box[i].y);
    }
    const int xmin = std::max(0, std::min(w - 1, (int)std::floor(minX)));
    const int xmax = std::max(0, std::min(w - 1, (int)std::ceil(maxX)));
    const int ymin = std::max(0, std::min(h - 1, (int)std::floor(minY)));
    const int ymax = std::max(0, std::min(h - 1, (int)std::ceil(maxY)));
    if (xmax <= xmin || ymax <= ymin) return 0.0f;

    cv::Mat mask = cv::Mat::zeros(ymax - ymin + 1, xmax - xmin + 1, CV_8U);
    std::vector<cv::Point> poly;
    poly.reserve(box.size());
    for (size_t i = 0; i < box.size(); ++i) {
        poly.push_back(cv::Point((int)std::lround(box[i].x) - xmin,
                                 (int)std::lround(box[i].y) - ymin));
    }
    cv::fillPoly(mask, std::vector<std::vector<cv::Point> >(1, poly), cv::Scalar(1));
    return (float)cv::mean(prob(cv::Rect(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1)), mask)[0];
}

static cv::RotatedRect UnclipBox(const std::vector<cv::Point2f>& box, float ratio)
{
    const double area = std::abs(cv::contourArea(box));
    const double length = cv::arcLength(box, true);
    const double distance = area * ratio / std::max(length, 1e-6);
    cv::RotatedRect rr = cv::minAreaRect(box);
    rr.size.width = (float)(rr.size.width + 2.0 * distance);
    rr.size.height = (float)(rr.size.height + 2.0 * distance);
    return rr;
}

// 概率图 -> 原图坐标系下的文本框
static void DetBoxes(const cv::Mat& prob, const cv::Size& srcSize, float thresh,
                     float boxThresh, std::vector<std::vector<cv::Point2f> >& boxes)
{
    cv::Mat bitmap;
    cv::compare(prob, thresh, bitmap, cv::CMP_GT);
    std::vector<std::vector<cv::Point> > contours;
    cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    const float sx = (float)srcSize.width / (float)std::max(1, prob.cols);
    const float sy = (float)srcSize.height / (float)std::max(1, prob.rows);
    const size_t maxCandidates = std::min<size_t>(contours.size(), 3000);
    for (size_t i = 0; i < maxCandidates; ++i) {
        if (contours[i].size() < 4) continue;
        cv::RotatedRect rr = cv::minAreaRect(contours[i]);
        if (std::min(rr.size.width, rr.size.height) < 3.0f) continue;

        std::vector<cv::Point2f> pts(4);
        rr.points(pts.data());
        if (BoxScoreFast(prob, pts) < boxThresh) continue;

        const cv::RotatedRect big = UnclipBox(pts, 1.4f);
        if (std::min(big.size.width, big.size.height) < 5.0f) continue;

        std::vector<cv::Point2f> out(4);
        big.points(out.data());
        for (size_t k = 0; k < out.size(); ++k) {
            out[k].x = std::min(std::max(out[k].x * sx, 0.0f), (float)(srcSize.width - 1));
            out[k].y = std::min(std::max(out[k].y * sy, 0.0f), (float)(srcSize.height - 1));
        }
        OrderBox(out);
        boxes.push_back(out);
    }
    std::sort(boxes.begin(), boxes.end(),
              [](const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b) {
                  const float ay = std::min(std::min(a[0].y, a[1].y), std::min(a[2].y, a[3].y));
                  const float by = std::min(std::min(b[0].y, b[1].y), std::min(b[2].y, b[3].y));
                  if (std::fabs(ay - by) > 10.0f) return ay < by;
                  const float ax = std::min(std::min(a[0].x, a[1].x), std::min(a[2].x, a[3].x));
                  const float bx = std::min(std::min(b[0].x, b[1].x), std::min(b[2].x, b[3].x));
                  return ax < bx;
              });
}

// 按四点透视裁剪；竖排文字转成横排
static cv::Mat CropTextLine(const cv::Mat& img, const std::vector<cv::Point2f>& box)
{
    const float wTop = cv::norm(box[0] - box[1]);
    const float wBottom = cv::norm(box[2] - box[3]);
    const float hLeft = cv::norm(box[0] - box[3]);
    const float hRight = cv::norm(box[1] - box[2]);
    const int w = (int)std::lround(std::max(wTop, wBottom));
    const int h = (int)std::lround(std::max(hLeft, hRight));
    if (w < 2 || h < 2 || w > 8192 || h > 8192) return cv::Mat();

    const std::vector<cv::Point2f> dst = {cv::Point2f(0, 0), cv::Point2f((float)w, 0),
                                          cv::Point2f((float)w, (float)h),
                                          cv::Point2f(0, (float)h)};
    const cv::Mat m = cv::getPerspectiveTransform(box, dst);
    cv::Mat crop;
    cv::warpPerspective(img, crop, m, cv::Size(w, h), cv::INTER_CUBIC, cv::BORDER_REPLICATE);
    if (h >= w * 1.5f) cv::rotate(crop, crop, cv::ROTATE_90_CLOCKWISE);
    return crop;
}

// 识别输入：高 48，宽按比例（至少 320），归一化到 -1..1，右侧补 0
static void RecInput(const cv::Mat& crop, std::vector<float>& blob, int& width)
{
    const int H = 48;
    int resizedW = (int)std::ceil((double)H * (double)crop.cols / (double)crop.rows);
    resizedW = std::min(std::max(resizedW, 1), 4096);
    width = std::max(320, resizedW);

    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(resizedW, H));
    cv::Mat f;
    resized.convertTo(f, CV_32F, 1.0 / 255.0);
    std::vector<cv::Mat> ch(3);
    cv::split(f, ch);
    for (int c = 0; c < 3; ++c) ch[c] = (ch[c] - 0.5f) * 2.0f;

    blob.assign((size_t)(3 * H * width), 0.0f);
    for (int c = 0; c < 3; ++c) {
        float* plane = blob.data() + (size_t)c * H * width;
        for (int y = 0; y < H; ++y) {
            std::memcpy(plane + (size_t)y * width, ch[c].ptr<float>(y),
                        sizeof(float) * (size_t)resizedW);
        }
    }
}

// -----------------------------------------------------------------------------
// OcrEngine
// -----------------------------------------------------------------------------
OcrEngine::~OcrEngine()
{
    Close();
}

void OcrEngine::Close()
{
    if (!g_ort) {
        ready_ = false;
        return;
    }
    if (det_) g_ort->ReleaseSession((OrtSession*)det_);
    if (rec_) g_ort->ReleaseSession((OrtSession*)rec_);
    if (memInfo_) g_ort->ReleaseMemoryInfo((OrtMemoryInfo*)memInfo_);
    if (env_) g_ort->ReleaseEnv((OrtEnv*)env_);
    det_ = rec_ = memInfo_ = env_ = nullptr;
    ready_ = false;
}

bool OcrEngine::Load(const std::string& modelDir, std::string& err)
{
    Close();
    if (!LoadOrt(modelDir, err)) return false;

    const std::string dir = modelDir;
    const std::string detPath = dir + "/PP-OCRv6_det_small.onnx";
    const std::string recPath = dir + "/PP-OCRv6_rec_small.onnx";
    const std::string keysPath = dir + "/ppocrv6_keys.txt";
    std::vector<char> detModel, recModel;
    if (!ReadFileBytes(detPath, detModel) || !ReadFileBytes(recPath, recModel)) {
        err = "模型文件缺失（" + dir + " 下需要 det/rec 两个 onnx）";
        return false;
    }
    if (!LoadCharset(keysPath, charset_)) {
        err = "字典文件缺失或损坏（ppocrv6_keys.txt）";
        return false;
    }

    OrtStatus* st = g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "aisop-ocr", (OrtEnv**)&env_);
    if (st) {
        err = "初始化推理环境失败：" + TakeOrtError(st);
        return false;
    }

    OrtSessionOptions* so = nullptr;
    IgnoreStatus(g_ort->CreateSessionOptions(&so));
    IgnoreStatus(g_ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    const unsigned int hw = std::thread::hardware_concurrency();
    IgnoreStatus(g_ort->SetIntraOpNumThreads(so, (int)std::min<unsigned int>(hw ? hw : 2, 8)));

    OrtAllocator* alloc = nullptr;
    IgnoreStatus(g_ort->GetAllocatorWithDefaultOptions(&alloc));
    bool ok = true;
    st = g_ort->CreateSessionFromArray((OrtEnv*)env_, detModel.data(), detModel.size(), so,
                                      (OrtSession**)&det_);
    if (st) {
        err = "加载检测模型失败：" + TakeOrtError(st);
        ok = false;
    }
    if (ok) {
        st = g_ort->CreateSessionFromArray((OrtEnv*)env_, recModel.data(), recModel.size(), so,
                                          (OrtSession**)&rec_);
        if (st) {
            err = "加载识别模型失败：" + TakeOrtError(st);
            ok = false;
        }
    }
    if (ok) {
        char* name = nullptr;
        IgnoreStatus(g_ort->SessionGetInputName((OrtSession*)det_, 0, alloc, &name));
        detIn_ = name ? name : "";
        if (name) alloc->Free(alloc, name);
        name = nullptr;
        IgnoreStatus(g_ort->SessionGetOutputName((OrtSession*)det_, 0, alloc, &name));
        detOut_ = name ? name : "";
        if (name) alloc->Free(alloc, name);
        name = nullptr;
        IgnoreStatus(g_ort->SessionGetInputName((OrtSession*)rec_, 0, alloc, &name));
        recIn_ = name ? name : "";
        if (name) alloc->Free(alloc, name);
        name = nullptr;
        IgnoreStatus(g_ort->SessionGetOutputName((OrtSession*)rec_, 0, alloc, &name));
        recOut_ = name ? name : "";
        if (name) alloc->Free(alloc, name);

        st = g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault,
                                        (OrtMemoryInfo**)&memInfo_);
        if (st) {
            err = "初始化内存信息失败：" + TakeOrtError(st);
            ok = false;
        }
    }
    g_ort->ReleaseSessionOptions(so);
    if (!ok) {
        Close();
        return false;
    }
    ready_ = true;
    return true;
}

// 判断一行是不是噪声：以"同一个单字符"反复出现为主（如 "P P P P"）基本是误识别；
// 数字串即使被拆成单字符（"2 2 5 1"），只要字符不同就保留
static bool LooksLikeNoise(const std::string& text)
{
    size_t i = 0;
    size_t tokens = 0;
    size_t singles = 0;
    std::string singleChar;
    bool mixedSingles = false;
    while (i < text.size()) {
        while (i < text.size() && text[i] == ' ') ++i;
        const size_t begin = i;
        while (i < text.size() && text[i] != ' ') ++i;
        if (i > begin) {
            ++tokens;
            if (i - begin == 1) {
                ++singles;
                if (singleChar.empty()) {
                    singleChar = text.substr(begin, 1);
                } else if (text.compare(begin, 1, singleChar) != 0) {
                    mixedSingles = true;
                }
            }
        }
    }
    return tokens >= 4 && singles * 2 >= tokens && !mixedSingles;
}

void OcrEngine::Recognize(const cv::Mat& bgr, std::vector<OcrLine>& out)
{
    out.clear();
    if (!ready_ || !g_ort || bgr.empty()) return;

    // ---- 1. 检测：短边不足 736 时放大，尺寸对齐到 32 的倍数 ----
    const int srcW = bgr.cols;
    const int srcH = bgr.rows;
    double ratio = 1.0;
    if (std::min(srcW, srcH) < 736) ratio = 736.0 / std::min(srcW, srcH);
    // 长边超过 3840 时降采样检测（分辨率主要由"采样压缩比"控制，这里只做安全上限）
    if (std::max(srcW, srcH) * ratio > 3840.0) ratio = 3840.0 / std::max(srcW, srcH);
    const int rh = std::max(32, (int)std::lround(srcH * ratio / 32.0) * 32);
    const int rw = std::max(32, (int)std::lround(srcW * ratio / 32.0) * 32);

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(rw, rh));
    cv::Mat f;
    resized.convertTo(f, CV_32F, 1.0 / 255.0);
    std::vector<cv::Mat> ch(3);
    cv::split(f, ch);
    static const float kMean[3] = {0.485f, 0.456f, 0.406f};
    static const float kStd[3] = {0.229f, 0.224f, 0.225f};
    for (int c = 0; c < 3; ++c) ch[c] = (ch[c] - kMean[c]) * (1.0f / kStd[c]);

    std::vector<float> detBlob((size_t)(3 * rh * rw));
    for (int c = 0; c < 3; ++c) {
        float* plane = detBlob.data() + (size_t)c * rh * rw;
        for (int y = 0; y < rh; ++y) {
            std::memcpy(plane + (size_t)y * rw, ch[c].ptr<float>(y), sizeof(float) * (size_t)rw);
        }
    }

    const int64_t detShape[4] = {1, 3, rh, rw};
    OrtValue* detIn = nullptr;
    OrtValue* detOut = nullptr;
    OrtStatus* st =
        g_ort->CreateTensorWithDataAsOrtValue((OrtMemoryInfo*)memInfo_, detBlob.data(),
                                              detBlob.size() * sizeof(float), detShape, 4,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &detIn);
    if (st) {
        TakeOrtError(st);
        return;
    }
    const char* detInNames[1] = {detIn_.c_str()};
    const char* detOutNames[1] = {detOut_.c_str()};
    st = g_ort->Run((OrtSession*)det_, nullptr, detInNames, (const OrtValue* const*)&detIn, 1,
                    detOutNames, 1, &detOut);
    g_ort->ReleaseValue(detIn);
    if (st) {
        TakeOrtError(st);
        return;
    }

    cv::Mat probMap;
    {
        OrtTensorTypeAndShapeInfo* info = nullptr;
        OrtStatus* shapeStatus = g_ort->GetTensorTypeAndShape(detOut, &info);
        IgnoreStatus(shapeStatus);
        if (info) {
            size_t dimCount = 0;
            IgnoreStatus(g_ort->GetDimensionsCount(info, &dimCount));
            int64_t dims[8] = {0};
            if (dimCount > 8) dimCount = 8;
            IgnoreStatus(g_ort->GetDimensions(info, dims, dimCount));
            void* raw = nullptr;
            IgnoreStatus(g_ort->GetTensorMutableData(detOut, &raw));
            size_t n = 0;
            IgnoreStatus(g_ort->GetTensorShapeElementCount(info, &n));
            const int64_t ph = dimCount >= 2 ? dims[dimCount - 2] : 0;
            const int64_t pw = dimCount >= 1 ? dims[dimCount - 1] : 0;
            if (raw && ph > 0 && pw > 0 && (size_t)(ph * pw) <= n) {
                probMap = cv::Mat((int)ph, (int)pw, CV_32F, raw).clone();
            }
            g_ort->ReleaseTensorTypeAndShapeInfo(info);
        }
    }
    g_ort->ReleaseValue(detOut);
    if (probMap.empty()) return;

    std::vector<std::vector<cv::Point2f> > boxes;
    DetBoxes(probMap, cv::Size(srcW, srcH), 0.15f, 0.35f, boxes);
    if (boxes.size() > 64) boxes.resize(64);

    // ---- 2. 逐行识别（CTC 贪心解码） ----
    for (size_t i = 0; i < boxes.size(); ++i) {
        cv::Mat crop = CropTextLine(bgr, boxes[i]);
        if (crop.empty()) continue;

        std::vector<float> recBlob;
        int recW = 0;
        RecInput(crop, recBlob, recW);
        const int64_t recShape[4] = {1, 3, 48, recW};
        OrtValue* recIn = nullptr;
        OrtValue* recOut = nullptr;
        st = g_ort->CreateTensorWithDataAsOrtValue((OrtMemoryInfo*)memInfo_, recBlob.data(),
                                                   recBlob.size() * sizeof(float), recShape, 4,
                                                   ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &recIn);
        if (st) {
            TakeOrtError(st);
            continue;
        }
        const char* recInNames[1] = {recIn_.c_str()};
        const char* recOutNames[1] = {recOut_.c_str()};
        st = g_ort->Run((OrtSession*)rec_, nullptr, recInNames, (const OrtValue* const*)&recIn, 1,
                        recOutNames, 1, &recOut);
        g_ort->ReleaseValue(recIn);
        if (st) {
            TakeOrtError(st);
            continue;
        }

        OrtTensorTypeAndShapeInfo* info = nullptr;
        IgnoreStatus(g_ort->GetTensorTypeAndShape(recOut, &info));
        if (info) {
            size_t dimCount = 0;
            IgnoreStatus(g_ort->GetDimensionsCount(info, &dimCount));
            int64_t dims[8] = {0};
            if (dimCount > 8) dimCount = 8;
            IgnoreStatus(g_ort->GetDimensions(info, dims, dimCount));
            void* raw = nullptr;
            IgnoreStatus(g_ort->GetTensorMutableData(recOut, &raw));
            if (dimCount == 3 && dims[2] > 0 && raw) {
                const int steps = (int)dims[1];
                const int classes = (int)dims[2];
                const float* data = (const float*)raw;
                std::string text;
                double sum = 0.0;
                int count = 0;
                int prev = -1;
                for (int t = 0; t < steps; ++t) {
                    const float* row = data + (size_t)t * classes;
                    int best = 0;
                    float bestScore = row[0];
                    for (int c = 1; c < classes; ++c) {
                        if (row[c] > bestScore) {
                            bestScore = row[c];
                            best = c;
                        }
                    }
                    if (best != 0 && best != prev && best < (int)charset_.size()) {
                        text += charset_[(size_t)best];
                        sum += bestScore;
                        ++count;
                    }
                    prev = best;
                }
                if (!text.empty() && count > 0) {
                    const float score = (float)(sum / count);
                    // 只返回高置信度结果：置信度低或明显是噪声的行直接丢弃（小字、虚焦常见）
                    if (score < 0.90f || LooksLikeNoise(text)) continue;
                    OcrLine line;
                    line.text = text;
                    line.score = score;
                    line.pts = boxes[i];
                    out.push_back(std::move(line));
                }
            }
            g_ort->ReleaseTensorTypeAndShapeInfo(info);
        }
        g_ort->ReleaseValue(recOut);
    }
}

// -----------------------------------------------------------------------------
// OcrRunner：单帧后台识别
// -----------------------------------------------------------------------------
struct OcrRunner::Impl
{
    std::thread thread;
    mutable std::mutex mtx;
    std::condition_variable cv;
    bool started = false;
    bool quit = false;
    bool ready = false;
    bool busy = false;
    std::string status = "未启动";
    std::string modelDir;
    float roiW = 1.0f;
    float roiH = 1.0f;
    float scale = 1.0f;
    cv::Mat pending;
    bool hasPending = false;
    OcrResult done;
    bool hasDone = false;
    OcrEngine engine;

    void Loop()
    {
        {
            std::string err;
            const bool ok = engine.Load(modelDir, err);
            std::lock_guard<std::mutex> lk(mtx);
            ready = ok;
            status = ok ? "就绪（PP-OCRv6 small）" : ("不可用：" + err);
            if (ok) busy = false;
        }
        for (;;) {
            cv::Mat frame;
            float ratioW = 1.0f;
            float ratioH = 1.0f;
            float ratioScale = 1.0f;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [this] { return quit || hasPending; });
                if (quit) return;
                frame = pending;
                pending.release();
                hasPending = false;
                busy = true;
                ratioW = roiW;
                ratioH = roiH;
                ratioScale = scale;
            }

            OcrResult res;
            res.frame = frame; // 截图用整帧
            res.time = LocalTimeString();

            // 只识别待检区：中心裁剪，识别框最后平移回整帧坐标
            cv::Mat view = frame;
            int offX = 0;
            int offY = 0;
            float sampleScale = 1.0f;
            if (ratioW < 0.999f || ratioH < 0.999f) {
                const int rw = std::max(1, (int)std::lround(frame.cols * ratioW));
                const int rh = std::max(1, (int)std::lround(frame.rows * ratioH));
                offX = (frame.cols - rw) / 2;
                offY = (frame.rows - rh) / 2;
                view = frame(cv::Rect(offX, offY, rw, rh));
            }
            // 采样压缩比：先缩再识别，识别框坐标最后乘回去
            cv::Mat scaled;
            if (ratioScale < 0.999f) {
                cv::resize(view, scaled, cv::Size(), ratioScale, ratioScale, cv::INTER_AREA);
                view = scaled;
                sampleScale = ratioScale;
            }
            engine.Recognize(view, res.lines);
            if (sampleScale != 1.0f || offX != 0 || offY != 0) {
                for (size_t i = 0; i < res.lines.size(); ++i) {
                    for (size_t k = 0; k < res.lines[i].pts.size(); ++k) {
                        res.lines[i].pts[k].x = res.lines[i].pts[k].x / sampleScale + (float)offX;
                        res.lines[i].pts[k].y = res.lines[i].pts[k].y / sampleScale + (float)offY;
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(mtx);
                if (quit) return;
                done = std::move(res);
                hasDone = true;
                busy = false;
            }
        }
    }
};

OcrRunner::OcrRunner() : impl_(new Impl()) {}

OcrRunner::~OcrRunner()
{
    Stop();
    delete impl_;
    impl_ = nullptr;
}

void OcrRunner::SetRoi(float wRatio, float hRatio)
{
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->roiW = std::max(0.2f, std::min(1.0f, wRatio));
    impl_->roiH = std::max(0.2f, std::min(1.0f, hRatio));
}

void OcrRunner::SetScale(float scaleRatio)
{
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->scale = std::max(0.25f, std::min(1.0f, scaleRatio));
}

void OcrRunner::Start(const std::string& modelDir)
{
    std::lock_guard<std::mutex> lk(impl_->mtx);
    if (impl_->started) return;
    impl_->started = true;
    impl_->ready = false;
    impl_->busy = true;
    impl_->status = "加载中…";
    impl_->modelDir = modelDir;
    impl_->thread = std::thread(&OcrRunner::Impl::Loop, impl_);
}

void OcrRunner::Stop()
{
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mtx);
        if (!impl_->started) return;
        impl_->quit = true;
    }
    impl_->cv.notify_all();
    if (impl_->thread.joinable()) impl_->thread.join();
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->started = false;
    impl_->ready = false;
    impl_->busy = false;
    impl_->hasPending = false;
    impl_->hasDone = false;
    impl_->status = "已停止";
}

bool OcrRunner::Started() const
{
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->started;
}

bool OcrRunner::Ready() const
{
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->ready;
}

bool OcrRunner::Busy() const
{
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->busy;
}

std::string OcrRunner::Status() const
{
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->status;
}

bool OcrRunner::Submit(const cv::Mat& bgr)
{
    if (bgr.empty()) return false;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    if (!impl_->started || impl_->quit || !impl_->ready) return false;
    if (impl_->busy || impl_->hasPending || impl_->hasDone) return false;
    impl_->pending = bgr.clone();
    impl_->hasPending = true;
    impl_->cv.notify_one();
    return true;
}

bool OcrRunner::Take(OcrResult& out)
{
    std::lock_guard<std::mutex> lk(impl_->mtx);
    if (!impl_->hasDone) return false;
    out = std::move(impl_->done);
    impl_->done = OcrResult();
    impl_->hasDone = false;
    return true;
}
