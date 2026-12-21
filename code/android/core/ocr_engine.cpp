// ocr_engine.cpp
// PP-OCRv6（small）文字识别：DB 检测 + CTC 识别，推理走 ONNX Runtime C API。
// 只在 Windows 下可用；dll 与模型缺失时 Load 返回失败，条码识别不受影响。
#include "ocr_engine.h"

// windows.h 必须先于 onnxruntime_c_api.h（后者用到 _stdcall 等 Win32 宏）
#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

#if defined(__ANDROID__)
#  include <dlfcn.h>
#  include <android/log.h>
#  define OCR_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "AISOP", __VA_ARGS__)
#else
#  define OCR_LOGI(...) ((void)0)
#endif

// MinGW 的 windows.h 不一定定义 _stdcall，而 onnxruntime 头文件直接用它
#if defined(_WIN32) && !defined(_stdcall)
#  define _stdcall __stdcall
#endif

#include <onnxruntime_c_api.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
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
#elif defined(__ANDROID__)
static void* g_ortModule = nullptr;
#endif

typedef const OrtApiBase*(ORT_API_CALL* OrtGetApiBaseFn)(void);

static bool LoadOrt(const std::string& modelDir, std::string& err)
{
    if (g_ort) return true;
#if defined(__ANDROID__)
    (void)modelDir; // Android 下 .so 由 APK 打包，直接按库名加载
    g_ortModule = dlopen("libonnxruntime.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_ortModule) {
        const char* reason = dlerror();
        err = "找不到 libonnxruntime.so";
        if (reason && *reason) err += std::string("（") + reason + "）";
        return false;
    }
    void* sym = dlsym(g_ortModule, "OrtGetApiBase");
    if (!sym) {
        err = "libonnxruntime.so 版本不匹配（缺少 OrtGetApiBase）";
        return false;
    }
    const OrtApiBase* apiBase = ((OrtGetApiBaseFn)sym)();
    g_ort = apiBase ? apiBase->GetApi(ORT_API_VERSION) : nullptr;
    if (!g_ort) {
        err = "libonnxruntime.so 版本过低";
        return false;
    }
    return true;
#elif !defined(_WIN32)
    (void)modelDir;
    err = "文字识别暂只支持 Windows / Android";
    return false;
#else
    // dll 优先找模型目录，其次找模型目录的上一级（exe 所在目录）
    wchar_t base[MAX_PATH * 2] = {0};
    MultiByteToWideChar(CP_UTF8, 0, modelDir.c_str(), -1, base, MAX_PATH * 2);
    const std::wstring dirs[2] = {std::wstring(base) + L"\\onnxruntime.dll",
                                 std::wstring(base) + L"\\..\\onnxruntime.dll"};
    for (int i = 0; i < 2 && !g_ortModule; ++i) {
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
        err = "文字识别字典文件缺失或损坏";
        return false;
    }

    OrtStatus* st = g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "aisop-ocr", (OrtEnv**)&env_);
    if (st) {
        err = "初始化推理环境失败：" + TakeOrtError(st);
        return false;
    }

    const unsigned int hw = std::thread::hardware_concurrency();
    const int threads = (int)std::min<unsigned int>(hw ? hw : 2, 8);
    // CPU 会话：动态 shape 直接用 CPU EP。
    // 实测 ORT 的 NNAPI 在 MTK 机型上检测单遍 2.8~4s（CPU 仅 0.4s）且 rec 输出错乱，
    // 静态 shape 的 XNNPACK 也比 CPU 慢，因此统一走 CPU EP
    OrtSessionOptions* so = nullptr;
    IgnoreStatus(g_ort->CreateSessionOptions(&so));
    IgnoreStatus(g_ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    IgnoreStatus(g_ort->SetIntraOpNumThreads(so, threads));

    OrtAllocator* alloc = nullptr;
    IgnoreStatus(g_ort->GetAllocatorWithDefaultOptions(&alloc));
    bool ok = true;
    st = g_ort->CreateSessionFromArray((OrtEnv*)env_, detModel.data(), detModel.size(), so,
                                       (OrtSession**)&det_);
    if (st) {
        err = "加载检测模型失败：" + TakeOrtError(st);
        ok = false;
    } else {
        st = g_ort->CreateSessionFromArray((OrtEnv*)env_, recModel.data(), recModel.size(), so,
                                           (OrtSession**)&rec_);
        if (st) {
            err = "加载识别模型失败：" + TakeOrtError(st);
            ok = false;
        }
    }
    g_ort->ReleaseSessionOptions(so);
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
    if (!ok) {
        Close();
        return false;
    }
OCR_LOGI("ocr ready ep=cpu threads=%d", threads);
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

    const auto tStart = std::chrono::steady_clock::now();
    auto msSince = [](const std::chrono::steady_clock::time_point& t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t)
            .count();
    };

    // ---- 1. 检测：CLAHE 增强 + 全幅/中心两遍，保证 1mm 小字不漏检 ----
    const int srcW = bgr.cols;
    const int srcH = bgr.rows;

    // 低对比度目标（金属刻字、反光表面）：检测前做 CLAHE 局部对比增强，
    // 识别裁剪仍取原始彩色图，避免增强影响字符笔画
    cv::Mat detSrc;
    {
        cv::Mat gray;
        if (bgr.channels() == 3) cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        else gray = bgr;
        cv::Mat eq;
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        clahe->apply(gray, eq);
        cv::cvtColor(eq, detSrc, cv::COLOR_GRAY2BGR);
    }

    std::vector<std::vector<cv::Point2f> > boxes;

    // 检测输入缩放：短边不足 736 时放大，长边超过 3840 时降采样；
    // 与旧版保持一致，不做低分辨率快检，识别精度优先
    auto detRatio = [](int w, int h) {
        double ratio = 1.0;
        if (std::min(w, h) < 736) ratio = 736.0 / std::min(w, h);
        if (std::max(w, h) * ratio > 3840.0) ratio = 3840.0 / std::max(w, h);
        // 整幅大图限制检测输入总像素约 5MP：4000×3000 整幅由 3840×2880(11MP)
        // 降到约 2580×1935，检测耗时减半；细长识别区本身约 2MP，不受影响
        const double pixels = (double)w * ratio * (double)h * ratio;
        const double kMaxDetPixels = 5.0e6;
        if (pixels > kMaxDetPixels) ratio *= std::sqrt(kMaxDetPixels / pixels);
        return ratio;
    };

    // 对一块图做一次检测，识别框坐标映射回整幅原图
    auto detectRegion = [&](const cv::Mat& region, int offX, int offY) {
        const int w = region.cols;
        const int h = region.rows;
        if (w < 32 || h < 32) return;
        const double ratio = detRatio(w, h);
        const int rh = std::max(32, (int)std::lround(h * ratio / 32.0) * 32);
        const int rw = std::max(32, (int)std::lround(w * ratio / 32.0) * 32);
        const auto tP0 = std::chrono::steady_clock::now();

        cv::Mat resized;
        cv::resize(region, resized, cv::Size(rw, rh));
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
                std::memcpy(plane + (size_t)y * rw, ch[c].ptr<float>(y),
                            sizeof(float) * (size_t)rw);
            }
        }

        const auto tP1 = std::chrono::steady_clock::now();
        const int64_t detShape[4] = {1, 3, rh, rw};
        auto runDet = [&](OrtSession* sess, OrtValue*& outVal) -> OrtStatus* {
            OrtValue* inVal = nullptr;
            OrtStatus* rst = g_ort->CreateTensorWithDataAsOrtValue(
                (OrtMemoryInfo*)memInfo_, detBlob.data(), detBlob.size() * sizeof(float), detShape,
                4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVal);
            if (rst) return rst;
            const char* inNames[1] = {detIn_.c_str()};
            const char* outNames[1] = {detOut_.c_str()};
            rst = g_ort->Run((OrtSession*)sess, nullptr, inNames, (const OrtValue* const*)&inVal,
                             1, outNames, 1, &outVal);
            g_ort->ReleaseValue(inVal);
            return rst;
        };
        OrtValue* detOut = nullptr;
        OrtStatus* st = runDet((OrtSession*)det_, detOut);
        if (st) {
            const std::string emsg = TakeOrtError(st);
            OCR_LOGI("ocr det run err: %s", emsg.c_str());
            return;
        }
        const auto tP2 = std::chrono::steady_clock::now();

        cv::Mat probMap;
        {
            OrtTensorTypeAndShapeInfo* info = nullptr;
            IgnoreStatus(g_ort->GetTensorTypeAndShape(detOut, &info));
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

        std::vector<std::vector<cv::Point2f> > local;
        DetBoxes(probMap, cv::Size(w, h), 0.12f, 0.22f, local);
        for (size_t i = 0; i < local.size(); ++i) {
            for (size_t k = 0; k < local[i].size(); ++k) {
                local[i][k].x += (float)offX;
                local[i][k].y += (float)offY;
            }
            boxes.push_back(local[i]);
        }
        const auto tP3 = std::chrono::steady_clock::now();
        auto dur = [](const std::chrono::steady_clock::time_point& a,
                      const std::chrono::steady_clock::time_point& b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        OCR_LOGI("ocr det pass %dx%d->%dx%d prep=%.0fms run=%.0fms post=%.0fms boxes=%u",
                 w, h, rw, rh, dur(tP0, tP1), dur(tP1, tP2), dur(tP2, tP3),
                 (unsigned)local.size());
    };

    auto mergeBoxes = [&]() {
        // 多遍检测的重叠/包含框去重（保留信息更全的大框）
        std::vector<std::vector<cv::Point2f> > merged;
        for (size_t i = 0; i < boxes.size(); ++i) {
            const cv::Rect br = cv::boundingRect(boxes[i]);
            bool dup = false;
            for (size_t k = 0; k < merged.size(); ++k) {
                const cv::Rect mr = cv::boundingRect(merged[k]);
                const int inter = (br & mr).area();
                const int uni = br.area() + mr.area() - inter;
                const int minArea = std::min(br.area(), mr.area());
                const double iou = uni > 0 ? (double)inter / (double)uni : 0.0;
                const double cover = minArea > 0 ? (double)inter / (double)minArea : 0.0;
                if (iou > 0.35 || cover > 0.6) {
                    if (br.area() > mr.area()) merged[k] = boxes[i];
                    dup = true;
                    break;
                }
            }
            if (!dup) merged.push_back(boxes[i]);
        }
        boxes.swap(merged);
        if (boxes.size() > 64) boxes.resize(64);
    };

    const auto tDet = std::chrono::steady_clock::now();
    detectRegion(detSrc, 0, 0);
    // 中心区域再放大检测一遍：1mm 小字在整幅图里占比太小，检测概率图容易漏；
    // 放大后的候选框映射回整图坐标，识别仍从原始整图裁剪。
    // 只有中心区域相对整幅确实放大（长条识别区约 1.5×）才值得跑：
    // 4000×3000 整幅时中心遍仅 1.04×，与整幅遍几乎重复，跳过
    {
        const int cw = (int)std::lround(srcW * 0.66);
        const int ch = (int)std::lround(srcH * 0.66);
        if (cw > 0 && ch > 0 && cw < srcW && ch < srcH) {
            const double zoom = detRatio(cw, ch) / detRatio(srcW, srcH);
            if (zoom >= 1.15) {
                const int cx = (srcW - cw) / 2;
                const int cy = (srcH - ch) / 2;
                detectRegion(detSrc(cv::Rect(cx, cy, cw, ch)), cx, cy);
            }
        }
    }
    mergeBoxes();
    OCR_LOGI("ocr det %dx%d boxes=%u", srcW, srcH, (unsigned)boxes.size());
    double detMs = msSince(tDet);
    double recMs = 0.0;

    // ---- 2. 逐行识别（CTC 贪心解码） ----
    // 方向无关：同一行按原方向与 180° 各识别一次，取置信度更高的结果
    // （CropTextLine 会把竖排裁剪自动转正，但文字朝上/朝下两种方向都可能出现）
    auto recognizeBest = [&](const cv::Mat& crop, std::string& text, float& score) -> bool {
        if (!RecognizeText(crop, text, score)) return false;
        cv::Mat flipped;
        cv::rotate(crop, flipped, cv::ROTATE_180);
        std::string text2;
        float score2 = 0.0f;
        if (RecognizeText(flipped, text2, score2) && score2 > score + 0.02f) {
            text = std::move(text2);
            score = score2;
        }
        return true;
    };

    auto recognizeBoxes = [&]() {
        for (size_t i = 0; i < boxes.size(); ++i) {
            cv::Mat crop = CropTextLine(bgr, boxes[i]);
            if (crop.empty()) continue;

            std::string text;
            float score = 0.0f;
            if (!recognizeBest(crop, text, score)) continue;

            const cv::Rect br = cv::boundingRect(boxes[i]);
            OCR_LOGI("ocr line score=%.3f box=%dx%d <%s>", score, br.width, br.height,
                     text.c_str());

            // 真机照片常有反光/轻微虚焦，平均置信度普遍低于干净样图；
            // 阈值过高会把可读文字整行丢掉（表现为“经常识别不到”）
            if (score < 0.80f || LooksLikeNoise(text)) continue;
            OcrLine line;
            line.text = text;
            line.score = score;
            line.pts = boxes[i];
            out.push_back(std::move(line));
        }
    };

    const auto tRec = std::chrono::steady_clock::now();
    recognizeBoxes();
    recMs = msSince(tRec);

    // ---- 3. 兜底：长条文字带整条识别 ----
    // 金属刻字 / 点阵码这类目标，检测模型容易把一整行切成碎片或直接漏掉；
    // 用形态学找出“一整条文字带”，整条送识别，横排竖排都支持。
    double bandMs = 0.0;
    {
        const auto tBand = std::chrono::steady_clock::now();
        // 用 CLAHE 增强后的灰度找暗像素，低对比度刻字也能连成一条
        cv::Mat gray;
        cv::cvtColor(detSrc, gray, cv::COLOR_BGR2GRAY);
        cv::Mat blur;
        cv::GaussianBlur(gray, blur, cv::Size(0, 0), 9);
        cv::Mat dark;
        cv::subtract(blur, gray, dark); // 比局部背景更暗的像素（刻字/印刷字）
        cv::threshold(dark, dark, 15, 255, cv::THRESH_BINARY);
        cv::Mat closedH;
        cv::Mat closedV;
        cv::morphologyEx(dark, closedH, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, cv::Size(101, 7)));
        cv::morphologyEx(dark, closedV, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 101)));

        int bands = 0;
        std::vector<cv::Rect> usedBands;
        for (int pass = 0; pass < 2 && bands < 8; ++pass) {
            const bool horizontal = pass == 0;
            std::vector<std::vector<cv::Point> > contours;
            cv::findContours(horizontal ? closedH : closedV, contours, cv::RETR_EXTERNAL,
                             cv::CHAIN_APPROX_SIMPLE);
            std::vector<cv::Rect> cands;
            for (size_t i = 0; i < contours.size(); ++i) {
                const cv::Rect r = cv::boundingRect(contours[i]);
                if (r.width < 120 || r.height < 16) continue;
                const float ar = (float)r.width / (float)r.height;
                if (horizontal && ar < 2.5f) continue;
                if (!horizontal && ar > 0.4f) continue;
                if (horizontal && r.height > gray.rows * 0.45f) continue;
                if (!horizontal && r.width > gray.cols * 0.45f) continue;
                cands.push_back(r);
            }
            // 只试最像文字带的几块，避免杂乱背景把识别时间拖长
            std::sort(cands.begin(), cands.end(),
                      [](const cv::Rect& a, const cv::Rect& b) { return a.area() > b.area(); });
            if (cands.size() > 6) cands.resize(6);
            for (size_t i = 0; i < cands.size() && bands < 8; ++i) {
                const cv::Rect r = cands[i];

                bool skip = false;
                for (size_t k = 0; k < usedBands.size(); ++k) {
                    const int inter = (r & usedBands[k]).area();
                    const int minArea = std::min(r.area(), usedBands[k].area());
                    if (minArea > 0 && (double)inter / (double)minArea > 0.5) {
                        skip = true;
                        break;
                    }
                }
                if (skip) continue;

                const int padX = std::max(4, (int)std::lround(r.width * (horizontal ? 0.06 : 0.35)));
                const int padY = std::max(4, (int)std::lround(r.height * (horizontal ? 0.35 : 0.06)));
                const int x0 = std::max(0, r.x - padX);
                const int y0 = std::max(0, r.y - padY);
                const int x1 = std::min(srcW, r.x + r.width + padX);
                const int y1 = std::min(srcH, r.y + r.height + padY);
                if (x1 - x0 < 8 || y1 - y0 < 8) continue;
                const cv::Rect bandRect(x0, y0, x1 - x0, y1 - y0);

                cv::Mat band = detSrc(bandRect).clone(); // 增强图对低对比度刻字识别更稳
                cv::Mat bandMask = dark(bandRect).clone();
                if (!horizontal) {
                    cv::rotate(band, band, cv::ROTATE_90_CLOCKWISE);
                    cv::rotate(bandMask, bandMask, cv::ROTATE_90_CLOCKWISE);
                }
                // 收紧到实际文字行：整条带里文字往往只占一部分高度，
                // 直接缩放会把字符压得太小，导致 S→8 这类误读
                {
                    cv::Mat rowSum;
                    cv::reduce(bandMask, rowSum, 1, cv::REDUCE_SUM, CV_32S);
                    const int bw = std::max(1, bandMask.cols);
                    int top = -1;
                    int bot = -1;
                    for (int y = 0; y < rowSum.rows; ++y) {
                        if (rowSum.at<int>(y) > bw * 255 * 0.005) {
                            if (top < 0) top = y;
                            bot = y;
                        }
                    }
                    if (top >= 0 && bot > top) {
                        const int pad = std::max(2, (bot - top + 1) / 6);
                        const int y0t = std::max(0, top - pad);
                        const int y1t = std::min(band.rows, bot + 1 + pad);
                        if (y1t - y0t >= 8) band = band.rowRange(y0t, y1t).clone();
                    }
                }
                std::string text;
                float score = 0.0f;
                if (!recognizeBest(band, text, score)) continue;
                OCR_LOGI("ocr band %dx%d score=%.3f <%s>", bandRect.width, bandRect.height,
                         score, text.c_str());
                if (score < 0.80f || LooksLikeNoise(text)) continue;
                usedBands.push_back(r);

                // 这条带已覆盖的碎片结果去掉，保留整条文本
                out.erase(std::remove_if(out.begin(), out.end(),
                                         [&](const OcrLine& l) {
                                             if (l.pts.size() < 4) return false;
                                             const cv::Rect lr = cv::boundingRect(l.pts);
                                             const int inter = (lr & bandRect).area();
                                             const int minArea =
                                                 std::min(lr.area(), bandRect.area());
                                             return minArea > 0 &&
                                                    (double)inter / (double)minArea > 0.6;
                                         }),
                          out.end());
                OcrLine line;
                line.text = text;
                line.score = score;
                line.pts = {cv::Point2f((float)bandRect.x, (float)bandRect.y),
                            cv::Point2f((float)(bandRect.x + bandRect.width), (float)bandRect.y),
                            cv::Point2f((float)(bandRect.x + bandRect.width),
                                        (float)(bandRect.y + bandRect.height)),
                            cv::Point2f((float)bandRect.x,
                                        (float)(bandRect.y + bandRect.height))};
                out.push_back(std::move(line));
                ++bands;
            }
        }
        bandMs = msSince(tBand);
    }
    OCR_LOGI("ocr time det=%.0fms rec=%.0fms band=%.0fms total=%.0fms lines=%u", detMs, recMs,
             bandMs, msSince(tStart), (unsigned)out.size());
}

bool OcrEngine::RecognizeText(const cv::Mat& crop, std::string& text, float& score)
{
    text.clear();
    score = 0.0f;
    if (crop.empty() || !ready_ || !g_ort) return false;

    std::vector<float> recBlob;
    int recW = 0;
    RecInput(crop, recBlob, recW);
    if (recBlob.empty()) return false;

    auto runOn = [&](OrtSession* sess, std::vector<float>& blob, int width, std::string& outText,
                     float& outScore) -> bool {
        outText.clear();
        outScore = 0.0f;
        const int64_t recShape[4] = {1, 3, 48, width};
        OrtValue* recIn = nullptr;
        OrtValue* recOut = nullptr;
        OrtStatus* st = g_ort->CreateTensorWithDataAsOrtValue(
            (OrtMemoryInfo*)memInfo_, blob.data(), blob.size() * sizeof(float), recShape, 4,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &recIn);
        if (st) {
            TakeOrtError(st);
            return false;
        }
        const char* recInNames[1] = {recIn_.c_str()};
        const char* recOutNames[1] = {recOut_.c_str()};
        st = g_ort->Run((OrtSession*)sess, nullptr, recInNames, (const OrtValue* const*)&recIn, 1,
                        recOutNames, 1, &recOut);
        g_ort->ReleaseValue(recIn);
        if (st) {
            const std::string emsg = TakeOrtError(st);
            OCR_LOGI("ocr rec run err: %s", emsg.c_str());
            return false;
        }

        double sum = 0.0;
        int count = 0;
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
                        outText += charset_[(size_t)best];
                        sum += bestScore;
                        ++count;
                    }
                    prev = best;
                }
            }
            g_ort->ReleaseTensorTypeAndShapeInfo(info);
        }
        g_ort->ReleaseValue(recOut);

        if (outText.empty() || count <= 0) return false;
        outScore = (float)(sum / count);
        return true;
    };

    return runOn((OrtSession*)rec_, recBlob, recW, text, score);
}
