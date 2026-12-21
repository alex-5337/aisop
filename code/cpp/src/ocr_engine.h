// ocr_engine.h
// 文字识别（PP-OCRv6 small，ONNX Runtime 动态加载）。
// onnxruntime.dll 与模型分开放：dll 在 <运行根>/common/lib（发布包也可放 exe 同级），
// 模型在 <运行根>/common/models，缺失时不影响条码识别。
#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

// 一行文字（含检测框，坐标相对原图）
struct OcrLine
{
    std::string text;
    float score = 0.0f;
    std::vector<cv::Point2f> pts;
    bool fresh = false; // 本次是否刚记入识别记录（界面据此上色）
};

// 一次文字识别的结果
struct OcrResult
{
    cv::Mat frame; // 提交识别时的画面（用于保存截图）
    std::string time;
    std::vector<OcrLine> lines;
};

// 识别引擎：检测 + 识别，可反复调用；非线程安全，由 OcrRunner 独占
class OcrEngine
{
public:
    ~OcrEngine();

    // modelDir 下需有 PP-OCRv6_det_small.onnx / PP-OCRv6_rec_small.onnx / ppocrv6_keys.txt
    bool Load(const std::string& modelDir, std::string& err);
    bool Ready() const { return ready_; }
    void Close();

    // 识别整幅画面，结果按从上到下、从左到右排序；低于 minScore 的行被丢弃
    void Recognize(const cv::Mat& bgr, std::vector<OcrLine>& out);

private:
    bool ready_ = false;
    void* env_ = nullptr;   // OrtEnv*
    void* det_ = nullptr;   // OrtSession*
    void* rec_ = nullptr;   // OrtSession*
    void* memInfo_ = nullptr; // OrtMemoryInfo*
    std::string detIn_, detOut_;
    std::string recIn_, recOut_;
    std::vector<std::string> charset_; // 0 = blank
};

// 后台识别器：提交一帧后由工作线程识别，主线程稍后取结果。
// 同一时间只处理一帧，忙时提交会被丢弃，避免排队拖慢实时画面。
class OcrRunner
{
public:
    OcrRunner();
    ~OcrRunner();

    // 只识别画面中心的待检区（比例 1,1 表示整幅）；识别框坐标仍映射回整帧
    void SetRoi(float wRatio, float hRatio);
    // 采样压缩比（0.25~1.0）：1.0 = 待检区原图，越小越快、小字越容易丢
    void SetScale(float scale);

    // 启动后台线程并在其中加载模型（不阻塞界面）；重复调用忽略
    void Start(const std::string& modelDir);
    void Stop();

    bool Started() const;
    bool Ready() const;
    bool Busy() const;
    // 加载状态：加载中… / 就绪 / 失败原因
    std::string Status() const;

    // 提交一帧；未就绪或正在识别时返回 false
    bool Submit(const cv::Mat& bgr);
    // 取一次已完成的结果；没有则返回 false
    bool Take(OcrResult& out);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};