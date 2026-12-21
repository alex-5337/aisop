// ocr_engine.h
// 文字识别（PP-OCRv6 small，ONNX Runtime 动态加载）。
// onnxruntime.dll 与模型放在 <exe>/models 同级目录，缺失时不影响条码识别。
#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

// 一行文字（含检测框，坐标相对原图）
struct OcrLine
{
    std::string text;
    float score = 0.0f;
    std::vector<cv::Point2f> pts;
    bool fresh = false; // 本次是否刚记入识别记录（界面据此上色）
};

// 识别引擎：检测 + 识别，可反复调用；非线程安全，由识别线程独占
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
    // 识别单行裁剪图（内部使用）：成功返回 true，score 为该行平均置信度
    bool RecognizeText(const cv::Mat& crop, std::string& text, float& score);

    bool ready_ = false;
    void* env_ = nullptr;   // OrtEnv*
    void* det_ = nullptr;   // OrtSession*
    void* rec_ = nullptr;   // OrtSession*
    void* memInfo_ = nullptr; // OrtMemoryInfo*
    std::string detIn_, detOut_;
    std::string recIn_, recOut_;
    std::vector<std::string> charset_; // 0 = blank
};