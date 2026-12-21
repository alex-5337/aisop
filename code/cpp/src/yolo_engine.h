// yolo_engine.h
// 目标检测（YOLO11n，ONNX Runtime 动态加载）。
// onnxruntime.dll 与 OCR 共用 <运行根>/common/lib；模型 best_opset17.onnx 与
// 类别表 classes.json 放在 <运行根>/common/models，缺失时不影响条码与文字识别。
#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

// 一个检出目标（坐标相对整帧）
struct YoloBox
{
    std::string name; // 类别名
    int cls = 0;
    float score = 0.0f;
    cv::Rect2f rect;
    bool fresh = false; // 本次是否刚记入识别记录（界面据此上色）
};

// 检测引擎：可反复调用；非线程安全，由调用方独占
class YoloEngine
{
public:
    ~YoloEngine();

    // modelDir 下需有 best_opset17.onnx 与 classes.json
    bool Load(const std::string& modelDir, std::string& err);
    bool Ready() const { return ready_; }
    void Close();

    // 整帧检测；低于 confThres 的目标丢弃，重叠框按 IoU 抑制
    void Detect(const cv::Mat& bgr, float confThres, std::vector<YoloBox>& out);

private:
    bool ready_ = false;
    void* env_ = nullptr;      // OrtEnv*
    void* session_ = nullptr;  // OrtSession*
    void* memInfo_ = nullptr;  // OrtMemoryInfo*
    std::string inName_, outName_;
    std::vector<std::string> names_;
    int inputW_ = 640;
    int inputH_ = 640;
    int numClasses_ = 0;
};
