// label_locator.h
// 自动取景定位：在低分辨率转正帧上找铜线本体（颜色 + 长条形状）。
// 纯 CV、无模型、无共享状态（线程安全）；不做文字检测——
// 1mm 级字符在低分辨率下不可见，文字识别留给变焦后的全分辨率帧。
#pragma once

#include <opencv2/core.hpp>

// 定位结果：坐标全部归一化到输入帧（0..1）
struct AimCandidate
{
    bool found = false;
    float cx = 0.5f;      // 铜线外接框中心
    float cy = 0.5f;
    float w = 0.0f;       // 轴对齐外接框宽（占帧宽比例）
    float h = 0.0f;       // 轴对齐外接框高（占帧高比例）
    float angleDeg = 0.f; // 铜线轴向与水平的夹角，(-90, 90]
    float sharp = -1.0f;  // 铜线区域清晰度（Laplacian 方差/灰度方差），-1 = 无纹理
    int areaPx = 0;       // 颜色掩码面积（像素），供置信度参考
    float elong = 0.0f;   // 长宽比 L/D，铜线通常 > 6
    float fill = 0.0f;    // 旋转矩形填充率 area/(L*D)，实心长条约 0.7~0.9
};

// 在 BGR 帧上定位铜线；找到返回 true。输入建议 ≤1280 宽。
bool LocateCopperWire(const cv::Mat& bgr, AimCandidate& out);