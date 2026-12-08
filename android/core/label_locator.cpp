// label_locator.cpp
// 铜线本体定位：HSV 铜色分割 + 形态学连断 + 长条轮廓筛选。
// 高光是铜线的主要干扰：镜面亮斑饱和度低会被颜色掩码漏掉，
// 用较大的闭运算把沿线的断裂桥接起来（多股并行线会合并成一条带，符合取景目标）。
#include "label_locator.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace
{
// 清晰度：与 CameraSession::SharpnessScore 同款公式，但只算铜线裁剪区，
// 避免整幅背景把分数稀释；无纹理返回 -1
float RegionSharpness(const cv::Mat& gray, const cv::Rect& roi)
{
    const cv::Rect r = roi & cv::Rect(0, 0, gray.cols, gray.rows);
    if (r.width < 16 || r.height < 8) return -1.0f;
    cv::Mat crop = gray(r);
    cv::Mat small;
    const bool shrink = crop.cols > 320 || crop.rows > 256;
    cv::resize(crop, small, cv::Size(320, 256), 0.0, 0.0,
               shrink ? cv::INTER_AREA : cv::INTER_LINEAR);
    cv::Mat blur;
    cv::GaussianBlur(small, blur, cv::Size(3, 3), 0.8);
    cv::Mat lap;
    cv::Laplacian(blur, lap, CV_32F, 3);
    cv::Scalar mu, sigma;
    cv::meanStdDev(blur, mu, sigma);
    const double varGray = sigma[0] * sigma[0];
    if (varGray < 8.0) return -1.0f;
    cv::meanStdDev(lap, mu, sigma);
    const double varLap = sigma[0] * sigma[0];
    return (float)(varLap / (varGray + 4.0));
}
} // namespace

bool LocateCopperWire(const cv::Mat& bgr, AimCandidate& out)
{
    out = AimCandidate();
    if (bgr.empty() || bgr.cols < 64 || bgr.rows < 64) return false;

    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    // 铜色：橙棕色相（OpenCV H 0..179），放宽到暖光/暗光偏移
    cv::Mat mask;
    cv::inRange(hsv, cv::Scalar(2, 40, 30), cv::Scalar(30, 255, 255), mask);
    // 闭运算桥接高光断裂，开运算去掉零散噪点
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(21, 21)));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));

    std::vector<std::vector<cv::Point> > contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const double frameArea = (double)bgr.cols * bgr.rows;
    double bestArea = 0.0;
    cv::RotatedRect bestRect;
    int bestMaskArea = 0;
    double bestFill = 0.0;
    bool have = false;
    for (size_t i = 0; i < contours.size(); ++i)
    {
        const double area = cv::contourArea(contours[i]);
        if (area < frameArea * 0.0015) continue;
        const cv::RotatedRect rr = cv::minAreaRect(contours[i]);
        const float L = std::max(rr.size.width, rr.size.height);
        const float D = std::min(rr.size.width, rr.size.height);
        // 长条形状：铜线长远大于线径；长度至少占画面 12%
        if (D < 3.0f) continue;
        // 实拍调参：长宽比 < 8 或填充率过低的多为场景误检
        // （实测 1132 帧：铜线帧保留 99%，无铜线办公场景误检从 64 降到 1）
        // 另外放行“高倍变焦后线径变粗”的情况：长宽比 ≥4 但填充率 ≥0.6 仍视为实心铜条
        const double fill = area / (double)(L * D);
        const bool slim = L >= 8.0f * D && fill >= 0.32;
        const bool zoomed = L >= 4.0f * D && fill >= 0.60;
        if (!slim && !zoomed) continue;
        if (L < bgr.cols * 0.12f) continue;
        if (area > bestArea) {
            bestArea = area;
            bestRect = rr;
            bestMaskArea = (int)area;
            bestFill = fill;
            have = true;
        }
    }
    if (!have) return false;

    // 轴向角归一化到 (-90, 90]：0 = 水平
    float ang = bestRect.angle; // OpenCV 4.5+ 为 [0, 90)
    if (bestRect.size.width < bestRect.size.height) ang += 90.0f;
    if (ang >= 90.0f) ang -= 180.0f;

    // 轴对齐外接框（供居中/变焦/strip 包含判断）
    cv::Point2f corners[4];
    bestRect.points(corners);
    float x0 = corners[0].x, y0 = corners[0].y, x1 = x0, y1 = y0;
    for (int i = 1; i < 4; ++i) {
        x0 = std::min(x0, corners[i].x);
        y0 = std::min(y0, corners[i].y);
        x1 = std::max(x1, corners[i].x);
        y1 = std::max(y1, corners[i].y);
    }
    x0 = std::max(0.0f, x0);
    y0 = std::max(0.0f, y0);
    x1 = std::min((float)bgr.cols, x1);
    y1 = std::min((float)bgr.rows, y1);
    if (x1 - x0 < 4 || y1 - y0 < 2) return false;

    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    const cv::Rect roi((int)x0, (int)y0, (int)(x1 - x0), (int)(y1 - y0));

    out.found = true;
    out.cx = (x0 + x1) * 0.5f / bgr.cols;
    out.cy = (y0 + y1) * 0.5f / bgr.rows;
    out.w = (x1 - x0) / bgr.cols;
    out.h = (y1 - y0) / bgr.rows;
    out.angleDeg = ang;
    out.sharp = RegionSharpness(gray, roi);
    out.areaPx = bestMaskArea;
    const float bl = std::max(bestRect.size.width, bestRect.size.height);
    const float bd = std::min(bestRect.size.width, bestRect.size.height);
    out.elong = bd > 0.5f ? bl / bd : 0.0f;
    out.fill = (float)bestFill;
    return true;
}