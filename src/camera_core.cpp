// camera_core.cpp
// 采集 + 识别 + 防抖的实现，与 UI 解耦。
#include "camera_core.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <initguid.h>
#  include <dshow.h>
#else
#  include <linux/videodev2.h>
#  include <sys/ioctl.h>
#  include <fcntl.h>
#  include <unistd.h>
#endif

// -----------------------------------------------------------------------------
// 小工具
// -----------------------------------------------------------------------------
static std::string FourccToString(int cc)
{
    char s[5];
    s[0] = (char)(cc & 0xFF);
    s[1] = (char)((cc >> 8) & 0xFF);
    s[2] = (char)((cc >> 16) & 0xFF);
    s[3] = (char)((cc >> 24) & 0xFF);
    s[4] = 0;
    for (int i = 0; i < 4; ++i) {
        if ((unsigned char)s[i] < 32 || (unsigned char)s[i] > 126) s[i] = '?';
    }
    return std::string(s);
}

static bool IsMjpg(int cc)
{
    const std::string s = FourccToString(cc);
    return s == "MJPG" || s == "mjpg";
}

std::string NowTimeString()
{
    const std::time_t t = std::time(nullptr);
    std::tm tmBuf;
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec);
    return std::string(buf);
}

// -----------------------------------------------------------------------------
// 设备枚举
// -----------------------------------------------------------------------------
#ifdef _WIN32
static std::string WideToUtf8(const wchar_t* w)
{
    if (!w || !*w) return std::string();
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return std::string();
    std::string s((size_t)(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], len, nullptr, nullptr);
    return s;
}

std::vector<DeviceInfo> EnumerateDevices()
{
    std::vector<DeviceInfo> devices;
    ICreateDevEnum* devEnum = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ICreateDevEnum, (void**)&devEnum);
    if (FAILED(hr) || !devEnum) return devices;

    IEnumMoniker* enumMoniker = nullptr;
    if (devEnum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &enumMoniker, 0) == S_OK &&
        enumMoniker) {
        int index = 0;
        IMoniker* moniker = nullptr;
        while (enumMoniker->Next(1, &moniker, nullptr) == S_OK && moniker) {
            std::string name = "(unnamed)";
            IPropertyBag* bag = nullptr;
            if (SUCCEEDED(moniker->BindToStorage(nullptr, nullptr, IID_IPropertyBag, (void**)&bag)) &&
                bag) {
                VARIANT v;
                VariantInit(&v);
                if (SUCCEEDED(bag->Read(L"FriendlyName", &v, nullptr)) && v.vt == VT_BSTR &&
                    v.bstrVal) {
                    name = WideToUtf8(v.bstrVal);
                }
                VariantClear(&v);
                bag->Release();
            }
            DeviceInfo d;
            d.index = index++;
            d.name = name;
            devices.push_back(d);
            moniker->Release();
        }
        enumMoniker->Release();
    }
    devEnum->Release();
    return devices;
}

// 按设备索引取 IAMCameraControl 接口（硬件变焦用）
static IAMCameraControl* OpenCameraControlByIndex(int index)
{
    ICreateDevEnum* devEnum = nullptr;
    if (FAILED(CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                IID_ICreateDevEnum, (void**)&devEnum)) ||
        !devEnum) {
        return nullptr;
    }
    IAMCameraControl* ctrl = nullptr;
    IEnumMoniker* enumMoniker = nullptr;
    if (devEnum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &enumMoniker, 0) == S_OK &&
        enumMoniker) {
        IMoniker* moniker = nullptr;
        int i = 0;
        while (enumMoniker->Next(1, &moniker, nullptr) == S_OK && moniker) {
            const bool target = (i++ == index);
            if (target) {
                moniker->BindToObject(nullptr, nullptr, IID_IAMCameraControl, (void**)&ctrl);
            }
            moniker->Release();
            if (target) break;
        }
        enumMoniker->Release();
    }
    devEnum->Release();
    return ctrl;
}
#else
std::vector<DeviceInfo> EnumerateDevices()
{
    std::vector<DeviceInfo> devices;
    for (int i = 0; i < 32; ++i) {
        const std::string path = "/dev/video" + std::to_string(i);
        int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
        if (fd < 0) continue;

        v4l2_capability cap;
        memset(&cap, 0, sizeof(cap));
        if (ioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
            uint32_t caps = cap.capabilities;
            if (caps & V4L2_CAP_DEVICE_CAPS) caps = cap.device_caps;
            const bool canCapture =
                (caps & V4L2_CAP_VIDEO_CAPTURE) || (caps & V4L2_CAP_VIDEO_CAPTURE_MPLANE);
            if (canCapture && (caps & V4L2_CAP_STREAMING)) {
                DeviceInfo d;
                d.index = i;
                d.name = (const char*)cap.card;
                devices.push_back(d);
            }
        }
        ::close(fd);
    }
    return devices;
}

// 查询 V4L2 变焦范围（V4L2_CID_ZOOM_ABSOLUTE）
static bool QueryV4l2Zoom(int index, int& vmin, int& vmax, int& vstep)
{
    const std::string path = "/dev/video" + std::to_string(index);
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) return false;
    v4l2_queryctrl qc;
    std::memset(&qc, 0, sizeof(qc));
    qc.id = V4L2_CID_ZOOM_ABSOLUTE;
    bool ok = false;
    if (ioctl(fd, VIDIOC_QUERYCTRL, &qc) == 0 && !(qc.flags & V4L2_CTRL_FLAG_DISABLED) &&
        qc.maximum > qc.minimum) {
        vmin = (int)qc.minimum;
        vmax = (int)qc.maximum;
        vstep = qc.step > 0 ? (int)qc.step : 1;
        ok = true;
    }
    ::close(fd);
    return ok;
}

static bool ApplyV4l2Zoom(int index, int value)
{
    const std::string path = "/dev/video" + std::to_string(index);
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) return false;
    v4l2_control c;
    std::memset(&c, 0, sizeof(c));
    c.id = V4L2_CID_ZOOM_ABSOLUTE;
    c.value = value;
    const bool ok = ioctl(fd, VIDIOC_S_CTRL, &c) == 0;
    ::close(fd);
    return ok;
}
#endif

// -----------------------------------------------------------------------------
// 识别器
// -----------------------------------------------------------------------------
CodeScanner::CodeScanner()
{
#ifdef HAS_ZBAR
    zbar_ = ZBAR_SCOPE zbar_image_scanner_create();
    if (zbar_) {
        ZBAR_SCOPE zbar_image_scanner_set_config(zbar_, ZBAR_SCOPE ZBAR_NONE,
                                                 ZBAR_SCOPE ZBAR_CFG_ENABLE, 1);
        // 关掉 GS1 DataBar：该解码器在噪声画面上会触发内部断言刷屏，日常也用不到
        ZBAR_SCOPE zbar_image_scanner_set_config(zbar_, ZBAR_SCOPE ZBAR_DATABAR,
                                                 ZBAR_SCOPE ZBAR_CFG_ENABLE, 0);
        ZBAR_SCOPE zbar_image_scanner_set_config(zbar_, ZBAR_SCOPE ZBAR_DATABAR_EXP,
                                                 ZBAR_SCOPE ZBAR_CFG_ENABLE, 0);
        // 不要设 X/Y_DENSITY：抽行会明显降低二维码识别率
    }
#endif
}

CodeScanner::~CodeScanner()
{
#ifdef HAS_ZBAR
    if (zbar_) ZBAR_SCOPE zbar_image_scanner_destroy(zbar_);
#endif
}

bool CodeScanner::HasZbar() const
{
#ifdef HAS_ZBAR
    return zbar_ != nullptr;
#else
    return false;
#endif
}

bool CodeScanner::HasQrFallback() const
{
#ifdef HAS_CV_QR
    return true;
#else
    return false;
#endif
}

void CodeScanner::Scan(const cv::Mat& bgrOrGray, std::vector<Detection>& out)
{
    out.clear();
#ifdef HAS_ZBAR
    if (zbar_) {
        cv::Mat gray;
        if (bgrOrGray.channels() == 3) cv::cvtColor(bgrOrGray, gray, cv::COLOR_BGR2GRAY);
        else gray = bgrOrGray;
        ScanZbar(gray, out);
        if (!out.empty()) return;
    }
#endif
#ifdef HAS_CV_QR
    ScanQr(bgrOrGray, out);
#else
    (void)bgrOrGray;
#endif
}

#ifdef HAS_ZBAR
void CodeScanner::ScanZbar(const cv::Mat& gray, std::vector<Detection>& out)
{
    if (gray.empty() || !gray.isContinuous()) return;

    ZBAR_SCOPE zbar_image_t* img = ZBAR_SCOPE zbar_image_create();
    if (!img) return;
    ZBAR_SCOPE zbar_image_set_format(img, 0x30303859UL); // 'Y800'
    ZBAR_SCOPE zbar_image_set_size(img, (unsigned)gray.cols, (unsigned)gray.rows);
    ZBAR_SCOPE zbar_image_set_data(img, (const void*)gray.data, (unsigned long)gray.total(), nullptr);

    int n = ZBAR_SCOPE zbar_scan_image(zbar_, img);
    if (n > 0) {
        const ZBAR_SCOPE zbar_symbol_t* sym = ZBAR_SCOPE zbar_image_first_symbol(img);
        for (; sym; sym = ZBAR_SCOPE zbar_symbol_next(sym)) {
            Detection d;
            const char* type =
                ZBAR_SCOPE zbar_get_symbol_name(ZBAR_SCOPE zbar_symbol_get_type(sym));
            d.type = type ? type : "UNKNOWN";
            const char* data = ZBAR_SCOPE zbar_symbol_get_data(sym);
            const unsigned int len = ZBAR_SCOPE zbar_symbol_get_data_length(sym);
            if (data && len > 0) d.data.assign(data, data + len);

            const unsigned int loc = ZBAR_SCOPE zbar_symbol_get_loc_size(sym);
            for (unsigned int i = 0; i < loc; ++i) {
                d.pts.push_back(cv::Point2f((float)ZBAR_SCOPE zbar_symbol_get_loc_x(sym, i),
                                            (float)ZBAR_SCOPE zbar_symbol_get_loc_y(sym, i)));
            }
            out.push_back(d);
        }
    }
    ZBAR_SCOPE zbar_image_destroy(img);
}
#endif

#ifdef HAS_CV_QR
void CodeScanner::ScanQr(const cv::Mat& bgr, std::vector<Detection>& out)
{
    std::vector<std::string> infos;
    std::vector<cv::Point2f> points;
    bool ok = false;
    try {
        ok = qr_.detectAndDecodeMulti(bgr, infos, points);
    } catch (const cv::Exception&) {
        return;
    }
    if (!ok) return;

    for (size_t i = 0; i < infos.size() && i * 4 + 3 < points.size(); ++i) {
        if (infos[i].empty()) continue;
        Detection d;
        d.type = "QR-Code";
        d.data = infos[i];
        for (int k = 0; k < 4; ++k) d.pts.push_back(points[i * 4 + (size_t)k]);

        bool dup = false;
        for (size_t j = 0; j < out.size(); ++j) {
            if (out[j].type == d.type && out[j].data == d.data) dup = true;
        }
        if (!dup) out.push_back(d);
    }
}
#endif

// -----------------------------------------------------------------------------
// 防抖
// -----------------------------------------------------------------------------
long long Debouncer::GapMs(const std::chrono::steady_clock::time_point& now,
                           const std::chrono::steady_clock::time_point& then)
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(now - then).count();
}

void Debouncer::Update(std::vector<Detection>& results, int resetMs)
{
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();

    for (size_t i = 0; i < results.size(); ++i) {
        const std::string key = results[i].type + "\x1f" + results[i].data;
        std::map<std::string, std::chrono::steady_clock::time_point>::iterator it =
            lastSeen_.find(key);

        bool announce = false;
        if (it == lastSeen_.end()) {
            announce = true;
        } else if (GapMs(now, it->second) > resetMs) {
            announce = true;
        }
        results[i].fresh = announce;
        lastSeen_[key] = now;
    }

    const long long keepMs = (long long)resetMs * 2 + 5000;
    for (std::map<std::string, std::chrono::steady_clock::time_point>::iterator it =
             lastSeen_.begin();
         it != lastSeen_.end();) {
        if (GapMs(now, it->second) > keepMs) {
            it = lastSeen_.erase(it);
        } else {
            ++it;
        }
    }
}

// -----------------------------------------------------------------------------
// 后台识别线程
// -----------------------------------------------------------------------------
struct CameraSession::ScanWorker
{
    explicit ScanWorker(CodeScanner* s) : scanner(s) {}
    ~ScanWorker() { Stop(); }

    void Start()
    {
        thread = std::thread(&ScanWorker::Run, this);
    }

    void Stop()
    {
        if (!thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv.notify_all();
        thread.join();
    }

    void Submit(const cv::Mat& gray)
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (stop || busy) return;
        pending = gray;
        hasPending = true;
        busy = true;
        cv.notify_one();
    }

    bool Take(std::vector<Detection>& out)
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (!hasResult) return false;
        out.swap(result);
        hasResult = false;
        return true;
    }

    void Run()
    {
        for (;;) {
            cv::Mat gray;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [this]() { return stop || hasPending; });
                if (stop) return;
                gray = pending;
                pending = cv::Mat();
                hasPending = false;
            }

            std::vector<Detection> res;
            scanner->Scan(gray, res);

            std::lock_guard<std::mutex> lk(mtx);
            result.swap(res);
            hasResult = true;
            busy = false;
        }
    }

    CodeScanner* scanner;
    std::thread thread;
    std::mutex mtx;
    std::condition_variable cv;
    cv::Mat pending;
    std::vector<Detection> result;
    bool hasPending = false;
    bool hasResult = false;
    bool busy = false;
    bool stop = false;
};

// -----------------------------------------------------------------------------
// 摄像头打开
// -----------------------------------------------------------------------------
bool OpenCameraStream(cv::VideoCapture& cap, int index, const CameraConfig& cfg, std::string& err,
                      std::string* actualDesc)
{
#ifdef _WIN32
    const int backend = cv::CAP_DSHOW;
#else
    const int backend = cv::CAP_V4L2;
#endif

    std::vector<int> params;
    params.push_back(cv::CAP_PROP_FRAME_WIDTH);
    params.push_back(cfg.width);
    params.push_back(cv::CAP_PROP_FRAME_HEIGHT);
    params.push_back(cfg.height);
    params.push_back(cv::CAP_PROP_FOURCC);
    params.push_back(cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    params.push_back(cv::CAP_PROP_FPS);
    params.push_back(cfg.fps);

    if (!cap.open(index, backend, params)) {
        err = "打开摄像头索引 " + std::to_string(index) + " 失败";
        return false;
    }

    int fourcc = (int)cap.get(cv::CAP_PROP_FOURCC);
    if (cfg.mjpg && !IsMjpg(fourcc)) {
        // 个别后端不认参数列表，退回逐个设置再试一次
        cap.set(cv::CAP_PROP_FRAME_WIDTH, (double)cfg.width);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, (double)cfg.height);
        cap.set(cv::CAP_PROP_FOURCC, (double)cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap.set(cv::CAP_PROP_FPS, (double)cfg.fps);
        fourcc = (int)cap.get(cv::CAP_PROP_FOURCC);
    }
#ifndef _WIN32
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
#endif

    if (actualDesc) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%dx%d %s", (int)cap.get(cv::CAP_PROP_FRAME_WIDTH),
                      (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT), FourccToString(fourcc).c_str());
        *actualDesc = buf;
    }
    err.clear();
    return true;
}

// -----------------------------------------------------------------------------
// 会话
// -----------------------------------------------------------------------------
CameraSession::~CameraSession()
{
    Close();
}

void CameraSession::InitHardwareZoom(int index)
{
    ReleaseHardwareZoom();
    hwZoomSupported_ = false;
    hwZoomActive_ = false;
    hwZoomIndex_ = index;
    hwZoomMin_ = 0;
    hwZoomMax_ = 0;
    hwZoomStep_ = 1;

#ifdef _WIN32
    IAMCameraControl* ctrl = OpenCameraControlByIndex(index);
    if (!ctrl) return;
    long flags = 0;
    long def = 0;
    if (SUCCEEDED(ctrl->GetRange(CameraControl_Zoom, &hwZoomMin_, &hwZoomMax_, &hwZoomStep_,
                                 &def, &flags)) &&
        hwZoomMax_ > hwZoomMin_) {
        hwZoomSupported_ = true;
        hwZoomCtrl_ = ctrl;
        return;
    }
    ctrl->Release();
#else
    int vmin = 0;
    int vmax = 0;
    int vstep = 1;
    if (QueryV4l2Zoom(index, vmin, vmax, vstep)) {
        hwZoomMin_ = vmin;
        hwZoomMax_ = vmax;
        hwZoomStep_ = vstep;
        hwZoomSupported_ = true;
    }
#endif
}

void CameraSession::ReleaseHardwareZoom()
{
#ifdef _WIN32
    if (hwZoomCtrl_) {
        static_cast<IAMCameraControl*>(hwZoomCtrl_)->Release();
        hwZoomCtrl_ = nullptr;
    }
#endif
    hwZoomActive_ = false;
}

void CameraSession::SetZoom(float zoom)
{
    zoom_ = zoom < 1.0f ? 1.0f : (zoom > 4.0f ? 4.0f : zoom);
    hwZoomActive_ = false;
    if (!hwZoomSupported_ || hwZoomMax_ <= hwZoomMin_) return;

    // 1.0x–4.0x 线性映射到硬件变焦范围
    long value = hwZoomMin_ + (long)((hwZoomMax_ - hwZoomMin_) * (zoom_ - 1.0f) / 3.0f);
    if (hwZoomStep_ > 1) {
        value = hwZoomMin_ + ((value - hwZoomMin_) / hwZoomStep_) * hwZoomStep_;
    }
    if (value > hwZoomMax_) value = hwZoomMax_;
    if (value < hwZoomMin_) value = hwZoomMin_;

    bool applied = false;
#ifdef _WIN32
    if (IAMCameraControl* ctrl = static_cast<IAMCameraControl*>(hwZoomCtrl_)) {
        applied = SUCCEEDED(ctrl->Set(CameraControl_Zoom, value, CameraControl_Flags_Manual));
    }
#else
    applied = ApplyV4l2Zoom(hwZoomIndex_, (int)value);
#endif
    // 硬件设置失败则退回软件裁剪（Poll 中按 zoom_ 裁剪）
    hwZoomActive_ = applied && zoom_ > 1.001f;
}

bool CameraSession::Open(int index, const CameraConfig& cfg, std::string& err)
{
    Close();
    std::string desc;
    if (!OpenCameraStream(cap_, index, cfg, err, &desc)) return false;

    InitHardwareZoom(index);

    opened_ = true;
    desc_ = desc;
    worker_ = new ScanWorker(&scanner_);
    worker_->Start();

    frameNo_ = 0;
    statFrames_ = 0;
    fps_ = 0.0;
    statTime_ = std::chrono::steady_clock::now();
    lost_ = false;
    hadDetection_ = false;
    results_.clear();
    history_.clear();
    newEvents_.clear();
    return true;
}

bool CameraSession::OpenFile(const std::string& path, std::string& err)
{
    Close();
    if (!cap_.open(path, cv::CAP_ANY) || !cap_.isOpened()) {
        err = "无法打开输入文件: " + path;
        return false;
    }
    ReleaseHardwareZoom();
    hwZoomSupported_ = false;
    hwZoomActive_ = false;

    opened_ = true;
    desc_ = path;
    worker_ = new ScanWorker(&scanner_);
    worker_->Start();

    frameNo_ = 0;
    statFrames_ = 0;
    fps_ = 0.0;
    statTime_ = std::chrono::steady_clock::now();
    lost_ = false;
    hadDetection_ = false;
    results_.clear();
    history_.clear();
    newEvents_.clear();
    return true;
}

void CameraSession::Close()
{
    if (worker_) {
        worker_->Stop();
        delete worker_;
        worker_ = nullptr;
    }
    if (cap_.isOpened()) cap_.release();
    ReleaseHardwareZoom();
    hwZoomSupported_ = false;
    opened_ = false;
    results_.clear();
    lost_ = false;
}

bool CameraSession::Poll(cv::Mat& frame)
{
    if (!opened_) return false;
    if (!cap_.read(frame) || frame.empty()) {
        lost_ = true;
        return false;
    }
    lost_ = false;

    // 数字变焦：中心裁剪（硬件变焦生效时不裁剪）
    if (!hwZoomActive_ && zoom_ > 1.001f) {
        const int w = frame.cols;
        const int h = frame.rows;
        int cw = (int)(w / zoom_);
        int ch = (int)(h / zoom_);
        if (cw < 2) cw = 2;
        if (ch < 2) ch = 2;
        const cv::Rect roi((w - cw) / 2, (h - ch) / 2, cw, ch);
        frame = frame(roi).clone();
    }
    ++frameNo_;
    ++statFrames_;

    SubmitIfNeeded(frame);
    CollectResults();

    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    const double dt =
        std::chrono::duration_cast<std::chrono::duration<double> >(now - statTime_).count();
    if (dt >= 1.0) {
        fps_ = statFrames_ / dt;
        statFrames_ = 0;
        statTime_ = now;
    }
    return true;
}

void CameraSession::SubmitIfNeeded(const cv::Mat& frame)
{
    if (!worker_) return;
    cv::Mat gray;
    if (frame.channels() == 3) cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    else gray = frame;
    worker_->Submit(gray);
}

// 把框重合的重复结果合并（UPC-A / EAN-13 是同一个码的两种表达）
static std::string NormalizeCode(const std::string& type, const std::string& data)
{
    if (type == "UPC-A" && data.size() == 12) return "0" + data;
    return data;
}

static cv::Rect DetectionRect(const Detection& d)
{
    if (d.pts.empty()) return cv::Rect();
    return cv::boundingRect(d.pts);
}

static void MergeDetections(std::vector<Detection>& results)
{
    for (size_t i = 0; i < results.size(); ++i) {
        for (size_t j = i + 1; j < results.size();) {
            const cv::Rect a = DetectionRect(results[i]);
            const cv::Rect b = DetectionRect(results[j]);
            if (a.width <= 0 || b.width <= 0) {
                ++j;
                continue;
            }
            const cv::Rect inter = a & b;
            const double minArea = std::min((double)a.area(), (double)b.area());
            const bool samePlace = minArea > 0 && (double)inter.area() / minArea > 0.5;
            if (!samePlace) {
                ++j;
                continue;
            }
            Detection& keep = results[i];
            const Detection& drop = results[j];
            if (NormalizeCode(drop.type, drop.data).size() >
                NormalizeCode(keep.type, keep.data).size()) {
                keep.type = drop.type;
                keep.data = drop.data;
            }
            if (b.area() > a.area()) keep.pts = drop.pts;
            results.erase(results.begin() + (long)j);
        }
    }
}

void CameraSession::CollectResults()
{
    if (!worker_) return;
    std::vector<Detection> scanned;
    if (!worker_->Take(scanned)) return;

    results_.swap(scanned);
    MergeDetections(results_);

    debouncer_.Update(results_, debounceMs_);
    for (size_t i = 0; i < results_.size(); ++i) {
        if (!results_[i].fresh) continue;
        HistoryEntry e;
        e.time = NowTimeString();
        e.type = results_[i].type;
        e.data = results_[i].data;
        history_.push_back(e);
        newEvents_.push_back(e);
        if (history_.size() > 200) history_.pop_front();
    }

    const bool has = !results_.empty();
    if (!has && hadDetection_) {
        HistoryEntry e;
        e.time = NowTimeString();
        e.type = "INFO";
        e.data = "未发现条码 / 二维码";
        newEvents_.push_back(e);
    }
    hadDetection_ = has;
}

std::vector<HistoryEntry> CameraSession::TakeNewEvents()
{
    std::vector<HistoryEntry> out;
    out.swap(newEvents_);
    return out;
}

void CameraSession::AttachSnapshotPath(int backIndex, const std::string& path)
{
    if (backIndex < 0 || (size_t)backIndex >= history_.size()) return;
    history_[history_.size() - 1 - (size_t)backIndex].snapshotPath = path;
}
