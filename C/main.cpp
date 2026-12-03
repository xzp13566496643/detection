#include <rknn_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
void check(int status, const char* operation) {
    if (status != RKNN_SUCC)
        throw std::runtime_error(std::string(operation) + " returned " + std::to_string(status));
}

class Model {
    rknn_context ctx_{};
public:
    std::vector<rknn_tensor_attr> attrs;
    Model(const std::string& path, rknn_core_mask core, int size,
          std::initializer_list<std::array<uint32_t, 3>> shapes) {
        require(std::filesystem::is_regular_file(path), "Missing model: " + path);
        check(rknn_init(&ctx_, const_cast<char*>(path.c_str()), 0, 0, nullptr), "rknn_init");
        try {
            check(rknn_set_core_mask(ctx_, core), "rknn_set_core_mask");
            rknn_input_output_num io{};
            check(rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)), "query IO count");
            require(io.n_input == 1 && io.n_output == shapes.size(), "Unexpected IO count: " + path);
            rknn_tensor_attr input{};
            check(rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input, sizeof(input)), "query input");
            const auto s = static_cast<uint32_t>(size);
            const bool nchw = input.fmt == RKNN_TENSOR_NCHW &&
                              input.dims[1] == 3 && input.dims[2] == s && input.dims[3] == s;
            const bool nhwc = input.fmt == RKNN_TENSOR_NHWC &&
                              input.dims[1] == s && input.dims[2] == s && input.dims[3] == 3;
            require(input.n_dims == 4 && input.dims[0] == 1 && (nchw || nhwc), "Unexpected input: " + path);
            uint32_t idx = 0;
            for (const auto& expected : shapes) {
                rknn_tensor_attr a{};
                a.index = idx++;
                check(rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &a, sizeof(a)), "query output");
                require(a.n_dims == 4 && a.fmt == RKNN_TENSOR_NCHW && a.dims[0] == 1 &&
                        std::equal(expected.begin(), expected.end(), a.dims + 1),
                        "Unexpected NCHW output " + std::to_string(a.index) + ": " + path);
                attrs.push_back(a);
            }
        } catch (...) {
            rknn_destroy(ctx_);
            throw;
        }
    }
    Model(const Model&) = delete;
    ~Model() { rknn_destroy(ctx_); }

    template<class Decode>
    void infer(const cv::Mat& rgb, bool as_float, Decode decode, double& infer_ms, double& post_ms) {
        const auto begin = Clock::now();
        require(rgb.type() == CV_8UC3 && rgb.isContinuous(), "Expected contiguous RGB uint8");
        rknn_input input{};
        input.buf = rgb.data;
        input.size = rgb.total() * rgb.elemSize();
        input.type = RKNN_TENSOR_UINT8;
        input.fmt = RKNN_TENSOR_NHWC;
        check(rknn_inputs_set(ctx_, 1, &input), "rknn_inputs_set");
        check(rknn_run(ctx_, nullptr), "rknn_run");
        std::array<rknn_output, 9> out{};
        const auto count = static_cast<uint32_t>(attrs.size());
        for (uint32_t i = 0; i < count; ++i) {
            out[i].index = i;
            out[i].want_float = as_float;
        }
        check(rknn_outputs_get(ctx_, count, out.data(), nullptr), "rknn_outputs_get");
        struct Release {
            rknn_context ctx;
            uint32_t count;
            rknn_output* out;
            ~Release() { rknn_outputs_release(ctx, count, out); }
        } guard{ctx_, count, out.data()};
        infer_ms = ms(begin);
        const auto post = Clock::now();
        for (uint32_t i = 0; i < count; ++i)
            require(out[i].buf && out[i].size == attrs[i].n_elems * (as_float ? sizeof(float) : 1),
                    "Unexpected returned output buffer size");
        decode(out);
        post_ms = ms(post);
    }
};

struct Timing { double pre{}, infer{}, post{}; };
struct Box { float x1, y1, x2, y2, score; int cls; };
struct Detection { uint64_t id{}; Timing t; std::vector<Box> boxes; };
struct Semantic { uint64_t id{}; Timing t; cv::Mat labels; };

float iou(const Box& a, const Box& b) {
    const float inter = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1)) *
                        std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    return inter / std::max(1e-9f, (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - inter);
}

class Detector {
    Model model_;
    cv::Mat resized_, padded_, rgb_;
    std::vector<Box> candidates_;
    float conf_, iou_;
public:
    Detector(const std::string& path, float conf, float nms)
        : model_(path, RKNN_NPU_CORE_0, 640,
                 {{64,80,80},{80,80,80},{1,80,80},{64,40,40},{80,40,40},{1,40,40},
                  {64,20,20},{80,20,20},{1,20,20}}), conf_(conf), iou_(nms) {}
    Detection run(uint64_t id, const cv::Mat& frame) {
        Detection result;
        result.id = id;
        const auto start = Clock::now();
        const double scale = std::min(640.0 / frame.cols, 640.0 / frame.rows);
        const int w = std::max(1, static_cast<int>(std::nearbyint(frame.cols * scale)));
        const int h = std::max(1, static_cast<int>(std::nearbyint(frame.rows * scale)));
        const int left = (640-w)/2, top = (640-h)/2;
        cv::resize(frame, resized_, {w,h});
        cv::copyMakeBorder(resized_, padded_, top, 640-h-top, left, 640-w-left, cv::BORDER_CONSTANT);
        cv::cvtColor(padded_, rgb_, cv::COLOR_BGR2RGB);
        result.t.pre = ms(start);
        model_.infer(rgb_, true, [&](const auto& out) {
            candidates_.clear();
            for (int level = 0; level < 3; ++level) {
                const int grid = 80 >> level, stride = 8 << level, n = grid * grid;
                const auto* reg = static_cast<const float*>(out[3*level].buf);
                const auto* cls = static_cast<const float*>(out[3*level+1].buf);
                const auto* sum = static_cast<const float*>(out[3*level+2].buf);
                for (int k = 0; k < n; ++k) {
                    if (!(sum[k] >= conf_)) continue;
                    int best = 0;
                    float score = cls[k];
                    for (int c = 1; c < 80; ++c)
                        if (cls[c*n+k] > score) { score = cls[c*n+k]; best = c; }
                    if (!std::isfinite(score) || score < conf_) continue;
                    float d[4]{};
                    for (int side = 0; side < 4; ++side) {
                        const float* bins = reg + side*16*n + k;
                        float peak = bins[0];
                        for (int b = 1; b < 16; ++b) peak = std::max(peak, bins[b*n]);
                        float norm = 0, weighted = 0;
                        for (int b = 0; b < 16; ++b) {
                            const float v = std::exp(bins[b*n] - peak);
                            norm += v;
                            weighted += b * v;
                        }
                        d[side] = weighted / norm;
                    }
                    const float x = k % grid + .5f, y = k / grid + .5f;
                    auto restore = [&](float v, int pad, int limit) {
                        return std::clamp(static_cast<float>((v * stride - pad) / scale), 0.f,
                                          static_cast<float>(limit));
                    };
                    Box b{restore(x-d[0],left,frame.cols), restore(y-d[1],top,frame.rows),
                          restore(x+d[2],left,frame.cols), restore(y+d[3],top,frame.rows), score, best};
                    if (b.x2 > b.x1 && b.y2 > b.y1) candidates_.push_back(b);
                }
            }
            std::stable_sort(candidates_.begin(), candidates_.end(),
                             [](const Box& a, const Box& b) { return a.score > b.score; });
            for (const auto& b : candidates_) {
                if (result.boxes.size() >= 100) break;
                if (std::none_of(result.boxes.begin(), result.boxes.end(), [&](const Box& a) {
                    return a.cls == b.cls && iou(a,b) > iou_;
                })) result.boxes.push_back(b);
            }
        }, result.t.infer, result.t.post);
        return result;
    }
};

class Segmenter {
    Model model_;
    cv::Mat rgb_, resized_, best_;
    bool raw_;
    template<class T>
    void argmax(const T* logits, cv::Mat& labels) {
        // Walk contiguous NCHW planes, retaining the first class on ties.
        constexpr int n = 512 * 512;
        auto* ids = labels.ptr<uint8_t>();
        best_.create(512, 512, cv::traits::Type<T>::value);
        auto* best = best_.ptr<T>();
        std::copy_n(logits, n, best);
        std::fill_n(ids, n, uint8_t{0});
        for (int c = 1; c < 19; ++c) {
            const auto* plane = logits + c*n;
            for (int i = 0; i < n; ++i) {
                if (plane[i] > best[i]) { best[i] = plane[i]; ids[i] = c; }
            }
        }
    }
public:
    Segmenter(const std::string& path, bool float_output)
        : model_(path, RKNN_NPU_CORE_1, 512, {{19,512,512}}),
          raw_(!float_output && model_.attrs[0].type == RKNN_TENSOR_INT8 &&
               model_.attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC &&
               model_.attrs[0].scale > 0.f) {
        std::cout << "Semantic output: " << (raw_ ? "INT8 argmax" : "FP32 argmax") << '\n';
    }
    Semantic run(uint64_t id, const cv::Mat& frame) {
        Semantic result;
        result.id = id;
        const auto start = Clock::now();
        cv::resize(frame, resized_, {512,512});
        cv::cvtColor(resized_, rgb_, cv::COLOR_BGR2RGB);
        result.t.pre = ms(start);
        model_.infer(rgb_, !raw_, [&](const auto& out) {
            result.labels.create(512, 512, CV_8UC1);
            if (raw_) argmax(static_cast<const int8_t*>(out[0].buf), result.labels);
            else argmax(static_cast<const float*>(out[0].buf), result.labels);
        }, result.t.infer, result.t.post);
        return result;
    }
};

template<class Result>
class Worker {
    std::mutex mutex_;
    std::condition_variable ready_;
    std::packaged_task<Result()> task_;
    bool stop_{};
    std::thread thread_{[this] {
        for (;;) {
            std::packaged_task<Result()> next;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [&] { return stop_ || task_.valid(); });
                if (stop_ && !task_.valid()) return;
                next = std::move(task_);
            }
            next();
        }
    }};
public:
    template<class F>
    std::future<Result> submit(F fn) {
        std::packaged_task<Result()> task(std::move(fn));
        auto future = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            require(!task_.valid(), "Worker queue already full");
            task_ = std::move(task);
        }
        ready_.notify_one();
        return future;
    }
    ~Worker() {
        { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
        ready_.notify_one();
        thread_.join();
    }
};

struct Frame { uint64_t id{}; cv::Mat image; Clock::time_point captured; };
class Camera {
    cv::VideoCapture caps_;
    std::mutex mutex_;
    std::condition_variable ready_;
    Frame latest_;
    bool stop_{}, failed_{};
    uint64_t dropped_{};
    std::thread thread_;
public:
    Camera(const std::string& device, int w, int h) {
        const std::string pipeline = "v4l2src device=" + device + " io-mode=4 ! "
            "video/x-raw,format=NV12,width=" + std::to_string(w) + ",height=" + std::to_string(h) +
            " ! videoconvert ! video/x-raw,format=BGR ! appsink sync=false max-buffers=1 drop=true";
        require(caps_.open(pipeline, cv::CAP_GSTREAMER), "Cannot open camera: " + device);
        thread_ = std::thread([this] {
            uint64_t sequence = 0;
            try {
                for (;;) {
                    // A fresh Mat owns each frame. Readers keep it alive by reference count.
                    cv::Mat image;
                    const bool ok = caps_.read(image);
                    const auto instant = Clock::now();
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        if (stop_) break;
                        if (!ok || image.empty()) { failed_ = true; break; }
                        dropped_ += !latest_.image.empty();
                        latest_ = {++sequence, std::move(image), instant};
                    }
                    ready_.notify_one();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                failed_ = true;
            }
            ready_.notify_one();
        });
    }
    Frame take() {
        std::unique_lock<std::mutex> lock(mutex_);
        require(ready_.wait_for(lock, std::chrono::seconds(5),
                               [&] { return failed_ || !latest_.image.empty(); }), "Camera timed out");
        require(!failed_, "Camera read failed");
        Frame frame = std::move(latest_);
        latest_ = {};
        return frame;
    }
    uint64_t dropped() {
        std::lock_guard<std::mutex> lock(mutex_);
        return dropped_;
    }
    ~Camera() {
        { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
        thread_.join();
    }
};

constexpr const char* coco[] = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
    "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush"
};

void render(const cv::Mat& frame, const Detection& det, const Semantic& seg, double alpha,
            cv::Mat& small, cv::Mat& colors, cv::Mat& result) {
    static const cv::Vec3b bgr[] = {
        {128,64,128},{232,35,244},{70,70,70},{156,102,102},{153,153,190},{153,153,153},
        {30,170,250},{0,220,220},{35,142,107},{152,251,152},{180,130,70},{60,20,220},
        {0,0,255},{142,0,0},{70,0,0},{100,60,0},{100,80,0},{230,0,0},{32,11,119}
    };
    small.create(seg.labels.size(), CV_8UC3);
    const auto* ids = seg.labels.ptr<uint8_t>();
    auto* dst = small.ptr<cv::Vec3b>();
    for (size_t i = 0; i < seg.labels.total(); ++i) dst[i] = bgr[ids[i]];
    // Palette lookup commutes with nearest-neighbor, so color at 512x512 first.
    cv::resize(small, colors, frame.size(), 0, 0, cv::INTER_NEAREST);
    cv::addWeighted(frame, 1-alpha, colors, alpha, 0, result);
    for (const auto& b : det.boxes) {
        const cv::Point tl(cvRound(b.x1),cvRound(b.y1)), br(cvRound(b.x2),cvRound(b.y2));
        const cv::Scalar color(0,255,0);
        cv::rectangle(result, tl, br, color, 2);
        cv::putText(result, cv::format("%s %.2f", coco[b.cls], b.score),
                    {tl.x,std::max(20, tl.y-6)}, cv::FONT_HERSHEY_SIMPLEX, .55, color, 2);
    }
}

int main(int argc, char** argv) try {
    const auto executable = std::filesystem::canonical("/proc/self/exe");
    const auto models = executable.parent_path().parent_path() / "models";
    std::string det_path = (models / "yolo11n_640_rkopt_int8.rknn").string();
    std::string seg_path = (models / "pp_liteseg_cityscapes_rk3588_tk230_int8.rknn").string();
    std::string image, output, mask, device = "/dev/video22";
    int width = 1920, height = 1080, limit = 0, warmup = 5, threads = 1;
    float conf = .25f, nms = .6f;
    double alpha = .42;
    bool display = true, float_seg = false;
    for (int i = 1; i < argc; ++i) {
        const std::string opt = argv[i];
        auto value = [&] { require(i+1 < argc, "Missing value for " + opt); return argv[++i]; };
        if (opt == "--det-model") det_path = value();
        else if (opt == "--seg-model") seg_path = value();
        else if (opt == "--device") device = value();
        else if (opt == "--width") width = std::stoi(value());
        else if (opt == "--height") height = std::stoi(value());
        else if (opt == "--frames") limit = std::stoi(value());
        else if (opt == "--warmup") warmup = std::stoi(value());
        else if (opt == "--cv-threads") threads = std::stoi(value());
        else if (opt == "--confidence") conf = std::stof(value());
        else if (opt == "--iou") nms = std::stof(value());
        else if (opt == "--alpha") alpha = std::stod(value());
        else if (opt == "--image") image = value();
        else if (opt == "--output") output = value();
        else if (opt == "--mask-output") mask = value();
        else if (opt == "--headless") display = false;
        else if (opt == "--float-seg") float_seg = true;
        else if (opt == "--help") {
            std::cout << "parallel_vision [--headless] [--device /dev/video22] [--width 1920] [--height 1080]\n"
                "  [--image FILE] [--frames N] [--warmup N] [--cv-threads N]\n"
                "  [--output IMAGE] [--mask-output PNG] [--alpha 0.42] [--confidence 0.25] [--iou 0.6]\n"
                "  [--det-model RKNN] [--seg-model RKNN] [--float-seg]\n"
                "  q / Esc exits the live window. Ctrl+C stops a headless run.\n";
            return 0;
        } else throw std::runtime_error("Unknown option: " + opt);
    }
    const auto unit = [](double x) { return x >= 0 && x <= 1; };
    require(width > 0 && height > 0 && limit >= 0 && warmup >= 0 && threads > 0 &&
            unit(alpha) && unit(conf) && unit(nms), "Invalid option value");
    require(device.rfind("/dev/video", 0) == 0 && device.size() > 10 &&
            device.find_first_not_of("0123456789", 10) == std::string::npos,
            "Expected V4L2 device /dev/videoN");
    cv::setNumThreads(threads);
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
    Detector detector(det_path, conf, nms);
    Segmenter segmenter(seg_path, float_seg);
    Worker<Detection> det_worker;
    Worker<Semantic> seg_worker;
    std::unique_ptr<Camera> camera;
    cv::Mat still;
    if (image.empty()) camera = std::make_unique<Camera>(device, width, height);
    else {
        still = cv::imread(image);
        require(!still.empty(), "Cannot read image: " + image);
        if (!limit) limit = 1;
    }

    cv::Mat small, colors, canvas, last_mask;
    std::array<double, 9> sums{};
    const char* names[] = {"det_pre", "det_rknn", "det_post", "seg_pre", "seg_rknn", "seg_post",
                           "parallel", "fusion", "full"};
    std::vector<double> compute_samples, full_samples;
    uint64_t processed = 0, sequence = 0;
    double capture_sum = 0;
    for (int warm = 0; !interrupted && (!limit || processed < static_cast<uint64_t>(limit));) {
        const Frame frame = camera ? camera->take() : Frame{++sequence, still, Clock::now()};
        const auto start = Clock::now();
        auto det_future = det_worker.submit([&detector, frame] { return detector.run(frame.id, frame.image); });
        auto seg_future = seg_worker.submit([&segmenter, frame] { return segmenter.run(frame.id, frame.image); });
        auto det = det_future.get();
        auto seg = seg_future.get();
        require(det.id == frame.id && seg.id == frame.id, "Frame ID mismatch");
        if (warm < warmup) { ++warm; continue; }
        const double compute = ms(start);
        const auto fusion = Clock::now();
        render(frame.image, det, seg, alpha, small, colors, canvas);
        const double draw = ms(fusion), full = ms(start);
        capture_sum += ms(frame.captured);
        const std::array<double, 9> times{det.t.pre,det.t.infer,det.t.post,seg.t.pre,seg.t.infer,
                                         seg.t.post,compute,draw,full};
        for (size_t j = 0; j < times.size(); ++j) sums[j] += times[j];
        if (limit) { compute_samples.push_back(compute); full_samples.push_back(full); }
        ++processed;
        if (!mask.empty()) last_mask = std::move(seg.labels);
        if (processed == 1 || processed % 30 == 0) {
            std::cout << "frame=" << frame.id << " det=" << det.boxes.size()
                      << " parallel_ms=" << compute << " fusion_ms=" << draw
                      << " full_ms=" << full << " dropped=" << (camera ? camera->dropped() : 0)
                      << std::endl;
            if (!camera && processed == 1)
                for (const auto& b : det.boxes)
                    std::cout << "box " << b.cls << ' ' << b.score << ' ' << b.x1 << ' ' << b.y1
                              << ' ' << b.x2 << ' ' << b.y2 << '\n';
        }
        if (display) {
            cv::imshow("YOLO11 C0 + PP-LiteSeg C1", canvas);
            const int key = cv::waitKey(1);
            if (key == 'q' || key == 27) break;
        }
    }
    if (processed) {
        if (!output.empty()) require(cv::imwrite(output, canvas), "Failed to save overlay");
        if (!mask.empty()) require(cv::imwrite(mask, last_mask), "Failed to save class IDs");
        std::cout << std::fixed << std::setprecision(2) << "frames=" << processed;
        for (size_t j = 0; j < sums.size(); ++j) std::cout << ' ' << names[j] << "_mean_ms=" << sums[j]/processed;
        std::cout << " capture_to_render_mean_ms=" << capture_sum/processed
                  << " fps_from_full_mean=" << 1000*processed/sums.back()
                  << " dropped=" << (camera ? camera->dropped() : 0) << '\n';
        auto p95 = [](std::vector<double>& samples) {
            std::sort(samples.begin(), samples.end());
            return samples[static_cast<size_t>(std::ceil(.95*samples.size()))-1];
        };
        if (limit) std::cout << "parallel_p95_ms=" << p95(compute_samples)
                             << " full_p95_ms=" << p95(full_samples) << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
