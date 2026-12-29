#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "lib_mem_dmabuf/dmabuf.hpp"
#include "qrb_ros_transport_image_type/image.hpp"
#include "rclcpp/rclcpp.hpp"

namespace fs = std::filesystem;

namespace {

struct CamConfig {
  std::string name;
  std::string path;
  std::string topic;
  std::string fourcc;
};

std::string run_cmd(const std::string & cmd) {
  std::string out;
  FILE * fp = popen(cmd.c_str(), "r");
  if (!fp) return out;
  char buf[512];
  while (fgets(buf, sizeof(buf), fp)) {
    out += buf;
  }
  pclose(fp);
  return out;
}

std::string find_realsense_rgb() {
  std::vector<std::pair<int, std::string>> cands;
  std::regex re("video(\\d+)$");
  std::error_code ec;
  for (const auto & entry : fs::directory_iterator("/sys/class/video4linux", ec)) {
    std::string fname = entry.path().filename().string();
    std::smatch m;
    if (!std::regex_search(fname, m, re)) continue;
    int idx = std::stoi(m[1].str());
    std::ifstream ifs(entry.path() / "name");
    std::string name_line;
    std::getline(ifs, name_line);
    if (name_line.find("RealSense") != std::string::npos) {
      cands.emplace_back(idx, "/dev/" + fname);
    }
  }
  std::sort(cands.begin(), cands.end());
  for (const auto & [idx, dev] : cands) {
    (void)idx;
    std::string fmts = run_cmd("v4l2-ctl -d " + dev + " --list-formats 2>&1");
    if (fmts.find("YUYV") != std::string::npos) {
      return dev;
    }
  }
  return "";
}

std::vector<CamConfig> resolve_cameras(bool include_front = true) {
  std::vector<std::string> dabai;
  std::vector<std::string> rs;
  std::error_code ec;
  std::vector<std::string> by_id;
  for (const auto & entry : fs::directory_iterator("/dev/v4l/by-id", ec)) {
    std::string p = entry.path().string();
    if (p.size() >= 13 && p.compare(p.size() - 13, 13, "-video-index0") == 0) {
      by_id.push_back(p);
    }
  }
  std::sort(by_id.begin(), by_id.end());
  for (const auto & p : by_id) {
    if (p.find("Dabai") != std::string::npos || p.find("Sonix") != std::string::npos) {
      dabai.push_back(p);
    } else if (p.find("RealSense") != std::string::npos) {
      rs.push_back(p);
    }
  }

  std::vector<CamConfig> out;
  if (include_front) {
    std::string front = find_realsense_rgb();
    if (front.empty() && !rs.empty()) front = rs.back();
    if (!front.empty()) {
      out.push_back({"mid", front, "/mid_camera/color/image_raw", "YUYV"});
    }
  }
  const char * swap_env = std::getenv("SWAP_WRIST_CAMS");
  bool swap_wrist = (swap_env && std::string(swap_env) == "1");
  if (dabai.size() >= 2) {
    out.push_back({"left", swap_wrist ? dabai[0] : dabai[1], "/left_camera/color/image_raw", "MJPG"});
    out.push_back({"right", swap_wrist ? dabai[1] : dabai[0], "/right_camera/color/image_raw", "MJPG"});
  } else if (!dabai.empty()) {
    out.push_back({"right", dabai[0], "/right_camera/color/image_raw", "MJPG"});
  }
  return out;
}

class QrbUsbCamNode : public rclcpp::Node {
public:
  explicit QrbUsbCamNode(const rclcpp::NodeOptions & opts, bool include_front = true)
  : Node("qrb_usb_cam_node", opts) {
    auto cams = resolve_cameras(include_front);
    for (const auto & cfg : cams) {
      RCLCPP_INFO(get_logger(), "Resolved camera %-5s -> %s (%s)",
                  cfg.name.c_str(), cfg.path.c_str(), cfg.topic.c_str());
      auto pub = create_publisher<qrb_ros::transport::type::Image>(cfg.topic, 1);
      pubs_.push_back(pub);
      threads_.emplace_back(&QrbUsbCamNode::capture_loop, this, cfg, pub);
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    if (cams.empty()) {
      RCLCPP_WARN(get_logger(), "No USB cameras found under /dev/v4l");
    }
  }

  ~QrbUsbCamNode() override {
    stop_.store(true);
    for (auto & t : threads_) {
      if (t.joinable()) t.join();
    }
  }

private:
  void capture_loop(
      CamConfig cfg,
      rclcpp::Publisher<qrb_ros::transport::type::Image>::SharedPtr pub) {
    cv::VideoCapture cap;
    int fails = 0;
    const auto period = std::chrono::milliseconds(66);  // ~15 Hz
    const std::size_t frame_bytes = 640u * 480u * 3u;

    while (rclcpp::ok() && !stop_.load()) {
      if (!cap.isOpened()) {
        cap.open(cfg.path, cv::CAP_V4L2);
        if (cap.isOpened()) {
          cap.set(cv::CAP_PROP_FOURCC,
                  cv::VideoWriter::fourcc(cfg.fourcc[0], cfg.fourcc[1], cfg.fourcc[2], cfg.fourcc[3]));
          cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
          cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
          cap.set(cv::CAP_PROP_FPS, 15.0);
          cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
        } else {
          std::this_thread::sleep_for(std::chrono::seconds(1));
          continue;
        }
      }

      auto t0 = std::chrono::steady_clock::now();
      cv::Mat bgr;
      if (!cap.read(bgr) || bgr.empty()) {
        fails++;
        auto elapsed = std::chrono::steady_clock::now() - t0;
        if (elapsed > std::chrono::milliseconds(1500) || fails >= 5) {
          RCLCPP_WARN(get_logger(), "Camera %s read failed (fails=%d), reopening...",
                      cfg.name.c_str(), fails);
          cap.release();
          fails = 0;
          std::this_thread::sleep_for(std::chrono::milliseconds(500));
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        continue;
      }
      fails = 0;

      if (bgr.cols != 640 || bgr.rows != 480) {
        cv::resize(bgr, bgr, cv::Size(640, 480));
      }
      cv::Mat rgb;
      cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

      auto dmabuf = lib_mem_dmabuf::DmaBuffer::alloc(frame_bytes, "/dev/dma_heap/system");
      if (!dmabuf || !dmabuf->map()) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                             "DmaBuffer alloc/map failed for %s", cfg.name.c_str());
        continue;
      }
      if (!dmabuf->sync_start()) {
        // best-effort sync
      }
      if (rgb.isContinuous()) {
        std::memcpy(dmabuf->addr(), rgb.data, frame_bytes);
      } else {
        for (int r = 0; r < 480; ++r) {
          std::memcpy(static_cast<uint8_t *>(dmabuf->addr()) + r * 640 * 3,
                      rgb.ptr(r), 640 * 3);
        }
      }
      dmabuf->sync_end();
      dmabuf->unmap();

      auto msg = std::make_unique<qrb_ros::transport::type::Image>();
      msg->header.stamp = now();
      msg->header.frame_id = cfg.name;
      msg->width = 640;
      msg->height = 480;
      msg->encoding = "rgb8";
      msg->dmabuf = std::move(dmabuf);
      pub->publish(std::move(msg));

      auto dt = std::chrono::steady_clock::now() - t0;
      if (dt < period) {
        std::this_thread::sleep_for(period - dt);
      }
    }
    if (cap.isOpened()) cap.release();
  }

  std::atomic<bool> stop_{false};
  std::vector<rclcpp::Publisher<qrb_ros::transport::type::Image>::SharedPtr> pubs_;
  std::vector<std::thread> threads_;
};

class QrbDmabufPrepNode : public rclcpp::Node {
public:
  explicit QrbDmabufPrepNode(const rclcpp::NodeOptions & opts)
  : Node("qrb_dmabuf_prep_node", opts) {
    const std::vector<std::pair<std::string, std::string>> topics = {
      {"mid", "/mid_camera/color/image_raw"},
      {"left", "/left_camera/color/image_raw"},
      {"right", "/right_camera/color/image_raw"},
    };
    for (const auto & [cam, topic] : topics) {
      stats_[cam] = {-1, 0};
      auto sub = create_subscription<qrb_ros::transport::type::Image>(
          topic, 1,
          [this, cam](std::shared_ptr<const qrb_ros::transport::type::Image> msg) {
            if (!msg || !msg->dmabuf || msg->dmabuf->fd() < 0) return;
            std::lock_guard<std::mutex> lk(mu_);
            stats_[cam].first = msg->dmabuf->fd();
            stats_[cam].second += 1;
          });
      subs_.push_back(sub);
    }
    timer_ = create_wall_timer(std::chrono::seconds(5), [this]() {
      std::lock_guard<std::mutex> lk(mu_);
      RCLCPP_INFO(
          get_logger(),
          "[QRB-ZeroCopy] mid(fd=%d,n=%lu) left(fd=%d,n=%lu) right(fd=%d,n=%lu)",
          stats_["mid"].first, stats_["mid"].second,
          stats_["left"].first, stats_["left"].second,
          stats_["right"].first, stats_["right"].second);
    });
  }

private:
  std::mutex mu_;
  std::map<std::string, std::pair<int, unsigned long>> stats_;
  std::vector<rclcpp::Subscription<qrb_ros::transport::type::Image>::SharedPtr> subs_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace

int main(int argc, char ** argv) {
  bool include_front = true;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--no-front") {
      include_front = false;
    }
  }
  rclcpp::init(argc, argv);
  rclcpp::NodeOptions opts;
  opts.use_intra_process_comms(true);

  auto cam_node = std::make_shared<QrbUsbCamNode>(opts, include_front);
  auto prep_node = std::make_shared<QrbDmabufPrepNode>(opts);

  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 4);
  exec.add_node(cam_node);
  exec.add_node(prep_node);
  exec.spin();

  rclcpp::shutdown();
  return 0;
}
