// Thin C ABI bridge around Qualcomm QIR SDK's QrbInferenceManager
// (ros-jazzy-qrb-inference-manager) for Python ctypes on IQ9.
// Compile on IQ9:
//   g++ -O3 -shared -fPIC -I/opt/ros/jazzy/include qrb_vision_bridge.cpp \
//     -L/opt/ros/jazzy/lib -lqrb_inference_manager -Wl,-rpath,/opt/ros/jazzy/lib \
//     -o libqrb_vision_bridge.so
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <memory>
#include <string>
#include <vector>

#include "qrb_inference_manager.hpp"

extern "C" {

void* qrb_vis_init(const char* model_path, const char* backend_option) {
    try {
        std::string mpath = model_path ? model_path : "";
        std::string bopt = backend_option ? backend_option : "";
        auto* mgr = new qrb::inference_mgr::QrbInferenceManager(mpath, bopt);
        return mgr;
    } catch (const std::exception& e) {
        fprintf(stderr, "[qrb_vision_bridge] init exception: %s\n", e.what());
        return nullptr;
    } catch (...) {
        fprintf(stderr, "[qrb_vision_bridge] init unknown exception\n");
        return nullptr;
    }
}

int qrb_vis_run(void* handle, const uint8_t* in_ptr, size_t in_bytes, uint8_t* out_ptr, size_t out_bytes) {
    auto* mgr = static_cast<qrb::inference_mgr::QrbInferenceManager*>(handle);
    if (!mgr || !in_ptr || !out_ptr) return -1;

    std::vector<uint8_t> in_vec(in_ptr, in_ptr + in_bytes);
    if (!mgr->inference_execute(in_vec)) {
        fprintf(stderr, "[qrb_vision_bridge] inference_execute failed\n");
        return -2;
    }
    auto outs = mgr->get_output_tensors();
    if (outs.empty()) {
        fprintf(stderr, "[qrb_vision_bridge] empty output tensors\n");
        return -3;
    }
    const auto& t0 = outs[0];
    if (t0.output_tensor_data.size() != out_bytes) {
        fprintf(stderr, "[qrb_vision_bridge] output size mismatch: got %zu expected %zu\n",
                t0.output_tensor_data.size(), out_bytes);
        return -4;
    }
    memcpy(out_ptr, t0.output_tensor_data.data(), out_bytes);
    return 0;
}

void qrb_vis_destroy(void* handle) {
    auto* mgr = static_cast<qrb::inference_mgr::QrbInferenceManager*>(handle);
    delete mgr;
}

}  // extern "C"
