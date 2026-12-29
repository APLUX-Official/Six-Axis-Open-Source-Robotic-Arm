// Lightweight in-process QNN HTP context binary runner for IQ9 (Python ctypes ABI).
// Compile on IQ9:
//   g++ -O3 -shared -fPIC -I/usr/include/QNN qnn_runner.cpp -ldl -o libqnn_runner.so
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "QnnBackend.h"
#include "QnnCommon.h"
#include "QnnContext.h"
#include "QnnDevice.h"
#include "QnnGraph.h"
#include "QnnInterface.h"
#include "QnnLog.h"
#include "QnnMem.h"
#include "QnnTypes.h"
#include "lib_mem_dmabuf/dmabuf.hpp"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "System/QnnSystemContext.h"
#include "System/QnnSystemInterface.h"

namespace {

static void qnnLogCb(const char* fmt, QnnLog_Level_t level, uint64_t /*ts*/, va_list args) {
    if (level > QNN_LOG_LEVEL_WARN) return;
    fprintf(stderr, "[QNN %d] ", (int)level);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
}

struct TensorSpec {
    std::string name;
    Qnn_DataType_t dataType;
    uint32_t rank;
    std::vector<uint32_t> dims;
    size_t nbytes;
    Qnn_Tensor_t templateTensor;
};

static size_t dtypeBytes(Qnn_DataType_t dt) {
    switch (dt) {
        case QNN_DATATYPE_FLOAT_16:
        case QNN_DATATYPE_INT_16:
        case QNN_DATATYPE_UINT_16:
        case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_SFIXED_POINT_16:
        case QNN_DATATYPE_BFLOAT_16:
            return 2;
        case QNN_DATATYPE_FLOAT_32:
        case QNN_DATATYPE_INT_32:
        case QNN_DATATYPE_UINT_32:
            return 4;
        case QNN_DATATYPE_FLOAT_64:
        case QNN_DATATYPE_INT_64:
        case QNN_DATATYPE_UINT_64:
            return 8;
        case QNN_DATATYPE_INT_8:
        case QNN_DATATYPE_UINT_8:
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_BOOL_8:
            return 1;
        default:
            return 0;
    }
}

static TensorSpec parseTensor(const Qnn_Tensor_t& src) {
    TensorSpec ts;
    memset(&ts.templateTensor, 0, sizeof(ts.templateTensor));
    ts.templateTensor.version = src.version;

    uint32_t rank = 0;
    uint32_t* dims = nullptr;
    const char* name = nullptr;
    Qnn_DataType_t dt = QNN_DATATYPE_UNDEFINED;

    if (src.version == QNN_TENSOR_VERSION_1) {
        name = src.v1.name;
        dt = src.v1.dataType;
        rank = src.v1.rank;
        dims = src.v1.dimensions;
        ts.templateTensor.v1 = src.v1;
        ts.templateTensor.v1.clientBuf = QNN_CLIENT_BUFFER_INIT;
        ts.templateTensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
    } else if (src.version == QNN_TENSOR_VERSION_2) {
        name = src.v2.name;
        dt = src.v2.dataType;
        rank = src.v2.rank;
        dims = src.v2.dimensions;
        ts.templateTensor.v2 = src.v2;
        ts.templateTensor.v2.clientBuf = QNN_CLIENT_BUFFER_INIT;
        ts.templateTensor.v2.memType = QNN_TENSORMEMTYPE_RAW;
    }
    ts.name = name ? name : "";
    ts.dataType = dt;
    ts.rank = rank;
    ts.dims.assign(dims, dims + rank);
    size_t elem = 1;
    for (uint32_t i = 0; i < rank; ++i) elem *= dims[i];
    ts.nbytes = elem * dtypeBytes(dt);
    return ts;
}

static void setTensorBuf(Qnn_Tensor_t& t, uint32_t* dims_ptr, void* ptr, uint32_t nbytes) {
    if (t.version == QNN_TENSOR_VERSION_1) {
        t.v1.dimensions = dims_ptr;
        t.v1.memType = QNN_TENSORMEMTYPE_RAW;
        t.v1.clientBuf.data = ptr;
        t.v1.clientBuf.dataSize = nbytes;
    } else if (t.version == QNN_TENSOR_VERSION_2) {
        t.v2.dimensions = dims_ptr;
        t.v2.memType = QNN_TENSORMEMTYPE_RAW;
        t.v2.clientBuf.data = ptr;
        t.v2.clientBuf.dataSize = nbytes;
    }
}

struct GraphHandle {
    Qnn_ContextHandle_t context = nullptr;
    Qnn_GraphHandle_t graph = nullptr;
    std::string graphName;
    std::vector<TensorSpec> inputs;
    std::vector<TensorSpec> outputs;
    std::unordered_map<std::string, size_t> inIndex;
    std::unordered_map<std::string, size_t> outIndex;
    std::shared_ptr<lib_mem_dmabuf::DmaBuffer> inDmaBuf;
    Qnn_MemHandle_t inMemHandle = nullptr;
};

struct RunnerState {
    void* htpLib = nullptr;
    void* sysLib = nullptr;
    QNN_INTERFACE_VER_TYPE qnn = {};
    QNN_SYSTEM_INTERFACE_VER_TYPE sys = {};
    Qnn_LogHandle_t log = nullptr;
    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;
    QnnHtpDevice_PerfInfrastructure_t perfInfra = {};
    uint32_t powerConfigId = 0;
    bool hasPowerConfig = false;
    std::vector<std::unique_ptr<GraphHandle>> graphs;
};

}  // namespace

extern "C" {

void* qnn_runner_init_device(const char* htp_so_path, const char* sys_so_path, int device_id) {
    auto* st = new RunnerState();
    st->htpLib = dlopen(htp_so_path, RTLD_NOW | RTLD_LOCAL);
    if (!st->htpLib) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", htp_so_path, dlerror());
        delete st;
        return nullptr;
    }
    st->sysLib = dlopen(sys_so_path, RTLD_NOW | RTLD_LOCAL);
    if (!st->sysLib) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", sys_so_path, dlerror());
        dlclose(st->htpLib);
        delete st;
        return nullptr;
    }

    using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto getProv = (GetProvidersFn)dlsym(st->htpLib, "QnnInterface_getProviders");
    if (!getProv) {
        fprintf(stderr, "dlsym QnnInterface_getProviders failed\n");
        delete st;
        return nullptr;
    }
    const QnnInterface_t** provs = nullptr;
    uint32_t nProvs = 0;
    if (getProv(&provs, &nProvs) != QNN_SUCCESS || nProvs == 0) {
        fprintf(stderr, "QnnInterface_getProviders failed\n");
        delete st;
        return nullptr;
    }
    st->qnn = provs[0]->QNN_INTERFACE_VER_NAME;

    using GetSysProvidersFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
    auto getSysProv = (GetSysProvidersFn)dlsym(st->sysLib, "QnnSystemInterface_getProviders");
    if (!getSysProv) {
        fprintf(stderr, "dlsym QnnSystemInterface_getProviders failed\n");
        delete st;
        return nullptr;
    }
    const QnnSystemInterface_t** sysProvs = nullptr;
    uint32_t nSysProvs = 0;
    if (getSysProv(&sysProvs, &nSysProvs) != QNN_SUCCESS || nSysProvs == 0) {
        fprintf(stderr, "QnnSystemInterface_getProviders failed\n");
        delete st;
        return nullptr;
    }
    st->sys = sysProvs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    if (st->qnn.logCreate) {
        st->qnn.logCreate(qnnLogCb, QNN_LOG_LEVEL_WARN, &st->log);
    }
    if (st->qnn.backendCreate(st->log, nullptr, &st->backend) != QNN_SUCCESS) {
        fprintf(stderr, "QnnBackend_create failed\n");
        delete st;
        return nullptr;
    }
    if (st->qnn.deviceCreate) {
        if (device_id == 0) {
            Qnn_ErrorHandle_t derr = st->qnn.deviceCreate(st->log, nullptr, &st->device);
            if (derr != QNN_SUCCESS) {
                fprintf(stderr, "QnnDevice_create failed: %lu\n", (unsigned long)derr);
                delete st;
                return nullptr;
            }
        } else {
            QnnHtpDevice_CustomConfig_t archCfg = {};
            archCfg.option = QNN_HTP_DEVICE_CONFIG_OPTION_ARCH;
            archCfg.arch.deviceId = (uint32_t)device_id;
            archCfg.arch.arch = QNN_HTP_DEVICE_ARCH_V73;
            QnnHtpDevice_CustomConfig_t pdCfg = {};
            pdCfg.option = QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD;
            pdCfg.useSignedProcessDomain.deviceId = (uint32_t)device_id;
            pdCfg.useSignedProcessDomain.useSignedProcessDomain = false;
            QnnDevice_Config_t cfg0 = {QNN_DEVICE_CONFIG_OPTION_CUSTOM, {&archCfg}};
            QnnDevice_Config_t cfg1 = {QNN_DEVICE_CONFIG_OPTION_CUSTOM, {&pdCfg}};
            const QnnDevice_Config_t* devCfgs[] = {&cfg0, &cfg1, nullptr};
            Qnn_ErrorHandle_t derr = st->qnn.deviceCreate(st->log, devCfgs, &st->device);
            if (derr != QNN_SUCCESS) {
                fprintf(stderr, "QnnDevice_create(device_id=%d) failed: %lu\n", device_id, (unsigned long)derr);
                delete st;
                return nullptr;
            }
        }
    }

    // Best-effort burst DCVS v3 power profile on HTP
    if (st->qnn.deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t infra = nullptr;
        if (st->qnn.deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra != nullptr) {
            auto* htpInfra = (const QnnHtpDevice_Infrastructure_t*)infra;
            if (htpInfra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                st->perfInfra = htpInfra->perfInfra;
                if (st->perfInfra.createPowerConfigId && st->perfInfra.setPowerConfig) {
                    if (st->perfInfra.createPowerConfigId((uint32_t)device_id, 0, &st->powerConfigId) == QNN_SUCCESS) {
                        st->hasPowerConfig = true;
                        QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                        dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
                        dcvs.dcvsV3Config.contextId = st->powerConfigId;
                        dcvs.dcvsV3Config.setDcvsEnable = 1;
                        dcvs.dcvsV3Config.dcvsEnable = 0;
                        dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
                        dcvs.dcvsV3Config.setSleepDisable = 1;
                        dcvs.dcvsV3Config.sleepDisable = 1;
                        dcvs.dcvsV3Config.setBusParams = 1;
                        dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                        dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                        dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                        dcvs.dcvsV3Config.setCoreParams = 1;
                        dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                        dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                        dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, nullptr};
                        st->perfInfra.setPowerConfig(st->powerConfigId, cfgs);
                    }
                }
            }
        }
    }
    return st;
}

void* qnn_runner_init(const char* htp_so_path, const char* sys_so_path) {
    return qnn_runner_init_device(htp_so_path, sys_so_path, 0);
}

void* qnn_runner_load_context(void* state_ptr, const char* bin_path) {
    auto* st = (RunnerState*)state_ptr;
    if (!st) return nullptr;

    FILE* fp = fopen(bin_path, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", bin_path);
        return nullptr;
    }
    fseek(fp, 0, SEEK_END);
    size_t sz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    std::vector<uint8_t> buf(sz);
    if (fread(buf.data(), 1, sz, fp) != sz) {
        fclose(fp);
        fprintf(stderr, "Failed reading %s\n", bin_path);
        return nullptr;
    }
    fclose(fp);

    QnnSystemContext_Handle_t sysCtx = nullptr;
    if (st->sys.systemContextCreate(&sysCtx) != QNN_SUCCESS) {
        fprintf(stderr, "systemContextCreate failed\n");
        return nullptr;
    }
    const QnnSystemContext_BinaryInfo_t* binInfo = nullptr;
    Qnn_ContextBinarySize_t binInfoSz = 0;
    if (st->sys.systemContextGetBinaryInfo(sysCtx, buf.data(), sz, &binInfo, &binInfoSz) != QNN_SUCCESS || !binInfo) {
        fprintf(stderr, "systemContextGetBinaryInfo failed for %s\n", bin_path);
        st->sys.systemContextFree(sysCtx);
        return nullptr;
    }

    uint32_t numGraphs = 0;
    QnnSystemContext_GraphInfo_t* graphs = nullptr;
    if (binInfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        numGraphs = binInfo->contextBinaryInfoV1.numGraphs;
        graphs = binInfo->contextBinaryInfoV1.graphs;
    } else if (binInfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        numGraphs = binInfo->contextBinaryInfoV2.numGraphs;
        graphs = binInfo->contextBinaryInfoV2.graphs;
    } else if (binInfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
        numGraphs = binInfo->contextBinaryInfoV3.numGraphs;
        graphs = binInfo->contextBinaryInfoV3.graphs;
    }
    if (numGraphs == 0 || !graphs) {
        fprintf(stderr, "No graphs in %s\n", bin_path);
        st->sys.systemContextFree(sysCtx);
        return nullptr;
    }

    auto gh = std::make_unique<GraphHandle>();
    const auto& g0 = graphs[0];
    Qnn_Tensor_t* gIn = nullptr;
    Qnn_Tensor_t* gOut = nullptr;
    uint32_t nIn = 0, nOut = 0;
    const char* gName = nullptr;
    if (g0.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
        gName = g0.graphInfoV1.graphName;
        nIn = g0.graphInfoV1.numGraphInputs;
        gIn = g0.graphInfoV1.graphInputs;
        nOut = g0.graphInfoV1.numGraphOutputs;
        gOut = g0.graphInfoV1.graphOutputs;
    } else if (g0.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
        gName = g0.graphInfoV2.graphName;
        nIn = g0.graphInfoV2.numGraphInputs;
        gIn = g0.graphInfoV2.graphInputs;
        nOut = g0.graphInfoV2.numGraphOutputs;
        gOut = g0.graphInfoV2.graphOutputs;
    } else if (g0.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
        gName = g0.graphInfoV3.graphName;
        nIn = g0.graphInfoV3.numGraphInputs;
        gIn = g0.graphInfoV3.graphInputs;
        nOut = g0.graphInfoV3.numGraphOutputs;
        gOut = g0.graphInfoV3.graphOutputs;
    }
    gh->graphName = gName ? gName : "";
    for (uint32_t i = 0; i < nIn; ++i) {
        TensorSpec ts = parseTensor(gIn[i]);
        gh->inIndex[ts.name] = gh->inputs.size();
        gh->inputs.push_back(std::move(ts));
    }
    for (uint32_t i = 0; i < nOut; ++i) {
        TensorSpec ts = parseTensor(gOut[i]);
        gh->outIndex[ts.name] = gh->outputs.size();
        gh->outputs.push_back(std::move(ts));
    }

    Qnn_ErrorHandle_t cerr = st->qnn.contextCreateFromBinary(
        st->backend, st->device, nullptr, buf.data(), sz, &gh->context, nullptr);
    st->sys.systemContextFree(sysCtx);
    if (cerr != QNN_SUCCESS) {
        fprintf(stderr, "contextCreateFromBinary failed for %s: %lu\n", bin_path, (unsigned long)cerr);
        return nullptr;
    }
    if (st->qnn.graphRetrieve(gh->context, gh->graphName.c_str(), &gh->graph) != QNN_SUCCESS) {
        fprintf(stderr, "graphRetrieve(%s) failed\n", gh->graphName.c_str());
        st->qnn.contextFree(gh->context, nullptr);
        return nullptr;
    }
    const char* use_dmabuf_env = getenv("QNN_RUNNER_USE_DMABUF");
    bool use_dmabuf = (use_dmabuf_env && strcmp(use_dmabuf_env, "1") == 0);
    if (use_dmabuf && gh->inputs.size() == 1 && st->qnn.memRegister != nullptr) {
        auto dma = lib_mem_dmabuf::DmaBuffer::alloc(gh->inputs[0].nbytes, "/dev/dma_heap/system");
        if (dma && dma->map()) {
            Qnn_MemDescriptor_t desc = QNN_MEM_DESCRIPTOR_INIT;
            desc.memShape.numDim = gh->inputs[0].rank;
            desc.memShape.dimSize = gh->inputs[0].dims.data();
            desc.memShape.shapeConfig = nullptr;
            desc.dataType = gh->inputs[0].dataType;
            desc.memType = QNN_MEM_TYPE_DMA_BUF;
            desc.dmaBufInfo.fd = dma->fd();
            desc.dmaBufInfo.data = dma->addr();
            Qnn_MemHandle_t mh = nullptr;
            Qnn_ErrorHandle_t merr = st->qnn.memRegister(gh->context, &desc, 1, &mh);
            if (merr == QNN_SUCCESS && mh != nullptr) {
                gh->inDmaBuf = std::move(dma);
                gh->inMemHandle = mh;
                fprintf(stderr, "[QNN-DMABUF] Registered DMA-BUF fd=%d size=%zu for %s\n",
                        gh->inDmaBuf->fd(), gh->inputs[0].nbytes, gh->graphName.c_str());
            } else {
                fprintf(stderr, "[QNN-DMABUF] memRegister failed for %s (err=%lu), using RAW fallback\n",
                        gh->graphName.c_str(), (unsigned long)merr);
            }
        }
    }
    GraphHandle* raw = gh.get();
    st->graphs.push_back(std::move(gh));
    return raw;
}

int qnn_runner_get_num_inputs(void* g_ptr) {
    return g_ptr ? (int)((GraphHandle*)g_ptr)->inputs.size() : -1;
}

int qnn_runner_get_num_outputs(void* g_ptr) {
    return g_ptr ? (int)((GraphHandle*)g_ptr)->outputs.size() : -1;
}

int qnn_runner_get_input_info(void* g_ptr, int idx, const char** name_out, int* dtype_out, uint64_t* nbytes_out) {
    auto* gh = (GraphHandle*)g_ptr;
    if (!gh || idx < 0 || idx >= (int)gh->inputs.size()) return -1;
    *name_out = gh->inputs[idx].name.c_str();
    *dtype_out = (int)gh->inputs[idx].dataType;
    *nbytes_out = (uint64_t)gh->inputs[idx].nbytes;
    return 0;
}

int qnn_runner_get_output_info(void* g_ptr, int idx, const char** name_out, int* dtype_out, uint64_t* nbytes_out) {
    auto* gh = (GraphHandle*)g_ptr;
    if (!gh || idx < 0 || idx >= (int)gh->outputs.size()) return -1;
    *name_out = gh->outputs[idx].name.c_str();
    *dtype_out = (int)gh->outputs[idx].dataType;
    *nbytes_out = (uint64_t)gh->outputs[idx].nbytes;
    return 0;
}

int qnn_runner_execute(void* state_ptr, void* g_ptr, void** in_ptrs, void** out_ptrs) {
    auto* st = (RunnerState*)state_ptr;
    auto* gh = (GraphHandle*)g_ptr;
    if (!st || !gh) return -1;

    std::vector<Qnn_Tensor_t> ins(gh->inputs.size());
    for (size_t i = 0; i < gh->inputs.size(); ++i) {
        ins[i] = gh->inputs[i].templateTensor;
        if (i == 0 && gh->inMemHandle != nullptr && gh->inDmaBuf && gh->inDmaBuf->addr()) {
            gh->inDmaBuf->sync_start();
            memcpy(gh->inDmaBuf->addr(), in_ptrs[0], gh->inputs[0].nbytes);
            gh->inDmaBuf->sync_end();
            if (ins[i].version == QNN_TENSOR_VERSION_1) {
                ins[i].v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
                ins[i].v1.memHandle = gh->inMemHandle;
            } else if (ins[i].version == QNN_TENSOR_VERSION_2) {
                ins[i].v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
                ins[i].v2.memHandle = gh->inMemHandle;
            }
        } else {
            setTensorBuf(ins[i], gh->inputs[i].dims.data(), in_ptrs[i], (uint32_t)gh->inputs[i].nbytes);
        }
    }
    std::vector<Qnn_Tensor_t> outs(gh->outputs.size());
    for (size_t i = 0; i < gh->outputs.size(); ++i) {
        outs[i] = gh->outputs[i].templateTensor;
        setTensorBuf(outs[i], gh->outputs[i].dims.data(), out_ptrs[i], (uint32_t)gh->outputs[i].nbytes);
    }
    Qnn_ErrorHandle_t err = st->qnn.graphExecute(
        gh->graph, ins.data(), (uint32_t)ins.size(), outs.data(), (uint32_t)outs.size(), nullptr, nullptr);
    if (err != QNN_SUCCESS) {
        fprintf(stderr, "graphExecute(%s) failed: %lu\n", gh->graphName.c_str(), (unsigned long)err);
        return (int)err;
    }
    return 0;
}

void qnn_runner_destroy(void* state_ptr) {
    auto* st = (RunnerState*)state_ptr;
    if (!st) return;
    if (st->hasPowerConfig && st->perfInfra.destroyPowerConfigId) {
        st->perfInfra.destroyPowerConfigId(st->powerConfigId);
    }
    for (auto& gh : st->graphs) {
        if (gh && gh->inMemHandle && st->qnn.memDeRegister) {
            st->qnn.memDeRegister(&gh->inMemHandle, 1);
            gh->inMemHandle = nullptr;
        }
        if (gh && gh->context) st->qnn.contextFree(gh->context, nullptr);
    }
    st->graphs.clear();
    if (st->device && st->qnn.deviceFree) st->qnn.deviceFree(st->device);
    if (st->backend && st->qnn.backendFree) st->qnn.backendFree(st->backend);
    if (st->log && st->qnn.logFree) st->qnn.logFree(st->log);
    if (st->sysLib) dlclose(st->sysLib);
    if (st->htpLib) dlclose(st->htpLib);
    delete st;
}

}  // extern "C"
