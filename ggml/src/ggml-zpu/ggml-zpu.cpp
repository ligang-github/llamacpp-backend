#include "ggml-zpu.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml.h"

#include "zpu-common.h"

#include "zpu_api.h"
#include "kernel_manager.h"

#include <string.h>
#include <string>
#include <mutex>

// Regarding ZPU device global id:
// In some scenarios, we need to get  zpu device global id. 
// Here is where you could retrieve the zpu device global id:
// device->context->device_id
// buft->device->context->device_id
// buffer->context->device_id
// backend->context->device_id

// How to get device from reg:
// Note for device indexing: CGs first, then follow CSGs
// ggml_backend_reg_dev_get(ggml_backend_zpu_reg(), device_idx)

struct ggml_zpu_device_info {
    uint32_t device_count;

    struct zpu_subdivice_info {
        uint32_t subdevice_idx; 
        uint32_t subdevice_id; // CSG subdevice id (global)
    };
    struct zpu_device_info {
        uint32_t device_idx;
        uint32_t device_id; // CG device id (global)
        uint32_t subdevice_count; 
        zpu_subdivice_info subdevices[GGML_ZPU_MAX_SUBDEVICES]; 
    };

    zpu_device_info devices[GGML_ZPU_MAX_DEVICES] = {};

};




static ggml_zpu_device_info ggml_zpu_init() {
    
    static bool zpu_initialized = false;
    // Initialize the ZPU backend, device and context
    ggml_zpu_device_info info = {};

    if (!zpu_initialized) {
        ZpuResult result = zpuInit();
        GGML_ASSERT(result == STATUS_OK);
        GGML_LOG_INFO("%s: ZPU initialized successfully\n", __func__);
        zpu_initialized = true;
    }

    //TODO: query zpu api to get device enumeration info
    info.device_count = 2; // 1 CG


    uint32_t sub_count = CSG_NUM;

    for (uint32_t i = 0; i < info.device_count; i++) {
        info.devices[i].device_idx = i; // CG device idx
        //TODO: get the real device id from ZPU API?
        info.devices[i].device_id = GLOBALID_FROM_CSG(i, 0); // CG device id (global)
        info.devices[i].subdevice_count = sub_count; // 4 CSGs per CG
        for (uint32_t j = 0; j < sub_count; j++) {
            info.devices[i].subdevices[j].subdevice_idx = j; // local CSG subdevice idx
            info.devices[i].subdevices[j].subdevice_id = GLOBALID_FROM_CSG(i, j); // CSG subdevice id (global)
        }
    }
    return info;

    
}

// zpu device
struct ggml_backend_zpu_device_context {
    uint32_t device_idx; // CG index
    uint32_t device_id;  // CG device id
    // uint32_t dev_global_id; // device global id
    uint32_t parent_dev_idx; // parent CG device_id
    std::string name;
    std::string description;

    // KernelManager kernel_manager;
    // device_queue[ZPU_MAX_SUBDEVICES]; 

};

static const ggml_backend_i ggml_backend_zpu_i = {
    // TODO: add all necessary functions to the interface for ZPU
    /* .get_name                = */ NULL, //ggml_backend_zpu_get_name,
    /* .free                    = */ NULL, //ggml_backend_zpu_free,
    /* .set_tensor_async        = */ NULL, //ggml_backend_zpu_set_tensor_async,
    /* .get_tensor_async        = */ NULL, //ggml_backend_zpu_get_tensor_async,
    /* .cpy_tensor_async        = */ NULL, //ggml_backend_zpu_cpy_tensor_async,
    /* .synchronize             = */ NULL, //ggml_backend_zpu_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ NULL, //ggml_backend_zpu_graph_compute,
    /* .event_record            = */ NULL, //ggml_backend_zpu_event_record,
    /* .event_wait              = */ NULL, //ggml_backend_zpu_event_wait,
};


static ggml_guid_t ggml_backend_zpu_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x11 };
    return &guid;
};

struct ggml_backend_zpu_context {
    // This context can be used to store backend specific data for each zpu device
    uint32_t device_idx; // CG index, used to locate the associated device
    uint32_t device_id; // global id
    // ZpuQueue, KernelManager and KernelInfo?

};

const ggml_zpu_device_info & ggml_zpu_info() {
    static ggml_zpu_device_info info = ggml_zpu_init();
    return info;
}

int ggml_backend_zpu_get_device_count() {
    return ggml_zpu_info().device_count;
}

// zpu buffer

struct ggml_backend_zpu_buffer_context {
    int device_idx;
    uint32_t device_id; // CG device id
    void * dev_ptr = nullptr;
    std::string name;

    // TODO: add buffer context initialization; May need to use zpuBuffer once zpu_rt is ready
    // ggml_backend_zpu_buffer_context(int device, void * dev_ptr) :
    //     device_idx(device_idx), dev_ptr(dev_ptr),
    //     name("ZPU_BUF_" + std::to_string(device_idx)) {
    // }

    // ~ggml_backend_zpu_buffer_context() {
    //     CUDA_CHECK(zpuFree(dev_ptr));
    // }
};

// Important Note:
// In ggml, base is used to adjust alignment.
// If we follow same logic, and return dev_ptr as base, base alignment adjustment would be wrong in most cases for zpu, 
// since dev_ptr is not real device address, it is the ZpuAddress obj addr ptr.
// We could return device physical address instead as base, but it will be store in tensor.data in ggml tensor init interface, 
// and would be used in tensor operation on zpu device.
// So remember to use tensor.buffer.ctx.dev_ptr during device data operation (cpy/get/set...) for zpu tensor instead !!!

static void * ggml_backend_zpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_zpu_buffer_context * ctx = (ggml_backend_zpu_buffer_context *)buffer->context;
    
    // return ctx->dev_ptr;
    // uint32_t cg_id = 0; // CG id
    // uint32_t csg_id = 0; // CSG id
    // uint32_t device_id = GLOBALID_FROM_CSG(cg_id, csg_id);
    // uint32_t device_id = ctx->device_id; // 
    uint64_t devAddr = zpuMemGetAddr((ZpuAddress *)ctx->dev_ptr); //, device_id);

    // GGML_LOG_INFO("%s: get base pointer for buffer %s on device %d: %p\n", __func__, ctx->name.c_str(), ctx->device_idx, (void *)ctx->dev_ptr);
    GGML_LOG_INFO("%s: get base pointer for buffer %s on device [idx=%d] id=%d : %p\n", __func__, ctx->name.c_str(), ctx->device_idx,ctx->device_id, (void *)devAddr);
    // return the physical address of the device memory to avoid wrong alignment adjustment
    return (void *)(uintptr_t)devAddr; 
}

static const ggml_backend_buffer_i ggml_backend_zpu_buffer_interface = {
    // TODO: add all necessary functions to the interface for ZPU
    /* .free_buffer     = */ NULL, //ggml_backend_zpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_zpu_buffer_get_base,
    /* .init_tensor     = */ NULL, //ggml_backend_zpu_buffer_init_tensor,
    /* .memset_tensor   = */ NULL, //ggml_backend_zpu_buffer_memset_tensor,
    /* .set_tensor      = */ NULL, //ggml_backend_zpu_buffer_set_tensor,
    /* .get_tensor      = */ NULL, //ggml_backend_zpu_buffer_get_tensor,
    /* .cpy_tensor      = */ NULL, //ggml_backend_zpu_buffer_cpy_tensor,
    /* .clear           = */ NULL, //ggml_backend_zpu_buffer_clear,
    /* .reset           = */ NULL,
};


// zpu buffer type

struct ggml_backend_zpu_buffer_type_context {
    int device_idx;
    // uint32_t device_id;
    std::string name;
};


static const char * ggml_backend_zpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_zpu_buffer_type_context * ctx = (ggml_backend_zpu_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_zpu_buffer_type_alloc_buffer_CG(ggml_backend_buffer_type_t buft, size_t size) {
    
    ggml_backend_zpu_buffer_type_context * buft_ctx = (ggml_backend_zpu_buffer_type_context *)buft->context;

    // ggml_cuda_set_device(buft_ctx->device);

    // void * dev_ptr;
    // uint32_t cg_id = 0;
    // uint32_t csg_id = 0;
    // uint32_t device_id = GLOBALID_FROM_CSG(cg_id, csg_id);
    ggml_backend_zpu_device_context * dev_ctx = (ggml_backend_zpu_device_context *) buft->device->context;
    uint32_t device_id = dev_ctx->device_id; // CG device id (global)
    ZpuAddress* dev_ptr; 
    ZpuResult result = zpuMemAlloc(
        &dev_ptr, size, SingleCg, device_id);
    GGML_ASSERT(result == STATUS_OK);
    GGML_ASSERT(dev_ptr);

    ggml_backend_zpu_buffer_context * buf_ctx = new ggml_backend_zpu_buffer_context;
    buf_ctx->device_idx = buft_ctx->device_idx;
    buf_ctx->device_id = device_id; 
    buf_ctx->dev_ptr = (void *)dev_ptr; 
    GGML_LOG_INFO("%s: allocating buffer of size %zu for buffer type %s\n", __func__, size, buft->iface.get_name(buft));
    GGML_LOG_INFO("\t on device [idx=%d] id=%d\n", buft_ctx->device_idx, device_id);
    return ggml_backend_buffer_init(buft, ggml_backend_zpu_buffer_interface, buf_ctx, size);
}

static ggml_backend_buffer_t ggml_backend_zpu_buffer_type_alloc_buffer_CSG(ggml_backend_buffer_type_t buft, size_t size) {
    
    ggml_backend_zpu_buffer_type_context * buft_ctx = (ggml_backend_zpu_buffer_type_context *)buft->context;

    // ggml_cuda_set_device(buft_ctx->device);

    // void * dev_ptr;
    // uint32_t cg_id = 0;
    // uint32_t csg_id = 0;
    // uint32_t device_id = GLOBALID_FROM_CSG(cg_id, csg_id);
    ggml_backend_zpu_device_context * dev_ctx = (ggml_backend_zpu_device_context *) buft->device->context;
    uint32_t device_id = dev_ctx->device_id; // CG device id (global)
    ZpuAddress* dev_ptr; 
    ZpuResult result = zpuMemAlloc(
        &dev_ptr, size, SingleCsg, device_id);
    GGML_ASSERT(result == STATUS_OK);
    GGML_ASSERT(dev_ptr);

    ggml_backend_zpu_buffer_context * buf_ctx = new ggml_backend_zpu_buffer_context;
    buf_ctx->device_idx = buft_ctx->device_idx;
    buf_ctx->device_id = device_id; 
    buf_ctx->dev_ptr = (void *)dev_ptr; 
    GGML_LOG_INFO("%s: allocating buffer of size %zu for buffer type %s\n", __func__, size, buft->iface.get_name(buft));
    GGML_LOG_INFO("\t on device [idx=%d] id=%d\n", buft_ctx->device_idx, device_id);
    return ggml_backend_buffer_init(buft, ggml_backend_zpu_buffer_interface, buf_ctx, size);
}

static size_t ggml_backend_zpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 2048;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_zpu_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    // This is optional, defaults to SIZE_MAX
    // return SIZE_MAX;
    // TODO: get this from buft ctx, store it at creation
    return 64ULL * 1024 * 1024 * 1024; // 64 GB
    GGML_UNUSED(buft);
}

static const ggml_backend_buffer_type_i ggml_backend_zpu_buffer_type_interface_CG = {
    // TODO: add all necessary functions to the interface for ZPU
    /* .get_name         = */ ggml_backend_zpu_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_zpu_buffer_type_alloc_buffer_CG,
    /* .get_alignment    = */ ggml_backend_zpu_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_zpu_buffer_type_get_max_size, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ NULL, //ggml_backend_zpu_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

static const ggml_backend_buffer_type_i ggml_backend_zpu_buffer_type_interface_CSG = {
    // TODO: add all necessary functions to the interface for ZPU
    /* .get_name         = */ ggml_backend_zpu_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_zpu_buffer_type_alloc_buffer_CSG,
    /* .get_alignment    = */ ggml_backend_zpu_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_zpu_buffer_type_get_max_size, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ NULL, //ggml_backend_zpu_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};


ggml_backend_buffer_type_t ggml_backend_zpu_buffer_type(int device_idx) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    // TODO: each device has CSG_NUM subdevices(CSG), so
    // total device_count() * (1+CSG_NUM) devices
    // for device_idx, CGs first, then CSG. Example of 2 CGs:
    // [CG0, CG1, CSG0_0, ..., CSG0_3, CSG1_0, ..., CSG1_3]
    int cg_count = ggml_backend_zpu_get_device_count();
    int total_devices = cg_count * (1 + CSG_NUM);
    // if (device_idx >= ggml_backend_zpu_get_device_count()) {
    if (device_idx >= total_devices) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_zpu_buffer_types[GGML_ZPU_MAX_DEVICES];

    static bool ggml_backend_zpu_buffer_type_initialized = false;

    if (!ggml_backend_zpu_buffer_type_initialized) {
        // TODO: create 2 kinds of buft, 1 for CG device, 1 for CSG subdevice
        // buft for CG allocate memIdType::SingleCG memory
        // buft for CSG allocate memIdType::SingleCsg memory

        // for (int i = 0; i < ggml_backend_zpu_get_device_count(); i++) {
        // CG device first in the indexing:
        for (int i = 0; i < cg_count; i++) {
            ggml_backend_zpu_buffer_types[i] = {
                /* .iface    = */ ggml_backend_zpu_buffer_type_interface_CG,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_zpu_reg(), i),
                /* .context  = */ new ggml_backend_zpu_buffer_type_context{i, "ZPU_BUFT_CG_" + std::to_string(i)},
            };
        }
        // CSG subdevices follow CG devices in the indexing:
        for (int i = 0; i < cg_count; i++) {
            for (int j = 0; j < CSG_NUM; j++) {
                int dev_idx = cg_count + i * CSG_NUM + j;
                ggml_backend_zpu_buffer_types[dev_idx] = {
                    /* .iface    = */ ggml_backend_zpu_buffer_type_interface_CSG,
                    /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_zpu_reg(), dev_idx),
                    /* .context  = */ new ggml_backend_zpu_buffer_type_context{dev_idx, "ZPU_BUFT_CG_" + std::to_string(i) + "_CSG_" + std::to_string(j)},
                };
            }
        }
        ggml_backend_zpu_buffer_type_initialized = true;
    }

    return &ggml_backend_zpu_buffer_types[device_idx];
}



static ggml_backend_buffer_type_t ggml_backend_zpu_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_zpu_device_context * ctx = (ggml_backend_zpu_device_context *)dev->context;
    return ggml_backend_zpu_buffer_type(ctx->device_idx);
}


ggml_backend_t ggml_backend_zpu_init(uint32_t device_idx, uint32_t device_id) {
    // TODO: check device_idx over device count
    GGML_LOG_INFO("%s: init backend for zpu device %d\n", __func__, device_idx);
    ggml_backend_zpu_context * ctx = new ggml_backend_zpu_context;
    ctx->device_idx = device_idx;
    ctx->device_id = device_id;
    ggml_backend_t zpu_backend = new ggml_backend {
        /* .guid      = */ ggml_backend_zpu_guid(),
        /* .iface = */ ggml_backend_zpu_i,
        /* .device    = */ ggml_backend_reg_dev_get(ggml_backend_zpu_reg(), device_idx),
        /* .context   = */ ctx,
    };

    return zpu_backend;
}


static ggml_backend_t ggml_backend_zpu_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_zpu_device_context * ctx = (ggml_backend_zpu_device_context *)dev->context;
    return ggml_backend_zpu_init(ctx->device_idx, ctx->device_id);
}

static const char * ggml_backend_zpu_device_get_name(ggml_backend_dev_t dev) {

    // TODO: return actual device name from RT api
    // TODO: how about subdevices name? ZPU000-000?
    // return "ZPU";
    ggml_backend_zpu_device_context * dev_ctx = (ggml_backend_zpu_device_context *) dev->context;
    return dev_ctx->name.c_str();


}

static const char * ggml_backend_zpu_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_zpu_device_context * ctx = (ggml_backend_zpu_device_context *)dev->context;
    return ctx->description.c_str();
}

static struct ggml_backend_device_i ggml_backend_zpu_device_i = {
    // TODO: add all necessary functions to the interface for ZPU
    /* .get_name             = */ ggml_backend_zpu_device_get_name,
    /* .get_description      = */ ggml_backend_zpu_device_get_description,
    /* .get_memory           = */ NULL, //ggml_backend_zpu_device_get_memory,
    /* .get_type             = */ NULL, //ggml_backend_zpu_device_get_type,
    /* .get_props            = */ NULL, //ggml_backend_zpu_device_get_props,
    /* .init_backend         = */ ggml_backend_zpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_zpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL, //ggml_backend_zpu_device_buffer_from_ptr,
    /* .supports_op          = */ NULL, //ggml_backend_zpu_device_supports_op,
    /* .supports_buft        = */ NULL, //ggml_backend_zpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};


struct ggml_backend_zpu_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_zpu_reg_get_name(ggml_backend_reg_t reg) {
    return "ZPU";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_zpu_reg_device_count(ggml_backend_reg_t reg) {
    ggml_backend_zpu_reg_context * reg_ctx = (ggml_backend_zpu_reg_context *) reg->context;
    return reg_ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_zpu_reg_device_get(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_zpu_reg_context * reg_ctx = (ggml_backend_zpu_reg_context *) reg->context;
    return reg_ctx->devices[index];

}


static struct ggml_backend_reg_i ggml_backend_zpu_reg_i = {
    // TODO: add all necessary functions to the interface for ZPU
    /* .get_name         = */ ggml_backend_zpu_reg_get_name,
    /* .device_count     = */ ggml_backend_zpu_reg_device_count,
    /* .device_get       = */ ggml_backend_zpu_reg_device_get,
    /* .get_proc_address = */ NULL,
};




ggml_backend_reg_t ggml_backend_zpu_reg(void) {
    // TODO: make this thread-safe if multi-user processes are used/allowed
    static ggml_backend_reg reg;
    static bool initialized = false;

    if (!initialized) {
        ggml_backend_zpu_reg_context * reg_ctx = new ggml_backend_zpu_reg_context;
        ggml_zpu_device_info info = ggml_zpu_init();

        // TODO: device indexing: refine the procedure based on 
        // how device is picked in tensor alloc at higher level

        // CG devices first
        // CSG devices follow CG devices
        // First create CG devices:
        for (uint32_t i = 0; i < info.device_count; i++) {
            ggml_backend_zpu_device_context * dev_ctx = new ggml_backend_zpu_device_context;
            dev_ctx->device_idx = info.devices[i].device_idx; // CG index, CGs first
            dev_ctx->device_id = info.devices[i].device_id; // zpu global id
            dev_ctx->description = "ZPU Device with global id " + std::to_string(dev_ctx->device_id);
            dev_ctx->name = "ZPU_CG_" + std::to_string(i);

            ggml_backend_dev_t dev = new ggml_backend_device {
                /* .iface   = */ ggml_backend_zpu_device_i,
                /* .reg     = */ &reg, 
                /* .context = */ dev_ctx,
            };
            reg_ctx->devices.push_back(dev);
        }
        // Then create CSG subdevices for each CG:
        for (uint32_t i = 0; i< info.device_count; i++) {
            for (uint32_t j = 0; j < info.devices[i].subdevice_count; j++) {
                ggml_backend_zpu_device_context * dev_ctx = new ggml_backend_zpu_device_context;
                dev_ctx->device_idx = info.device_count + i * info.devices[i].subdevice_count + j; // CGs first, CSGs follow
                dev_ctx->device_id = info.devices[i].subdevices[j].subdevice_id;
                dev_ctx->parent_dev_idx = i; // parent CG device idx
                dev_ctx->description = "ZPU Sub-Device with global id " + std::to_string(dev_ctx->device_id);
                dev_ctx->name = "ZPU_CG_" + std::to_string(i) + "_CSG_" + std::to_string(j);

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_zpu_device_i,
                    /* .reg     = */ &reg, 
                    /* .context = */ dev_ctx,
                };
                reg_ctx->devices.push_back(dev);
            }
        }

        reg = ggml_backend_reg {
            /* .api_version = */ GGML_BACKEND_API_VERSION,
            /* .iface   = */ ggml_backend_zpu_reg_i,
            /* .context = */ reg_ctx,
        };
        
        initialized = true;
    }

    return &reg;
}