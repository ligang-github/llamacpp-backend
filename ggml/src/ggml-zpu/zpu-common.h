#ifndef _ZPU_COMMON_H_
#define _ZPU_COMMON_H_
#include "zpu_api.h"

#define GGML_ZPU_MAX_DEVICES ((CSG_NUM + 1)*5)
#define GGML_ZPU_MAX_SUBDEVICES (CSG_NUM)

class ZpuQueue {
    uint32_t device_id;
};


#endif // _ZPU_COMMON_H_