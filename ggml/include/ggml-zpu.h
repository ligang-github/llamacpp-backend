#ifndef GGML_ZPU_H
#define GGML_ZPU_H

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

//
// backend API
//
GGML_BACKEND_API ggml_backend_t ggml_backend_zpu_init(uint32_t device_idx);
// GGML_BACKEND_API bool ggml_backend_is_opencl(ggml_backend_t backend);

// GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_opencl_buffer_type(void);
// GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_opencl_host_buffer_type(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_zpu_reg(void);

#ifdef  __cplusplus
}
#endif

#endif // GGML_ZPU_H