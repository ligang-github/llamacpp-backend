

#include <ggml.h>
#include <ggml-backend.h>
// #include <ggml-backend-impl.h>
#include <ggml-alloc.h>
#include "../ggml/src/ggml-impl.h"

#include <array>

ggml_tensor * build_graph(ggml_context * ctx_cg, ggml_context * ctx_csg);


ggml_tensor * build_graph(ggml_context * ctx_cg, ggml_context * ctx_csg) {
    ggml_type type = GGML_TYPE_F16;
    std::array<int64_t, 2> ne = {256,32};
    // Step 1: create input tensors that don't depend on any other tensors:
    ggml_tensor * a = ggml_new_tensor(ctx_csg, type, 2, ne.data());
    ggml_set_name(a, "a"); // Setting names is optional but it's useful for debugging.

    ggml_tensor * w = ggml_new_tensor(ctx_cg, type, 2, ne.data());
    ggml_set_name(w, "w");

    // Step 2: use the op that you want to test in the GGML compute graph.
    ggml_tensor * out = ggml_mul_mat(ctx_csg, a, w); // For this example we're just doing a simple addition.
    ggml_set_name(out, "out");

    // Step 3: return the output tensor.
    return out;
}

int main(int argc, char ** argv) {

    // load and enumerate backends
    ggml_backend_load_all();

    printf("Testing %zu devices\n\n", ggml_backend_dev_count());

    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        printf("get backend device...");
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        printf("done\n");
        if(dev==nullptr) {
            printf("Device %zu is null\n", i);
            continue;
        }
        printf("Backend %zu/%zu: %s\n", i + 1, ggml_backend_dev_count(), ggml_backend_dev_name(dev));
    }
    uint32_t dev_idx;
    
    dev_idx = 1; // for ZPU_CG_0
    ggml_backend_dev_t dev_cg0 = ggml_backend_dev_get(dev_idx);
    ggml_backend_t backend_cg0 = ggml_backend_dev_init(dev_cg0, NULL);
    GGML_ASSERT(backend_cg0 != NULL);

    dev_idx = 3; // for ZPU_CG_0_CSG_0
    ggml_backend_dev_t dev_csg0 = ggml_backend_dev_get(dev_idx);
    ggml_backend_t backend_csg0 = ggml_backend_dev_init(dev_csg0, NULL);
    GGML_ASSERT(backend_csg0 != NULL);

    // cg0 context
    ggml_init_params params_cg0 = {
        /* .mem_size = */ 128 * 1024 * 1024, // 128 MB
        /* .mem_base = */ NULL,
        /* .no_alloc = */ true,
    };
    ggml_context * ctx_cg0 = ggml_init(params_cg0);
    printf("ggml ctx created. \n");
    GGML_ASSERT(ctx_cg0);
    // csg0 context
    ggml_init_params params_csg0 = {
        /* .mem_size = */ 128 * 1024 * 1024, // 128 MB
        /* .mem_base = */ NULL,
        /* .no_alloc = */ true,
    };
    ggml_context * ctx_csg0 = ggml_init(params_csg0);
    printf("ggml ctx created. \n");
    GGML_ASSERT(ctx_csg0);

    


    // ggml_cgraph * gf = ggml_new_graph(ctx);

    ggml_tensor * out = build_graph(ctx_cg0, ctx_csg0);

    ggml_backend_buffer_type_t zpu_buffer_type_cg0 = ggml_backend_get_default_buffer_type(backend_cg0);
    printf("ZPU buffer type: %s\n", ggml_backend_buft_name(zpu_buffer_type_cg0));
    ggml_backend_buffer_t buf_cg0 = ggml_backend_alloc_ctx_tensors(ctx_cg0, backend_cg0);

    ggml_backend_buffer_type_t zpu_buffer_type_csg0 = ggml_backend_get_default_buffer_type(backend_csg0);
    printf("ZPU buffer type: %s\n", ggml_backend_buft_name(zpu_buffer_type_csg0));
    ggml_backend_buffer_t buf_csg0 = ggml_backend_alloc_ctx_tensors(ctx_csg0, backend_csg0);


}