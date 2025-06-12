set(TARGET_NAME ggml-zpu)

set(ZPU_PATH /usr/local/zpu)
set(ZPU_LIB_PATH ${ZPU_PATH}/lib)
set(ZPU_INC_PATH ${ZPU_PATH}/include)

ggml_add_backend_library(${TARGET_NAME}
                         ggml-zpu.cpp
                         ../../include/ggml-zpu.h)

target_include_directories(${TARGET_NAME} PRIVATE ${ZPU_INC_PATH})
target_link_libraries(${TARGET_NAME} PRIVATE ${ZPU_LIB_PATH}/libzpu_api.so)                        
