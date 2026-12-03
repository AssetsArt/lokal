
            #pragma once
            #include <cuda/std/cstdint>
            using namespace cuda::std;
            typedef uint64_t cuuint64_t;
            #define CU_TENSOR_MAP_NUM_QWORDS 16
            typedef struct CUtensorMap_st {
                alignas(64) cuuint64_t opaque[CU_TENSOR_MAP_NUM_QWORDS];
            } CUtensorMap;
        