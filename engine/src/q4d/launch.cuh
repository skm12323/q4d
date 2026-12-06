#pragma once
// PDL（programmatic dependent launch）：下一个 kernel 可在本 kernel 结束前开始调度；
// 每个 kernel 开头先 griddepcontrol.wait（等上游完成且内存可见）再读写，然后放行下游。
// 关闭：环境变量 Q4D_NO_PDL=1。
#include "common.hpp"
#include <cstdlib>
#include <utility>

namespace q4d {

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// 绝大多数 kernel 在入口处调用：先等上游，再允许下游开始调度
__device__ __forceinline__ void pdl_sync() { pdl_wait(); pdl_launch(); }

inline bool pdl_enabled() {
    static const bool on = std::getenv("Q4D_NO_PDL") == nullptr;
    return on;
}

template <typename... KArgs, typename... Args>
inline void q4d_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    if (pdl_enabled()) { cfg.attrs = at; cfg.numAttrs = 1; }
    Q4D_CK(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...));
}

template <typename... KArgs, typename... Args>
inline void q4d_launch_cluster(void (*kernel)(KArgs...), dim3 grid, dim3 block, dim3 cluster, size_t smem,
                               cudaStream_t st, Args&&... args) {
    cudaLaunchAttribute at[3] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cluster.x;
    at[0].val.clusterDim.y = cluster.y;
    at[0].val.clusterDim.z = cluster.z;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
    at[2].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[2].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cfg.attrs = at;
    cfg.numAttrs = pdl_enabled() ? 3 : 2;
    Q4D_CK(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...));
}

}  // namespace q4d
