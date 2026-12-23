// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include "nv_includes.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace trt_rtx_ep
{

//!
//! \class GpuAsyncAllocator
//! \brief The default nvinfer1::IGpuAsyncAllocator for TensorRT RTX: cudaMallocAsync/cudaFreeAsync,
//!        with default-stream allocations completed before they are returned.
//!
//! \details TensorRT RTX's built-in allocator returns default-stream allocations without waiting for
//!          them. For some FP16 convolutions the runtime requests a buffer on the default stream and
//!          then writes to it from the non-blocking inference stream. CUDA does not order those two
//!          streams implicitly, so the write is undefined behavior (memcheck reports it as "potentially
//!          made before memory is allocated").
//!
//!          The consuming stream is not known here, so a default-stream allocation is synchronized
//!          before it is returned, as CudaMempoolAllocator already does. Allocations on any other
//!          stream stay fully asynchronous.
//!
//! \note Stateless and thread-safe. Owned by the factory, which outlives every runtime that uses it.
//!
class GpuAsyncAllocator final : public nvinfer1::IGpuAsyncAllocator
{
public:
    GpuAsyncAllocator() = default;
    ~GpuAsyncAllocator() override = default;

    void* allocateAsync(uint64_t size, uint64_t /*alignment*/, nvinfer1::AllocatorFlags /*flags*/,
                        cudaStream_t stream) noexcept override
    {
        if (size == 0)
        {
            return nullptr;
        }

        void* memory = nullptr;
        if (cudaMallocAsync(&memory, static_cast<size_t>(size), stream) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return nullptr;
        }

        if (IsDefaultStream(stream) && cudaStreamSynchronize(stream) != cudaSuccess)
        {
            (void)cudaGetLastError();
            (void)cudaFreeAsync(memory, stream);
            return nullptr;
        }
        return memory;
    }

    bool deallocateAsync(void* memory, cudaStream_t stream) noexcept override
    {
        if (memory == nullptr)
        {
            return true;
        }
        if (cudaFreeAsync(memory, stream) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

private:
    static bool IsDefaultStream(cudaStream_t stream) noexcept
    {
        return stream == nullptr || stream == cudaStreamLegacy;
    }

    // Non-copyable, non-movable: the address is handed to TensorRT via setGpuAllocator().
    GpuAsyncAllocator(const GpuAsyncAllocator&) = delete;
    GpuAsyncAllocator& operator=(const GpuAsyncAllocator&) = delete;
    GpuAsyncAllocator(GpuAsyncAllocator&&) = delete;
    GpuAsyncAllocator& operator=(GpuAsyncAllocator&&) = delete;
};

}  // namespace trt_rtx_ep
