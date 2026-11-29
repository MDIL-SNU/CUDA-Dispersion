#include "cudad3.h"

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <tuple>

namespace {

void check_tensor(const at::Tensor& tensor, at::ScalarType dtype, c10::Device device,
                  at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(tensor.scalar_type() == dtype && tensor.device() == device &&
                    tensor.sizes() == shape && tensor.is_contiguous(),
                "cuda-d3: expected a contiguous ", name, " tensor with shape ",
                shape, ", dtype ", dtype, " and device ", device);
}

CudaD3* engine_from_address(int64_t address) {
    TORCH_CHECK(address != 0, "cuda-d3: invalid engine");
    return reinterpret_cast<CudaD3*>(static_cast<uintptr_t>(address));
}

template <class Function>
Function core_function(int64_t address) {
    TORCH_CHECK(address != 0, "cuda-d3: missing core function");
    return reinterpret_cast<Function>(static_cast<uintptr_t>(address));
}

auto compute(int64_t address, int64_t call_address, int64_t error_address,
             const at::Tensor& positions, const at::Tensor& types,
             const at::Tensor& cell, const at::Tensor& pbc, bool atomic_energies) {
    const auto N = positions.size(0);
    const auto device = positions.device();
    const c10::Device cpu(c10::kCPU);
    TORCH_CHECK(device.is_cuda() && N > 0 && N <= std::numeric_limits<int>::max(),
                "cuda-d3: expected nonempty positions on CUDA");
    check_tensor(positions, at::kDouble, device, {N, 3}, "positions");
    check_tensor(types, at::kInt, device, {N}, "types");
    check_tensor(cell, at::kDouble, cpu, {3, 3}, "cell");
    check_tensor(pbc, at::kInt, cpu, {3}, "periodic flags");

    CudaD3* engine = engine_from_address(address);
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    auto energy = at::empty({}, positions.options());
    auto forces = at::empty({N, 3}, positions.options());
    auto virial = at::empty({3, 3}, positions.options());
    auto energies = at::empty({atomic_energies ? N : 0}, positions.options());
    const int n = static_cast<int>(N);
    const auto call =
        core_function<decltype(&cudad3_compute_mpi_device)>(call_address);
    const auto last_error =
        core_function<decltype(&cudad3_last_error)>(error_address);
    const int status =
        call(engine, stream, n, positions.data_ptr<double>(), types.data_ptr<int>(),
             cell.data_ptr<double>(), pbc.data_ptr<int>(), 0, n, nullptr, 0, 1,
             nullptr, nullptr, nullptr, energy.data_ptr<double>(),
             forces.data_ptr<double>(), virial.data_ptr<double>(),
             atomic_energies ? energies.data_ptr<double>() : nullptr);
    TORCH_CHECK(status == 0, last_error(engine));
    return std::make_tuple(energy, forces, virial, energies);
}

auto compute_batch(int64_t address, int64_t call_address, int64_t error_address,
                   const at::Tensor& positions, const at::Tensor& sizes,
                   const at::Tensor& types, const at::Tensor& cells,
                   const at::Tensor& pbc) {
    const auto N = positions.size(0);
    const auto B = sizes.numel();
    const auto device = positions.device();
    const c10::Device cpu(c10::kCPU);
    TORCH_CHECK(
        device.is_cuda() && N > 0 && B <= std::numeric_limits<int>::max(),
        "cuda-d3: expected nonempty positions on CUDA and a valid batch size");
    check_tensor(positions, at::kDouble, device, {N, 3}, "positions");
    check_tensor(sizes, at::kInt, cpu, {B}, "atom counts");
    check_tensor(types, at::kInt, cpu, {N}, "types");
    check_tensor(cells, at::kDouble, cpu, {B, 3, 3}, "cells");
    check_tensor(pbc, at::kInt, cpu, {B, 3}, "periodic flags");
    const int* nat = sizes.data_ptr<int>();
    int64_t total = 0;
    for (int64_t b = 0; b < B; ++b) {
        TORCH_CHECK(nat[b] >= 0, "cuda-d3: negative atom count in batch");
        total += nat[b];
    }
    TORCH_CHECK(total == N, "cuda-d3: batch atom counts do not match positions");

    CudaD3* engine = engine_from_address(address);
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    auto energy = at::empty({B}, positions.options());
    auto forces = at::empty({N, 3}, positions.options());
    auto virial = at::empty({B, 3, 3}, positions.options());
    const auto call =
        core_function<decltype(&cudad3_compute_batch_device)>(call_address);
    const auto last_error =
        core_function<decltype(&cudad3_last_error)>(error_address);
    const int status =
        call(engine, stream, static_cast<int>(B), nat, positions.data_ptr<double>(),
             types.data_ptr<int>(), cells.data_ptr<double>(), pbc.data_ptr<int>(),
             energy.data_ptr<double>(), forces.data_ptr<double>(),
             virial.data_ptr<double>());
    TORCH_CHECK(status == 0, last_error(engine));
    return std::make_tuple(energy, forces, virial);
}

}

TORCH_LIBRARY(cuda_d3, module) {
    module.def(
        "_compute(int engine, int call, int error, Tensor positions, Tensor types, "
        "Tensor cell, Tensor pbc, bool atomic_energies) -> (Tensor, Tensor, Tensor, "
        "Tensor)");
    module.def(
        "_compute_batch(int engine, int call, int error, Tensor positions, Tensor "
        "sizes, "
        "Tensor types, Tensor cells, Tensor pbc) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(cuda_d3, CUDA, module) {
    module.impl("_compute", &compute);
    module.impl("_compute_batch", &compute_batch);
}
