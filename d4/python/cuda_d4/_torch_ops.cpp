#include "cudad4.h"

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

namespace {

template <class Pointer>
Pointer from_address(int64_t address) {
    TORCH_CHECK(address != 0, "cuda-d4: invalid core address");
    return reinterpret_cast<Pointer>(static_cast<uintptr_t>(address));
}

void check_tensor(const at::Tensor& tensor, at::ScalarType dtype, c10::Device device,
                  at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(tensor.scalar_type() == dtype && tensor.device() == device &&
                    tensor.sizes() == shape && tensor.is_contiguous(),
                "cuda-d4: expected a contiguous ", name, " tensor with shape ",
                shape, ", dtype ", dtype, " and device ", device);
}

auto compute(int64_t address, int64_t call_address, int64_t error_address,
             const at::Tensor& positions, const at::Tensor& numbers,
             const std::optional<at::Tensor>& cell, const at::Tensor& pbc) {
    const auto N = positions.size(0);
    const auto device = positions.device();
    TORCH_CHECK(device.is_cuda() && N > 0 && N <= std::numeric_limits<int>::max(),
                "cuda-d4: expected nonempty positions on CUDA");
    check_tensor(positions, at::kDouble, device, {N, 3}, "positions");
    check_tensor(numbers, at::kInt, device, {N}, "atomic numbers");
    check_tensor(pbc, at::kInt, c10::Device(c10::kCPU), {3}, "periodic flags");
    if (cell) {
        check_tensor(*cell, at::kDouble, device, {3, 3}, "cell");
    }
    const int* flags = pbc.const_data_ptr<int>();
    TORCH_CHECK(cell || !(flags[0] || flags[1] || flags[2]),
                "cuda-d4: a periodic structure requires a cell");

    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    auto energy = at::empty({}, positions.options());
    auto forces = at::empty({N, 3}, positions.options());
    auto virial = at::empty({3, 3}, positions.options());
    auto charges = at::empty({N}, positions.options());
    auto* engine = from_address<CudaD4*>(address);
    const auto call = from_address<decltype(&cudad4_compute_device)>(call_address);
    const auto last_error =
        from_address<decltype(&cudad4_last_error)>(error_address);
    const int status =
        call(engine, static_cast<int>(N), numbers.const_data_ptr<int>(),
             positions.const_data_ptr<double>(),
             cell ? cell->const_data_ptr<double>() : nullptr, flags, nullptr, stream,
             energy.data_ptr<double>(), forces.data_ptr<double>(),
             virial.data_ptr<double>(), charges.data_ptr<double>());
    TORCH_CHECK(status == 0, last_error(engine));
    return std::make_tuple(energy, forces, virial, charges);
}

auto compute_batch(int64_t address, int64_t call_address, int64_t error_address,
                   const at::Tensor& positions, const at::Tensor& numbers,
                   const at::Tensor& sizes, const at::Tensor& cells,
                   const at::Tensor& pbc,
                   const std::optional<at::Tensor>& total_charges) {
    const auto N = positions.size(0);
    const auto B = sizes.numel();
    const auto device = positions.device();
    const c10::Device cpu(c10::kCPU);
    TORCH_CHECK(
        device.is_cuda() && N > 0 && B < std::numeric_limits<int>::max(),
        "cuda-d4: expected nonempty positions on CUDA and a valid batch size");
    check_tensor(positions, at::kDouble, device, {N, 3}, "positions");
    check_tensor(numbers, at::kInt, device, {N}, "atomic numbers");
    check_tensor(sizes, at::kInt, cpu, {B}, "atom counts");
    check_tensor(cells, at::kDouble, device, {B, 3, 3}, "cells");
    check_tensor(pbc, at::kInt, cpu, {B, 3}, "periodic flags");
    if (total_charges) {
        check_tensor(*total_charges, at::kDouble, cpu, {B}, "total charges");
    }
    const int* nat = sizes.const_data_ptr<int>();
    int64_t total = 0;
    for (int64_t b = 0; b < B; ++b) {
        TORCH_CHECK(nat[b] >= 0, "cuda-d4: negative atom count in batch");
        total += nat[b];
    }
    TORCH_CHECK(total == N, "cuda-d4: batch atom counts do not match positions");

    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    auto energy = at::empty({B}, positions.options());
    auto forces = at::empty({N, 3}, positions.options());
    auto virial = at::empty({B, 3, 3}, positions.options());
    auto charges = at::empty({N}, positions.options());
    auto* engine = from_address<CudaD4*>(address);
    const auto call =
        from_address<decltype(&cudad4_compute_batch_device)>(call_address);
    const auto last_error =
        from_address<decltype(&cudad4_last_error)>(error_address);
    const int status =
        call(engine, static_cast<int>(B), nat, numbers.const_data_ptr<int>(),
             positions.const_data_ptr<double>(), cells.const_data_ptr<double>(),
             pbc.const_data_ptr<int>(),
             total_charges ? total_charges->const_data_ptr<double>() : nullptr,
             stream, energy.data_ptr<double>(), forces.data_ptr<double>(),
             virial.data_ptr<double>(), charges.data_ptr<double>());
    TORCH_CHECK(status == 0, last_error(engine));
    return std::make_tuple(energy, forces, virial, charges);
}

}

TORCH_LIBRARY(cuda_d4, module) {
    module.def(
        "_compute(int engine, int call, int error, Tensor positions, Tensor "
        "numbers, "
        "Tensor? cell, Tensor pbc) -> (Tensor, Tensor, Tensor, Tensor)");
    module.def(
        "_compute_batch(int engine, int call, int error, Tensor positions, "
        "Tensor numbers, Tensor sizes, Tensor cells, Tensor pbc, "
        "Tensor? total_charges) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(cuda_d4, CUDA, module) {
    module.impl("_compute", &compute);
    module.impl("_compute_batch", &compute_batch);
}
