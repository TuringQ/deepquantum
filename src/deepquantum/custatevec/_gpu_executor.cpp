// Shared cuStateVec API executor for cuQuantum and ixquantum.
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuComplex.h>
#include <cuda_runtime_api.h>
#include <custatevec.h>
#include <pybind11/complex.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef DQ_USE_FP64
using Real = double;
constexpr auto kCudaType = CUDA_C_64F;
constexpr auto kComputeType = CUSTATEVEC_COMPUTE_64F;
#else
using Real = float;
constexpr auto kCudaType = CUDA_C_32F;
constexpr auto kComputeType = CUSTATEVEC_COMPUTE_32F;
#endif
using Complex = c10::complex<Real>;
constexpr auto kStateType = c10::CppTypeToScalarType<Complex>::value;
constexpr auto kRealType = c10::CppTypeToScalarType<Real>::value;

// Adjoint kernels defined in adjoint_kernels.cu.
extern "C" void dq_pauli_action(const void*, void*, uint64_t, uint64_t, uint64_t, int, const Real*, cudaStream_t);
extern "C" void dq_pauli_contract(const void*, const void*, Real*, uint64_t, uint64_t, uint64_t, int, uint64_t,
                                  cudaStream_t);
extern "C" void dq_z_observables(const void*, void*, uint64_t, uint64_t, const uint64_t*, int, const Real*,
                                 cudaStream_t);

extern "C" void dq_apply_scalar(void*, uint64_t, uint64_t, Real, Real, cudaStream_t);

namespace py = pybind11;
namespace {
void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": CUDA status " + std::to_string(static_cast<int>(status)) +
                             " (" + cudaGetErrorString(status) + ")");
}
void check_custatevec(custatevecStatus_t status, const char* operation) {
  if (status != CUSTATEVEC_STATUS_SUCCESS)
    // ixquantum 1.8.0 does not implement custatevecGetErrorString reliably.
    throw std::runtime_error(std::string(operation) + ": cuStateVec status " +
                             std::to_string(static_cast<int>(status)));
}

// Own native resources independently of executor construction and tensor allocation.
struct NativeResources {
  explicit NativeResources(int device) : device(device) {}
  NativeResources(const NativeResources&) = delete;
  NativeResources& operator=(const NativeResources&) = delete;
  ~NativeResources() {
    try {
      const c10::cuda::CUDAGuard guard(device);
      close();
    } catch (...) {
      // Destructors cannot report runtime shutdown errors.
    }
  }

  void initialize() {
    const c10::cuda::CUDAGuard guard(device);
    check_custatevec(custatevecCreate(&handle), "custatevecCreate");
    check_cuda(cudaEventCreateWithFlags(&torch_to_custatevec, cudaEventDisableTiming),
               "create torch-to-cuStateVec event");
    check_cuda(cudaEventCreateWithFlags(&custatevec_to_torch, cudaEventDisableTiming),
               "create cuStateVec-to-torch event");
    check_cuda(cudaEventCreateWithFlags(&stream_handoff, cudaEventDisableTiming), "create stream handoff event");
  }

  void close() {
    // Attempt every release before reporting an error; subsequent calls are harmless.
    const auto sampler_status =
        sampler ? custatevecSamplerDestroy(std::exchange(sampler, nullptr)) : CUSTATEVEC_STATUS_SUCCESS;
    const auto handle_status = handle ? custatevecDestroy(std::exchange(handle, nullptr)) : CUSTATEVEC_STATUS_SUCCESS;
    const auto input_status =
        torch_to_custatevec ? cudaEventDestroy(std::exchange(torch_to_custatevec, nullptr)) : cudaSuccess;
    const auto output_status =
        custatevec_to_torch ? cudaEventDestroy(std::exchange(custatevec_to_torch, nullptr)) : cudaSuccess;
    const auto handoff_status = stream_handoff ? cudaEventDestroy(std::exchange(stream_handoff, nullptr)) : cudaSuccess;
    check_custatevec(sampler_status, "custatevecSamplerDestroy");
    check_custatevec(handle_status, "custatevecDestroy");
    check_cuda(input_status, "destroy torch-to-cuStateVec event");
    check_cuda(output_status, "destroy cuStateVec-to-torch event");
    check_cuda(handoff_status, "destroy stream handoff event");
  }

  int device;
  custatevecHandle_t handle{nullptr};
  custatevecSamplerDescriptor_t sampler{nullptr};
  cudaEvent_t torch_to_custatevec{nullptr}, custatevec_to_torch{nullptr};
  cudaEvent_t stream_handoff{nullptr};
};

// Values match the plan constants in compiler.py.
enum class OpCode { Matrix = 0, PauliRotation = 1, Phase = 2, Permutation = 3, RuntimeMatrix = 4 };
enum class GradientKind { None = 0, PauliGenerator = 1, Phase = 2 };

struct Op {
  OpCode opcode{};
  std::vector<int32_t> targets, controls, values;
  torch::Tensor matrix, inverse_matrix;
  bool diagonal_only = false, permutation_only = false;
  std::vector<custatevecIndex_t> permutations[2];
  std::vector<Complex> diagonals[2];
  int64_t diagonal_offset{-1};
  double angle{};
  std::vector<int> paulis;
  int parameter_index{-1};
  double parameter_scale{1.0};
  GradientKind gradient_kind{};
  double generator_coeff{};
};

class GPUCircuitExecutor {
  friend class DistributedGPUCircuitExecutor;
  bool distributed_ = false;
  // Lease scratch from the PyTorch allocator for the current stream.
  struct WorkspaceLease {
    c10::cuda::CUDAGuard guard;
    GPUCircuitExecutor& owner;
    bool acquired = false;
    explicit WorkspaceLease(GPUCircuitExecutor& value) : guard(value.device_), owner(value) {
      owner.bind_current_stream();
      if (owner.workspace_bytes_ && !owner.workspace_.defined()) {
        acquired = true;
        owner.workspace_ =
            torch::empty({static_cast<int64_t>(owner.workspace_bytes_)},
                         torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, owner.device_));
      }
    }
    ~WorkspaceLease() {
      if (acquired) owner.workspace_ = torch::Tensor();
    }
  };

 public:
  GPUCircuitExecutor(int nqubit, int device) : nqubit_(nqubit), device_(device), resources_(device) {
    if (nqubit < 1 || nqubit > 30) throw std::invalid_argument("nqubit must be in [1, 30]");
    resources_.initialize();
  }
  ~GPUCircuitExecutor() {
    try {
      close();
    } catch (...) {
    }
  }

  void compile(const std::vector<int>& codes, const std::vector<std::vector<int>>& targets,
               const std::vector<std::vector<int>>& controls, const py::list& matrices,
               const std::vector<std::vector<int64_t>>& permutations,
               const std::vector<std::vector<std::complex<Real>>>& diagonals, const std::vector<double>& angles,
               const std::vector<std::vector<int>>& paulis, const std::vector<int>& parameter_indices,
               const std::vector<double>& parameter_scales, const std::vector<int>& gradient_kinds,
               const std::vector<double>& generator_coeffs, const std::vector<std::vector<int>>& obs_p,
               const std::vector<std::vector<int>>& obs_b, const py::object& initial_state) {
    if (closed_) throw std::runtime_error("executor is closed");
    const c10::cuda::CUDAGuard guard(device_);
    // The old plan can hold tensors allocated on a stream other than their last reader.
    if (stream_bound_) {
      check_cuda(cudaStreamSynchronize(current_stream_), "finish previous plan before recompile");
      stream_bound_ = false;
    }
    bind_current_stream();
    ++generation_;
    ++plan_version_;
    state_ready_ = false;
    compiled_ = false;
    const auto n = codes.size();
    if (permutations.size() != n || diagonals.size() != n || targets.size() != n || controls.size() != n ||
        matrices.size() != n || angles.size() != n || paulis.size() != n || parameter_indices.size() != n ||
        parameter_scales.size() != n || gradient_kinds.size() != n || generator_coeffs.size() != n)
      throw std::invalid_argument("inconsistent plan lengths");
    ops_.clear();
    runtime_op_indices_.clear();
    runtime_matrices_ready_ = false;
    workspace_bytes_ = 0;
    parameter_count_ = 0;

    prepared_generation_ = -1;
    last_parameter_values_.clear();
    initial_state_ = torch::Tensor();
    if (!initial_state.is_none()) {
      initial_state_ = py::cast<torch::Tensor>(initial_state);
      if (!initial_state_.is_cuda() || initial_state_.scalar_type() != kStateType ||
          !initial_state_.is_contiguous() || initial_state_.numel() != (int64_t{1} << nqubit_))
        throw std::invalid_argument("initial_state must contain 2**n contiguous CUDA amplitudes of the executor dtype");
      initial_state_ = initial_state_.clone();
    }

    // Store each fixed diagonal next to its inverse in a single device buffer.
    std::vector<Complex> fixed_diagonals;
    for (size_t i = 0; i < n; ++i) {
      Op op;
      op.opcode = static_cast<OpCode>(codes[i]);
      op.angle = angles[i];
      op.paulis = paulis[i];
      op.parameter_index = parameter_indices[i];
      op.parameter_scale = parameter_scales[i];
      op.gradient_kind = static_cast<GradientKind>(gradient_kinds[i]);
      op.generator_coeff = generator_coeffs[i];
      parameter_count_ = std::max(parameter_count_, op.parameter_index + 1);
      for (int value : targets[i]) op.targets.push_back(value);
      for (int value : controls[i]) {
        op.controls.push_back(value);
        op.values.push_back(1);
      }
      if (op.targets.empty() &&
          !(distributed_ && (op.opcode == OpCode::Permutation || op.opcode == OpCode::PauliRotation)))
        throw std::invalid_argument("operation has no targets");
      size_t size = 0;
      if (op.opcode == OpCode::Matrix || op.opcode == OpCode::RuntimeMatrix) {
        if (matrices[i].is_none()) throw std::invalid_argument("MATRIX op has no matrix");
        op.matrix = py::cast<torch::Tensor>(matrices[i]);
        if (!op.matrix.is_cuda() || op.matrix.scalar_type() != kStateType || !op.matrix.is_contiguous())
          throw std::invalid_argument("matrices must be contiguous CUDA tensors of the executor dtype");
        const int64_t dim = int64_t{1} << op.targets.size();
        if (op.matrix.dim() != 2 || op.matrix.size(0) != dim || op.matrix.size(1) != dim)
          throw std::invalid_argument("matrix shape does not match target count");
        // Current ixquantum does not reliably round-trip non-symmetric ROW matrices
        // with adjoint=1. Cache U^dagger explicitly and always dispatch adjoint=0.
        if (op.opcode == OpCode::RuntimeMatrix) {
          const c10::InferenceMode inference_mode(false);
          runtime_op_indices_.push_back(ops_.size());
          op.matrix = torch::empty_like(op.matrix);
          op.inverse_matrix = torch::empty_like(op.matrix);
        } else {
          op.inverse_matrix = op.matrix.conj().transpose(0, 1).contiguous();
        }

        check_custatevec(
            custatevecApplyMatrixGetWorkspaceSize(resources_.handle, kCudaType, nqubit_, op.matrix.data_ptr(),
                                                  kCudaType, CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, op.targets.size(),
                                                  op.controls.size(), kComputeType, &size),
            "matrix workspace");
      } else if (op.opcode == OpCode::Permutation) {
        const auto dim = size_t{1} << op.targets.size();
        if (permutations[i].size() != dim || diagonals[i].size() != dim)
          throw std::invalid_argument("invalid permutation descriptor size");
        op.permutations[0].assign(permutations[i].begin(), permutations[i].end());
        op.permutations[1].resize(dim);
        op.diagonals[0].resize(dim);
        op.diagonals[1].resize(dim);
        std::vector<bool> seen(dim, false);
        for (size_t row = 0; row < dim; ++row) {
          auto col = op.permutations[0][row];
          if (col < 0 || size_t(col) >= dim || seen[col]) throw std::invalid_argument("invalid permutation");
          seen[col] = true;
          op.diagonals[0][row] = Complex(diagonals[i][row].real(), diagonals[i][row].imag());
          op.permutations[1][col] = row;
          op.diagonals[1][col] = Complex(diagonals[i][row].real(), -diagonals[i][row].imag());
        }
        op.diagonal_only = true;
        op.permutation_only = true;
        for (size_t row = 0; row < dim; ++row) {
          op.diagonal_only &= op.permutations[0][row] == static_cast<int64_t>(row);
          op.permutation_only &= op.diagonals[0][row] == Complex(1, 0);
        }
        // Keep local identities so operation indices match across shards.
        if (!distributed_ && op.diagonal_only && op.permutation_only) continue;
        if (op.diagonal_only && !op.permutation_only && !op.targets.empty()) {
          op.diagonal_offset = fixed_diagonals.size();
          for (const auto& d : op.diagonals) fixed_diagonals.insert(fixed_diagonals.end(), d.begin(), d.end());
        }
        for (int inverse = 0; inverse < 2 && !op.targets.empty(); ++inverse) {
          size_t bytes = 0;
          check_custatevec(
              custatevecApplyGeneralizedPermutationMatrixGetWorkspaceSize(
                  resources_.handle, kCudaType, nqubit_, op.permutations[inverse].data(), op.diagonals[inverse].data(),
                  kCudaType, op.targets.data(), op.targets.size(), op.controls.size(), &bytes),
              "permutation workspace");
          size = std::max(size, bytes);
        }
      } else if (op.opcode == OpCode::PauliRotation) {
        if (op.paulis.size() != op.targets.size())
          throw std::invalid_argument("PauliRotation requires one Pauli per target");
        for (int pauli : op.paulis)
          if (pauli < 1 || pauli > 3) throw std::invalid_argument("invalid Pauli generator");
        if (op.parameter_index >= 0 && op.gradient_kind != GradientKind::PauliGenerator)
          throw std::invalid_argument("trainable Pauli rotations require generator gradients");
      } else if (op.opcode == OpCode::Phase) {
        if (op.targets.size() != 1) throw std::invalid_argument("phase requires one target");
        if (op.parameter_index < 0) {
          op.diagonal_offset = fixed_diagonals.size();
          Real c = std::cos(op.angle), s = std::sin(op.angle);
          fixed_diagonals.insert(fixed_diagonals.end(), {{1, 0}, {c, s}, {1, 0}, {c, -s}});
        }
        Complex diagonal[2] = {{1, 0}, {1, 0}};
        check_custatevec(custatevecApplyGeneralizedPermutationMatrixGetWorkspaceSize(
                             resources_.handle, kCudaType, nqubit_, nullptr, diagonal, kCudaType, op.targets.data(),
                             1, op.controls.size(), &size),
                         "phase workspace");
      } else
        throw std::invalid_argument("unknown opcode");

      workspace_bytes_ = std::max(workspace_bytes_, size);
      ops_.push_back(std::move(op));
    }

    fixed_diagonals_ = torch::Tensor();
    if (!fixed_diagonals.empty())
      fixed_diagonals_ = torch::from_blob(fixed_diagonals.data(), {int64_t(fixed_diagonals.size())},
                                          torch::TensorOptions().dtype(kStateType).device(torch::kCPU))
                             .to(torch::Device(torch::kCUDA, device_));
    obs_p_ = obs_p;
    obs_b_ = obs_b;
    if (obs_p_.size() != obs_b_.size()) throw std::invalid_argument("inconsistent Pauli observable plan");
    workspace_ = torch::Tensor();

    state_ready_ = false;
    compiled_ = true;
  }

  void set_runtime_matrices(const std::vector<torch::Tensor>& matrices) {
    ready();
    if (matrices.size() != runtime_op_indices_.size())
      throw std::invalid_argument("expected one runtime matrix per compiled dynamic gate");
    if (matrices.empty()) return;
    const c10::cuda::CUDAGuard guard(device_);
    const torch::NoGradGuard no_grad;
    bind_current_stream();
    for (size_t i = 0; i < matrices.size(); ++i) {
      const auto& m = matrices[i];
      if (!m.is_cuda() || m.get_device() != device_ || m.scalar_type() != kStateType || !m.is_contiguous() ||
          m.sizes() != ops_[runtime_op_indices_[i]].matrix.sizes())
        throw std::invalid_argument(
            "runtime matrix must be contiguous on the executor device and match the gate shape and executor dtype");
    }
    ++generation_;
    state_ready_ = false;
    runtime_matrices_ready_ = false;
    for (size_t i = 0; i < matrices.size(); ++i) {
      auto& op = ops_[runtime_op_indices_[i]];
      op.matrix.copy_(matrices[i]);
      op.inverse_matrix.copy_(op.matrix.conj().transpose(0, 1));
    }
    runtime_matrices_ready_ = true;
  }

  void restore_forward(const torch::Tensor& state, const torch::Tensor& parameters) {
    const c10::cuda::CUDAGuard guard(device_);
    ready();
    require_runtime_matrices();
    validate_external_state(state);
    bind_current_stream();
    ++generation_;
    state_ready_ = false;
    last_parameter_values_ = parameter_values(parameters);
    ensure_state();
    state_.copy_(state);
    mark_forward_prepared();
  }

  torch::Tensor execute(const torch::Tensor& parameters) {
    WorkspaceLease lease(*this);
    run_forward(parameters);
    return state_;
  }
  void wait_for_state() {
    const c10::cuda::CUDAGuard guard(device_);
    bind_current_stream();
  }
  torch::Tensor expectation() {
    WorkspaceLease lease(*this);
    ready();
    if (!state_ready_) throw std::runtime_error("expectation requires a completed forward pass");
    bind_current_stream();
    if (obs_p_.empty()) throw std::runtime_error("there is no compiled observable");
    return compute_pauli_expectations(state_, obs_p_, obs_b_);
  }

  torch::Tensor expectation_from_state(const torch::Tensor& state, const std::vector<std::vector<int>>& paulis,
                                       const std::vector<std::vector<int>>& bits) {
    if (closed_) throw std::runtime_error("executor is closed");
    const c10::cuda::CUDAGuard guard(device_);
    validate_external_state(state);

    return compute_pauli_expectations(state, paulis, bits);
  }

  torch::Tensor sample(int shots, const std::vector<int>& bit_ordering, const torch::Tensor& randnums) {
    const c10::cuda::CUDAGuard guard(device_);
    ready();
    if (!state_ready_) throw std::runtime_error("sample requires a completed forward pass");
    if (shots <= 0 || bit_ordering.empty() || bit_ordering.size() > static_cast<size_t>(nqubit_))
      throw std::invalid_argument("invalid sampling arguments");
    if (!randnums.device().is_cpu() || randnums.scalar_type() != torch::kFloat64 || !randnums.is_contiguous() ||
        randnums.numel() != shots)
      throw std::invalid_argument("randnums must be contiguous CPU float64 with one value per shot");
    std::vector<int32_t> bits;
    for (int bit : bit_ordering) {
      if (bit < 0 || bit >= nqubit_) throw std::invalid_argument("sampling bit is out of range");
      bits.push_back(bit);
    }
    bind_current_stream();
    torch_to_custatevec();
    ensure_sampler(static_cast<uint32_t>(shots));
    check_custatevec(custatevecSamplerPreprocess(resources_.handle, resources_.sampler,
                                                 sampler_workspace_.defined() ? sampler_workspace_.data_ptr() : nullptr,
                                                 sampler_workspace_bytes_),
                     "custatevecSamplerPreprocess");
    // ixquantum 1.8.0 sampling reads preprocessing results on the host.
    // Non-default streams need an explicit completion before that API call.
    check_cuda(cudaStreamSynchronize(custatevec_uses_current_stream_ ? current_stream_ : nullptr),
               "synchronize sampler preprocessing");
    auto output = torch::empty({shots}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    check_custatevec(custatevecSamplerSample(resources_.handle, resources_.sampler,
                                             reinterpret_cast<custatevecIndex_t*>(output.data_ptr<int64_t>()),
                                             bits.data(), bits.size(), randnums.data_ptr<double>(), shots,
                                             CUSTATEVEC_SAMPLER_OUTPUT_RANDNUM_ORDER),
                     "custatevecSamplerSample");
    custatevec_to_torch();
    check_cuda(cudaDeviceSynchronize(), "synchronize sampler");
    return output;
  }

  torch::Tensor adjoint_vjp_prepared(const torch::Tensor& parameters, const torch::Tensor& grad_output,
                                     int64_t expected_generation) {
    WorkspaceLease lease(*this);
    validate_parameters(parameters);
    validate_weights(grad_output);

    return reverse_prepared(grad_output, expected_generation);
  }

  py::tuple adjoint_vjp_with_matrices(const torch::Tensor& parameters, const torch::Tensor& grad_output,
                                      int64_t expected_generation) {
    WorkspaceLease lease(*this);
    validate_parameters(parameters);
    validate_weights(grad_output);
    std::vector<torch::Tensor> matrix_gradients;
    auto gradients = reverse_prepared(grad_output, expected_generation, &matrix_gradients);
    return py::make_tuple(gradients, matrix_gradients);
  }

  py::dict memory_report() const {
    py::dict out;
    out["live_workspace_bytes"] = workspace_.defined() ? workspace_.nbytes() : 0;
    out["state_bytes"] = state_.defined() ? state_.nbytes() : 0;
    out["adjoint_bytes"] = 0;  // The adjoint lives only during backward.
    out["initial_snapshot_bytes"] = initial_state_.defined() ? initial_state_.nbytes() : 0;
    out["workspace_bytes"] = workspace_bytes_;
    out["sampler_workspace_bytes"] = sampler_workspace_bytes_;
    return out;
  }

  int64_t generation() const { return generation_; }
  int64_t plan_version() const { return plan_version_; }

  void close() {
    if (closed_) return;
    ++generation_;
    const c10::cuda::CUDAGuard guard(device_);
    const auto sync_status = cudaDeviceSynchronize();
    std::exception_ptr release_error;
    try {
      resources_.close();
    } catch (...) {
      release_error = std::current_exception();
    }
    sampler_max_shots_ = 0;
    sampler_workspace_bytes_ = 0;
    workspace_ = torch::Tensor();
    state_ = torch::Tensor();
    initial_state_ = torch::Tensor();
    fixed_diagonals_ = torch::Tensor();
    sampler_workspace_ = torch::Tensor();
    ops_.clear();
    state_ready_ = false;
    closed_ = true;
    if (release_error) std::rethrow_exception(release_error);
    check_cuda(sync_status, "synchronize executor close");
  }

 private:
  void ready() const {
    if (closed_) throw std::runtime_error("executor is closed");
    if (!compiled_) throw std::runtime_error("executor has not been compiled");
  }
  void bind_current_stream() {
    if (closed_) throw std::runtime_error("executor is closed");
    const auto stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    if (stream_bound_ && custatevec_uses_current_stream_ && stream == current_stream_) return;
    if (stream_bound_ && stream != current_stream_) {
      check_cuda(cudaEventRecord(resources_.stream_handoff, current_stream_), "record previous executor stream");
      check_cuda(cudaStreamWaitEvent(stream, resources_.stream_handoff, 0), "wait for previous executor stream");
    }
    if (!set_stream_known_unsupported_) {
      const auto status = custatevecSetStream(resources_.handle, stream);
      if (status != CUSTATEVEC_STATUS_NOT_SUPPORTED) check_custatevec(status, "set stream");
      set_stream_known_unsupported_ = status == CUSTATEVEC_STATUS_NOT_SUPPORTED;
    }
    current_stream_ = stream;
    stream_bound_ = true;
    custatevec_uses_current_stream_ = !set_stream_known_unsupported_;
  }
  void torch_to_custatevec() {
    if (custatevec_uses_current_stream_ || current_stream_ == nullptr) return;
    check_cuda(cudaEventRecord(resources_.torch_to_custatevec, current_stream_), "record torch-to-cuStateVec event");
    check_cuda(cudaStreamWaitEvent(nullptr, resources_.torch_to_custatevec, 0), "wait torch-to-cuStateVec event");
  }
  void custatevec_to_torch() {
    if (custatevec_uses_current_stream_ || current_stream_ == nullptr) return;
    check_cuda(cudaEventRecord(resources_.custatevec_to_torch, nullptr), "record cuStateVec-to-torch event");
    check_cuda(cudaStreamWaitEvent(current_stream_, resources_.custatevec_to_torch, 0),
               "wait cuStateVec-to-torch event");
  }
  void validate_parameters(const torch::Tensor& parameters) const {
    if (!parameters.is_cuda() || parameters.get_device() != device_ || parameters.scalar_type() != kRealType ||
        !parameters.is_contiguous() || parameters.dim() != 1 || parameters.numel() != parameter_count_)
      throw std::invalid_argument(
          "parameters must be a contiguous CUDA vector matching the parameter count and executor precision");
  }
  void validate_weights(const torch::Tensor& weights) const {
    ready();
    if (!weights.is_cuda() || weights.get_device() != device_ || weights.scalar_type() != kRealType ||
        !weights.is_contiguous() || weights.dim() != 1 || weights.numel() != static_cast<int64_t>(obs_p_.size()))
      throw std::invalid_argument(
          "coefficients must be a contiguous CUDA vector matching the observable count and executor precision");
  }
  void validate_external_state(const torch::Tensor& state) const {
    if (!state.is_cuda() || state.get_device() != device_ || state.scalar_type() != kStateType ||
        state.dim() != 1 || !state.is_contiguous() || state.requires_grad() || state.numel() != (int64_t{1} << nqubit_))
      throw std::invalid_argument(
          "state must be a contiguous, non-differentiable tensor of the executor dtype on its device with 2**n "
          "amplitudes");
  }
  torch::Tensor compute_pauli_expectations(const torch::Tensor& state,
                                           const std::vector<std::vector<int>>& observable_paulis,
                                           const std::vector<std::vector<int>>& observable_bits) {
    if (observable_paulis.empty() || observable_paulis.size() != observable_bits.size())
      throw std::invalid_argument("Pauli observables must be non-empty and have consistent plan lengths");
    std::vector<std::vector<custatevecPauli_t>> paulis(observable_paulis.size());
    std::vector<std::vector<int32_t>> bits(observable_bits.size());
    std::vector<const custatevecPauli_t*> pauli_ptrs;
    std::vector<const int32_t*> bit_ptrs;
    std::vector<uint32_t> lengths;
    std::vector<double> output(observable_paulis.size());
    for (size_t i = 0; i < observable_paulis.size(); ++i) {
      if (observable_paulis[i].empty() || observable_paulis[i].size() != observable_bits[i].size())
        throw std::invalid_argument("each Pauli observable must have matching non-empty Pauli and bit lists");
      for (int value : observable_paulis[i]) {
        if (value < 1 || value > 3) throw std::invalid_argument("invalid Pauli observable value");
        paulis[i].push_back(static_cast<custatevecPauli_t>(value));
      }
      for (int value : observable_bits[i]) {
        if (value < 0 || value >= nqubit_) throw std::invalid_argument("Pauli observable bit is out of range");
        bits[i].push_back(value);
      }
      pauli_ptrs.push_back(paulis[i].data());
      bit_ptrs.push_back(bits[i].data());
      lengths.push_back(bits[i].size());
    }
    bind_current_stream();
    // The conjugate copy must run after any producer stream has handed off the state.
    const auto resolved_state = state.resolve_conj();
    torch_to_custatevec();
    check_custatevec(custatevecComputeExpectationsOnPauliBasis(resources_.handle, resolved_state.data_ptr(), kCudaType,
                                                               nqubit_, output.data(), pauli_ptrs.data(), output.size(),
                                                               bit_ptrs.data(), lengths.data()),
                     "custatevecComputeExpectationsOnPauliBasis");
    custatevec_to_torch();
    if (custatevec_uses_current_stream_) {
      check_cuda(cudaStreamSynchronize(current_stream_), "synchronize Pauli expectation stream");
    } else {
      check_cuda(cudaDeviceSynchronize(), "synchronize Pauli expectation");
    }
    return torch::from_blob(output.data(), {static_cast<int64_t>(output.size())},
                            torch::TensorOptions().dtype(torch::kFloat64))
        .clone()
        .to(kRealType)
        .to(torch::Device(torch::kCUDA, device_));
  }
  std::vector<Real> parameter_values(const torch::Tensor& parameters) {
    validate_parameters(parameters);
    if (parameters.numel() == 0) return {};

    auto host = parameters.to(torch::kCPU).contiguous();
    const Real* ptr = host.data_ptr<Real>();
    return std::vector<Real>(ptr, ptr + host.numel());
  }
  void ensure_state() {
    if (!state_.defined()) {
      const c10::InferenceMode inference_mode(false);
      state_ = torch::empty({int64_t{1} << nqubit_},
                            torch::TensorOptions().dtype(kStateType).device(torch::kCUDA, device_));
    }
  }
  void prepare_initial(Complex amplitude = {1, 0}) {
    ensure_state();
    if (initial_state_.defined()) {
      state_.copy_(initial_state_);
      return;
    }
    state_.zero_();
    if (amplitude != Complex(0, 0)) state_.index({0}).fill_(amplitude);
  }
  void run_forward(const torch::Tensor& parameters) {
    ready();
    require_runtime_matrices();
    bind_current_stream();
    ++generation_;
    state_ready_ = false;
    last_parameter_values_ = parameter_values(parameters);
    prepare_initial();
    for (const auto& op : ops_) apply_forward(op);
    mark_forward_prepared();
  }
  void apply_forward(const Op& op) {
    if (op.opcode == OpCode::Matrix || op.opcode == OpCode::RuntimeMatrix || op.opcode == OpCode::Permutation)
      apply_matrix(state_, op, false);
    else if (op.opcode == OpCode::PauliRotation)
      apply_rotation(
          state_, op,
          op.parameter_index >= 0 ? -0.5 * op.parameter_scale * last_parameter_values_[op.parameter_index] : op.angle);
    else if (op.opcode == OpCode::Phase)
      apply_phase(state_, op,
                  op.parameter_index >= 0 ? op.parameter_scale * last_parameter_values_[op.parameter_index] : op.angle);
  }
  void require_runtime_matrices() const {
    if (!runtime_op_indices_.empty() && !runtime_matrices_ready_)
      throw std::runtime_error("set runtime matrices before executing a dynamic gate");
  }
  void mark_forward_prepared() {
    state_ready_ = true;
    prepared_generation_ = generation_;
    prepared_state_version_ = state_._version();
  }
  void ensure_sampler(uint32_t shots) {
    if (resources_.sampler != nullptr) {
      if (sampler_max_shots_ >= shots) return;
      sampler_max_shots_ = 0;
      check_custatevec(custatevecSamplerDestroy(std::exchange(resources_.sampler, nullptr)),
                       "custatevecSamplerDestroy");
    }
    size_t size = 0;
    check_custatevec(custatevecSamplerCreate(resources_.handle, state_.data_ptr(), kCudaType, nqubit_,
                                             &resources_.sampler, shots, &size),
                     "custatevecSamplerCreate");
    sampler_workspace_ = size ? torch::empty({static_cast<int64_t>(size)},
                                             torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_))
                              : torch::Tensor();
    sampler_workspace_bytes_ = size;
    sampler_max_shots_ = shots;
  }
  // A diagonal with only global targets becomes a controlled scalar on this rank.
  void apply_scalar(torch::Tensor& state, const Op& op, Real real, Real imag) {
    uint64_t mask = 0;
    for (int bit : op.controls) mask |= uint64_t{1} << bit;
    dq_apply_scalar(state.data_ptr(), state.numel(), mask, real, imag, current_stream_);
    check_cuda(cudaGetLastError(), "apply shard phase");
  }
  void apply_matrix(torch::Tensor& state, const Op& op, bool adjoint) {
    if (op.opcode == OpCode::Permutation) {
      if (op.diagonal_only && op.permutation_only) return;
      if (op.targets.empty()) {
        const auto value = op.diagonals[adjoint ? 1 : 0][0];
        return apply_scalar(state, op, value.real(), value.imag());
      }
      torch_to_custatevec();
      auto& permutation = op.permutations[adjoint ? 1 : 0];
      const auto* diagonal = op.diagonals[adjoint ? 1 : 0].data();
      if (op.diagonal_offset >= 0)
        diagonal = fixed_diagonals_.data_ptr<Complex>() + op.diagonal_offset +
                   (adjoint ? op.diagonals[0].size() : 0);
      check_custatevec(
          custatevecApplyGeneralizedPermutationMatrix(
              resources_.handle, state.data_ptr(), kCudaType, nqubit_,
              op.diagonal_only ? nullptr : const_cast<custatevecIndex_t*>(permutation.data()),
              op.permutation_only ? nullptr : diagonal, kCudaType, 0, op.targets.data(), op.targets.size(),
              op.controls.empty() ? nullptr : op.controls.data(), op.values.empty() ? nullptr : op.values.data(),
              op.controls.size(), workspace_bytes_ ? workspace_.data_ptr() : nullptr, workspace_bytes_),
          "structured matrix");
      custatevec_to_torch();
      return;
    }

    torch_to_custatevec();

    const auto& matrix = adjoint ? op.inverse_matrix : op.matrix;
    check_custatevec(custatevecApplyMatrix(resources_.handle, state.data_ptr(), kCudaType, nqubit_, matrix.data_ptr(),
                                           kCudaType, CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, op.targets.data(),
                                           op.targets.size(), op.controls.empty() ? nullptr : op.controls.data(),
                                           op.values.empty() ? nullptr : op.values.data(), op.controls.size(),
                                           kComputeType, workspace_bytes_ ? workspace_.data_ptr() : nullptr,
                                           workspace_bytes_),
                     "custatevecApplyMatrix");
    custatevec_to_torch();
  }
  void apply_phase(torch::Tensor& state, const Op& op, double angle, bool adjoint = false) {
    Complex runtime[2];
    const auto* diagonal = runtime;
    if (op.diagonal_offset >= 0) {
      diagonal = fixed_diagonals_.data_ptr<Complex>() + op.diagonal_offset + (adjoint ? 2 : 0);
    } else {
      runtime[0] = {1, 0};
      runtime[1] = {Real(std::cos(angle)), Real(std::sin(adjoint ? -angle : angle))};
    }

    torch_to_custatevec();
    check_custatevec(custatevecApplyGeneralizedPermutationMatrix(
                         resources_.handle, state.data_ptr(), kCudaType, nqubit_, nullptr, diagonal, kCudaType, 0,
                         op.targets.data(), 1, op.controls.empty() ? nullptr : op.controls.data(),
                         op.values.empty() ? nullptr : op.values.data(), op.controls.size(),
                         workspace_bytes_ ? workspace_.data_ptr() : nullptr, workspace_bytes_),
                     "phase diagonal");
    custatevec_to_torch();
  }
  void apply_rotation(torch::Tensor& state, const Op& op, double angle) {
    if (op.targets.empty()) return apply_scalar(state, op, std::cos(angle), std::sin(angle));
    torch_to_custatevec();
    std::vector<custatevecPauli_t> paulis;
    for (int pauli : op.paulis) paulis.push_back(static_cast<custatevecPauli_t>(pauli));
    check_custatevec(custatevecApplyPauliRotation(resources_.handle, state.data_ptr(), kCudaType, nqubit_, angle,
                                                  paulis.data(), op.targets.data(), op.targets.size(),
                                                  op.controls.empty() ? nullptr : op.controls.data(),
                                                  op.values.empty() ? nullptr : op.values.data(), op.controls.size()),
                     "custatevecApplyPauliRotation");
    custatevec_to_torch();
  }
  void apply_inverse(torch::Tensor& state, const Op& op, double theta) {
    if (op.opcode == OpCode::Matrix || op.opcode == OpCode::RuntimeMatrix || op.opcode == OpCode::Permutation)
      apply_matrix(state, op, true);
    else if (op.opcode == OpCode::PauliRotation)
      apply_rotation(state, op, op.parameter_index >= 0 ? 0.5 * op.parameter_scale * theta : -op.angle);
    else if (op.opcode == OpCode::Phase)
      apply_phase(state, op, op.parameter_index >= 0 ? op.parameter_scale * theta : op.angle, true);
  }
  torch::Tensor build_weighted_adjoint_state(const torch::Tensor& weights) {
    bind_current_stream();
    auto adjoint = torch::zeros_like(state_);
    const auto resolved_weights = weights.resolve_neg();
    for (int64_t index = 0; index < resolved_weights.numel(); ++index) {
      uint64_t x = 0, z = 0;
      int num_y = 0;
      for (size_t j = 0; j < obs_p_[index].size(); ++j) {
        int pauli = obs_p_[index][j], bit = obs_b_[index][j];
        if (pauli == 1 || pauli == 2) x |= uint64_t{1} << bit;
        if (pauli == 2 || pauli == 3) z |= uint64_t{1} << bit;
        if (pauli == 2) ++num_y;
      }
      dq_pauli_action(state_.data_ptr(), adjoint.data_ptr(), state_.numel(), x, z, num_y,
                      resolved_weights.data_ptr<Real>() + index, current_stream_);
      check_cuda(cudaGetLastError(), "adjoint Pauli accumulation");
    }
    return adjoint;
  }
  void require_prepared_state(int64_t expected_generation) const {
    if (!state_ready_ || prepared_generation_ != expected_generation || generation_ != expected_generation)
      throw std::runtime_error("prepared adjoint state is stale; execute forward again");
    if (state_._version() != prepared_state_version_)
      throw std::runtime_error("prepared adjoint state was modified in place; execute forward again");
  }
  torch::Tensor matrix_gradient(const Op& op, const torch::Tensor& adjoint) const {
    // cuStateVec lists target bits from least to most significant. Form (target, environment)
    // matrices in row-major gate order, selecting only active control amplitudes.
    std::vector<int64_t> axes;
    for (auto bit = op.targets.rbegin(); bit != op.targets.rend(); ++bit) axes.push_back(nqubit_ - 1 - *bit);
    for (int axis = 0; axis < nqubit_; ++axis)
      if (std::find(op.targets.begin(), op.targets.end(), nqubit_ - 1 - axis) == op.targets.end()) axes.push_back(axis);
    const std::vector<int64_t> shape(nqubit_, 2);
    auto local = [&](const torch::Tensor& state) {
      auto view = state.view(shape);
      for (int bit : op.controls) view = view.narrow(nqubit_ - 1 - bit, 1, 1);
      return view.permute(axes);
    };
    auto psi = local(state_);
    auto lambda = local(adjoint);
    // Tile before reshaping to limit each packed operand to 64 MiB.
    constexpr int64_t tile_bytes = 64LL << 20;
    int64_t bytes = psi.nbytes();
    std::vector<int64_t> split;
    for (int axis = op.targets.size(); axis < nqubit_ && bytes > tile_bytes; ++axis) {
      if (psi.size(axis) == 1) continue;
      split.push_back(axis);
      bytes /= 2;
    }
    auto grad = torch::zeros_like(op.matrix);
    for (int64_t tile = 0; tile < (int64_t{1} << split.size()); ++tile) {
      auto part = [&](torch::Tensor view) {
        for (size_t i = 0; i < split.size(); ++i) view = view.narrow(split[i], (tile >> i) & 1, 1);
        return view.reshape({op.matrix.size(0), -1});
      };
      grad.addmm_(part(lambda), part(psi).conj().transpose(0, 1));
    }
    return grad.mul_(2);
  }
  torch::Tensor reverse_prepared(const torch::Tensor& weights, int64_t expected_generation,
                                 std::vector<torch::Tensor>* matrix_gradients = nullptr) {
    require_prepared_state(expected_generation);
    auto adjoint = build_weighted_adjoint_state(weights);
    auto gradients =
        torch::zeros({parameter_count_}, torch::TensorOptions().dtype(kRealType).device(torch::kCUDA, device_));

    // A block-reduction buffer is reused in stream order for all parameter contributions.
    auto partial = torch::empty({1024}, gradients.options());
    state_ready_ = false;
    prepared_generation_ = -1;
    ++generation_;
    for (auto iterator = ops_.rbegin(); iterator != ops_.rend(); ++iterator) {
      const Op& op = *iterator;
      reverse_gate(op, adjoint, gradients, partial, matrix_gradients);
    }
    if (matrix_gradients) std::reverse(matrix_gradients->begin(), matrix_gradients->end());
    return gradients;
  }

  void reverse_gate(const Op& op, torch::Tensor& adjoint, torch::Tensor& gradients, torch::Tensor& partial,
                    std::vector<torch::Tensor>* matrix_gradients) {
    const double theta = op.parameter_index >= 0 ? last_parameter_values_[op.parameter_index] : 0.0;
    uint64_t controls = 0;
    for (int bit : op.controls) controls |= uint64_t{1} << bit;
    if (op.parameter_index >= 0 && op.gradient_kind == GradientKind::Phase) {
      // The phase generator projects onto target=1 with all controls active.
      uint64_t projector = controls | (uint64_t{1} << op.targets[0]);
      dq_pauli_contract(state_.data_ptr(), adjoint.data_ptr(), partial.data_ptr<Real>(), state_.numel(), 0, 0, 0,
                        projector, current_stream_);
      check_cuda(cudaGetLastError(), "phase gradient contraction");
      gradients.index({op.parameter_index}).add_(partial.sum() * (-2.0 * op.parameter_scale));
    }
    if (op.parameter_index >= 0 && op.gradient_kind == GradientKind::PauliGenerator) {
      uint64_t x = 0, z = 0;
      int num_y = 0;
      for (size_t j = 0; j < op.paulis.size(); ++j) {
        int pauli = op.paulis[j], bit = op.targets[j];
        if (pauli == 1 || pauli == 2) x |= uint64_t{1} << bit;
        if (pauli == 2 || pauli == 3) z |= uint64_t{1} << bit;
        if (pauli == 2) ++num_y;
      }
      dq_pauli_contract(state_.data_ptr(), adjoint.data_ptr(), partial.data_ptr<Real>(), state_.numel(), x, z, num_y,
                        controls, current_stream_);
      check_cuda(cudaGetLastError(), "Pauli gradient contraction");
      gradients.index({op.parameter_index}).add_(partial.sum() * (-2.0 * op.generator_coeff));
    }
    apply_inverse(state_, op, theta);
    if (matrix_gradients && op.opcode == OpCode::RuntimeMatrix)
      matrix_gradients->push_back(matrix_gradient(op, adjoint));
    apply_inverse(adjoint, op, theta);
  }

  int nqubit_, device_;
  NativeResources resources_;
  cudaStream_t current_stream_{nullptr};
  bool stream_bound_{false};
  bool set_stream_known_unsupported_{false}, custatevec_uses_current_stream_{false};
  torch::Tensor state_, initial_state_, workspace_, sampler_workspace_, fixed_diagonals_;
  size_t workspace_bytes_{0}, sampler_workspace_bytes_{0};
  uint32_t sampler_max_shots_{0};
  int parameter_count_{0};
  int64_t generation_{0}, plan_version_{0}, prepared_generation_{-1};
  int64_t prepared_state_version_{0};
  std::vector<Real> last_parameter_values_;
  std::vector<Op> ops_;
  std::vector<size_t> runtime_op_indices_;
  bool runtime_matrices_ready_{false};
  std::vector<std::vector<int>> obs_p_, obs_b_;
  bool compiled_{false}, closed_{false}, state_ready_{false};
};
#include "_distributed.h"
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  py::class_<GPUCircuitExecutor>(module, "GPUCircuitExecutor", py::module_local())
      .def(py::init<int, int>())
      .def("compile", &GPUCircuitExecutor::compile)
      .def("set_runtime_matrices", &GPUCircuitExecutor::set_runtime_matrices)
      .def("restore_forward", &GPUCircuitExecutor::restore_forward)
      .def("execute", &GPUCircuitExecutor::execute)
      .def("wait_for_state", &GPUCircuitExecutor::wait_for_state)
      .def("expectation", &GPUCircuitExecutor::expectation)
      .def("expectation_from_state", &GPUCircuitExecutor::expectation_from_state)
      .def("adjoint_vjp_prepared", &GPUCircuitExecutor::adjoint_vjp_prepared)
      .def("adjoint_vjp_with_matrices", &GPUCircuitExecutor::adjoint_vjp_with_matrices)

      .def("memory_report", &GPUCircuitExecutor::memory_report)

      .def("sample", &GPUCircuitExecutor::sample)
      .def("generation", &GPUCircuitExecutor::generation)
      .def("plan_version", &GPUCircuitExecutor::plan_version)
      .def("close", &GPUCircuitExecutor::close);
  bind_distributed(module);
}
