// Each rank reuses one GPUCircuitExecutor from _gpu_executor.cpp.
class DistributedGPUCircuitExecutor {
  using State = std::vector<torch::Tensor>;
  using Bits = std::vector<std::vector<int>>;
  struct Segment {
    size_t begin, end;
    std::vector<int2> swaps;
  };
  struct Word {
    uint64_t x = 0, z = 0;
    int ny = 0;
  };
  int local_, global_ = 0;
  bool peer_access_ = true;
  // Host staging uses at most two 64 MiB slots per device.
  static constexpr int64_t chunk_size = (64LL << 20) / sizeof(Complex);
  struct Staging {
    torch::Tensor buffer;
    c10::cuda::CUDAStream receive;
    cudaEvent_t sent{}, received[2]{};

    Staging(int device, int64_t elements)
        : buffer(torch::empty(
              {elements}, torch::TensorOptions().dtype(kStateType).device(torch::kCPU).pinned_memory(true))),
          receive(c10::cuda::getStreamFromPool(false, device)) {}
    void initialize() {
      check_cuda(cudaEventCreateWithFlags(&sent, cudaEventDisableTiming), "create send event");
      for (auto& event : received)
        check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "create receive event");
    }
    ~Staging() {
      if (sent) cudaEventDestroy(sent);
      for (auto event : received)
        if (event) cudaEventDestroy(event);
    }
  };
  std::vector<std::unique_ptr<Staging>> staging_;
  std::vector<std::unique_ptr<GPUCircuitExecutor>> ranks_;
  std::vector<custatevecHandle_t> handles_;
  std::vector<Segment> segments_;
  std::vector<uint32_t> active_;
  std::vector<Word> words_;
  std::vector<uint64_t> z_masks_;
  std::vector<Complex> initial_column_;
  int64_t forward_count_ = 0, forward_swaps_ = 0, reverse_swaps_ = 0;
  int64_t forward_pairs_ = 0, reverse_pairs_ = 0, sent_ = 0;

 public:
  DistributedGPUCircuitExecutor(int local, const std::vector<int>& devices,
                                const std::vector<std::vector<std::pair<int, int>>>& swaps,
                                std::vector<uint32_t> active, const Bits& paulis, const Bits& bits)
      : local_(local), active_(std::move(active)) {
    size_t count = devices.size();
    if (count < 2 || count > 32 || (count & (count - 1)) || swaps.size() != active_.size())
      throw std::invalid_argument("invalid distributed plan");
    while ((size_t{1} << global_) < count) ++global_;
    initial_column_.resize(count, {0, 0});
    initial_column_[0] = {1, 0};
    for (int device : devices) {
      const c10::cuda::CUDAGuard guard(device);
      for (int peer : devices) {
        if (device == peer || !peer_access_) continue;
        int supported = 0;
        check_cuda(cudaDeviceCanAccessPeer(&supported, device, peer), "query P2P");
        if (!supported) {
          peer_access_ = false;
          continue;
        }
        // The allocator also grants access to async pools and expandable segments.
        try {
          c10::cuda::CUDACachingAllocator::enablePeerAccess(device, peer);
        } catch (const c10::Error& error) {
          peer_access_ = false;
          TORCH_WARN("Failed to enable P2P from GPU ", device, " to GPU ", peer,
                     ", falling back to host staging. ", error.what_without_backtrace());
        }
      }
      auto rank = std::make_unique<GPUCircuitExecutor>(local, device);
      rank->distributed_ = true;
      handles_.push_back(rank->resources_.handle);
      ranks_.push_back(std::move(rank));
    }
    // Verify peer memory access with a device-side read.
    for (auto& dst : ranks_) {
      for (auto& src : ranks_) {
        if (src == dst || !peer_access_) continue;
        auto options = torch::TensorOptions().dtype(kRealType);
        auto input = torch::full({2}, 1.f, options.device(torch::kCUDA, src->device_));
        auto output = torch::zeros({2}, options.device(torch::kCUDA, dst->device_));
        auto weight = torch::ones({1}, output.options());
        const c10::cuda::CUDAGuard guard(dst->device_);
        c10::cuda::getCurrentCUDAStream(src->device_).synchronize();
        dq_pauli_action(input.data_ptr(), output.data_ptr(), 1, 0, 0, 0, weight.data_ptr<Real>(),
                        c10::cuda::getCurrentCUDAStream(dst->device_).stream());
        check_cuda(cudaGetLastError(), "probe peer read");
        peer_access_ = output.sum().item<Real>() == 2.f;
      }
    }
    // Each segment starts at a layout change and runs locally until the next exchange.
    for (size_t i = 0; i < swaps.size(); ++i) {
      if (i && swaps[i].empty()) continue;
      if (i) segments_.back().end = i;
      segments_.push_back({i, swaps.size(), {}});
      for (auto [g, l] : swaps[i]) {
        if (g < local || g >= local + global_ || l < 0 || l >= local)
          throw std::invalid_argument("invalid global/local swap");
        segments_.back().swaps.push_back(int2{g, l});
      }
    }
    if (!peer_access_ &&
        std::any_of(segments_.begin(), segments_.end(), [](const auto& s) { return !s.swaps.empty(); })) {
      const int64_t elements = std::min(int64_t{1} << (local_ - 1), 2 * chunk_size);
      staging_.reserve(count);
      for (int device : devices) {
        const c10::cuda::CUDAGuard guard(device);
        staging_.push_back(std::make_unique<Staging>(device, elements));
        staging_.back()->initialize();
      }
    }
    words_ = compile_words(paulis, bits);
    if (words_.size() > 1 && std::all_of(words_.begin(), words_.end(), [](Word word) { return word.x == 0; }))
      for (auto word : words_) z_masks_.push_back(word.z);
  }

  void set_initial_column(const std::vector<std::complex<Real>>& values) {
    if (values.size() != ranks_.size()) throw std::invalid_argument("invalid initial column size");
    for (size_t i = 0; i < values.size(); ++i) initial_column_[i] = {values[i].real(), values[i].imag()};
  }
  bool peer_access() const { return peer_access_; }
  torch::Tensor transfer(const torch::Tensor& source, torch::Device dest) const {
    if (source.device() == dest) return source;
    return peer_access_ ? source.to(dest) : source.cpu().to(dest);
  }
  GPUCircuitExecutor& shard(size_t rank) { return *ranks_.at(rank); }
  int64_t generation() const { return ranks_.front()->generation(); }
  int64_t plan_version() const { return ranks_.front()->plan_version(); }
  void close() {
    for (auto& rank : ranks_) rank->close();
    staging_.clear();
  }
  void wait_for_state() {
    for (auto& rank : ranks_) rank->wait_for_state();
  }
  void set_runtime_matrices(const State& matrices) {
    for (auto& rank : ranks_) {
      State local;
      for (const auto& m : matrices) local.push_back(transfer(m, torch::Device(torch::kCUDA, rank->device_)));
      rank->set_runtime_matrices(local);
    }
  }
  void restore_forward(const State& states, const torch::Tensor& angles) {
    check_state(states);
    auto values = ranks_[0]->parameter_values(angles);
    for (size_t i = 0; i < ranks_.size(); ++i) {
      auto& r = shard(i);
      const c10::cuda::CUDAGuard guard(r.device_);
      r.ready();
      r.require_runtime_matrices();
      r.bind_current_stream();
      ++r.generation_;
      r.last_parameter_values_ = values;
      r.ensure_state();
      r.state_.copy_(states[i]);
      r.mark_forward_prepared();
    }
  }
  State execute(const torch::Tensor& angles) {
    auto values = ranks_[0]->parameter_values(angles);
    ++forward_count_;
    State states;
    for (size_t i = 0; i < ranks_.size(); ++i) {
      auto& r = shard(i);
      const c10::cuda::CUDAGuard guard(r.device_);
      r.ready();
      r.require_runtime_matrices();
      if (r.ops_.size() != active_.size()) throw std::invalid_argument("inconsistent local plan");
      r.bind_current_stream();
      ++r.generation_;
      r.state_ready_ = false;
      r.last_parameter_values_ = values;
      r.prepare_initial(initial_column_[i]);
      states.push_back(r.state_);
    }
    for (const auto& segment : segments_) {
      swap(states, segment.swaps, false);
      for (size_t i = 0; i < ranks_.size(); ++i) {
        auto& r = shard(i);
        GPUCircuitExecutor::WorkspaceLease lease(r);
        for (size_t j = segment.begin; j < segment.end; ++j)
          if (active_[j] & (1u << i)) r.apply_forward(r.ops_[j]);
      }
    }
    for (auto& rank : ranks_) rank->mark_forward_prepared();
    return states;
  }

  torch::Tensor expectation(const State& states) { return read(states, words_); }
  torch::Tensor expectation_from_state(const State& states, const Bits& paulis, const Bits& bits) {
    return read(states, compile_words(paulis, bits));
  }

  py::tuple adjoint(const torch::Tensor& angles, const torch::Tensor& weights, int64_t generation) {
    ranks_[0]->validate_parameters(angles);
    if (!weights.is_cuda() || weights.get_device() != ranks_[0]->device_ || !weights.is_contiguous() ||
        weights.scalar_type() != kRealType || weights.numel() != int64_t(words_.size()))
      throw std::invalid_argument("invalid adjoint weights");
    State states, lambdas, partials, gradients;
    std::vector<State> matrix_grads(ranks_.size());
    wait_for_state();
    for (auto& rank : ranks_) {
      auto& r = *rank;
      r.require_prepared_state(generation);
      const c10::cuda::CUDAGuard guard(r.device_);
      states.push_back(r.state_);
      lambdas.push_back(z_masks_.empty() ? torch::zeros_like(r.state_) : torch::empty_like(r.state_));
      auto options = r.state_.options().dtype(kRealType);
      gradients.push_back(torch::zeros({r.parameter_count_}, options));
      partials.push_back(torch::empty({1024}, options));
    }
    // The global X mask selects one source shard per destination.
    peer_barrier(words_);
    auto coefficients = weights.resolve_neg();
    auto remote_weights = peer_access_ ? coefficients : coefficients.cpu();
    for (size_t i = 0; i < ranks_.size(); ++i) {
      auto& r = shard(i);
      const c10::cuda::CUDAGuard guard(r.device_);
      r.state_ready_ = false;
      r.prepared_generation_ = -1;
      ++r.generation_;
      auto w = i == 0 ? coefficients : remote_weights.to(r.state_.device());
      if (!z_masks_.empty()) {
        dq_z_observables(states[i].data_ptr(), lambdas[i].data_ptr(), states[i].numel(), i << local_, z_masks_.data(),
                         z_masks_.size(), w.data_ptr<Real>(), r.current_stream_);
        check_cuda(cudaGetLastError(), "distributed Z adjoint");
        continue;
      }
      for (size_t j = 0; j < words_.size(); ++j) {
        auto p = words_[j];
        const auto source = i ^ (p.x >> local_);
        auto input = peer_access_ ? states[source] : transfer(states[source], states[i].device());
        dq_pauli_action(input.data_ptr(), lambdas[i].data_ptr(), states[i].numel(), p.x & local_mask(),
                        p.z & local_mask(), phase(p, source), w.data_ptr<Real>() + j, r.current_stream_);
      }
      check_cuda(cudaGetLastError(), "distributed Pauli action");
    }
    peer_barrier(words_);
    // Stop after the first differentiable gate to skip earlier layout exchanges.
    const auto& ops = ranks_[0]->ops_;
    size_t first = 0;
    while (first < ops.size() && ops[first].parameter_index < 0 && ops[first].opcode != OpCode::RuntimeMatrix) ++first;
    for (auto segment = segments_.rbegin(); segment != segments_.rend(); ++segment) {
      for (size_t i = 0; i < ranks_.size(); ++i) {
        auto& r = shard(i);
        GPUCircuitExecutor::WorkspaceLease lease(r);
        for (size_t j = segment->end; j-- > std::max(segment->begin, first);) {
          const auto& op = r.ops_[j];
          if (active_[j] & (1u << i))
            r.reverse_gate(op, lambdas[i], gradients[i], partials[i], &matrix_grads[i]);
          else if (op.opcode == OpCode::RuntimeMatrix)
            matrix_grads[i].push_back(torch::zeros_like(op.matrix));
        }
      }
      if (segment->begin <= first) break;
      swap(states, segment->swaps, true);
      swap(lambdas, segment->swaps, true);
    }
    for (size_t i = 1; i < ranks_.size(); ++i) {
      gradients[0].add_(transfer(gradients[i], gradients[0].device()));
      for (size_t j = 0; j < matrix_grads[0].size(); ++j)
        matrix_grads[0][j].add_(transfer(matrix_grads[i][j], gradients[0].device()));
    }
    std::reverse(matrix_grads[0].begin(), matrix_grads[0].end());
    return py::make_tuple(gradients[0], matrix_grads[0]);
  }

  py::dict memory_report() const {
    py::dict out;
    for (auto& rank : ranks_) {
      auto report = rank->memory_report();
      for (auto entry : report) {
        int64_t prior = out.contains(entry.first) ? py::cast<int64_t>(out[entry.first]) : 0;
        out[entry.first] = prior + py::cast<int64_t>(entry.second);
      }
    }
    out["host_staging_bytes"] = staging_.empty() ? 0 : staging_[0]->buffer.nbytes() * staging_.size();
    return out;
  }
  py::dict stats() const {
    py::dict out;
    out["p2p"] = peer_access_;
    out["forward_calls"] = forward_count_;
    out["forward_swap_calls"] = forward_swaps_;
    out["forward_swap_pairs"] = forward_pairs_;
    out["backward_swap_calls"] = reverse_swaps_;
    out["backward_swap_pairs"] = reverse_pairs_;
    out["estimated_bytes_sent"] = sent_;
    return out;
  }

  torch::Tensor sample(const State& states, const std::vector<int>& bits, const torch::Tensor& randoms) {
    check_state(states);
    if (randoms.is_cuda() || randoms.scalar_type() != torch::kFloat64 || !randoms.is_contiguous() ||
        randoms.numel() <= 0 || randoms.numel() > INT32_MAX)
      throw std::invalid_argument("expected CPU float64 randoms");
    for (int bit : bits)
      if (bit < 0 || bit >= local_ + global_) throw std::invalid_argument("invalid sample bit");
    int shots = randoms.numel();
    wait_for_state();
    std::vector<double> edges(ranks_.size() + 1);
    for (size_t i = 0; i < ranks_.size(); ++i) {
      auto& r = shard(i);
      const c10::cuda::CUDAGuard guard(r.device_);
      // The sampler points to the executor buffer, which holds the last batch row.
      if (states[i].data_ptr() != r.state_.data_ptr()) r.state_.copy_(states[i]);
      r.torch_to_custatevec();
      r.ensure_sampler(shots);
      check_custatevec(
          custatevecSamplerPreprocess(handles_[i], r.resources_.sampler,
                                      r.sampler_workspace_bytes_ ? r.sampler_workspace_.data_ptr() : nullptr,
                                      r.sampler_workspace_bytes_),
          "sampler preprocess");
    }
    for (size_t i = 0; i < ranks_.size(); ++i) {
      auto& r = shard(i);
      const c10::cuda::CUDAGuard guard(r.device_);
      check_cuda(cudaStreamSynchronize(r.custatevec_uses_current_stream_ ? r.current_stream_ : nullptr), "sampler");
      double norm = 0;
      check_custatevec(custatevecSamplerGetSquaredNorm(handles_[i], r.resources_.sampler, &norm), "sampler norm");
      edges[i + 1] = edges[i] + norm;
    }
    if (!(edges.back() > 0)) throw std::runtime_error("invalid state norm");
    std::vector<double> sorted(randoms.data_ptr<double>(), randoms.data_ptr<double>() + shots);
    std::sort(sorted.begin(), sorted.end());
    auto result = torch::empty({shots}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    auto output = reinterpret_cast<custatevecIndex_t*>(result.data_ptr<int64_t>());
    for (size_t i = 0; i < ranks_.size(); ++i) {
      auto& r = shard(i);
      const c10::cuda::CUDAGuard guard(r.device_);
      auto lo = std::lower_bound(sorted.begin(), sorted.end(), edges[i] / edges.back());
      auto hi = std::lower_bound(lo, sorted.end(), edges[i + 1] / edges.back());
      if (hi == lo) continue;
      auto sampler = r.resources_.sampler;
      check_custatevec(
          custatevecSamplerApplySubSVOffset(handles_[i], sampler, i, ranks_.size(), edges[i], edges.back()),
          "sampler offset");
      check_custatevec(custatevecSamplerSample(handles_[i], sampler, output + (lo - sorted.begin()), bits.data(),
                                               bits.size(), &*lo, hi - lo, CUSTATEVEC_SAMPLER_OUTPUT_RANDNUM_ORDER),
                       "sample shard");
      check_cuda(cudaStreamSynchronize(r.custatevec_uses_current_stream_ ? r.current_stream_ : nullptr), "sample");
    }
    return result;
  }

 private:
  void check_state(const State& states) {
    if (states.size() != ranks_.size()) throw std::invalid_argument("invalid shard count");
    for (size_t i = 0; i < states.size(); ++i) {
      shard(i).ready();
      shard(i).validate_external_state(states[i]);
    }
  }
  uint64_t local_mask() const { return (uint64_t{1} << local_) - 1; }
  int phase(Word p, size_t source) const {
    // Each global Z sign adds two powers of i. Evaluate parity on the source shard.
    return p.ny + 2 * __builtin_parityll(source & (p.z >> local_));
  }
  std::vector<Word> compile_words(const Bits& paulis, const Bits& bits) const {
    if (paulis.size() != bits.size()) throw std::invalid_argument("invalid observable count");
    std::vector<Word> words(paulis.size());
    for (size_t j = 0; j < words.size(); ++j) {
      if (paulis[j].size() != bits[j].size()) throw std::invalid_argument("invalid Pauli string");
      for (size_t k = 0; k < bits[j].size(); ++k) {
        int p = paulis[j][k], b = bits[j][k];
        if (b < 0 || b >= local_ + global_ || p < 1 || p > 3) throw std::invalid_argument("invalid observable");
        if (p != 3) words[j].x |= uint64_t{1} << b;
        if (p != 1) words[j].z |= uint64_t{1} << b;
        words[j].ny += p == 2;
      }
    }
    return words;
  }
  void peer_barrier(const std::vector<Word>& words) {
    if (!peer_access_ || std::none_of(words.begin(), words.end(), [&](Word w) { return w.x >> local_; })) return;
    synchronize_ranks();
  }
  void synchronize_ranks() {
    for (auto& r : ranks_) {
      const c10::cuda::CUDAGuard guard(r->device_);
      check_cuda(cudaEventRecord(r->resources_.stream_handoff, r->current_stream_), "record peer read");
    }
    for (auto& r : ranks_) {
      const c10::cuda::CUDAGuard guard(r->device_);
      for (auto& peer : ranks_)
        if (peer != r)
          check_cuda(cudaStreamWaitEvent(r->current_stream_, peer->resources_.stream_handoff, 0), "wait for peer");
    }
  }
  torch::Tensor read(const State& states, const std::vector<Word>& words) {
    check_state(states);
    wait_for_state();
    peer_barrier(words);
    State values;
    for (size_t i = 0; i < ranks_.size(); ++i) {
      auto& r = shard(i);
      const c10::cuda::CUDAGuard guard(r.device_);
      auto partial = torch::empty({int64_t(words.size()), 1024}, states[i].options().dtype(kRealType));
      if (&words == &words_ && !z_masks_.empty()) {
        dq_z_observables(states[i].data_ptr(), partial.data_ptr(), states[i].numel(), i << local_, z_masks_.data(),
                         z_masks_.size(), nullptr, r.current_stream_);
        check_cuda(cudaGetLastError(), "distributed Z expectations");
        values.push_back(partial.sum(1));
        continue;
      }
      for (size_t j = 0; j < words.size(); ++j) {
        auto p = words[j];
        const auto source = i ^ (p.x >> local_);
        // Im <psi|i P|psi> = Re <psi|P|psi>.
        auto input = peer_access_ ? states[source] : transfer(states[source], states[i].device());
        dq_pauli_contract(input.data_ptr(), states[i].data_ptr(), partial.data_ptr<Real>() + 1024 * j,
                          states[i].numel(), p.x & local_mask(), p.z & local_mask(), phase(p, source) + 1, 0,
                          r.current_stream_);
      }
      check_cuda(cudaGetLastError(), "distributed expectation");
      values.push_back(partial.sum(1));
    }
    peer_barrier(words);
    for (size_t i = 1; i < ranks_.size(); ++i) values[0].add_(transfer(values[i], values[0].device()));
    return values[0];
  }
  void swap(const State& states, const std::vector<int2>& pairs, bool backward) {
    if (pairs.empty()) return;
    if (peer_access_)
      peer_swap(states, pairs);
    else
      staged_swap(states, pairs);
    ++(backward ? reverse_swaps_ : forward_swaps_);
    (backward ? reverse_pairs_ : forward_pairs_) += pairs.size();
    // Count amplitudes whose destination rank differs, excluding intermediate hops.
    const int64_t bytes = states[0].nbytes() * states.size();
    sent_ += bytes - (bytes >> pairs.size());
  }
  void peer_swap(const State& states, const std::vector<int2>& pairs) {
    std::vector<void*> ptrs;
    for (size_t i = 0; i < ranks_.size(); ++i) {
      auto& r = shard(i);
      const c10::cuda::CUDAGuard guard(r.device_);
      r.torch_to_custatevec();
      ptrs.push_back(states[i].data_ptr());
    }
    const c10::cuda::CUDAGuard guard(ranks_[0]->device_);
    check_custatevec(custatevecMultiDeviceSwapIndexBits(handles_.data(), handles_.size(), ptrs.data(), kCudaType,
                                                        global_, local_, pairs.data(), pairs.size(), nullptr, nullptr,
                                                        0, CUSTATEVEC_DEVICE_NETWORK_TYPE_SWITCH),
                     "multi-device swap");
    for (auto& rank : ranks_) {
      const c10::cuda::CUDAGuard local_guard(rank->device_);
      rank->custatevec_to_torch();
    }
  }

  // Each XOR mask partitions the ranks into disjoint pairs. Overlap the send of chunk j+1
  // with the receive of chunk j.
  void staged_swap(const State& states, const std::vector<int2>& pairs) {
    const int64_t count = states[0].numel() >> pairs.size();
    const std::vector<int64_t> shape(local_, 2);
    for (size_t mask = 1; mask < (size_t{1} << pairs.size()); ++mask) {
      size_t delta = 0;
      for (size_t j = 0; j < pairs.size(); ++j)
        if ((mask >> j) & 1) delta |= size_t{1} << (pairs[j].x - local_);
      State slices, packed;
      for (size_t i = 0; i < ranks_.size(); ++i) {
        auto slice = states[i].view(shape);
        for (const auto& p : pairs) slice = slice.narrow(local_ - 1 - p.y, ((i ^ delta) >> (p.x - local_)) & 1, 1);
        slices.push_back(slice);
        packed.push_back(slice.contiguous());
      }
      int slot = 0;
      for (int64_t offset = 0; offset < count; offset += chunk_size) {
        slot = (offset / chunk_size) & 1;
        const auto bytes = std::min(chunk_size, count - offset) * sizeof(Complex);
        for (size_t i = 0; i < ranks_.size(); ++i) {
          auto& link = *staging_[i];
          const c10::cuda::CUDAGuard guard(shard(i).device_);
          auto stream = shard(i).current_stream_;
          // Wait for the peer to finish reading this slot before reusing it.
          if (offset >= 2 * chunk_size)
            check_cuda(cudaStreamWaitEvent(stream, staging_[i ^ delta]->received[slot], 0), "reuse send buffer");
          check_cuda(cudaMemcpyAsync(link.buffer.data_ptr<Complex>() + slot * chunk_size,
                                     packed[i].data_ptr<Complex>() + offset, bytes, cudaMemcpyDeviceToHost,
                                     stream),
                     "send shard chunk");
          check_cuda(cudaEventRecord(link.sent, stream), "record sent");
        }
        for (size_t i = 0; i < ranks_.size(); ++i) {
          auto& link = *staging_[i];
          auto& peer = *staging_[i ^ delta];
          const c10::cuda::CUDAGuard guard(shard(i).device_);
          auto stream = count > chunk_size ? link.receive.stream() : shard(i).current_stream_;
          // Both sends must finish before the receive overwrites the outgoing slice.
          if (count > chunk_size) check_cuda(cudaStreamWaitEvent(stream, link.sent, 0), "wait for outgoing copy");
          check_cuda(cudaStreamWaitEvent(stream, peer.sent, 0), "wait for incoming copy");
          check_cuda(cudaMemcpyAsync(packed[i].data_ptr<Complex>() + offset,
                                     peer.buffer.data_ptr<Complex>() + slot * chunk_size, bytes,
                                     cudaMemcpyHostToDevice, stream),
                     "receive shard chunk");
          check_cuda(cudaEventRecord(link.received[slot], stream), "record received");
        }
      }
      for (size_t i = 0; i < ranks_.size(); ++i) {
        const c10::cuda::CUDAGuard guard(shard(i).device_);
        auto stream = shard(i).current_stream_;
        if (count > chunk_size)
          check_cuda(cudaStreamWaitEvent(stream, staging_[i]->received[slot], 0), "wait for receive");
        check_cuda(cudaStreamWaitEvent(stream, staging_[i ^ delta]->received[slot], 0), "wait for peer receive");
        if (!slices[i].is_contiguous()) slices[i].copy_(packed[i]);
      }
    }
  }
};

void bind_distributed(py::module_& module) {
  using Executor = DistributedGPUCircuitExecutor;
  using Bits = std::vector<std::vector<int>>;
  py::class_<Executor>(module, "DistributedGPUCircuitExecutor", py::module_local())
      .def(py::init<int, const std::vector<int>&, const std::vector<std::vector<std::pair<int, int>>>&,
                    std::vector<uint32_t>, const Bits&, const Bits&>())
      .def("set_initial_column", &Executor::set_initial_column)
      .def("peer_access", &Executor::peer_access)
      .def("shard", &Executor::shard, py::return_value_policy::reference_internal)
      .def("set_runtime_matrices", &Executor::set_runtime_matrices)
      .def("restore_forward", &Executor::restore_forward)
      .def("execute", &Executor::execute)
      .def("wait_for_state", &Executor::wait_for_state)
      .def("expectation", &Executor::expectation)
      .def("expectation_from_state", &Executor::expectation_from_state)
      .def("adjoint_vjp_with_matrices", &Executor::adjoint)
      .def("memory_report", &Executor::memory_report)
      .def("stats", &Executor::stats)
      .def("sample", &Executor::sample)
      .def("generation", &Executor::generation)
      .def("plan_version", &Executor::plan_version)
      .def("close", &Executor::close);
}
