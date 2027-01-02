#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace vulkann
{
namespace compiler
{

struct JitCompileResult
{
    uint64_t hash = 0;
    std::vector<uint32_t> spirv;
    bool cache_hit = false;
};

// In-process Slang -> SPIR-V JIT compiler backed by libslang-compiler with
// memory + disk (~/.cache/vulkann/jit/) caching keyed by source+entry hash.
class SlangJitCompiler
{
  public:
    static SlangJitCompiler &instance();

    JitCompileResult compile_to_spirv(const std::string &source, const std::string &entry_point);

    size_t compile_count() const noexcept;
    size_t cache_size() const noexcept;
    void clear_memory_cache();

  private:
    SlangJitCompiler() = default;
    ~SlangJitCompiler() = default;

    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> cache_;
    size_t total_compiles_ = 0;
};

} // namespace compiler
} // namespace vulkann
