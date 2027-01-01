#include "compiler/slang_jit.hpp"

#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <shader-slang/slang-com-ptr.h>
#include <shader-slang/slang.h>
#include <stdexcept>

namespace vulkann
{
namespace compiler
{

namespace
{

uint64_t fnv1a_hash(const std::string &a, const std::string &b) noexcept
{
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const std::string &s)
    {
        for (unsigned char c : s)
        {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        h ^= 0xffULL;
        h *= 1099511628211ULL;
    };
    mix(a);
    mix(b);
    return h;
}

std::filesystem::path jit_cache_dir()
{
    const char *home = std::getenv("HOME");
    if (home == nullptr || home[0] == '\0')
    {
        return {};
    }
    return std::filesystem::path(home) / ".cache" / "vulkann" / "jit";
}

bool try_load_disk_spv(uint64_t hash, std::vector<uint32_t> &out_spv)
{
    const auto dir = jit_cache_dir();
    if (dir.empty())
    {
        return false;
    }
    const auto path = dir / (std::to_string(hash) + ".spv");
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open())
    {
        return false;
    }
    const std::streamsize bytes = ifs.tellg();
    if (bytes <= 0 || (bytes % 4) != 0)
    {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out_spv.resize(static_cast<size_t>(bytes) / 4u);
    if (!ifs.read(reinterpret_cast<char *>(out_spv.data()), bytes))
    {
        out_spv.clear();
        return false;
    }
    return true;
}

void try_save_disk_spv(uint64_t hash, const std::vector<uint32_t> &spv) noexcept
{
    try
    {
        const auto dir = jit_cache_dir();
        if (dir.empty())
        {
            return;
        }
        std::filesystem::create_directories(dir);
        const auto path = dir / (std::to_string(hash) + ".spv");
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (ofs.is_open())
        {
            ofs.write(reinterpret_cast<const char *>(spv.data()),
                      static_cast<std::streamsize>(spv.size() * sizeof(uint32_t)));
        }
    }
    catch (...)
    {
    }
}

slang::IGlobalSession *get_global_session()
{
    static Slang::ComPtr<slang::IGlobalSession> global_session;
    static std::once_flag once;
    std::call_once(
        once,
        []()
        {
            SlangGlobalSessionDesc desc{};
            if (SLANG_FAILED(slang::createGlobalSession(&desc, global_session.writeRef())))
            {
                throw std::runtime_error("Failed to create Slang global session");
            }
        });
    return global_session.get();
}

} // namespace

SlangJitCompiler &SlangJitCompiler::instance()
{
    static SlangJitCompiler *inst = new SlangJitCompiler();
    return *inst;
}

size_t SlangJitCompiler::compile_count() const noexcept
{
    std::lock_guard<std::mutex> lk(mutex_);
    return total_compiles_;
}

size_t SlangJitCompiler::cache_size() const noexcept
{
    std::lock_guard<std::mutex> lk(mutex_);
    return cache_.size();
}

void SlangJitCompiler::clear_memory_cache()
{
    std::lock_guard<std::mutex> lk(mutex_);
    cache_.clear();
}

JitCompileResult SlangJitCompiler::compile_to_spirv(const std::string &source,
                                                    const std::string &entry_point)
{
    const uint64_t hash = fnv1a_hash(entry_point, source);
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = cache_.find(hash);
        if (it != cache_.end())
        {
            return JitCompileResult{hash, it->second, true};
        }
    }

    std::vector<uint32_t> spv;
    if (try_load_disk_spv(hash, spv))
    {
        std::lock_guard<std::mutex> lk(mutex_);
        cache_.emplace(hash, spv);
        return JitCompileResult{hash, std::move(spv), true};
    }

    slang::IGlobalSession *global = get_global_session();

    slang::TargetDesc target_desc{};
    target_desc.format = SLANG_SPIRV;
    target_desc.profile = global->findProfile("spirv_1_5");

    slang::SessionDesc session_desc{};
    session_desc.targets = &target_desc;
    session_desc.targetCount = 1;

    Slang::ComPtr<slang::ISession> session;
    if (SLANG_FAILED(global->createSession(session_desc, session.writeRef())))
    {
        throw std::runtime_error("Failed to create Slang JIT session");
    }

    Slang::ComPtr<slang::IBlob> diag;
    const std::string mod_name = "vulkann_jit_" + std::to_string(hash);
    slang::IModule *module = session->loadModuleFromSourceString(
        mod_name.c_str(), (mod_name + ".slang").c_str(), source.c_str(), diag.writeRef());
    if (module == nullptr)
    {
        std::string msg = diag ? std::string(static_cast<const char *>(diag->getBufferPointer()),
                                             diag->getBufferSize())
                               : "unknown Slang parse error";
        throw std::runtime_error("Slang JIT loadModuleFromSourceString failed: " + msg);
    }

    Slang::ComPtr<slang::IEntryPoint> ep;
    if (SLANG_FAILED(module->findEntryPointByName(entry_point.c_str(), ep.writeRef())) || !ep)
    {
        throw std::runtime_error("Slang JIT entry point not found: " + entry_point);
    }

    std::array<slang::IComponentType *, 2> components = {module, ep.get()};
    Slang::ComPtr<slang::IComponentType> program;
    if (SLANG_FAILED(session->createCompositeComponentType(components.data(),
                                                           static_cast<SlangInt>(components.size()),
                                                           program.writeRef(), diag.writeRef())))
    {
        std::string msg = diag ? std::string(static_cast<const char *>(diag->getBufferPointer()),
                                             diag->getBufferSize())
                               : "composite error";
        throw std::runtime_error("Slang JIT createCompositeComponentType failed: " + msg);
    }

    Slang::ComPtr<slang::IComponentType> linked;
    if (SLANG_FAILED(program->link(linked.writeRef(), diag.writeRef())))
    {
        std::string msg = diag ? std::string(static_cast<const char *>(diag->getBufferPointer()),
                                             diag->getBufferSize())
                               : "link error";
        throw std::runtime_error("Slang JIT link failed: " + msg);
    }

    Slang::ComPtr<slang::IBlob> code_blob;
    if (SLANG_FAILED(linked->getEntryPointCode(0, 0, code_blob.writeRef(), diag.writeRef())) ||
        !code_blob)
    {
        std::string msg = diag ? std::string(static_cast<const char *>(diag->getBufferPointer()),
                                             diag->getBufferSize())
                               : "codegen error";
        throw std::runtime_error("Slang JIT getEntryPointCode failed: " + msg);
    }

    const size_t byte_size = code_blob->getBufferSize();
    if (byte_size == 0 || (byte_size % 4u) != 0u)
    {
        throw std::runtime_error("Slang JIT produced invalid SPIR-V byte size");
    }
    spv.resize(byte_size / 4u);
    std::memcpy(spv.data(), code_blob->getBufferPointer(), byte_size);

    try_save_disk_spv(hash, spv);

    {
        std::lock_guard<std::mutex> lk(mutex_);
        cache_.emplace(hash, spv);
        total_compiles_ += 1;
    }
    return JitCompileResult{hash, std::move(spv), false};
}

} // namespace compiler
} // namespace vulkann
