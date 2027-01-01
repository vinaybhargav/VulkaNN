#include "core/intrusive_ptr.hpp"
#include "core/small_vec.hpp"
#include "runtime/vk_context.hpp"
#include "runtime/vk_debug.hpp"
#include "runtime/vk_graph.hpp"
#include "runtime/vk_memory.hpp"
#include "runtime/vk_pipeline.hpp"
#include "tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <string>
#include <type_traits>
#include <vector>

namespace nb = nanobind;

namespace
{

struct ScopedPyAllocSite
{
    uint32_t prev_site = 0;

    explicit ScopedPyAllocSite(const char *scope = "")
    {
        prev_site = vulkann::VulkanMemoryManager::current_alloc_site();
        PyFrameObject *borrowed = PyEval_GetFrame();
        if (!borrowed)
        {
            return;
        }
        PyFrameObject *cur = borrowed;
        Py_INCREF(cur);
        const char *chosen_file = nullptr;
        int chosen_line = 0;
        for (int depth = 0; depth < 6 && cur != nullptr; ++depth)
        {
            PyCodeObject *code = PyFrame_GetCode(cur);
            const char *fname = nullptr;
            if (code && code->co_filename)
            {
                fname = PyUnicode_AsUTF8(code->co_filename);
            }
            const int lineno = PyFrame_GetLineNumber(cur);
            if (code)
            {
                Py_DECREF(code);
            }
            if (fname != nullptr)
            {
                if (chosen_file == nullptr)
                {
                    chosen_file = fname;
                    chosen_line = lineno;
                }
                if (std::strstr(fname, "/vulkann/") == nullptr &&
                    std::strstr(fname, "\\vulkann\\") == nullptr)
                {
                    chosen_file = fname;
                    chosen_line = lineno;
                    break;
                }
            }
            PyFrameObject *next = PyFrame_GetBack(cur);
            Py_DECREF(cur);
            cur = next;
        }
        if (cur)
        {
            Py_DECREF(cur);
        }
        if (chosen_file != nullptr)
        {
            const uint32_t sid =
                vulkann::VulkanMemoryManager::register_alloc_site(scope, chosen_file, chosen_line);
            vulkann::VulkanMemoryManager::set_current_alloc_site(sid);
        }
    }

    ~ScopedPyAllocSite()
    {
        vulkann::VulkanMemoryManager::set_current_alloc_site(prev_site);
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Custom zero-allocation nanobind type casters for IntrusivePtr<T> and ShapeVec
// ---------------------------------------------------------------------------
NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)

template <typename T> struct type_caster<vulkann::IntrusivePtr<T>>
{
    static constexpr bool IsClass = true;
    using Td = std::decay_t<T>;
    using Caster = make_caster<Td>;

    NB_TYPE_CASTER(vulkann::IntrusivePtr<T>, Caster::Name)

    bool from_python(handle src, uint32_t flags, cleanup_list *cleanup) noexcept
    {
        if (src.is_none())
        {
            if ((flags & static_cast<uint32_t>(cast_flags::accepts_none)) != 0u)
            {
                value.reset();
                return true;
            }
            return false;
        }

        Caster caster;
        if (!caster.from_python(src, flags & ~static_cast<uint32_t>(cast_flags::convert), cleanup))
        {
            return false;
        }

        Td *ptr = caster.operator Td *();
        value = vulkann::IntrusivePtr<T>(ptr, true);
        return true;
    }

    static handle from_cpp(const vulkann::IntrusivePtr<T> &src, rv_policy,
                           cleanup_list *cleanup) noexcept
    {
        Td *ptr = src.get();
        if (ptr == nullptr)
        {
            return none().release();
        }

        bool is_new = false;
        handle result = NB_CALL(nb_type_put)(NB_CTX_C(cleanup), &typeid(Td), nullptr, ptr,
                                             rv_policy::reference, cleanup, &is_new);
        if (is_new && result.is_valid())
        {
            ptr->add_ref();
            NB_CALL(keep_alive_ptr)(NB_CTX, result.ptr(), ptr,
                                    [](void *p) noexcept { static_cast<Td *>(p)->release_ref(); });
        }
        return result;
    }
};

template <size_t N> struct type_caster<vulkann::SmallVec<int64_t, N>>
{
    using VecType = vulkann::SmallVec<int64_t, N>;
    NB_TYPE_CASTER(VecType, const_name("Sequence[int]"))

    static bool extract_i64(PyObject *item, int64_t &out) noexcept
    {
        if (PyBool_Check(item))
        {
            return false;
        }
        if (PyLong_CheckExact(item))
        {
            int overflow = 0;
            long long v = PyLong_AsLongLongAndOverflow(item, &overflow);
            if (overflow != 0 || (v == -1 && PyErr_Occurred() != nullptr))
            {
                PyErr_Clear();
                return false;
            }
            out = static_cast<int64_t>(v);
            return true;
        }
        if (PyIndex_Check(item))
        {
            Py_ssize_t v = PyNumber_AsSsize_t(item, PyExc_OverflowError);
            if (v == -1 && PyErr_Occurred() != nullptr)
            {
                PyErr_Clear();
                return false;
            }
            out = static_cast<int64_t>(v);
            return true;
        }
        return false;
    }

    bool from_python(handle src, uint32_t, cleanup_list *) noexcept
    {
        PyObject *obj = src.ptr();
        if (PyTuple_Check(obj))
        {
            const Py_ssize_t n = PyTuple_GET_SIZE(obj);
            value.clear();
            value.reserve(static_cast<size_t>(n));
            for (Py_ssize_t i = 0; i < n; ++i)
            {
                int64_t v = 0;
                if (!extract_i64(PyTuple_GET_ITEM(obj, i), v))
                {
                    return false;
                }
                value.push_back(v);
            }
            return true;
        }
        if (PyList_Check(obj))
        {
            const Py_ssize_t n = PyList_GET_SIZE(obj);
            value.clear();
            value.reserve(static_cast<size_t>(n));
            for (Py_ssize_t i = 0; i < n; ++i)
            {
                int64_t v = 0;
                if (!extract_i64(PyList_GET_ITEM(obj, i), v))
                {
                    return false;
                }
                value.push_back(v);
            }
            return true;
        }
        if (PyUnicode_Check(obj) || PyBytes_Check(obj) || !PySequence_Check(obj))
        {
            return false;
        }
        const Py_ssize_t n = PySequence_Size(obj);
        if (n < 0)
        {
            PyErr_Clear();
            return false;
        }
        value.clear();
        value.reserve(static_cast<size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i)
        {
            PyObject *item = PySequence_GetItem(obj, i);
            if (item == nullptr)
            {
                PyErr_Clear();
                return false;
            }
            int64_t v = 0;
            const bool ok = extract_i64(item, v);
            Py_DECREF(item);
            if (!ok)
            {
                return false;
            }
            value.push_back(v);
        }
        return true;
    }

    static handle from_cpp(const vulkann::SmallVec<int64_t, N> &src, rv_policy,
                           cleanup_list *) noexcept
    {
        const size_t n = src.size();
        PyObject *tup = PyTuple_New(static_cast<Py_ssize_t>(n));
        if (tup == nullptr)
        {
            return handle();
        }
        for (size_t i = 0; i < n; ++i)
        {
            PyObject *v = PyLong_FromLongLong(static_cast<long long>(src[i]));
            if (v == nullptr)
            {
                Py_DECREF(tup);
                return handle();
            }
            PyTuple_SET_ITEM(tup, static_cast<Py_ssize_t>(i), v);
        }
        return handle(tup);
    }
};

NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)

using namespace vulkann;

namespace
{

const char *scalar_type_to_numpy_name(ScalarType dt)
{
    switch (dt)
    {
    case ScalarType::Float32:
    case ScalarType::BFloat16:
        return "float32";
    case ScalarType::Float16:
        return "float16";
    case ScalarType::Int32:
        return "int32";
    case ScalarType::Int64:
        return "int64";
    case ScalarType::Bool:
        return "bool";
    case ScalarType::UInt8:
        return "uint8";
    }
    return "float32";
}

nb::dlpack::dtype scalar_type_to_dlpack(ScalarType dt)
{
    switch (dt)
    {
    case ScalarType::Float32:
    case ScalarType::BFloat16:
        return nb::dlpack::dtype{static_cast<uint8_t>(nb::dlpack::dtype_code::Float), 32, 1};
    case ScalarType::Float16:
        return nb::dlpack::dtype{static_cast<uint8_t>(nb::dlpack::dtype_code::Float), 16, 1};
    case ScalarType::Int32:
        return nb::dlpack::dtype{static_cast<uint8_t>(nb::dlpack::dtype_code::Int), 32, 1};
    case ScalarType::Int64:
        return nb::dlpack::dtype{static_cast<uint8_t>(nb::dlpack::dtype_code::Int), 64, 1};
    case ScalarType::Bool:
        return nb::dlpack::dtype{static_cast<uint8_t>(nb::dlpack::dtype_code::Bool), 8, 1};
    case ScalarType::UInt8:
        return nb::dlpack::dtype{static_cast<uint8_t>(nb::dlpack::dtype_code::UInt), 8, 1};
    }
    return nb::dlpack::dtype{static_cast<uint8_t>(nb::dlpack::dtype_code::Float), 32, 1};
}

bool infer_scalar_type_from_dlpack(const nb::dlpack::dtype &dt, ScalarType &out_dt,
                                   bool &needs_cast)
{
    needs_cast = false;
    const auto code = static_cast<nb::dlpack::dtype_code>(dt.code);
    if (code == nb::dlpack::dtype_code::Float && dt.bits == 32)
    {
        out_dt = ScalarType::Float32;
        return true;
    }
    if (code == nb::dlpack::dtype_code::Float && dt.bits == 64)
    {
        out_dt = ScalarType::Float32;
        needs_cast = true;
        return true;
    }
    if (code == nb::dlpack::dtype_code::Float && dt.bits == 16)
    {
        out_dt = ScalarType::Float16;
        return true;
    }
    if (code == nb::dlpack::dtype_code::Int && dt.bits == 32)
    {
        out_dt = ScalarType::Int32;
        return true;
    }
    if (code == nb::dlpack::dtype_code::Int && dt.bits == 64)
    {
        out_dt = ScalarType::Int64;
        return true;
    }
    if (code == nb::dlpack::dtype_code::Bool && dt.bits == 8)
    {
        out_dt = ScalarType::Bool;
        return true;
    }
    if (code == nb::dlpack::dtype_code::UInt && dt.bits == 8)
    {
        out_dt = ScalarType::UInt8;
        return true;
    }
    out_dt = ScalarType::Float32;
    needs_cast = true;
    return false;
}

using ContigCpuArray = nb::ndarray<nb::ro, nb::device::cpu, nb::c_contig>;
using AnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;

ContigCpuArray ensure_contiguous_array_for_dtype(nb::handle obj, ScalarType target_dt,
                                                 nb::object &keep_alive_holder)
{
    ContigCpuArray fast_arr;
    if (nb::try_cast<ContigCpuArray>(obj, fast_arr, false) &&
        fast_arr.dtype() == scalar_type_to_dlpack(target_dt))
    {
        return fast_arr;
    }
    nb::module_ np = nb::module_::import_("numpy");
    keep_alive_holder = np.attr("ascontiguousarray")(obj, scalar_type_to_numpy_name(target_dt));
    return nb::cast<ContigCpuArray>(keep_alive_holder);
}

double read_dlpack_elem_as_double(const uint8_t *ptr, const nb::dlpack::dtype &dt)
{
    const auto code = static_cast<nb::dlpack::dtype_code>(dt.code);
    if (code == nb::dlpack::dtype_code::Float)
    {
        if (dt.bits == 32)
        {
            float v = 0.0f;
            std::memcpy(&v, ptr, 4);
            return static_cast<double>(v);
        }
        if (dt.bits == 64)
        {
            double v = 0.0;
            std::memcpy(&v, ptr, 8);
            return v;
        }
        if (dt.bits == 16)
        {
            uint16_t v = 0;
            std::memcpy(&v, ptr, 2);
            return static_cast<double>(fp16_to_fp32(v));
        }
    }
    else if (code == nb::dlpack::dtype_code::Int)
    {
        if (dt.bits == 32)
        {
            int32_t v = 0;
            std::memcpy(&v, ptr, 4);
            return static_cast<double>(v);
        }
        if (dt.bits == 64)
        {
            int64_t v = 0;
            std::memcpy(&v, ptr, 8);
            return static_cast<double>(v);
        }
        if (dt.bits == 16)
        {
            int16_t v = 0;
            std::memcpy(&v, ptr, 2);
            return static_cast<double>(v);
        }
        if (dt.bits == 8)
        {
            return static_cast<double>(*reinterpret_cast<const int8_t *>(ptr));
        }
    }
    else if (code == nb::dlpack::dtype_code::UInt)
    {
        if (dt.bits == 8)
        {
            return static_cast<double>(*ptr);
        }
        if (dt.bits == 16)
        {
            uint16_t v = 0;
            std::memcpy(&v, ptr, 2);
            return static_cast<double>(v);
        }
        if (dt.bits == 32)
        {
            uint32_t v = 0;
            std::memcpy(&v, ptr, 4);
            return static_cast<double>(v);
        }
        if (dt.bits == 64)
        {
            uint64_t v = 0;
            std::memcpy(&v, ptr, 8);
            return static_cast<double>(v);
        }
    }
    else if (code == nb::dlpack::dtype_code::Bool)
    {
        return (*ptr != 0) ? 1.0 : 0.0;
    }
    throw std::runtime_error("Unsupported buffer/DLPack element dtype");
}

IntrusivePtr<NativeTensor> native_from_cpu_ndarray(const AnyCpuArray &arr, int device_id,
                                                   const std::string &target_dtype)
{
    ShapeVec shape(arr.ndim());
    size_t total_elems = 1;
    for (size_t i = 0; i < arr.ndim(); ++i)
    {
        shape[i] = static_cast<int64_t>(arr.shape(i));
        total_elems *= arr.shape(i);
    }

    ScalarType dt = ScalarType::Float32;
    bool needs_cast = false;
    if (target_dtype.empty())
    {
        infer_scalar_type_from_dlpack(arr.dtype(), dt, needs_cast);
    }
    else
    {
        dt = parse_dtype(target_dtype);
    }

    if (total_elems == 0)
    {
        nb::gil_scoped_release release;
        return NativeTensor::create(shape, device_id, dt);
    }

    // Fast path: C-contiguous matching dtype (not BFloat16)
    bool is_c_contig = true;
    int64_t expected_stride = 1;
    for (int i = static_cast<int>(arr.ndim()) - 1; i >= 0; --i)
    {
        const size_t ui = static_cast<size_t>(i);
        if (arr.shape(ui) != 1 && arr.stride(ui) != expected_stride)
        {
            is_c_contig = false;
            break;
        }
        expected_stride *= static_cast<int64_t>(arr.shape(ui));
    }

    if (is_c_contig && arr.dtype() == scalar_type_to_dlpack(dt) && dt != ScalarType::BFloat16)
    {
        const void *ptr = arr.data();
        const size_t bytes = total_elems * element_size(dt);
        nb::gil_scoped_release release;
        return NativeTensor::from_raw_bytes(ptr, bytes, shape, device_id, dt);
    }

    // General strided/cast path (zero NumPy dependency)
    const uint8_t *src_base = static_cast<const uint8_t *>(arr.data());
    const size_t src_itemsize = arr.itemsize();
    const nb::dlpack::dtype src_dt = arr.dtype();
    const size_t ndim = arr.ndim();
    std::vector<uint8_t> packed(total_elems * element_size(dt));

    SmallVec<size_t, 6> coord(ndim, 0);
    int64_t elem_off = 0;
    for (size_t n = 0; n < total_elems; ++n)
    {
        const uint8_t *src_ptr = src_base + elem_off * static_cast<int64_t>(src_itemsize);
        const double val = read_dlpack_elem_as_double(src_ptr, src_dt);
        write_scalar_from_double(packed.data(), n, dt, val);

        for (int d = static_cast<int>(ndim) - 1; d >= 0; --d)
        {
            const size_t ud = static_cast<size_t>(d);
            elem_off += arr.stride(ud);
            if (++coord[ud] < arr.shape(ud))
            {
                break;
            }
            elem_off -= arr.stride(ud) * static_cast<int64_t>(arr.shape(ud));
            coord[ud] = 0;
        }
    }

    nb::gil_scoped_release release;
    return NativeTensor::from_raw_bytes(packed.data(), packed.size(), shape, device_id, dt);
}

void inspect_py_sequence(PyObject *obj, size_t depth, ShapeVec &shape, bool &all_bool)
{
    if (PyBool_Check(obj))
    {
        return;
    }
    if (PyLong_Check(obj) || PyFloat_Check(obj))
    {
        all_bool = false;
        return;
    }
    if (!PyList_Check(obj) && !PyTuple_Check(obj))
    {
        throw std::runtime_error("Unsupported element type inside tensor data sequence");
    }
    const Py_ssize_t len = PySequence_Fast_GET_SIZE(obj);
    if (depth == shape.size())
    {
        shape.push_back(static_cast<int64_t>(len));
    }
    else if (shape[depth] != static_cast<int64_t>(len))
    {
        throw std::runtime_error("Inconsistent nested sequence shape in tensor()");
    }
    PyObject **items = PySequence_Fast_ITEMS(obj);
    for (Py_ssize_t i = 0; i < len; ++i)
    {
        inspect_py_sequence(items[i], depth + 1, shape, all_bool);
    }
}

void flatten_py_sequence(PyObject *obj, ScalarType dt, uint8_t *dst, size_t &cursor)
{
    if (PyBool_Check(obj))
    {
        write_scalar_from_double(dst, cursor++, dt, (obj == Py_True) ? 1.0 : 0.0);
        return;
    }
    if (PyLong_Check(obj))
    {
        if (dt == ScalarType::Int64)
        {
            int64_t iv = static_cast<int64_t>(PyLong_AsLongLong(obj));
            if (iv == -1 && PyErr_Occurred())
                nb::raise_python_error();
            std::memcpy(dst + (cursor++) * 8, &iv, 8);
        }
        else if (dt == ScalarType::Int32)
        {
            int32_t iv = static_cast<int32_t>(PyLong_AsLongLong(obj));
            if (iv == -1 && PyErr_Occurred())
                nb::raise_python_error();
            std::memcpy(dst + (cursor++) * 4, &iv, 4);
        }
        else
        {
            double dv = PyLong_AsDouble(obj);
            if (dv == -1.0 && PyErr_Occurred())
                nb::raise_python_error();
            write_scalar_from_double(dst, cursor++, dt, dv);
        }
        return;
    }
    if (PyFloat_Check(obj))
    {
        double dv = PyFloat_AS_DOUBLE(obj);
        write_scalar_from_double(dst, cursor++, dt, dv);
        return;
    }
    PyObject *fast = PySequence_Fast(obj, "Expected list or tuple");
    if (!fast)
        nb::raise_python_error();
    const Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
    PyObject **items = PySequence_Fast_ITEMS(fast);
    for (Py_ssize_t i = 0; i < len; ++i)
    {
        flatten_py_sequence(items[i], dt, dst, cursor);
    }
    Py_DECREF(fast);
}

IntrusivePtr<NativeTensor> native_from_py_data(nb::object obj, int device_id,
                                               const std::string &target_dtype)
{
    ScopedPyAllocSite site("from_py_data");
    // 1. Zero-copy / direct C++20 Buffer Protocol & CPU DLPack path
    AnyCpuArray cpu_arr;
    if (nb::try_cast<AnyCpuArray>(obj, cpu_arr, false))
    {
        return native_from_cpu_ndarray(cpu_arr, device_id, target_dtype);
    }

    // 2. Python scalar or nested list/tuple path (zero NumPy dependency)
    PyObject *raw = obj.ptr();
    if (!PyBool_Check(raw) && !PyLong_Check(raw) && !PyFloat_Check(raw) && !PyList_Check(raw) &&
        !PyTuple_Check(raw))
    {
        nb::raise_type_error("Unsupported data type for Tensor");
    }

    ShapeVec shape;
    bool all_bool = true;
    inspect_py_sequence(raw, 0, shape, all_bool);

    ScalarType dt = target_dtype.empty() ? (all_bool ? ScalarType::Bool : ScalarType::Float32)
                                         : parse_dtype(target_dtype);
    size_t total_elems = 1;
    for (int64_t d : shape)
    {
        total_elems *= static_cast<size_t>(d);
    }
    if (total_elems == 0)
    {
        nb::gil_scoped_release release;
        return NativeTensor::create(shape, device_id, dt);
    }

    std::vector<uint8_t> packed(total_elems * element_size(dt));
    size_t cursor = 0;
    flatten_py_sequence(raw, dt, packed.data(), cursor);

    nb::gil_scoped_release release;
    return NativeTensor::from_raw_bytes(packed.data(), packed.size(), shape, device_id, dt);
}

} // namespace

NB_MODULE(_vulkann_backend, m)
{
    m.doc() = "VulkaNN: High-Performance Vulkan-Native Deep Learning Engine";
    nb::set_leak_warnings(false);

    // Ensure Vulkan pipelines and pooled buffers are cleaned up before Python
    // process teardown (while GPU drivers and ThreadPoolExecutor are still
    // cleanly shutting down).
    auto atexit = nb::module_::import_("atexit");
    atexit.attr("register")(nb::cpp_function(
        []()
        {
            nb::gil_scoped_release release;
            VulkanManager::instance_ref().synchronize_all();
            VulkanGraph::release_all();
            VulkanMemoryManager::instance().shutdown();
            VulkanPipelineManager::instance().clear();
        }));

    // Vulkan Device & Manager functions
    m.def("get_device_count", []() { return VulkanManager::instance_ref().get_device_count(); });

    m.def("get_device_info",
          [](uint32_t device_id)
          {
              auto info = VulkanManager::instance_ref().get_device_info(device_id);
              nb::dict d;
              d["id"] = info.id;
              d["name"] = info.name;
              d["vendor"] = info.vendor;
              d["api_version"] =
                  std::to_string(info.api_major) + "." + std::to_string(info.api_minor);
              d["total_memory"] = info.total_memory;
              d["is_discrete"] = info.is_discrete;
              d["has_cooperative_matrix"] = info.has_cooperative_matrix;
              d["vendor_id"] = info.vendor_id;
              d["device_id"] = info.device_id;

              nb::dict caps;
              caps["subgroup_size"] = info.capabilities.subgroup_size;
              caps["max_workgroup_invocations"] = info.capabilities.max_workgroup_invocations;
              caps["max_shared_memory_bytes"] = info.capabilities.max_shared_memory_bytes;
              caps["float16_arithmetic"] = info.capabilities.float16_arithmetic;
              caps["storage_16bit"] = info.capabilities.storage_16bit;
              caps["subgroup_basic"] = info.capabilities.subgroup_basic;
              caps["subgroup_arithmetic"] = info.capabilities.subgroup_arithmetic;
              caps["shader_atomic_float"] = info.capabilities.shader_atomic_float;
              caps["fp16_coopmat_16x16"] = info.capabilities.fp16_coopmat_16x16;
              d["capabilities"] = caps;

              nb::list configs;
              for (const auto &c : info.cooperative_matrix_configs)
              {
                  nb::dict cd;
                  cd["M"] = c.M;
                  cd["N"] = c.N;
                  cd["K"] = c.K;
                  cd["a_type"] = c.a_type;
                  cd["b_type"] = c.b_type;
                  cd["c_type"] = c.c_type;
                  cd["result_type"] = c.result_type;
                  cd["scope"] = c.scope;
                  configs.append(cd);
              }
              d["cooperative_matrix_configs"] = configs;
              d["has_buffer_device_address"] = info.has_buffer_device_address;
              return d;
          });

    m.def("get_all_devices",
          []()
          {
              auto list = VulkanManager::instance_ref().get_all_device_info();
              nb::list pylist;
              for (const auto &info : list)
              {
                  nb::dict d;
                  d["id"] = info.id;
                  d["name"] = info.name;
                  d["vendor"] = info.vendor;
                  d["api_version"] =
                      std::to_string(info.api_major) + "." + std::to_string(info.api_minor);
                  d["total_memory"] = info.total_memory;
                  d["is_discrete"] = info.is_discrete;
                  d["has_cooperative_matrix"] = info.has_cooperative_matrix;
                  d["has_buffer_device_address"] = info.has_buffer_device_address;
                  d["cooperative_matrix_configs_count"] = info.cooperative_matrix_configs.size();
                  pylist.append(d);
              }
              return pylist;
          });

    m.def(
        "synchronize",
        [](int device_id)
        {
            if (device_id >= 0)
            {
                VulkanManager::instance_ref().synchronize_device(static_cast<uint32_t>(device_id));
            }
        },
        nb::arg("device_id") = 0, nb::call_guard<nb::gil_scoped_release>());

    m.def(
        "synchronize_all", []() { VulkanManager::instance_ref().synchronize_all(); },
        nb::call_guard<nb::gil_scoped_release>());

    m.def("set_shader_directory", [](const std::string &dir)
          { VulkanPipelineManager::instance().set_shader_directory(dir); });

    m.def("get_shader_directory",
          []() { return VulkanPipelineManager::instance().get_shader_directory(); });

    m.def(
        "recorded_dispatches", [](uint32_t device_id)
        { return VulkanManager::instance_ref().get_device(device_id)->recorded_dispatches(); },
        nb::arg("device_id") = 0);

    m.def(
        "submitted_batches", [](uint32_t device_id)
        { return VulkanManager::instance_ref().get_device(device_id)->submitted_batches(); },
        nb::arg("device_id") = 0);

    m.def(
        "driver_allocation_count", [](int device_id)
        { return VulkanMemoryManager::instance().driver_allocation_count(device_id); },
        nb::arg("device_id") = -1);

    m.def(
        "active_arena_bytes",
        [](int device_id) { return VulkanMemoryManager::instance().active_arena_bytes(device_id); },
        nb::arg("device_id") = -1);

    m.def(
        "reserved_arena_bytes", [](int device_id)
        { return VulkanMemoryManager::instance().reserved_arena_bytes(device_id); },
        nb::arg("device_id") = -1);

    m.def("pooled_buffer_count",
          []() { return VulkanMemoryManager::instance().pooled_buffer_count(); });

    m.def("live_allocation_count",
          []() { return VulkanMemoryManager::instance().live_allocation_count(); });

    m.def(
        "memory_summary",
        [](int device_id)
        {
            const MemorySummary s = VulkanMemoryManager::instance().memory_summary(device_id);
            nb::dict d;
            d["device_id"] = s.device_id;
            d["allocated_bytes"] = s.allocated_bytes;
            d["reserved_bytes"] = s.reserved_bytes;
            d["free_bytes"] = s.free_bytes;
            d["largest_free_block"] = s.largest_free_block;
            d["fragmentation_ratio"] = s.fragmentation_ratio;
            d["driver_allocations"] = s.driver_allocations;
            d["live_allocations"] = s.live_allocations;
            d["slab_count"] = s.slab_count;
            d["preferred_slab_bytes"] = s.preferred_slab_bytes;
            d["has_bda"] = s.has_bda;
            nb::list sites;
            for (const auto &site : s.sites)
            {
                nb::dict sd;
                sd["scope"] = site.scope;
                sd["file"] = site.file;
                sd["line"] = site.line;
                sd["bytes"] = site.bytes;
                sd["count"] = site.count;
                sites.append(sd);
            }
            d["sites"] = sites;
            return d;
        },
        nb::arg("device_id") = -1);

    m.def(
        "memory_snapshot",
        [](int device_id)
        {
            const auto snaps = VulkanMemoryManager::instance().memory_snapshot(device_id);
            nb::list out;
            for (const auto &b : snaps)
            {
                nb::dict bd;
                bd["device_id"] = b.device_id;
                bd["slab_index"] = b.slab_index;
                bd["offset"] = b.offset;
                bd["size"] = b.size;
                bd["is_free"] = b.is_free;
                bd["alloc_id"] = b.alloc_id;
                bd["scope"] = b.scope;
                bd["file"] = b.file;
                bd["line"] = b.line;
                out.append(bd);
            }
            return out;
        },
        nb::arg("device_id") = -1);

    m.def(
        "benchmark_tlsf_alloc_free",
        [](uint32_t device_id, size_t size_bytes, size_t iters)
        {
            // Warmup slab + recycled shell cache so driver/heap allocations are excluded.
            for (size_t i = 0; i < 100; ++i)
            {
                auto warm = VulkanMemoryManager::instance().allocate(device_id, size_bytes);
                (void)warm;
            }
            const size_t driver_before = VulkanMemoryManager::instance().driver_allocation_count(
                static_cast<int>(device_id));
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < iters; ++i)
            {
                auto buf = VulkanMemoryManager::instance().allocate(device_id, size_bytes);
                (void)buf;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const size_t driver_after = VulkanMemoryManager::instance().driver_allocation_count(
                static_cast<int>(device_id));
            const double ns_per_op = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                                     static_cast<double>(std::max<size_t>(iters, 1u));
            nb::dict res;
            res["ns_per_alloc_free"] = ns_per_op;
            res["driver_alloc_delta"] = driver_after - driver_before;
            return res;
        },
        nb::arg("device_id") = 0, nb::arg("size_bytes") = 4096, nb::arg("iters") = 10000);

    m.def("native_tensor_heap_allocations", []() { return NativeTensor::heap_alloc_count(); });

    // Debug runtime hooks (crash breadcrumbs + blocking-sync detector)
    m.def("set_crash_breadcrumbs",
          [](bool enabled) { DebugRuntime::instance().set_crash_breadcrumbs(enabled); });
    m.def("crash_breadcrumbs_enabled",
          []() { return DebugRuntime::instance().crash_breadcrumbs_enabled(); });
    m.def("set_next_call_site",
          [](const std::string &site) { DebugRuntime::instance().set_next_call_site(site); });
    m.def(
        "recent_breadcrumbs",
        [](uint32_t device_id)
        {
            auto dev = VulkanManager::instance_ref().get_device(device_id);
            auto entries = dev->recent_breadcrumbs();
            nb::list out;
            for (const auto &e : entries)
            {
                nb::dict d;
                d["seq_id"] = e.seq_id;
                d["kernel"] = std::string(kernel_name(static_cast<KernelId>(e.kernel_id)));
                d["grid"] = nb::make_tuple(e.group_x, e.group_y, e.group_z);
                d["completed"] = e.completed;
                d["call_site"] = e.call_site;
                out.append(d);
            }
            return out;
        },
        nb::arg("device_id") = 0);
    m.def("push_sync_warn", [](uint8_t mode)
          { DebugRuntime::instance().push_sync_warn(static_cast<SyncWarnMode>(mode)); });
    m.def("pop_sync_warn", []() { DebugRuntime::instance().pop_sync_warn(); });
    m.def("sync_event_count", []() { return DebugRuntime::instance().sync_event_count(); });
    m.def(
        "set_sync_callback",
        [](nb::object cb)
        {
            if (cb.is_none())
            {
                DebugRuntime::instance().set_sync_callback(nullptr);
                return;
            }
            auto shared_cb = std::make_shared<nb::object>(std::move(cb));
            DebugRuntime::instance().set_sync_callback(
                [shared_cb](uint32_t dev_id, const char *reason)
                {
                    nb::gil_scoped_acquire gil;
                    (*shared_cb)(dev_id, reason);
                });
        },
        nb::arg("cb").none());

    // NativeTensor Bindings (IntrusivePtr + SmallVec<int64_t, 6> + pooled wrapper slots)
    nb::class_<NativeTensor>(m, "NativeTensor", nb::is_final(), nb::pooled(256))
        .def(nb::new_([](const ShapeVec &shape, int dev_id, const std::string &dt)
                      {
                          ScopedPyAllocSite site("NativeTensor");
                          return make_intrusive<NativeTensor>(shape, dev_id, parse_dtype(dt));
                      }),
             nb::arg("shape"), nb::arg("device_id") = 0, nb::arg("dtype") = "float32")
        .def_static(
            "create", [](const ShapeVec &shape, int dev_id, const std::string &dt)
            { return NativeTensor::create(shape, dev_id, parse_dtype(dt)); }, nb::arg("shape"),
            nb::arg("device_id") = 0, nb::arg("dtype") = "float32")
        .def_ro("device_id", &NativeTensor::device_id)
        .def_ro("shape", &NativeTensor::shape)
        .def_ro("strides", &NativeTensor::strides)
        .def_ro("numel", &NativeTensor::numel)
        .def_ro("storage_offset", &NativeTensor::storage_offset)
        .def_prop_ro("dtype", &NativeTensor::dtype_str)
        .def("use_count", &NativeTensor::use_count)
        .def("itemsize", &NativeTensor::itemsize)
        .def("nbytes", &NativeTensor::nbytes)
        .def("storage_id", &NativeTensor::storage_id)
        .def("version", &NativeTensor::version)
        .def("bump_version", &NativeTensor::bump_version)
        .def("data_ptr", &NativeTensor::data_ptr)
        .def(
            "to_device",
            [](NativeTensor &self, int target_device_id)
            {
                ScopedPyAllocSite site("to_device");
                nb::gil_scoped_release release;
                return self.to_device(target_device_id);
            },
            nb::arg("target_device_id"))
        .def("copy_from_numpy",
             [](NativeTensor &self, nb::object arr_obj)
             {
                 nb::object holder;
                 ContigCpuArray arr_c = ensure_contiguous_array_for_dtype(arr_obj, self.dtype,
                                                                          holder);
                 const size_t count = std::min(self.numel, arr_c.size());
                 if (count == 0)
                 {
                     return;
                 }
                 if (self.dtype == ScalarType::BFloat16)
                 {
                     const auto *fptr = static_cast<const float *>(arr_c.data());
                     std::vector<uint16_t> bf_buf(count);
                     for (size_t i = 0; i < count; ++i)
                     {
                         bf_buf[i] = fp32_to_bf16(fptr[i]);
                     }
                     nb::gil_scoped_release release;
                     self.copy_from_raw_bytes(bf_buf.data(), count * sizeof(uint16_t));
                 }
                 else
                 {
                     const void *ptr = arr_c.data();
                     const size_t bytes = count * self.itemsize();
                     nb::gil_scoped_release release;
                     self.copy_from_raw_bytes(ptr, bytes);
                 }
             })
        .def("clone", &NativeTensor::clone, nb::call_guard<nb::gil_scoped_release>())
        .def("strided_copy", &NativeTensor::strided_copy, nb::arg("out_shape"),
             nb::arg("src_strides"), nb::call_guard<nb::gil_scoped_release>())
        .def("contiguous", &NativeTensor::contiguous, nb::call_guard<nb::gil_scoped_release>())
        .def("force_contiguous", &NativeTensor::force_contiguous,
             nb::call_guard<nb::gil_scoped_release>())
        .def(
            "cast",
            [](const NativeTensor &self, const std::string &dt)
            {
                ScalarType target = parse_dtype(dt);
                nb::gil_scoped_release release;
                return self.cast(target);
            },
            nb::arg("dtype"))
        .def("as_strided", &NativeTensor::as_strided, nb::arg("shape"), nb::arg("strides"),
             nb::arg("storage_offset") = -1)
        .def("transpose_view", &NativeTensor::transpose_view, nb::arg("dim0"), nb::arg("dim1"))
        .def("permute_view", &NativeTensor::permute_view, nb::arg("dims"))
        .def("expand_view", &NativeTensor::expand_view, nb::arg("shape"))
        .def("slice_view", &NativeTensor::slice_view, nb::arg("dim"), nb::arg("start"),
             nb::arg("end"), nb::arg("step") = 1)
        .def("reshape_view", &NativeTensor::reshape_view, nb::arg("new_shape"))
        .def("copy_from_native", &NativeTensor::copy_from_native, nb::arg("src"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("slice_dim0", &NativeTensor::slice_dim0, nb::arg("start"), nb::arg("end"),
             nb::call_guard<nb::gil_scoped_release>())
        .def_static("cat_dim0", &NativeTensor::cat_dim0, nb::arg("tensors"),
                    nb::arg("target_device_id"), nb::call_guard<nb::gil_scoped_release>())
        .def("fill_", &NativeTensor::fill_, nb::arg("val"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("zero_", &NativeTensor::zero_, nb::call_guard<nb::gil_scoped_release>())
        .def("is_contiguous", &NativeTensor::is_contiguous)
        .def("is_dense_zero_offset", &NativeTensor::is_dense_zero_offset)
        .def("adam_step_", &NativeTensor::adam_step_, nb::arg("grad"), nb::arg("exp_avg"),
             nb::arg("exp_avg_sq"), nb::arg("lr"), nb::arg("beta1"), nb::arg("beta2"),
             nb::arg("eps"), nb::arg("weight_decay"), nb::arg("decoupled"), nb::arg("step"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("sgd_step_", &NativeTensor::sgd_step_, nb::arg("grad"),
             nb::arg("momentum_buf").none() = nullptr, nb::arg("lr"), nb::arg("momentum") = 0.0f,
             nb::arg("dampening") = 0.0f, nb::arg("weight_decay") = 0.0f,
             nb::arg("nesterov") = false, nb::arg("first_step") = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("random_philox_", &NativeTensor::random_philox_, nb::arg("mode"), nb::arg("p1"),
             nb::arg("p2"), nb::arg("seed"), nb::arg("offset"), nb::arg("src").none() = nullptr,
             nb::call_guard<nb::gil_scoped_release>())
        .def("binary_op", &NativeTensor::binary_op, nb::arg("op_type"), nb::arg("other"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("binary_op_scalar", &NativeTensor::binary_op_scalar, nb::arg("op_type"),
             nb::arg("scalar_val"), nb::arg("reverse") = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("unary_op", &NativeTensor::unary_op, nb::arg("op_type"), nb::arg("p1") = 0.0f,
             nb::arg("p2") = 0.0f, nb::call_guard<nb::gil_scoped_release>())
        .def("matmul", &NativeTensor::matmul, nb::arg("other"), nb::arg("trans_a") = false,
             nb::arg("trans_b") = false, nb::arg("bias").none() = nullptr, nb::arg("epilogue") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("reduce_sum", &NativeTensor::reduce_sum, nb::arg("dim") = -1,
             nb::arg("keepdim") = false, nb::call_guard<nb::gil_scoped_release>())
        .def("reduce_mean", &NativeTensor::reduce_mean, nb::arg("dim") = -1,
             nb::arg("keepdim") = false, nb::call_guard<nb::gil_scoped_release>())
        .def("reduce_max", &NativeTensor::reduce_max, nb::arg("dim") = -1,
             nb::arg("keepdim") = false, nb::call_guard<nb::gil_scoped_release>())
        .def("softmax", &NativeTensor::softmax, nb::arg("dim") = -1, nb::arg("is_log") = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("cross_entropy_per_row", &NativeTensor::cross_entropy_per_row, nb::arg("targets"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("cross_entropy_grad", &NativeTensor::cross_entropy_grad, nb::arg("targets"),
             nb::arg("grad_out").none() = nullptr, nb::arg("scale") = 1.0f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("conv2d", &NativeTensor::conv2d, nb::arg("weight"), nb::arg("bias").none() = nullptr,
             nb::arg("stride_h") = 1, nb::arg("stride_w") = 1, nb::arg("pad_h") = 0,
             nb::arg("pad_w") = 0, nb::arg("groups") = 1, nb::arg("use_im2col") = true,
             nb::call_guard<nb::gil_scoped_release>())
        .def("conv2d_backward_input", &NativeTensor::conv2d_backward_input, nb::arg("weight"),
             nb::arg("in_shape"), nb::arg("stride_h") = 1, nb::arg("stride_w") = 1,
             nb::arg("pad_h") = 0, nb::arg("pad_w") = 0, nb::arg("groups") = 1,
             nb::arg("use_im2col") = true, nb::call_guard<nb::gil_scoped_release>())
        .def("conv2d_backward_weight", &NativeTensor::conv2d_backward_weight, nb::arg("input"),
             nb::arg("weight_shape"), nb::arg("stride_h") = 1, nb::arg("stride_w") = 1,
             nb::arg("pad_h") = 0, nb::arg("pad_w") = 0, nb::arg("groups") = 1,
             nb::arg("use_im2col") = true, nb::call_guard<nb::gil_scoped_release>())
        .def("batchnorm", &NativeTensor::batchnorm, nb::arg("running_mean"), nb::arg("running_var"),
             nb::arg("gamma").none() = nullptr, nb::arg("beta").none() = nullptr,
             nb::arg("training") = true, nb::arg("momentum") = 0.1f, nb::arg("eps") = 1e-5f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("batchnorm_backward", &NativeTensor::batchnorm_backward, nb::arg("grad_out"),
             nb::arg("save_mean"), nb::arg("save_invstd"), nb::arg("gamma").none() = nullptr,
             nb::arg("eps") = 1e-5f, nb::arg("need_dx") = true, nb::arg("need_dgamma") = true,
             nb::arg("need_dbeta") = true, nb::call_guard<nb::gil_scoped_release>())
        .def("groupnorm", &NativeTensor::groupnorm, nb::arg("num_groups"),
             nb::arg("gamma").none() = nullptr, nb::arg("beta").none() = nullptr,
             nb::arg("eps") = 1e-5f, nb::call_guard<nb::gil_scoped_release>())
        .def("groupnorm_backward", &NativeTensor::groupnorm_backward, nb::arg("grad_out"),
             nb::arg("mean_invstd"), nb::arg("num_groups"), nb::arg("gamma").none() = nullptr,
             nb::arg("need_dx") = true, nb::arg("need_dgamma") = true, nb::arg("need_dbeta") = true,
             nb::call_guard<nb::gil_scoped_release>())
        .def("snake", &NativeTensor::snake, nb::arg("alpha").none() = nullptr,
             nb::arg("beta").none() = nullptr, nb::arg("channel_dim") = 1,
             nb::arg("log_scale") = false, nb::arg("scalar_a") = 1.0f, nb::arg("eps") = 1e-9f,
             nb::arg("mode") = 0, nb::arg("gamma").none() = nullptr, nb::arg("scalar_gamma") = 0.0f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("snake_backward", &NativeTensor::snake_backward, nb::arg("grad_out"),
             nb::arg("alpha").none() = nullptr, nb::arg("beta").none() = nullptr,
             nb::arg("channel_dim") = 1, nb::arg("log_scale") = false, nb::arg("scalar_a") = 1.0f,
             nb::arg("eps") = 1e-9f, nb::arg("need_dx") = true, nb::arg("need_dalpha") = false,
             nb::arg("need_dbeta") = false, nb::arg("mode") = 0, nb::arg("gamma").none() = nullptr,
             nb::arg("scalar_gamma") = 0.0f, nb::arg("need_dgamma") = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("selective_scan", &NativeTensor::selective_scan, nb::arg("delta"), nb::arg("A"),
             nb::arg("B_mat"), nb::arg("C_mat"), nb::arg("D_vec").none() = nullptr,
             nb::call_guard<nb::gil_scoped_release>())
        .def("selective_scan_backward", &NativeTensor::selective_scan_backward, nb::arg("grad_out"),
             nb::arg("delta"), nb::arg("A"), nb::arg("B_mat"), nb::arg("C_mat"),
             nb::arg("D_vec").none() = nullptr, nb::call_guard<nb::gil_scoped_release>())
        .def("flash_attention", &NativeTensor::flash_attention, nb::arg("K"), nb::arg("V"),
             nb::arg("is_causal") = false, nb::arg("scale") = -1.0f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("flash_attention_backward", &NativeTensor::flash_attention_backward,
             nb::arg("grad_out"), nb::arg("K"), nb::arg("V"), nb::arg("O"), nb::arg("L"),
             nb::arg("is_causal") = false, nb::arg("scale") = -1.0f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("rope", &NativeTensor::rope, nb::arg("cos_t"), nb::arg("sin_t"),
             nb::arg("seq_dim") = 2, nb::arg("is_backward") = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("glu", &NativeTensor::glu, nb::arg("b"), nb::arg("mode") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("glu_backward", &NativeTensor::glu_backward, nb::arg("grad_out"), nb::arg("b"),
             nb::arg("mode") = 0, nb::call_guard<nb::gil_scoped_release>())
        .def("gemm_quant", &NativeTensor::gemm_quant, nb::arg("qweight"), nb::arg("scales"),
             nb::arg("bias").none() = nullptr, nb::arg("group_size") = 64, nb::arg("bits") = 4,
             nb::call_guard<nb::gil_scoped_release>())
        .def("quantize_weights", &NativeTensor::quantize_weights, nb::arg("group_size") = 64,
             nb::arg("bits") = 4, nb::call_guard<nb::gil_scoped_release>())
        .def_static("amp_unscale_and_check", &NativeTensor::amp_unscale_and_check, nb::arg("grads"),
                    nb::arg("inv_scale"), nb::call_guard<nb::gil_scoped_release>())
        .def("autodiff_unary_fwd", &NativeTensor::autodiff_unary_fwd, nb::arg("op_type"),
             nb::arg("param") = 0.0f, nb::call_guard<nb::gil_scoped_release>())
        .def("autodiff_unary_bwd", &NativeTensor::autodiff_unary_bwd, nb::arg("op_type"),
             nb::arg("grad_out"), nb::arg("param") = 0.0f, nb::call_guard<nb::gil_scoped_release>())
        .def("autodiff_binary_fwd", &NativeTensor::autodiff_binary_fwd, nb::arg("op_type"),
             nb::arg("other"), nb::arg("param") = 1.0f, nb::call_guard<nb::gil_scoped_release>())
        .def("autodiff_binary_bwd", &NativeTensor::autodiff_binary_bwd, nb::arg("op_type"),
             nb::arg("other"), nb::arg("grad_out"), nb::arg("param") = 1.0f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("layernorm", &NativeTensor::layernorm, nb::arg("gamma").none() = nullptr,
             nb::arg("beta").none() = nullptr, nb::arg("eps") = 1e-5f, nb::arg("norm_dims") = 1,
             nb::call_guard<nb::gil_scoped_release>())
        .def("layernorm_backward", &NativeTensor::layernorm_backward, nb::arg("grad_out"),
             nb::arg("gamma").none() = nullptr, nb::arg("eps") = 1e-5f, nb::arg("norm_dims") = 1,
             nb::arg("need_dx") = true, nb::arg("need_dgamma") = true, nb::arg("need_dbeta") = true,
             nb::call_guard<nb::gil_scoped_release>())
        .def("rmsnorm", &NativeTensor::rmsnorm, nb::arg("gamma").none() = nullptr,
             nb::arg("eps") = 1e-6f, nb::arg("norm_dims") = 1,
             nb::call_guard<nb::gil_scoped_release>())
        .def("rmsnorm_backward", &NativeTensor::rmsnorm_backward, nb::arg("grad_out"),
             nb::arg("gamma").none() = nullptr, nb::arg("eps") = 1e-6f, nb::arg("norm_dims") = 1,
             nb::arg("need_dx") = true, nb::arg("need_dgamma") = true,
             nb::call_guard<nb::gil_scoped_release>())
        .def("maxpool2d", &NativeTensor::maxpool2d, nb::arg("kH"), nb::arg("kW"),
             nb::arg("stride_h"), nb::arg("stride_w"), nb::arg("pad_h") = 0, nb::arg("pad_w") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("maxpool2d_backward", &NativeTensor::maxpool2d_backward, nb::arg("indices"),
             nb::arg("in_shape"), nb::arg("kH"), nb::arg("kW"), nb::arg("stride_h"),
             nb::arg("stride_w"), nb::arg("pad_h") = 0, nb::arg("pad_w") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("avgpool2d", &NativeTensor::avgpool2d, nb::arg("kH"), nb::arg("kW"),
             nb::arg("stride_h"), nb::arg("stride_w"), nb::arg("pad_h") = 0, nb::arg("pad_w") = 0,
             nb::arg("count_include_pad") = true, nb::arg("is_adaptive") = false,
             nb::arg("out_h") = 0, nb::arg("out_w") = 0, nb::call_guard<nb::gil_scoped_release>())
        .def("avgpool2d_backward", &NativeTensor::avgpool2d_backward, nb::arg("in_shape"),
             nb::arg("kH"), nb::arg("kW"), nb::arg("stride_h"), nb::arg("stride_w"),
             nb::arg("pad_h") = 0, nb::arg("pad_w") = 0, nb::arg("count_include_pad") = true,
             nb::arg("is_adaptive") = false, nb::call_guard<nb::gil_scoped_release>())
        .def("embedding", &NativeTensor::embedding, nb::arg("weight"), nb::arg("padding_idx") = -1,
             nb::call_guard<nb::gil_scoped_release>())
        .def("embedding_backward", &NativeTensor::embedding_backward, nb::arg("indices"),
             nb::arg("num_embeddings"), nb::arg("padding_idx") = -1,
             nb::call_guard<nb::gil_scoped_release>())
        .def_static("cat", &NativeTensor::cat, nb::arg("tensors"), nb::arg("dim") = 0,
                    nb::arg("target_device_id") = 0, nb::call_guard<nb::gil_scoped_release>())
        .def_static("where_op", &NativeTensor::where_op, nb::arg("cond"), nb::arg("a"),
                    nb::arg("b"), nb::call_guard<nb::gil_scoped_release>())
        .def("masked_fill", &NativeTensor::masked_fill, nb::arg("mask"), nb::arg("value"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("gather", &NativeTensor::gather, nb::arg("dim"), nb::arg("index"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("scatter", &NativeTensor::scatter, nb::arg("dim"), nb::arg("index"),
             nb::arg("src").none() = nullptr, nb::arg("scalar_val") = 0.0f,
             nb::arg("use_scalar") = false, nb::arg("accumulate") = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("index_select", &NativeTensor::index_select, nb::arg("dim"), nb::arg("index"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("index_add_", &NativeTensor::index_add_, nb::arg("dim"), nb::arg("index"),
             nb::arg("src"), nb::arg("alpha") = 1.0f, nb::call_guard<nb::gil_scoped_release>())
        .def("pad_nd", &NativeTensor::pad_nd, nb::arg("pad_before"), nb::arg("pad_after"),
             nb::arg("mode") = 0, nb::arg("pad_value") = 0.0f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("pad_nd_backward", &NativeTensor::pad_nd_backward, nb::arg("in_shape"),
             nb::arg("pad_before"), nb::arg("mode") = 0, nb::call_guard<nb::gil_scoped_release>())
        .def("tril_triu", &NativeTensor::tril_triu, nb::arg("is_upper"), nb::arg("diagonal") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("flip", &NativeTensor::flip, nb::arg("dims"), nb::call_guard<nb::gil_scoped_release>())
        .def("roll", &NativeTensor::roll, nb::arg("shifts"), nb::arg("dims"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("argmax_argmin", &NativeTensor::argmax_argmin, nb::arg("dim") = -999999,
             nb::arg("keepdim") = false, nb::arg("is_min") = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("reduce_prod_all_any", &NativeTensor::reduce_prod_all_any, nb::arg("dim") = -999999,
             nb::arg("keepdim") = false, nb::arg("mode") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("scan_op", &NativeTensor::scan_op, nb::arg("dim"), nb::arg("mode") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("sort_topk", &NativeTensor::sort_topk, nb::arg("dim"), nb::arg("k") = -1,
             nb::arg("descending") = true, nb::call_guard<nb::gil_scoped_release>())
        .def("to_memview",
             [](const IntrusivePtr<NativeTensor> &self) -> nb::ndarray<nb::memview>
             {
                 if (self->device_id != -1)
                 {
                     throw std::runtime_error(
                         "Buffer protocol / memoryview is only supported for CPU tensors; call "
                         ".cpu() first");
                 }
                 if (self->dtype == ScalarType::BFloat16)
                 {
                     throw std::runtime_error(
                         "bfloat16 does not have a standard PEP 3118 buffer format");
                 }
                 SmallVec<size_t, 6> py_shape(self->shape.size());
                 SmallVec<int64_t, 6> py_strides(self->strides.size());
                 for (size_t i = 0; i < self->shape.size(); ++i)
                 {
                     py_shape[i] = static_cast<size_t>(self->shape[i]);
                     py_strides[i] = self->strides[i];
                 }
                 NativeTensor *raw_ptr = self.get();
                 raw_ptr->add_ref();
                 nb::capsule owner(raw_ptr, [](void *p) noexcept
                                   { static_cast<NativeTensor *>(p)->release_ref(); });
                 void *data = reinterpret_cast<void *>(self->data_ptr());
                 return nb::ndarray<nb::memview>(data, py_shape.size(), py_shape.data(), owner,
                                                 py_strides.data(),
                                                 scalar_type_to_dlpack(self->dtype));
             })
        .def_static("from_buffer", &native_from_py_data, nb::arg("data"), nb::arg("device_id") = 0,
                    nb::arg("dtype") = "")
        .def_static("from_py_data", &native_from_py_data, nb::arg("data"),
                    nb::arg("device_id") = 0, nb::arg("dtype") = "")
        .def("raw_bytes",
             [](const NativeTensor &self) -> nb::bytes
             {
                 const size_t bytes = self.nbytes();
                 std::string buf(bytes, '\0');
                 if (bytes > 0)
                 {
                     nb::gil_scoped_release release;
                     self.to_raw_bytes(buf.data(), bytes);
                 }
                 return nb::bytes(buf.data(), bytes);
             })
        .def_static(
            "from_raw_bytes",
            [](nb::bytes raw, const ShapeVec &shape, int device_id, const std::string &dt_str)
            {
                const char *ptr = raw.c_str();
                const size_t len = raw.size();
                ScalarType dt = parse_dtype(dt_str);
                nb::gil_scoped_release release;
                return NativeTensor::from_raw_bytes(ptr, len, shape, device_id, dt);
            },
            nb::arg("raw"), nb::arg("shape"), nb::arg("device_id") = 0,
            nb::arg("dtype") = "float32")
        .def("to_numpy",
             [](const NativeTensor &self) -> nb::ndarray<nb::numpy>
             {
                 SmallVec<size_t, 6> py_shape(self.shape.size());
                 for (size_t i = 0; i < self.shape.size(); ++i)
                 {
                     py_shape[i] = static_cast<size_t>(self.shape[i]);
                 }

                 if (self.dtype == ScalarType::BFloat16)
                 {
                     std::vector<uint16_t> bf_buf(self.numel);
                     {
                         nb::gil_scoped_release release;
                         self.to_raw_bytes(bf_buf.data(), self.numel * sizeof(uint16_t));
                     }
                     auto *out_ptr = new float[std::max<size_t>(self.numel, 1)]();
                     for (size_t i = 0; i < self.numel; ++i)
                     {
                         out_ptr[i] = bf16_to_fp32(bf_buf[i]);
                     }
                     nb::capsule owner(out_ptr,
                                       [](void *p) noexcept { delete[] static_cast<float *>(p); });
                     return nb::ndarray<nb::numpy>(out_ptr, py_shape.size(), py_shape.data(), owner,
                                                   nullptr,
                                                   scalar_type_to_dlpack(ScalarType::Float32));
                 }

                 const size_t bytes = self.nbytes();
                 auto *raw_buf = new uint8_t[std::max<size_t>(bytes, 1)]();
                 {
                     nb::gil_scoped_release release;
                     self.to_raw_bytes(raw_buf, bytes);
                 }
                 nb::capsule owner(raw_buf,
                                   [](void *p) noexcept { delete[] static_cast<uint8_t *>(p); });
                 return nb::ndarray<nb::numpy>(raw_buf, py_shape.size(), py_shape.data(), owner,
                                               nullptr, scalar_type_to_dlpack(self.dtype));
             })
        .def_static(
            "from_numpy",
            [](nb::object arr_obj, int device_id, const std::string &target_dtype)
            {
                AnyCpuArray any_arr;
                if (nb::try_cast<AnyCpuArray>(arr_obj, any_arr, false))
                {
                    return native_from_cpu_ndarray(any_arr, device_id, target_dtype);
                }
                nb::module_ np = nb::module_::import_("numpy");
                nb::object arr_np = np.attr("asarray")(arr_obj);
                return native_from_cpu_ndarray(nb::cast<AnyCpuArray>(arr_np), device_id,
                                               target_dtype);
            },
            nb::arg("array"), nb::arg("device_id") = 0, nb::arg("dtype") = "");

    nb::class_<VulkanGraph>(m, "VulkanGraph", nb::is_final())
        .def(nb::init<uint32_t>(), nb::arg("device_id") = 0)
        .def("capture_begin", &VulkanGraph::capture_begin, nb::call_guard<nb::gil_scoped_release>())
        .def("capture_end", &VulkanGraph::capture_end, nb::call_guard<nb::gil_scoped_release>())
        .def("replay", &VulkanGraph::replay, nb::call_guard<nb::gil_scoped_release>())
        .def("release", &VulkanGraph::release, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("device_id", &VulkanGraph::device_id)
        .def_prop_ro("num_dispatches", &VulkanGraph::num_dispatches)
        .def_prop_ro("is_captured", &VulkanGraph::is_captured);
}
