#pragma once
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace a770 {

class ModuleLoadError : public std::runtime_error {
public:
    int64_t code;
    explicit ModuleLoadError(int64_t code_val, const std::string& msg = "zeModuleCreate failed")
        : std::runtime_error(msg), code(code_val) {}
};

/* Header-only load-or-compile with at most one selective cache-invalidation retry.
 * Never let C++ exceptions cross a DLL boundary: wrap in C try/catch at exports.
 */
template <typename Image, typename Handle, typename CacheMap, typename CompileFn, typename LoaderFn, typename Recoverable>
Handle run_module_load_with_retry(
    CacheMap& cache,
    const typename CacheMap::key_type& key,
    CompileFn&& compile_fn,
    LoaderFn&& loader_fn,
    const Recoverable& recoverable,
    int& out_loader_calls,
    int& out_compile_calls,
    bool* out_cache_hit = nullptr) {
    out_loader_calls = 0;
    out_compile_calls = 0;

    auto compile_and_store = [&]() -> Image {
        ++out_compile_calls;
        Image image = compile_fn();
        if (image.empty()) {
            throw std::runtime_error("compile_fn must return nonempty image");
        }
        cache[key] = image;
        return image;
    };

    auto load_image = [&](const Image& image) -> Handle {
        ++out_loader_calls;
        std::optional<Handle> handle = loader_fn(image);
        if (!handle.has_value()) {
            throw std::runtime_error("loader_fn must return a non-None handle");
        }
        return *handle;
    };

    const bool cache_hit = cache.find(key) != cache.end();
    if (out_cache_hit) *out_cache_hit = cache_hit;
    Image image = cache_hit ? cache[key] : compile_and_store();

    try {
        return load_image(image);
    } catch (const ModuleLoadError& exc) {
        if (recoverable.find(exc.code) == recoverable.end()) {
            throw;
        }
        cache.erase(key);
        Image replacement = compile_and_store();
        return load_image(replacement);
    }
}

}  // namespace a770
