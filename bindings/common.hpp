#pragma once

#include <nanobind/nanobind.h>
#include <memory>
#include <stdexcept>
#include <utility>

namespace bindings {
void require_runtime();
std::shared_ptr<void> runtime_lease();

template <class T, class... Args>
std::shared_ptr<T> managed(Args&&... args) {
    require_runtime();
    auto lease = runtime_lease();
    return std::shared_ptr<T>{new T(std::forward<Args>(args)...), [lease](T* p) { delete p; }};
}
} // namespace bindings
