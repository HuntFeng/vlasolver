#include "hook.hpp"
#include <utility>

void Hook::setup(State& /*s*/) {}

std::string Hook::name() const { return "hook"; }

FunctionHook::FunctionHook(std::function<void(State&)> fn, std::string name)
    : fn_(std::move(fn)),
      name_(std::move(name)) {}

void FunctionHook::apply(State& s) { fn_(s); }

std::string FunctionHook::name() const { return name_; }

std::shared_ptr<Hook> make_hook(std::function<void(State&)> fn, std::string name) {
    return std::make_shared<FunctionHook>(std::move(fn), std::move(name));
}
