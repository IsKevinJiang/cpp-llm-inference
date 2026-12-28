#pragma once

#include "dispatch.hpp"
#include "expert.hpp"
#include "router.hpp"
#include "tensor.hpp"
#include "tensor_input.hpp"
#include "tensor_view.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

struct MoEWeights {
    TensorView router_weights;
    TensorView expert_bias;
    ExpertWeights shared_expert;
    std::vector<ExpertWeights> routed_experts;
};

struct MoEWorkspace {
    Tensor logits;
    RouterOutput routing;
    DispatchWorkspace dispatch;
    ExpertWorkspace expert;
    Tensor expert_output;

    MoEWorkspace(std::size_t num_tokens, std::size_t hidden_dim,
                 std::size_t intermediate_dim, std::size_t num_experts)
        : logits({num_tokens, num_experts}),
          routing(num_tokens),
          dispatch(num_tokens, num_experts, hidden_dim),
          expert(num_tokens, intermediate_dim),
          expert_output({num_tokens, hidden_dim}) {}
};

namespace moe_detail {

inline void validate(const TensorInput auto& input, const MoEWeights& weights,
                     const MoEWorkspace& workspace, const TensorOutput auto& output) {
    const auto shape = expert_detail::matrix_shape(input, "MoE input");
    const auto hidden_dim = shape[1];
    if (expert_detail::matrix_shape(output, "MoE output") != shape) {
        throw std::invalid_argument("MoE output shape must match the input");
    }
    const auto num_experts = weights.routed_experts.size();
    if (num_experts < 2 || workspace.dispatch.counts.size() != num_experts ||
        expert_detail::matrix_shape(weights.router_weights, "router weights") !=
            std::array{num_experts, hidden_dim}) {
        throw std::invalid_argument("MoE router, dispatch plan, and routed experts must agree");
    }
    if (expert_detail::matrix_shape(workspace.dispatch.gather_buffer, "gather buffer") != shape ||
        expert_detail::matrix_shape(workspace.expert_output, "expert output buffer") != shape) {
        throw std::invalid_argument("MoE gather and expert output buffers must match the input shape");
    }

    const std::span<const float> scratch[] = {
        workspace.logits.values(), workspace.dispatch.gather_buffer.values(), workspace.expert_output.values(),
        workspace.expert.gate.values(), workspace.expert.up.values(), workspace.expert.activated.values()
    };
    const auto check_source = [&](std::span<const float> values) {
        if (tensor_detail::overlaps(values, output.values())) {
            throw std::invalid_argument("MoE output must not overlap the input or weights");
        }
        for (const auto buffer : scratch) {
            if (tensor_detail::overlaps(values, buffer)) {
                throw std::invalid_argument("MoE workspace must not overlap the input or weights");
            }
        }
    };
    for (const auto buffer : scratch) {
        if (tensor_detail::overlaps(output.values(), buffer)) {
            throw std::invalid_argument("MoE output must be separate from the workspace");
        }
    }
    check_source(input.values());
    check_source(weights.router_weights.values());
    check_source(weights.expert_bias.values());

    const auto intermediate_dim = expert_detail::matrix_shape(workspace.expert.gate, "gate buffer")[1];
    const std::array expand{intermediate_dim, hidden_dim};
    const std::array reduce{hidden_dim, intermediate_dim};
    const auto check_expert = [&](const ExpertWeights& expert) {
        if (expert_detail::matrix_shape(expert.gate_proj, "gate projection") != expand ||
            expert_detail::matrix_shape(expert.up_proj, "up projection") != expand ||
            expert_detail::matrix_shape(expert.down_proj, "down projection") != reduce) {
            throw std::invalid_argument("MoE expert projection dimensions must agree");
        }
        check_source(expert.gate_proj.values());
        check_source(expert.up_proj.values());
        check_source(expert.down_proj.values());
    };
    check_expert(weights.shared_expert);
    for (const auto& expert : weights.routed_experts) {
        check_expert(expert);
    }
}

}

inline void moe_forward(const TensorInput auto& input, const MoEWeights& weights,
                        MoEWorkspace& workspace, TensorOutput auto& output) {
    moe_detail::validate(input, weights, workspace, output);

    route(input, weights.router_weights, weights.expert_bias, workspace.logits, workspace.routing);

    build_dispatch_plan(workspace.routing, workspace.dispatch);

    expert_forward(input, weights.shared_expert, workspace.expert, output);

    for (std::size_t id = 0; id < weights.routed_experts.size(); ++id) {
        if (workspace.dispatch.counts[id] == 0) {
            continue;
        }

        const auto tokens = gather_tokens(input, id, workspace.dispatch);

        MutableTensorView result(tokens.get_shape(), workspace.expert_output.values().first(tokens.size()));

        expert_forward(tokens, weights.routed_experts[id], workspace.expert, result);

        weighted_scatter_add(result, id, workspace.dispatch, output);
    }
}
