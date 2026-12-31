# How ModelForge decodes with a compact KV cache

For one new token, each attention head asks two questions. Which past tokens matter? What information should I retrieve from them? The first calculation uses keys. The second uses values. ModelForge can answer both from the same compressed history.

## Follow a token through the implementation

The three public entry points in [mla.hpp](../inference/mla.hpp) take input and output matrices shaped `[new_tokens, hidden_dim]`. Each call handles one sequence at one layer.

| Entry point | What it does |
| --- | --- |
| `mla_forward` | Computes causal attention within the input. Its optional offset only shifts RoPE positions. |
| `mla_forward_cached` | Stores compressed rows and reconstructs all visible per-head keys and values. Use this as a reference for cached decoding. |
| `mla_forward_cached_absorbed` | Stores the same rows and reads them directly during attention. |

Pass the input, weights, RoPE table, workspace, layer cache and output to either cached function in that order. Both functions handle prompt prefill, a chunk of prompt tokens or a single decode token. They append automatically. Calling `append` separately on the same rows would duplicate tokens.

1. Create one `MLACache(capacity, latent_dim, rope_dim)` per layer and sequence. For ModelForge, use 16 caches of shape `[2048, 128]` for normalized KV latents and `[2048, 64]` for rotated positional keys.
2. Use an `MLAWorkspace(new_tokens, 512, 8, 128, 64)` for a chunk. Reuse a one-token workspace across sequential decode calls and layers. Keep the checkpoint that owns the weights alive.
3. Prefill with the prompt. Each layer projects only its new input rows. `project` produces queries, normalized KV latents and once-rotated positional keys. Old rows retain their original positions.
4. The model uses the last output downstream to choose the next token. Feed just that token through the layers for the next step. Both cached paths can continue the same prefix.
5. Call `reset()` on every layer's cache before starting a new sequence. This clears the logical length in constant time. Unused rows can still contain previous values. Keep separate caches and workspaces for concurrently active computations.

### Chunk boundaries and failures

Suppose three tokens are cached and two arrive together. The old length sets both the starting RoPE position and the causal mask.

```text
                   cached       new
position           0  1  2     3  4
query at 3         ✓  ✓  ✓     ✓  ·
query at 4         ✓  ✓  ✓     ✓  ✓
```

The new chunk's row `t` can see exactly `old_length + t + 1` rows. The layer stages new rows in the unused tail and advances its length only after the output projection succeeds. If attention throws, retry the same input at the old length. In a future multi-layer driver, restore prior lengths for any earlier layers that already finished before retrying a failed step.

Use `MLACache::append` directly only to import already normalized latents and already rotated positional keys. The cache owns copies of those rows. Consume only the first `length` rows, and keep the cache alive while borrowing them.

## Why weight absorption works

Consider one head. Use column vectors in the equations. In memory each weight row still occupies a contiguous span. Let $c_j$ be the 128-number latent at token $j$, $p_j$ its 64-number rotated positional key, $q$ the new 64-number content query and $r$ the 64-number rotated query. Each head has its own $W_K$ and $W_V$, both $64 \times 128$.

### Keys decide the attention probabilities

The reference path projects a content key $W_K c_j$ at every visible position. Its inner product with the query is a scalar, so we can regroup the products.

$$
q^\top (W_K c_j) = (W_K^\top q)^\top c_j
$$

The right side computes $W_K^\top q$ **once per new query and head**. Every cached row can then be scored using two dot products. The positional term stays separate.

$$
s_j = \frac{(W_K^\top q)^\top c_j + r^\top p_j}{\sqrt{64+64}},
\qquad a = \operatorname{softmax}(s)
$$

The denominator keeps the original 128-feature query/key scale. Changing it to $\sqrt{192}$ would change the softmax probabilities. The new dot products use 128 latent and 64 positional features, but still compute the same original score.

### Values supply the information

After softmax, the coefficients $a_j$ are fixed scalars. All tokens within this head use the same value projection, so it distributes over their weighted sum.

$$
\sum_j a_j (W_V c_j) = W_V \left(\sum_j a_j c_j\right)
$$

Combine the 128-number latent rows first. Project that single weighted latent to 64 features. Concatenate all eight 64-feature head results into 512 features and apply the usual output projection. The checkpoint weights stay unchanged. We never move a projection through softmax.

**Small example.** Two latent rows are $(2,0)$ and $(0,4)$, the attention weights are $0.25$ and $0.75$, and the value projection is $[3,1]$. Projecting first gives $0.25(6)+0.75(4)=4.5$. Combining first gives $(0.5,3)$, then $3(0.5)+3=4.5$. Floating-point accumulation order can cause small differences in the real implementation.

## Memory and runtime

| Persistent history per token and layer | FP32 floats | 16 layers × 2,048 tokens |
| --- | ---: | ---: |
| Fully expanded keys and values, with positional keys repeated per head | 1,536 | 192 MiB |
| Expanded content keys and values, with one shared positional key | 1,088 | 136 MiB |
| Compact latent and one shared positional key | 192 | 24 MiB |

Both cached functions use the last layout. These totals cover cache payload only. The weights, activations, workspace and RoPE tables are separate.

During one-token decode with 2,048 visible positions, the expanded reference computes two projections for every position and head. The absorbed path computes one query transform and one value projection per head, while still scanning every visible latent. Its attention work grows linearly with prefix length. The absorbed workspace reuses one score row and two latent vectors. A workspace previously used for expanded decode retains its expanded scratch buffers.

Prefill has a different tradeoff. The expanded implementation can reuse projected keys and values across many queries, and the absorbed path uses wider dot products. Measure prefill and decode separately.

## Verify and time a change

The [MLA tests](../tests/test_mla.cpp) compare both cached paths with full causal attention and fixed PyTorch outputs. They exercise all partitions of a four-token sequence, mixed execution, cache capacity, invalid views, retry after failure, and reuse.

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --target test_mla --parallel
ctest --test-dir build -R '^MLA' --output-on-failure

cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKS=ON -DBUILD_TESTING=OFF
cmake --build build-release --target benchmark_mla --parallel
./build-release/benchmark_mla --benchmark_min_time=0.15s --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
```

The [benchmark](../benchmarks/benchmark_mla.cpp) measures one new token in one layer at fixed visible lengths, including the new token. It checks outputs and warms the workspace before timing. Inputs, weights and compressed histories are synthetic. The comparison measures the cost of repeatedly reconstructing expanded history. A conventional decoder that retains full keys and values has different memory and latency costs.
