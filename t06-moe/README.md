[English](README.md) · [简体中文](README.zh.md) · [Course](../README.md)

# T06 · Route tokens to experts

A mixture-of-experts (MoE) layer lets each token use a small subset of a much larger feed-forward network. DeepInfer turns that choice into four steps. It selects experts, dispatches token rows, runs the selected experts, and combines their contributions in token order.

## The mechanism

A conventional feed-forward layer applies the same weights to every token row. An MoE layer has a bank of feed-forward networks called *experts*. A learned router gives each token a score for each routed expert. Top-k selection chooses a fixed number of those experts for the token. The selected weights control how much each expert contributes. A configured shared expert also processes the token and adds a separate contribution.

The router starts with logical expert IDs, which identify learned weights. Dispatch needs physical expert IDs, which identify runnable placements. DeepInfer passes a placement map to the gate, so a logical expert can have more than one physical copy while keeping the same learned function. T07 follows that map.

## Follow the source

This graph follows the explicit dispatch–compute–combine branch of `DeepseekMoE.forward`. The dashed edge is the fused branch.

```mermaid
flowchart TD
    A["DeepseekMoE.forward"] --> B["gate_forward"]
    A --> E["shared_forward"]
    B --> C["dispatch"]
    C --> D["routed_experts_forward"]
    D --> F["combine"]
    E --> F
    A -.-> G["mega_moe_forward"]
    F --> H["MoE output"]
    G --> H
```

| Diagram step | Runtime behavior | Official source |
| --- | --- | --- |
| `gate_forward` | Takes BF16 hidden states and calls `bf16_mega_gate` with top-k settings, score corrections, the valid-token mask, and the logical-to-physical map. | [`deepinfer/model_executor/models/v4_modules/mlp.py:365–403`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L365-L403) |
| `dispatch` | Sends token rows and selected weights to their physical experts. The returned handle carries the layout, including prefix sums of received rows per expert. | [`deepinfer/model_executor/models/v4_modules/mlp.py:463–491`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L463-L491) |
| `routed_experts_forward` | Runs grouped gate/up projections, passes the routing weights into the SwiGLU and cast operation, then runs grouped down projections. | [`deepinfer/model_executor/models/v4_modules/mlp.py:408–461`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L408-L461) |
| `shared_forward` → `combine` | Computes the optional shared output and supplies it as a bias to the combine operation, which returns routed outputs to token order. | [`deepinfer/model_executor/models/v4_modules/mlp.py:494–526`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L494-L526) |
| `DeepseekMoE.forward` | Selects the fused `mega_moe_forward` branch when configured. The explicit branch waits for dispatch and combine at the points where their results are needed. | [`deepinfer/model_executor/models/v4_modules/mlp.py:571–623`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L571-L623) |

## Trace it by hand

Take one token and three routed experts, `E0`, `E1`, and `E2`. Set `k = 2`. The gate has already chosen `E0` with weight `3/4` and `E2` with weight `1/4`. In this scalar illustration their unweighted outputs would be `4` and `8`, and the shared output is `1`.

The token becomes two routed rows. Their contributions are `(3/4) × 4 = 3` and `(1/4) × 8 = 2`. Combine puts them back at the original token position and adds the shared contribution, giving **`3 + 2 + 1 = 6`**. `E1` receives zero rows for this token. The scalar values stand in for vectors and expose the reduction; the source applies routing weights inside the expert calculation before the down projection.

## Costs and trade-offs

Sparse activation lets the model use fewer routed expert computations per token than a dense pass over the whole expert bank. The engine still stores the expert weights across its devices. The savings depend on the batch, routing balance, and placement. An expert that receives only a few rows may use its matrix unit poorly, while a hot expert can determine when its entire group finishes. Dispatch and combine also add data movement and coordination. The fused path is a second implementation of the flow, with different communication and hardware requirements.

## Read the upstream check

Follow `routed_experts_forward` and `combine` in the table. Check that the SwiGLU cast receives the routed weights, the down projection consumes those rows, and the combine call receives the shared result as its bias. Those three points explain the weighted sum and shared term in the hand trace.

Read `test_profile_scope_does_not_change_another_model` and `test_profile_scope_resets_after_failure`. The tests build lightweight instances and inject a simulated imbalance ratio of `1.8`. They check isolation between the two instances and expect the first instance's ratio to return to `0.0` even after an exception. The gate has a separate branch for this profiling input, so use the normal branch above to trace learned routing. [Profiling-scope tests](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/unit/test_moe_profile_scope.py#L12-L37)

[← T05 · Cross-layer cache](../t05-cross-layer-cache/README.md) · [T07 · Place attention and experts across ranks →](../t07-parallelism/README.md)
