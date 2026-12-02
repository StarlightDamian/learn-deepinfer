[English](README.md) · [简体中文](README.zh.md) · [Course](../README.md)

# T07 · Place attention and experts across ranks

DeepInfer groups the same devices differently for different work. Data parallelism assigns requests to attention replicas, context parallelism shares a long prefill across devices, and expert parallelism brings tokens to the devices that own the selected experts. Expert-parallel load balancing uses the physical placement of experts to spread hot routes.

## The mechanism

A *rank* identifies a process in the distributed runtime. A process group states which ranks can participate in a collective, an operation they call together.

- **Attention DP** gives replicas separate request data. When CP is enabled, each attention replica is a CP group. That replica uses its own request metadata and cache.
- **Balanced CP** divides a prompt's prefill work within a replica. DeepInfer's full V4 metadata assigns two mirrored segments per CP rank and aligns the layout to complete compression groups. Pairing work from the beginning and end distributes the longer key histories that come later in a causal prompt. The attention layer opens a CP session in the prefill path and can exchange KV data within that group.
- **MoE EP** places experts on ranks in a group. Each participating rank can send a routed row to a peer that holds the expert. It receives the resulting contribution during combine.
- **EPLB** can give a frequently used logical expert several physical replicas. Its placement policy uses token-count history, replica limits, and local capacity to choose where the expert weights live.

## Follow the source

The arrows from the process-group constructor show which communication groups it creates. Attention and MoE use their respective groups in the forward path.

```mermaid
flowchart TD
    A["create_process_groups"] --> D["DP group"]
    A --> C["CP group"]
    A --> E["EP group"]
    D --> F["Attention replicas"]
    C --> G["Prefill CP session"]
    G --> F
    E --> H["MoE dispatch and combine"]
    I["schedule_experts"] --> J["Expert placement maps"]
    J --> K["gate_forward"]
    K --> H
```

| Diagram step | Runtime behavior | Official source |
| --- | --- | --- |
| `create_process_groups` | Builds DP groups at fixed CP indices, CP groups within attention replicas, and contiguous EP groups. A full-width EP group reuses `world`. | [`deepinfer/model_executor/parallel_utils/parallel_state.py:133–186`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/parallel_utils/parallel_state.py#L133-L186) |
| Prefill CP | Builds a per-rank mirrored input length, then prepares the CP exchange when executing prefill attention. | [`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:493–535`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp#L493-L535)<br>[`deepinfer/model_executor/models/v4_modules/attn.py:813–853`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L813-L853) |
| `schedule_experts` | Allocates physical copies, can rearrange them across ranks, and returns both mapping directions plus the replica count for each logical expert. | [`deepinfer/model_executor/eplb/policy.py:55–94`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/policy.py#L55-L94) |
| `gate_forward` → dispatch and combine | Uses the inverse map to route to a physical expert. The dispatch and combine calls exchange activations and results through the EP buffer. | [`deepinfer/model_executor/models/v4_modules/mlp.py:365–403`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L365-L403)<br>[`deepinfer/model_executor/models/v4_modules/mlp.py:463–512`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L463-L512) |

## Trace it by hand

Take four ranks with `DP = 2`, `CP = 2`, and `EP = 4`. Lay them out as two attention replicas with two CP positions each.

| Attention replica | CP position 0 | CP position 1 |
| --- | ---: | ---: |
| 0 | 0 | 1 |
| 1 | 2 | 3 |

The constructor yields DP groups `{0, 2}` and `{1, 3}`, CP groups `{0, 1}` and `{2, 3}`, and one EP group `{0, 1, 2, 3}`. One replica can split a prompt across ranks `0` and `1`. A token row on rank `1` can be routed to an expert on rank `3` through EP, even though the ranks belong to different attention replicas.

For a separate two-rank placement example, suppose logical experts `E0`, `E1`, and `E2` receive `12`, `4`, and `4` rows. If rank `0` holds `E0` and `E1` while rank `1` holds two copies of `E2`, the rank loads are `16` and `4`. Relocate the spare copy so each rank holds one copy of `E0` and one of the other experts. With an even split of `E0` traffic, the loads become **`10` and `10`**, with four slots in both layouts. This illustrates what load-aware placement can achieve under even routing.

## Costs and trade-offs

Greater EP width can reduce expert weights per device and increase the number of rows drawn from the group. Dispatch traffic, synchronization with the slowest rank, and the communication fabric affect the outcome. Redundant expert copies consume memory, and moving weights consumes bandwidth. CP may shorten a long prompt's prefill but adds group communication and padding, and the new token placement can change the MoE load. DeepSeek's deployment Q&A documents a production configuration using attention DP and wide decode EP within a supernode. The public engine also exposes balanced CP for workloads that benefit from it. [Deployment trade-offs](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L45-L69)

## Read the upstream check

`test_schedule_experts_structure` feeds a token-count tensor indexed by step, MoE layer, and logical expert. It checks that every physical slot appears in its logical expert's inverse map, that each replica count matches the number of valid slots, and that counts sum to the physical capacity. The assertions check layout consistency; the load in the hand trace depends on the assumed traffic split. [EPLB structure test](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_eplb_policy.py#L13-L50)

[← T06 · Route tokens to experts](../t06-moe/README.md) · [T08 · Overlap consecutive inference steps →](../t08-async-scheduling/README.md)
