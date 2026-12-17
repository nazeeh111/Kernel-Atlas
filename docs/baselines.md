# Comparison scope

The main table reports the model controls that can be reproduced within the same action space and inference meter. Each sees the same twenty-one legal schedules per operator. A code-generating agent with arbitrary access to a GPU profiler faces a different problem. The following source review determined what could be compared.

| System and inspected revision | Relevant mechanism | Boundary of the comparison |
|---|---|---|
| [KernelAgent](https://github.com/meta-pytorch/KernelAgent/tree/e0647170da36ef9b059ac0bd3d60103aa4ed378b) | Parallel Triton workers, validation and hardware profiling | The portfolio control allocates proposals across workers and uses feedback. It has no real profiler or free-form kernel synthesis. |
| [GEAK](https://github.com/AMD-AGI/GEAK/tree/e0dbe580e9096ec7f9cb785ec4e74922417fc94c) | Hierarchical search and a cost-controlled verification loop | The portfolio keeps an explicit budget and separate verification. No claim of reproducing its AMD or coding-agent stack. |
| [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve/tree/3bbae63ca87276e072eef475fbd13a38d9cc3ae0) | MAP-Elites, islands and mutation with a model | Evolution uses these mechanisms over schedule descriptors and a single local model. No upstream population or evaluator is imported. |
| [ForgeKernel](https://github.com/OpenBMB/ForgeKernel/tree/b2c8ae8510e02c28576808910a6b8827721ab7dc) | Profile-driven milestones and repeated promotion against a reference | Hardware milestones and reviewer evidence require real systems. No published result is put on the simulated frontier. |

The comparison class excludes services requiring an account change, external model spending, new device grants or a separate hardware stack. This limits the scope of any claim about the strongest reproducible search. The unconstrained frontier-agent target remains a separate question. The local reference rule includes all three metered model policies. Deterministic and zero-token algorithms stay on the reported frontier even when they outrank model agents.
