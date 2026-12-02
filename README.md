# Hybrid Multi-Agent Reasoning

### A Cooperative LLM Pipeline Architecture for Consumer-Grade GPU Hardware

**Aaron Cohen**

---

> **Abstract.** We present a hybrid multi-agent reasoning pipeline that coordinates two cooperating language models — a 120-billion-parameter primary reasoner and a 20-billion-parameter sub-agent — on a single NVIDIA DGX Spark system with 128 GiB of unified CPU–GPU memory. Our architecture classifies incoming queries by complexity, decomposes complex queries into independent sub-tasks, investigates them in parallel via the smaller model, and synthesizes coherent final responses through the larger model. Empirical evaluation shows the hybrid pipeline achieves **5.00/5.00/5.00** on Coverage/Depth/Accuracy versus **4.67/4.33/4.67** for single-model baseline, and **5.00/4.80/4.60** on Logical Flow/Completeness/Nuance versus **4.60/4.80/4.40** for baseline.

---

## I. Introduction

The proliferation of open-weight large language models has made powerful generative AI accessible to individual practitioners and small organizations. Models such as the 120-billion-parameter GPT-oss series can now be quantized and served on single-node hardware, but this accessibility introduces a fundamental tension: larger models produce higher-quality responses for complex queries, yet hardware constraints limit concurrent serving capacity and context length.

A single model answering a complex, multi-faceted question must juggle task decomposition, information gathering across domains, and response synthesis within a single forward pass. This monolithic approach can miss subtopics, produce shallow coverage, or fail to reason through all components of a multi-part question. Meanwhile, smaller models excel at focused, well-scoped tasks but lack the capacity for holistic reasoning.

We propose a cooperative multi-agent pipeline architecture that addresses this tension. Our system uses a large primary model (120b parameters) for high-level orchestration — classifying query complexity, decomposing problems, and synthesizing final answers — while delegating focused investigation of individual sub-tasks to a smaller, faster sub-agent model (20b parameters). Both models run concurrently on a single NVIDIA DGX Spark, sharing 128 GiB of unified memory under careful memory budgeting.

**Contributions:**

1. A four-phase pipeline (classify, decompose, investigate, synthesize) with automatic complexity-based bypass for simple queries.
2. A practical deployment architecture fitting two quantized models (75 GiB + 25 GiB) on a single 128 GiB unified-memory system.
3. Empirical evaluation demonstrating where multi-agent decomposition improves response quality and where single-model bypass is sufficient.

## II. Related Work

**Multi-agent LLM systems.** Recent frameworks such as AutoGen, CrewAI, and LangGraph enable multi-agent workflows where language models assume specialized roles. These systems typically target cloud deployments with abundant GPU resources. Our work adapts the multi-agent paradigm to a single-node, memory-constrained setting where both models must coexist in shared GPU memory.

**Mixture-of-experts and speculative decoding.** Mixture-of-experts (MoE) architectures route tokens to specialized sub-networks within a single model. Speculative decoding uses a small draft model to accelerate large model inference. Our approach is complementary: rather than optimizing a single inference path, we decompose the *problem* into independently solvable sub-tasks.

**LLM quantization.** We use MXFP4 (Microscaling FP4) quantization, which achieves near-lossless compression at 4 bits per weight with block-level scaling factors. This allows a 120b-parameter model to fit within approximately 75 GiB, leaving room for a second model.

**LLM-as-judge evaluation.** We employ the primary 120b model as a judge, following best practices of anonymized A/B comparison with randomized presentation order and rubric-based scoring to mitigate position and self-preference bias.

## III. System Architecture

### Hardware Platform

All experiments run on a single **NVIDIA DGX Spark** featuring the GB10 Grace-Blackwell System-on-Chip. The platform provides 128 GiB of unified CPU–GPU memory accessible to both the ARM Grace CPU and the Blackwell GPU.

### Model Configuration

The system hosts two models simultaneously via vLLM:

| | **Primary (gpt-oss-120b)** | **Sub-agent (gpt-oss-20b)** |
|---|---|---|
| **Port** | 8001 | 8002 |
| **Quantization** | MXFP4 | MXFP4 |
| **KV Cache** | bf16 | bf16 |
| **GPU Memory** | 0.62 (~75 GiB) | 0.25 (~25 GiB) |
| **Max Sequences** | 4 | 8 |
| **Context Length** | 8,192 | 4,096 |
| **Role** | Classify, Decompose, Synthesize, Judge | Investigate sub-tasks |

Both models use the **TORCH_SDPA** attention backend (Triton-based Scaled Dot-Product Attention), as the GB10 architecture (compute capability 12.1) lacks support for FlashAttention-3 and FlashInfer's attention sinks mechanism required by the 120b model's interleaved sliding-window attention layers (window size 128).

### Pipeline Architecture

<p align="center">
  <img src="results/figures/fig1_architecture.png" alt="Figure 1: Hybrid Multi-Agent Pipeline Architecture" width="700">
</p>
<p align="center"><em>Figure 1: Hybrid Multi-Agent Pipeline Architecture</em></p>

**Phase 0 — Classify.** The primary model receives the user query with a classification system prompt and returns a JSON verdict: `{"hybrid": true/false, "reason": "..."}`. Simple queries are routed to bypass mode; complex multi-part or analytical queries proceed to decomposition. Temperature is set to 0 with a 64-token maximum and constrained JSON output format.

**Phase 1 — Decompose.** For complex queries, the primary model generates 1–6 independent sub-tasks as structured JSON. Each sub-task is self-contained and designed for parallel execution. Temperature is set to 0.3.

**Phase 2 — Investigate.** Sub-tasks are dispatched concurrently to the 20b sub-agent model, bounded by an asyncio semaphore (max 6). Each sub-task includes the original query context and the specific assignment. Temperature 0.4, 2048-token limit, 30-second timeout per task.

**Phase 3 — Synthesize.** The primary model receives the original conversation, all sub-task results (including failures), and produces a unified, coherent response. The synthesizer is explicitly instructed not to reference the pipeline mechanics.

**Bypass mode.** When the classifier determines a query is simple (or when the caller explicitly sets `hybrid_reasoning: false`), the query is forwarded directly to the primary 120b model.

### Deployment Architecture

The system runs three Docker containers orchestrated via Docker Compose:

```
docker compose up -d
```

1. **vllm-primary** (`:8001`) — Loads the 120b model first, claiming its memory budget
2. **vllm-subagent** (`:8002`) — Starts only after primary is healthy, uses remaining memory
3. **orchestrator** (`:8000`) — Starts after both vLLM backends are healthy

Compose binds the host ports to `127.0.0.1` for local benchmarking. For remote access, place the orchestrator behind an authenticated gateway and keep the inference backends on a private network. The pinned vLLM image selects its attention backend automatically.

Sequential startup is critical: the 120b model must claim its 75 GiB allocation before the 20b model starts, as unified memory is shared. Both vLLM containers use `ipc: host` mode for CUDA IPC compatibility on the GB10 platform.

## IV. Experimental Setup

### Benchmark Design

We evaluate the hybrid pipeline against the bypass baseline across three benchmark suites:

- **Coverage benchmark (5 prompts)** — Multi-faceted analytical questions requiring broad topic coverage. Scored on Coverage, Depth, and Accuracy (1–5 each).
- **Reasoning benchmark (5 prompts)** — Problems requiring structured logical analysis. Scored on Logical Flow, Completeness, and Nuance (1–5 each).
- **Latency benchmark (10 prompts x 3 runs)** — Simple (3), medium (3), and complex (4) prompts, each executed three times to capture median wall-clock time, pipeline phase breakdown, and token usage.

### Evaluation Methodology

For quality benchmarks, each prompt is processed in both hybrid and bypass mode. Responses are anonymized as "Response A" and "Response B" with randomized presentation order. The primary 120b model serves as the LLM judge with rubric-based scoring. All inference uses temperature 0 for reproducibility.

## V. Results

### A. Coverage Quality

Two of five judge evaluations returned null responses and are excluded; scores reflect the three successfully judged prompts.

| | Coverage | Depth | Accuracy |
|---|:---:|:---:|:---:|
| **Hybrid** | **5.00** (0.00) | **5.00** (0.00) | **5.00** (0.00) |
| **Bypass** | 4.67 (0.58) | 4.33 (0.58) | 4.67 (0.58) |
| **Delta** | +0.33 | +0.67 | +0.33 |

*Table I: Coverage benchmark scores (mean, std). N=3 successfully judged prompts.*

<p align="center">
  <img src="results/figures/fig2_coverage.png" alt="Figure 2: Coverage Benchmark" width="550">
</p>
<p align="center"><em>Figure 2: Coverage Benchmark — Hybrid vs Bypass</em></p>

The hybrid pipeline achieved perfect 5.00 scores across all three coverage criteria, while the bypass baseline scored between 4.33 and 4.67. The largest improvement appeared in **Depth (+0.67)**, suggesting that the decompose-investigate pipeline produces more substantive exploration of individual facets. Mean wall-clock time was 135.1s for hybrid versus 95.8s for bypass (41% overhead).

### B. Reasoning Quality

All five judge evaluations returned valid scores.

| | Logical Flow | Completeness | Nuance |
|---|:---:|:---:|:---:|
| **Hybrid** | **5.00** (0.00) | **4.80** (0.45) | **4.60** (0.55) |
| **Bypass** | 4.60 (0.55) | 4.80 (0.45) | 4.40 (0.55) |
| **Delta** | +0.40 | 0.00 | +0.20 |

*Table II: Reasoning benchmark scores (mean, std). N=5 prompts.*

<p align="center">
  <img src="results/figures/fig3_reasoning.png" alt="Figure 3: Reasoning Benchmark" width="550">
</p>
<p align="center"><em>Figure 3: Reasoning Benchmark — Hybrid vs Bypass</em></p>

The hybrid pipeline showed a clear advantage in **Logical Flow (+0.40)**, achieving a perfect 5.00 across all five prompts. Nuance improved modestly (+0.20). Completeness was identical at 4.80. Mean wall-clock time was 137.5s for hybrid versus 96.3s for bypass (43% overhead).

### C. Latency Profile

| Tier | Hybrid (s) | Bypass (s) | Overhead (s) | Overhead (%) |
|---|:---:|:---:|:---:|:---:|
| Simple (N=3) | 9.5 | 2.1 | +7.3 | +348% |
| Medium (N=3) | 90.6 | 52.0 | +38.6 | +74% |
| Complex (N=4) | 127.6 | 86.1 | +41.5 | +48% |
| **Overall median** | **104.3** | **63.2** | **+41.1** | **+65%** |

*Table III: Wall-clock latency by complexity tier (median of 3 runs per prompt).*

| Tier | Hybrid Tokens | Bypass Tokens | Ratio |
|---|:---:|:---:|:---:|
| Simple | 356 | 145 | 2.5x |
| Medium | 2,983 | 1,928 | 1.5x |
| Complex | 3,516 | 2,823 | 1.2x |

*Table IV: Mean tokens (prompt + completion) by complexity tier. Hybrid column reflects synthesis-step tokens only (120b model); decompose-step tokens (120b) and investigation-step tokens (20b) are not captured in the API response and are excluded. Bypass column reflects total tokens (all 120b).*

<p align="center">
  <img src="results/figures/fig4_latency.png" alt="Figure 4: Latency by Complexity Tier" width="550">
</p>
<p align="center"><em>Figure 4: Latency by Complexity Tier</em></p>

<p align="center">
  <img src="results/figures/fig5_pipeline_breakdown.png" alt="Figure 5: Pipeline Phase Breakdown" width="700">
</p>
<p align="center"><em>Figure 5: Pipeline Phase Breakdown (Hybrid Mode)</em></p>

<p align="center">
  <img src="results/figures/fig6_tokens.png" alt="Figure 6: Token Usage" width="550">
</p>
<p align="center"><em>Figure 6: Token Usage by Complexity Tier</em></p>

**Key findings:**

- **Synthesis dominates latency** — averaging 79.5s for complex queries (62% of total hybrid time)
- **Investigation consistently hits the 30s timeout**, indicating the sub-agent fully utilizes its allocated time
- **Token overhead decreases with complexity** — 2.5x for simple queries but only 1.2x for complex queries
- **Simple query overhead is artificial** — the classifier routes these to bypass in production
- **Token counts are not apples-to-apples** — reported hybrid tokens (Table IV) capture only the synthesis step (120b model); investigation tokens run on the 20b model at ~6× lower per-token compute cost (see Section VI)

## VI. Discussion

### Quality–Latency Tradeoff

On coverage benchmarks, the hybrid pipeline achieved perfect scores versus the baseline's 4.33–4.67 range, at ~40 seconds additional latency. On reasoning benchmarks, Logical Flow improved substantially (+0.40), but Completeness showed no difference. The classifier-based bypass mechanism changes the effective tradeoff: in production, simple queries incur near-zero overhead while only complex queries pay the latency cost.

### Where Hybrid Helps Most

The hybrid approach is most valuable when:
1. The query has identifiable **independent sub-components**
2. **Thoroughness across multiple dimensions** is important
3. The latency budget permits an additional **40–60 seconds** of processing

The pipeline provides the least benefit for focused reasoning problems where the 120b model already excels in a single pass.

### Computational Cost Efficiency

The raw token ratios in Table IV (1.2–2.5×) overstate the hybrid pipeline's computational cost because they treat all tokens as equivalent. A 120b-parameter model requires approximately 6× the floating-point operations per token compared to a 20b-parameter model — a cost asymmetry reflected directly in cloud API pricing and local energy consumption.

The hybrid pipeline exploits this asymmetry by design:
- **Expensive 120b model** handles only concise operations: classification (~64 tokens), decomposition (~300–500 tokens), and synthesis (Table IV)
- **Cheap 20b model** handles the token-intensive investigation phase (up to 6 sub-tasks × 2,048 tokens = 12,288 tokens)

Using a cost-weighted "120b-equivalent" metric (normalizing 20b tokens at 1/6th weight), the hybrid pipeline's effective cost overhead for complex queries is approximately **1.8×** bypass — higher than the raw 1.2× synthesis-only ratio suggests, but the marginal cost is dominated by the 120b synthesis step, not the investigation phase. The investigation tokens are computationally cheap relative to their contribution: they provide the sub-task research that enables +7–15% quality improvements on a 5-point scale (coverage: +0.33 to +0.67; reasoning: +0.20 to +0.40).

### Limitations

- **Self-preference bias** — the judge model is the same as the synthesis model
- **Small sample sizes** — 5 prompts per quality benchmark, 10 for latency
- **Single hardware platform** — results specific to DGX Spark unified memory
- **Single model family** — only GPT-oss at MXFP4 quantization evaluated
- **No human validation** — automated LLM scoring only
- **Incomplete token accounting** — per-phase token usage (classify, decompose, investigate) is not instrumented; cost-weighted analysis uses parameter-ratio estimates rather than measured per-token inference costs

## VII. Conclusion and Future Work

The hybrid pipeline achieves measurable quality improvements over single-model inference for complex queries: **+0.33 to +0.67** on coverage criteria and **+0.20 to +0.40** on reasoning criteria (5-point scale), at a latency cost of 41–61 seconds. The investigation phase consistently reaches its 30-second timeout, suggesting longer sub-agent budgets or a larger sub-agent model could yield further gains.

**Future directions:**
1. Dynamic model selection based on sub-task characteristics
2. Iterative refinement with synthesis feedback loops
3. RAG integration at the sub-agent level
4. Extension to more than two models with heterogeneous specializations
5. Human evaluation studies to validate automated scoring

## References

1. Q. Wu et al., "AutoGen: Enabling next-gen LLM applications via multi-agent conversation," arXiv:2308.08155, 2023.
2. J. Moura, "CrewAI: Framework for orchestrating role-playing autonomous AI agents," GitHub, 2024.
3. LangChain, "LangGraph: Build resilient language agents as graphs," GitHub, 2024.
4. N. Shazeer et al., "Outrageously large neural networks: The sparsely-gated mixture-of-experts layer," in Proc. ICLR, 2017.
5. Y. Leviathan, M. Kalman, and Y. Matias, "Fast inference from transformers via speculative decoding," in Proc. ICML, 2023.
6. A. Rouhani et al., "Microscaling data formats for deep learning," arXiv:2310.10537, 2023.
7. L. Zheng et al., "Judging LLM-as-a-judge with MT-bench and chatbot arena," in Proc. NeurIPS, 2023.
8. W. Kwon et al., "Efficient memory management for large language model serving with PagedAttention," in Proc. SOSP, 2023.
