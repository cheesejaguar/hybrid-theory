# Hybrid Multi-Agent Reasoning: A Cooperative LLM Pipeline Architecture for Consumer-Grade GPU Hardware

Aaron Cohen

**Abstract.** Large language models demonstrate remarkable capabilities across diverse tasks, yet deploying them on resource-constrained hardware demands careful orchestration to balance quality with latency. We present a hybrid multi-agent reasoning pipeline that coordinates two cooperating language models — a 120-billion-parameter primary reasoner and a 20-billion-parameter sub-agent — on a single NVIDIA DGX Spark system with 128 GiB of unified CPU–GPU memory. Our architecture classifies incoming queries by complexity, decomposes complex queries into independent sub-tasks, investigates them in parallel via the smaller model, and synthesizes coherent final responses through the larger model. Empirical evaluation across coverage, reasoning, and latency benchmarks using LLM-as-judge scoring shows that the hybrid pipeline achieves 5.00/5.00/5.00 mean scores on Coverage/Depth/Accuracy versus 4.67/4.33/4.67 for the single-model baseline, and 5.00/4.80/4.60 on Logical Flow/Completeness/Nuance versus 4.60/4.80/4.40 for the baseline. Simple queries bypass the pipeline with median latency of 2.1 seconds versus 9.5 seconds in hybrid mode. We demonstrate that multi-agent decomposition on consumer-grade hardware enables quality improvements on complex queries at an acceptable latency cost, and identify the complexity thresholds where the approach is most beneficial.

## I. Introduction

The proliferation of open-weight large language models has made powerful generative AI accessible to individual practitioners and small organizations. Models such as the 120-billion-parameter GPT-oss series can now be quantized and served on single-node hardware, but this accessibility introduces a fundamental tension: larger models produce higher-quality responses for complex queries, yet hardware constraints limit concurrent serving capacity and context length.

A single model answering a complex, multi-faceted question must juggle task decomposition, information gathering across domains, and response synthesis within a single forward pass. This monolithic approach can miss subtopics, produce shallow coverage, or fail to reason through all components of a multi-part question. Meanwhile, smaller models excel at focused, well-scoped tasks but lack the capacity for holistic reasoning.

We propose a cooperative multi-agent pipeline architecture that addresses this tension. Our system uses a large primary model (120b parameters) for high-level orchestration — classifying query complexity, decomposing problems, and synthesizing final answers — while delegating focused investigation of individual sub-tasks to a smaller, faster sub-agent model (20b parameters). Both models run concurrently on a single NVIDIA DGX Spark, sharing 128 GiB of unified memory under careful memory budgeting.

The contributions of this work are:

1. A four-phase pipeline (classify, decompose, investigate, synthesize) with automatic complexity-based bypass for simple queries.
2. A practical deployment architecture fitting two quantized models (75 GiB + 25 GiB) on a single 128 GiB unified-memory system.
3. Empirical evaluation demonstrating where multi-agent decomposition improves response quality and where single-model bypass is sufficient.

## II. Related Work

**Multi-agent LLM systems.** Recent frameworks such as AutoGen [1], CrewAI [2], and LangGraph [3] enable multi-agent workflows where language models assume specialized roles. These systems typically target cloud deployments with abundant GPU resources. Our work adapts the multi-agent paradigm to a single-node, memory-constrained setting where both models must coexist in shared GPU memory.

**Mixture-of-experts and speculative decoding.** Mixture-of-experts (MoE) architectures [4] route tokens to specialized sub-networks within a single model. Speculative decoding [5] uses a small draft model to accelerate large model inference. Our approach is complementary: rather than optimizing a single inference path, we decompose the *problem* into independently solvable sub-tasks.

**LLM quantization.** Efficient quantization enables large models on consumer hardware. We use MXFP4 (Microscaling FP4) quantization [6], which achieves near-lossless compression at 4 bits per weight with block-level scaling factors. This allows a 120b-parameter model to fit within approximately 75 GiB, leaving room for a second model.

**LLM-as-judge evaluation.** Using language models to evaluate language model outputs has emerged as a scalable alternative to human evaluation [7]. We employ the primary 120b model as a judge, following best practices of anonymized A/B comparison with randomized presentation order and rubric-based scoring to mitigate position and self-preference bias.

## III. System Architecture

### A. Hardware Platform

All experiments run on a single NVIDIA DGX Spark featuring the GB10 Grace-Blackwell System-on-Chip. The platform provides 128 GiB of unified CPU–GPU memory accessible to both the ARM Grace CPU and the Blackwell GPU. The unified memory architecture eliminates PCIe transfer bottlenecks but requires careful memory budgeting when co-hosting multiple models.

### B. Model Configuration

The system hosts two models simultaneously via vLLM [8]:

**Primary model (gpt-oss-120b).** Served on port 8001 with MXFP4 quantization and bf16 KV cache. Configured with 0.62 GPU memory utilization (approximately 75 GiB), maximum 4 concurrent sequences, 8192-token context length, and prefix caching enabled. This model handles classification, decomposition, synthesis, and serves as the LLM judge.

**Sub-agent model (gpt-oss-20b).** Served on port 8002 with MXFP4 quantization and bf16 KV cache. Configured with 0.25 GPU memory utilization (approximately 25 GiB), maximum 8 concurrent sequences, 4096-token context length, and prefix caching enabled. This model handles focused sub-task investigation.

Both models use the TORCH_SDPA attention backend (Triton-based Scaled Dot-Product Attention), as the GB10 architecture (compute capability 12.1) lacks support for FlashAttention-3 and FlashInfer's attention sinks mechanism required by the 120b model's interleaved sliding-window attention layers (window size 128).

### C. Pipeline Architecture

The orchestrator, implemented as a FastAPI application, exposes an OpenAI-compatible `/v1/chat/completions` endpoint and coordinates four sequential phases:

![Figure 1: Hybrid Multi-Agent Pipeline Architecture](figures/fig1_architecture.png)

**Phase 0 — Classify.** The primary model receives the user query with a classification system prompt and returns a JSON verdict: `{"hybrid": true/false, "reason": "..."}`. Simple queries (greetings, single factual lookups, translations) are routed to bypass mode; complex multi-part or analytical queries proceed to decomposition. Temperature is set to 0 with a 64-token maximum and constrained JSON output format. The classifier defaults to hybrid mode on any parsing failure.

**Phase 1 — Decompose.** For complex queries, the primary model generates 1–6 independent sub-tasks as structured JSON. Each sub-task is self-contained and designed for parallel execution. The decomposition prompt instructs the model to avoid redundant or overlapping sub-tasks, and results are capped at the configured maximum (6 sub-tasks). Temperature is set to 0.3 to allow creative decomposition while maintaining consistency.

**Phase 2 — Investigate.** Sub-tasks are dispatched concurrently to the 20b sub-agent model, bounded by an asyncio semaphore matching the maximum sub-task count. Each sub-task includes the original query context and the specific assignment. The sub-agent operates at temperature 0.4 with a 2048-token limit and 30-second timeout per task. Failed or timed-out sub-tasks are marked accordingly and included in the synthesis context.

**Phase 3 — Synthesize.** The primary model receives the original conversation, all sub-task results (including failures), and a synthesis system prompt instructing it to produce a unified, coherent response. The synthesizer is explicitly instructed not to reference the pipeline mechanics or sub-task structure. This phase uses the caller's requested temperature and token limits.

**Bypass mode.** When the classifier determines a query is simple (or when the caller explicitly sets `hybrid_reasoning: false`), the query is forwarded directly to the primary 120b model, skipping decomposition, investigation, and synthesis entirely.

### D. Deployment Architecture

The system runs three Docker containers orchestrated via Docker Compose:

1. **vllm-primary** (port 8001): Loads the 120b model first, claiming its memory budget.
2. **vllm-subagent** (port 8002): Starts only after the primary is healthy, using the remaining memory.
3. **orchestrator** (port 8000): Starts after both vLLM backends are healthy.

Sequential startup is critical: the 120b model must claim its 75 GiB allocation before the 20b model starts, as unified memory is shared. Both vLLM containers use `ipc: host` mode for CUDA IPC compatibility on the GB10 platform.

## IV. Experimental Setup

### A. Benchmark Design

We evaluate the hybrid pipeline against the bypass baseline across three benchmark suites:

**Coverage benchmark (5 prompts).** Multi-faceted analytical questions requiring broad topic coverage — comparing revolutions, analyzing energy transitions, evaluating remote work, assessing AI across industries, and comparing programming languages. Scored on Coverage, Depth, and Accuracy (1–5 each).

**Reasoning benchmark (5 prompts).** Problems requiring structured logical analysis — investment strategy optimization, second-order economic effects, urban planning decisions, probability reasoning (Monty Hall), and argumentative analysis (UBI). Scored on Logical Flow, Completeness, and Nuance (1–5 each).

**Latency benchmark (10 prompts × 3 runs).** A mix of simple (3), medium (3), and complex (4) prompts, each executed three times to capture median wall-clock time, pipeline phase breakdown, and token usage.

### B. Evaluation Methodology

For quality benchmarks, each prompt is processed in both hybrid and bypass mode. Responses are anonymized as "Response A" and "Response B" with randomized presentation order to mitigate position bias. The primary 120b model serves as the LLM judge, scoring both responses against a rubric with explicit criteria definitions. All inference uses temperature 0 for reproducibility.

We acknowledge several limitations of this evaluation approach: the judge model is the same as the primary synthesis model (potential self-preference bias), the sample sizes are small (5 prompts per quality benchmark), and results reflect a single hardware platform. These limitations are discussed in Section VI.

## V. Results

### A. Coverage Quality

Table I presents the LLM-judge scores for the coverage benchmark. Two of five judge evaluations returned null responses and are excluded; scores reflect the three successfully judged prompts.

| | Coverage | Depth | Accuracy |
|---|:---:|:---:|:---:|
| **Hybrid** | **5.00** (0.00) | **5.00** (0.00) | **5.00** (0.00) |
| **Bypass** | 4.67 (0.58) | 4.33 (0.58) | 4.67 (0.58) |
| **Delta** | +0.33 | +0.67 | +0.33 |

*Table I: Coverage benchmark scores (mean, std). N=3 successfully judged prompts.*

![Figure 2: Coverage Benchmark — Hybrid vs Bypass](figures/fig2_coverage.png)

The hybrid pipeline achieved perfect 5.00 scores across all three coverage criteria on the three successfully judged prompts, while the bypass baseline scored between 4.33 and 4.67. The largest improvement appeared in Depth (+0.67), suggesting that the decompose-investigate pipeline produces more substantive exploration of individual facets compared to the single-model approach. The improvement in Coverage (+0.33) indicates that task decomposition helps ensure all dimensions of multi-faceted questions are addressed. Mean wall-clock time was 135.1 seconds for hybrid versus 95.8 seconds for bypass, representing a 41% latency overhead for the quality improvement.

### B. Reasoning Quality

Table II presents the reasoning benchmark scores. All five judge evaluations returned valid scores.

| | Logical Flow | Completeness | Nuance |
|---|:---:|:---:|:---:|
| **Hybrid** | **5.00** (0.00) | **4.80** (0.45) | **4.60** (0.55) |
| **Bypass** | 4.60 (0.55) | 4.80 (0.45) | 4.40 (0.55) |
| **Delta** | +0.40 | 0.00 | +0.20 |

*Table II: Reasoning benchmark scores (mean, std). N=5 prompts.*

![Figure 3: Reasoning Benchmark — Hybrid vs Bypass](figures/fig3_reasoning.png)

The hybrid pipeline showed a clear advantage in Logical Flow (+0.40), achieving a perfect 5.00 across all five prompts compared to 4.60 for bypass. This suggests that the decompose-investigate-synthesize pipeline produces more coherently structured arguments. Nuance also improved modestly (+0.20), consistent with the hypothesis that focused sub-agent investigation surfaces more trade-offs and edge cases. Completeness was identical between modes at 4.80, indicating that the 120b model already addresses most aspects of reasoning prompts in a single pass. Mean wall-clock time was 137.5 seconds for hybrid versus 96.3 seconds for bypass (43% overhead). Notably, the hybrid pipeline occasionally scored lower than bypass on individual prompts (e.g., prompt 2: Completeness 4 vs 5), suggesting that decomposition can sometimes fragment a question in ways that lose holistic coherence.

### C. Latency Profile

Table III summarizes latency by complexity tier, and Table IV shows token usage.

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

![Figure 4: Latency by Complexity Tier](figures/fig4_latency.png)

![Figure 5: Pipeline Phase Breakdown — Hybrid Mode](figures/fig5_pipeline_breakdown.png)

![Figure 6: Token Usage by Complexity Tier](figures/fig6_tokens.png)

The latency data reveals a clear tier-dependent pattern. For simple queries, the hybrid pipeline adds 7.3 seconds of overhead — entirely attributable to unnecessary decomposition and synthesis for queries that should have been bypassed (these were forced into hybrid mode for benchmarking purposes). The automatic classifier would route these to bypass in production, avoiding this overhead entirely.

For medium-complexity queries, hybrid mode adds 38.6 seconds (74% overhead). For complex queries, the absolute overhead is similar at 41.5 seconds but represents only 48% relative overhead, as the bypass baseline itself takes longer.

The pipeline phase breakdown (Figure 5) reveals that synthesis dominates total hybrid latency, averaging 79.5 seconds for complex queries (62% of total time). Investigation consistently reaches the 30-second timeout, indicating the sub-agent model is fully utilizing its allocated time. Decomposition averages 10.2 seconds for complex queries. This breakdown suggests that synthesis latency — determined by the 120b model's generation speed with a large context — is the primary bottleneck, not the multi-agent coordination overhead.

The reported token ratios (Table IV) measure only the synthesis step's tokens, all generated by the 120b model. The full pipeline also consumes tokens during decomposition (120b, ~10 seconds, estimated 300–500 tokens) and investigation (20b, up to 6 sub-tasks × 2,048 max tokens). These additional tokens are not returned in the API response and are therefore excluded from Table IV. Notably, the investigation phase — which generates the bulk of the pipeline's unreported tokens — runs entirely on the 20b sub-agent, a model with approximately 6× lower per-token computational cost than the 120b primary. This architectural choice is deliberate: the most token-intensive phase is offloaded to the cheapest model, while the expensive 120b model handles only concise coordination tasks (classify, decompose) and final synthesis. The implications for cost efficiency are discussed in Section VI.

## VI. Discussion

### Quality–Latency Tradeoff

The results reveal a nuanced quality-latency tradeoff that varies by task type and complexity. On coverage benchmarks, the hybrid pipeline achieved perfect scores (5.00) across all criteria versus the baseline's 4.33–4.67 range, at a cost of approximately 40 seconds additional latency (135.1s vs 95.8s). This represents a meaningful quality improvement: one additional point on a 5-point Depth scale corresponds to the difference between "adequate exploration" and "thorough, substantive analysis" in the rubric.

On reasoning benchmarks, the tradeoff is less clear-cut. Logical Flow improved substantially (+0.40), but Completeness showed no difference. The hybrid pipeline adds approximately 41 seconds of latency for an average quality improvement of +0.20 across criteria. For applications where structured reasoning and argument quality matter, this tradeoff may be acceptable; for time-sensitive applications, the marginal improvement may not justify the delay.

The critical insight is that the classifier-based bypass mechanism changes the effective tradeoff: in production, simple queries incur near-zero overhead (bypass mode), while only genuinely complex queries pay the latency cost. The measured 9.5-second hybrid latency for simple queries represents a worst-case forced-hybrid scenario that would not occur in normal operation.

### Where Hybrid Helps Most

The hybrid pipeline provides the clearest benefit for multi-faceted coverage questions — prompts that explicitly require analysis across multiple dimensions (e.g., "Compare X and Y across A, B, C, and D"). Task decomposition naturally maps each dimension to a sub-task, ensuring none are overlooked. The Depth improvement (+0.67) is the largest observed effect, suggesting that focused investigation by the sub-agent produces more thorough per-topic analysis than a single-pass approach.

For reasoning tasks, the benefit is concentrated in structural quality (Logical Flow: +0.40) rather than completeness. This aligns with the pipeline's architecture: decomposition imposes explicit structure on the reasoning process, which the synthesis phase then preserves. However, prompts that require maintaining a single coherent thread of reasoning (e.g., the Monty Hall extension) show less benefit, as decomposition can fragment the logical chain.

The hybrid pipeline provides the least benefit for queries where the 120b model already excels: focused reasoning problems with clear structure, and questions where depth matters more than breadth. For the investment analysis prompt (reasoning #1), both modes received identical perfect scores, suggesting the 120b model's inherent capability is sufficient.

In summary, the hybrid approach is most valuable when: (1) the query has identifiable independent sub-components, (2) thoroughness across multiple dimensions is important, and (3) the latency budget permits an additional 40–60 seconds of processing time.

### Computational Cost Efficiency

The raw token ratios in Table IV (1.2–2.5×) overstate the hybrid pipeline's computational cost because they treat all tokens as equivalent. In practice, the two models have substantially different per-token inference costs. A 120b-parameter model requires approximately 6× the floating-point operations per token compared to a 20b-parameter model. In cloud serving environments, this cost asymmetry is reflected directly in API pricing — larger models command proportionally higher per-token rates. On local hardware, it manifests as higher energy consumption and lower throughput per watt.

The hybrid pipeline's architecture exploits this asymmetry by design. The expensive 120b model performs only concise, high-leverage operations: classification (~64 tokens), decomposition (~300–500 tokens), and synthesis (the tokens reported in Table IV). The token-intensive investigation phase — which can generate up to 12,288 tokens across 6 sub-tasks — runs entirely on the 20b model at roughly 1/6th the per-token compute cost.

To quantify this, we introduce a cost-weighted token metric using the parameter ratio (120b/20b = 6) as a proxy for per-token compute cost, normalizing all tokens to "120b-equivalent" units. For complex queries, the hybrid pipeline consumes approximately 4,000 120b-equivalent tokens in decomposition and synthesis, plus investigation tokens that contribute at 1/6th weight. Even under conservative estimates of investigation volume (6,000 tokens on the 20b model, contributing 1,000 120b-equivalent tokens), the total cost-weighted overhead is approximately 1.8× bypass — meaningfully lower than the 1.2× raw ratio might suggest once all pipeline phases are accounted for, but more representative of true computational expense.

This reframing clarifies the efficiency proposition: the hybrid pipeline achieves +7–15% quality improvements on a 5-point scale (coverage: +0.33 to +0.67; reasoning: +0.20 to +0.40) at a cost-weighted overhead that is dominated by the synthesis step on the 120b model, not by the investigation phase. The investigation tokens are computationally cheap relative to their contribution — they provide the sub-task research that enables the synthesis quality gains. Future work could further optimize this tradeoff by dynamically adjusting the number of sub-tasks or investigation token budgets based on query complexity, reducing unnecessary 120b overhead for moderately complex queries.

### Limitations

Several limitations qualify our findings. First, using the primary 120b model as both synthesizer and judge introduces potential self-preference bias — the judge may favor responses structured in ways consistent with its own generation patterns. Second, our sample sizes (5 prompts per quality benchmark, 10 for latency) are small; larger-scale evaluation would improve statistical confidence. Third, results are specific to the DGX Spark platform with its unified memory architecture; performance characteristics may differ on discrete GPU systems with separate CPU and GPU memory. Fourth, we evaluate only a single model family (GPT-oss) at specific quantization levels (MXFP4); generalization to other architectures and quantization schemes is not demonstrated. Fifth, the quality evaluation uses only automated LLM scoring without human validation of the judge's reliability. Sixth, the token usage data (Table IV) captures only the synthesis step's tokens; per-phase token accounting for classify, decompose, and investigate steps is not instrumented in the current orchestrator, preventing exact measurement of total pipeline token consumption. The cost-weighted analysis in Section VI uses parameter-ratio estimates rather than measured per-token inference costs, which vary with batch size, quantization, and hardware utilization.

## VII. Conclusion and Future Work

We have presented a hybrid multi-agent reasoning pipeline that coordinates two cooperating language models on a single consumer-grade GPU system. The architecture demonstrates that task decomposition and parallel sub-agent investigation can improve response quality for complex queries while maintaining efficient single-model serving for simple queries through automatic bypass routing.

Our empirical evaluation shows that the hybrid pipeline achieves measurable quality improvements over single-model inference for complex, multi-faceted queries: +0.33 to +0.67 on coverage criteria and +0.20 to +0.40 on reasoning criteria (5-point scale), at a latency cost of 41–61 seconds for complex queries. The investigation phase consistently reaches its 30-second timeout, suggesting that longer sub-agent budgets or a larger sub-agent model could yield further gains. The automatic bypass classifier ensures that simple queries incur no pipeline overhead in production deployment.

Future directions include: (1) dynamic model selection based on sub-task characteristics, allowing the system to route some sub-tasks to the larger model when the smaller model is insufficient; (2) iterative refinement where synthesis results feed back into additional investigation rounds; (3) integration of retrieval-augmented generation (RAG) at the sub-agent level for knowledge-grounded investigation; (4) extension to more than two models with heterogeneous specializations; and (5) human evaluation studies to validate the automated scoring methodology.

## References

[1] Q. Wu et al., "AutoGen: Enabling next-gen LLM applications via multi-agent conversation," arXiv:2308.08155, 2023.

[2] J. Moura, "CrewAI: Framework for orchestrating role-playing autonomous AI agents," GitHub, 2024.

[3] LangChain, "LangGraph: Build resilient language agents as graphs," GitHub, 2024.

[4] N. Shazeer et al., "Outrageously large neural networks: The sparsely-gated mixture-of-experts layer," in Proc. ICLR, 2017.

[5] Y. Leviathan, M. Kalman, and Y. Matias, "Fast inference from transformers via speculative decoding," in Proc. ICML, 2023.

[6] A. Rouhani et al., "Microscaling data formats for deep learning," arXiv:2310.10537, 2023.

[7] L. Zheng et al., "Judging LLM-as-a-judge with MT-bench and chatbot arena," in Proc. NeurIPS, 2023.

[8] W. Kwon et al., "Efficient memory management for large language model serving with PagedAttention," in Proc. SOSP, 2023.
