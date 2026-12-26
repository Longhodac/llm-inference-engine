# GPU-Accelerated LLM Inference Engine

**Project 3 of 3 · Long HoDac**

**User problem** — Can I get a follow-up answer without waiting behind background tasks?

**Engineering focus** — GPU programming, serving and performance

**Status** — Planning. Nothing here is built yet.

Serve the lesson model so live questions are answered quickly while background lessons are still being prepared.

**The critical path.** The feed returns prepared cards immediately. A background worker generates likely next lessons. Only an uncached question needs live inference. If the GPU is offline, saved cards, source links and prepared quizzes still work.

**Stack** — Python, PyTorch, vLLM, Triton, CUDA, C++ and FastAPI.

## Build

1. Serve the model from Project 2 with a basic PyTorch generation loop. Record the model revision, adapter, GPU, precision, input length and output length.
2. Run the same workload through [vLLM](https://docs.vllm.ai/) as a serving reference. Distinguish built-in KV caching and continuous batching from code you implement yourself.
3. Write a scheduler that prioritizes live questions over speculative lesson generation. Cancel stale work when a user changes topics and reserve capacity so background jobs eventually finish.
4. Predict which cards to prepare from Project 1’s shortlist. Cache results by source version, model version, difficulty and prompt version. Isolate personalized responses by user.
5. Profile a bottleneck in the PyTorch path. Implement one focused Triton or CUDA kernel, such as RMSNorm, and compare outputs with the reference across shapes and precisions. Add a C++ extension only if useful.
6. Test quantization separately. Rerun Project 2’s quality checks to see whether memory savings affect lesson accuracy.

## Evaluate

Replay the same mix of interactive prompts and background lessons on the same GPU. Warm up each configuration, repeat trials and report cache hits separately from uncached requests.

| Metric | Why it matters |
| --- | --- |
| p95 time to first token | How long do slower interactive requests wait before output starts? |
| Output tokens per second | How much generation work can the GPU sustain? |
| Peak GPU memory | Which model and batch sizes fit? |
| Prefetch hit rate and discarded tokens | How often does preparing lessons help, and how much compute is wasted? |

**Demo milestone** — Start a batch of background lessons, then submit a live question. Compare the wait with and without priority scheduling. Report kernel speed separately from end-to-end latency.

## How it connects to the other projects

- [Project 1: Personalized Technology Recommendation System](https://github.com/Longhodac/tech-recommendation-system)
- [Project 2: Fine-Tuned LLM for Adaptive Learning](https://github.com/Longhodac/adaptive-learning-llm)

~~~text
Official docs, GitHub releases, arXiv, blogs and RSS
                      |
          Ingest, deduplicate and version
                      |
           PostgreSQL + source passages
                /                 \
        Project 1              Project 2
     Retrieve and rank       Train lesson model
             |                     |
             |                 Project 3
             |              Serve lesson model
             |                     |
             +---- FastAPI + cached cards
                         |
                 Next.js mobile app
                         |
              Saves, skips, quiz results
                         |
              Ranking and difficulty updates
~~~

**Needs** — The model, adapter and quality checks from Project 2. The ranked shortlist and topic changes from Project 1.

**Provides** — Generated lessons and streamed answers for the app.

**Starting on its own** — Serve the untuned base model and replay a scripted mix of live and background prompts. Swap in Project 2’s adapter later and rerun the benchmarks.

## API

| Endpoint | Responsibility |
| --- | --- |
| POST /lessons | Return a cached lesson or enqueue generation |
| POST /questions | Stream a source-grounded answer to a live question |

## Build order

- [ ] **Inference** — Benchmark live and background requests, implement scheduling and profile before writing GPU kernels.
- [ ] **Portfolio** — Record one end-to-end demo. Publish a reproducible benchmark, limitations and one experiment that failed for each project.

## Budget

Start locally with a single API and PostgreSQL. Use prepared cards while developing the UI. Run training and GPU benchmarks in short sessions on available hardware or an approved university GPU allocation. Hosted notebooks may have usage limits. Continuous GPU hosting is optional and may cost money.
