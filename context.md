# RecsYs Project — Context File
> Paste this at the start of any new chat to resume without re-explaining anything.

---

## Who I Am
- ML engineer building a portfolio project to target NVIDIA, Wayfair, Tesla-level roles
- M3 Pro, 18GB unified memory, MPS GPU, Mac
- Fast learner, comfortable with math, prefer to understand things from first principles
- I want to be able to defend every decision cold in an interview
- Docker is available, comfortable using it

---

## What We're Building
**A production-grade real-time video feed ranking system**, modeled after how TikTok/Netflix actually work.

Not a toy. Every architectural decision is made as if this is running at Netflix/TikTok scale (500M users, 100M items, millions of requests/sec, sub-50ms P99 latency). We build a working local version but document every "at Netflix scale this becomes X" decision explicitly.

### The Core Problem
Predict **watch-time** (not just clicks) for video content. Watch-time is a regression problem — harder and more honest than CTR. This is the signal YouTube switched to in 2016 and TikTok is built on.

### What Makes This Different From Every Other Rec System Portfolio Project

Two additions that give the project a spine — a central argument, not just components bolted together:

**1. Position Bias Correction in Re-Ranker Training**
Items shown at position 1 get watched more than position 10 regardless of quality. Training data is poisoned by this — labels are a function of position, not just item quality. We explicitly correct for this using position as a feature during training that gets dropped at inference. This is the same problem YouTube addressed in their 2019 production paper. Being able to say "I measured position bias in my training data and corrected for it" signals you've thought about real production problems, not just tutorials.

**2. Staleness vs NDCG Measurement**
We empirically measure how ranking quality (NDCG) degrades as the FFM model gets staler — 1 hour, 6 hours, 24 hours, 1 week without updates. This produces a concrete curve that justifies the entire online learning architecture non-arbitrarily. The interview answer becomes: "NDCG dropped X% after 6 hours of staleness on this dataset — that's the empirical justification for the Kafka updater, not just theoretical preference."

Together these turn "I built a rec system" into "I built a rec system with a measurable argument for every architectural choice."

---

## Architecture

### Two-Stage Pipeline
```
100M items
    │
    ▼
Stage 1: Retrieval (Two-Tower + FAISS)
    "Is this item plausibly relevant?"
    Output: top-500 candidates, <10ms
    │
    ▼
Stage 2: Re-Ranking (FFM, online incremental)
    "Of these 500, which 20 to show, and in what order?"
    Output: top-20 ranked by predicted watch-time, <5ms
    │
    ▼
20 items shown to user
```

### Full Component Map

| Component | Technology | Purpose |
|---|---|---|
| Two-Tower model | PyTorch (MPS) | User/item embedding learning |
| ANN search | FAISS (IVF-PQ) | Sub-10ms candidate retrieval |
| Re-ranker | FFM (hand-rolled) | Watch-time prediction with field-aware interactions |
| Online learning | Kafka + incremental SGD | FFM adapts to behavior within current session |
| Feature store | Redis | Sub-5ms user/item feature serving |
| Serving | FastAPI (async) | Candidate retrieval + re-ranking endpoint |
| Orchestration | Airflow | Weekly retrain DAG |
| Monitoring | Prometheus + Grafana | Latency, throughput, model quality metrics |
| Offline evaluation | Recall@K, NDCG | Retrieval and ranking quality |
| Counterfactual eval | IPS (Inverse Propensity Scoring) | Online policy quality without A/B tests |
| Position bias correction | Position-as-feature (dropped at inference) | Debias training data — items at position 1 get watched more regardless of quality |
| Staleness experiment | NDCG vs model age curve | Empirical justification for online learning architecture |

---

## Dataset
**Amazon Reviews — Movies and TV** (proxy for video platform)
- Watch-time proxied from: review rating × log(review length)
- Why: real interaction data, messy, cold start is a genuine problem, defensible domain story
- Minimum 5 interactions per user, 5 interactions per item (standard filtering)
- Temporal train/val/test split — no leakage

---

## Tech Stack
```
Python 3.11
PyTorch 2.3 (MPS backend)
FAISS (CPU build — MPS not supported by FAISS)
Redis (Docker)
Kafka + Zookeeper (Docker)
Airflow (Docker)
Prometheus + Grafana (Docker)
FastAPI + Uvicorn
```

---

## Project Directory Structure
```
recsys/
├── data/
│   ├── raw/              ← downloaded Amazon JSON, untouched
│   ├── processed/        ← cleaned interactions, train/val/test splits
│   ├── embeddings/       ← saved numpy arrays post-training
│   └── logs/             ← interaction logs for IPS evaluation
│
├── src/
│   ├── retrieval/        ← two-tower model, training loop, embedding generation
│   ├── reranker/         ← FFM model definition, online SGD updater
│   ├── serving/          ← FastAPI app, FAISS loader, Redis client
│   ├── pipeline/         ← Airflow DAG, preprocessing scripts
│   ├── evaluation/       ← Recall@K, NDCG, IPS estimator
│   └── monitoring/       ← Prometheus metrics definitions
│
├── infra/
│   ├── kafka/            ← docker-compose for Kafka + Zookeeper
│   ├── redis/            ← redis.conf
│   ├── airflow/          ← airflow config
│   ├── prometheus/       ← prometheus.yml
│   └── grafana/          ← dashboard JSON
│
├── scripts/              ← CLI scripts: download data, build index, push embeddings
├── notebooks/            ← EDA, debugging
├── tests/                ← unit tests per module
├── config.yaml           ← all hyperparams and paths, single source of truth
├── requirements.txt
├── .env                  ← connection strings, never committed
├── .gitignore
└── README.md
```

---

## Build Order
We build one file at a time, one decision at a time.

- [x] Project structure defined
- [ ] `config.yaml`
- [ ] `requirements.txt`
- [ ] `.gitignore` + `.env`
- [ ] `scripts/download_data.py`
- [ ] `src/pipeline/preprocess.py`
- [ ] `src/retrieval/dataset.py`
- [ ] `src/retrieval/model.py`
- [ ] `src/retrieval/train.py`
- [ ] `src/retrieval/generate_embeddings.py`
- [ ] `src/reranker/ffm.py`
- [ ] `src/reranker/online_updater.py`
- [ ] `infra/redis/` setup
- [ ] `infra/kafka/` docker-compose
- [ ] `src/serving/redis_client.py`
- [ ] `src/serving/faiss_index.py`
- [ ] `src/serving/app.py`
- [ ] `src/evaluation/metrics.py`
- [ ] `src/evaluation/ips.py`
- [ ] `src/evaluation/staleness_experiment.py`  ← NDCG vs model age curve
- [ ] `src/evaluation/position_bias.py`         ← measure + correct position bias
- [ ] `src/monitoring/metrics.py`
- [ ] `infra/prometheus/` + `infra/grafana/`
- [ ] `src/pipeline/dag.py`
- [ ] `README.md`

---

## Design Philosophy
**Build order**: one file at a time, explain every decision before writing code.

**Every decision has a reason.** Not "we used Redis because it's fast" but "we used Redis over Memcached because we need native sorted sets for candidate caching and per-key TTL for embedding expiry."

**Two layers of documentation:**
1. What we build locally (working, testable)
2. What this becomes at Netflix/TikTok scale (documented in the MD as we go)

**The scaling gap we explicitly acknowledge:**
What differs between our build and Netflix is operational complexity (1000-machine fleets, network partitions, multi-region deployments) — not ML concepts, not system design principles. Those are identical.

---

## Scaling Reference (At Netflix/TikTok Scale)

| Component | Our Build | Netflix/TikTok Version |
|---|---|---|
| FAISS | Single IVF index, ~500K items | Sharded across 50+ machines, scatter-gather |
| Redis | Single Docker node | Redis Cluster, 100+ shards, read replicas |
| FFM updater | Single Kafka consumer | Partitioned by user_id, 1 consumer per shard |
| FastAPI | Single process | Stateless fleet, Kubernetes HPA, load balanced |
| Airflow DAG | Local single-machine | Distributed PyTorch on Kubernetes / Kubeflow |
| Monitoring | Prometheus + Grafana | Prometheus federation + PagerDuty alerting |
| Feature store | Redis only | Tiered: Redis (hot) + Cassandra (warm) + S3 (cold) |
| Model serving | In-process | Triton Inference Server on GPU fleet |

---

## Key Interview Angles

**Why watch-time over CTR?**
Clicks are easy to bait. Watch-time measures genuine engagement. This is the shift YouTube made in 2016 (documented in their RecSys paper) and the core signal TikTok optimizes. It also makes the problem a regression, not binary classification — more interesting mathematically.

**Why two-stage?**
Can't run a heavy model over 100M items in real time. Retrieval is fast but coarse (dot products via ANN), re-ranking is slow but precise (field-aware interactions). The funnel compresses 100M → 500 → 20, each stage affording more compute per item.

**Why FFM over a neural re-ranker?**
At 500 candidates, the re-ranking budget is ~5ms. FFM inference is microseconds — it's dot products and additions. A neural re-ranker is 10-100x slower per sample. More importantly, FFM has a clean per-sample SGD update rule — online learning with neural nets suffers from catastrophic forgetting.

**Why Kafka over Redis Pub/Sub for events?**
Durability and replay. Redis Pub/Sub is fire-and-forget — if the consumer is down, events are lost. Kafka persists events to disk, allows replay for offline IPS evaluation, and lets multiple consumers (FFM updater + evaluation pipeline) read the same topic independently.

**Why IPS instead of A/B testing?**
A/B testing requires splitting traffic, which means some users get a worse experience during the test. IPS evaluates a new policy offline using logged data from the current policy, reweighting by propensity scores. Same technique used at Netflix and Spotify in production.

**Why position bias correction?**
Training data for the re-ranker is collected from a live system where position 1 always gets more watch-time than position 10 regardless of item quality. Without correction, the model learns to predict position effects, not item quality. We include position as a feature during training so the model can separate the two signals, then drop it at inference so rankings aren't self-reinforcing. Reference: YouTube's 2019 paper "Recommending What Video to Watch Next."

**Why does the staleness curve matter?**
Online learning adds real infrastructure complexity — Kafka, incremental SGD, checkpoint management. That complexity needs a justification beyond "it's what TikTok does." We measure NDCG at different model ages and show the degradation empirically. The curve is the justification. Without it, the Kafka consumer is over-engineering. With it, it's a measured engineering tradeoff.

---

## Current Status
> Update this section at the end of each session.

**Last session:** Defined project scope, architecture, directory structure. Decided on feed ranking (watch-time prediction) over ad CTR. Agreed to build production-grade with explicit Netflix/TikTok scaling documentation. Added two differentiators: position bias correction in re-ranker training, and empirical staleness vs NDCG measurement to justify online learning architecture.

**Next step:** Write `config.yaml` — every hyperparameter as a conscious decision.

---

## Decisions Log
> Every non-obvious decision goes here with its reason. This becomes interview ammunition.

| Decision | Chose | Over | Reason |
|---|---|---|---|
| Prediction target | Watch-time (regression) | CTR (classification) | Clicks are gameable; watch-time measures genuine engagement; more interesting math |
| Dataset | Amazon Reviews Movies/TV | MovieLens | Real-world messiness, cold start is a genuine problem, more defensible |
| Re-ranker | FFM (hand-rolled) | Neural MLP | Microsecond inference, clean online SGD update rule, field structure maps naturally to rec system features |
| Event stream | Kafka | Redis Pub/Sub | Durability, replay for IPS evaluation, multiple independent consumers |
| Offline eval | IPS | A/B testing | No traffic splitting, no degraded user experience, same technique as Netflix/Spotify |
| ANN index | FAISS IVF-PQ | HNSW | Lower memory footprint at scale (PQ compression), better suited for disk-based serving at 100M+ items |
| Position bias | Correct via position-as-feature, drop at inference | Ignore it | Training data is poisoned by position effects; ignoring it means the model learns position, not quality — same fix as YouTube 2019 |
| Online learning justification | Empirical staleness curve (NDCG vs model age) | Theoretical argument only | Complexity needs measurement to be defensible; the curve makes the Kafka consumer a reasoned tradeoff, not over-engineering |