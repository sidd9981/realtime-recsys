# Production Recommendation System — Complete Mastery Guide

> Everything you need to build and defend this project at NVIDIA/Wayfair/Tesla level. Nothing omitted.

---

## Table of Contents

1. [System Architecture Overview](#1-system-architecture-overview)
2. [Two-Tower Retrieval Model](#2-two-tower-retrieval-model)
3. [FAISS Approximate Nearest Neighbor Search](#3-faiss-approximate-nearest-neighbor-search)
4. [Factorization Machines (FM)](#4-factorization-machines-fm)
5. [Field-Aware Factorization Machines (FFM)](#5-field-aware-factorization-machines-ffm)
6. [Online FFM — Incremental Updates from Kafka](#6-online-ffm--incremental-updates-from-kafka)
7. [Redis Feature Store](#7-redis-feature-store)
8. [Kafka Event Streaming](#8-kafka-event-streaming)
9. [FastAPI Serving Layer](#9-fastapi-serving-layer)
10. [Airflow Retraining DAG](#10-airflow-retraining-dag)
11. [Inverse Propensity Scoring (IPS)](#11-inverse-propensity-scoring-ips)
12. [Offline Evaluation — Recall@K and NDCG](#12-offline-evaluation--recallk-and-ndcg)
13. [Monitoring — Prometheus and Grafana](#13-monitoring--prometheus-and-grafana)
14. [End-to-End Request Flow](#14-end-to-end-request-flow)
15. [Interview Cheat Sheet](#15-interview-cheat-sheet)

---

## 1. System Architecture Overview

### The Two-Stage Paradigm

Every major rec system at scale (TikTok, YouTube, Netflix, Spotify) uses a two-stage architecture for one core reason: **you can't run a heavy model over millions of items in real time.**

```
Millions of items
      │
      ▼
┌─────────────────────┐
│  Stage 1: Retrieval │  ← Two-Tower model + FAISS
│  ~100ms, top-K=500  │    "Is this item plausibly relevant?"
└─────────────────────┘
      │
      ▼ 500 candidates
┌─────────────────────┐
│  Stage 2: Re-Ranking│  ← FFM (online, incremental)
│  ~10ms, top-K=20    │    "Of these 500, which 20 to show?"
└─────────────────────┘
      │
      ▼ 20 items shown to user
```

**Why this split?**
- Retrieval is fast but coarse — it uses embedding dot products which are O(1) per item with FAISS
- Re-ranking is slower but precise — it can use rich cross-feature interactions that retrieval can't afford
- The funnel compresses millions → hundreds → tens, so each stage can afford more compute per item

### Full System Components

```
┌─────────────────────────────────────────────────────────────┐
│                        OFFLINE                              │
│                                                             │
│  Airflow DAG (weekly)                                       │
│  ├── Train Two-Tower model (PyTorch, MovieLens/CelebA)      │
│  ├── Generate item embeddings (inference pass)              │
│  ├── Build FAISS index (IVF-PQ)                             │
│  └── Push user/item embeddings → Redis                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                        ONLINE                               │
│                                                             │
│  User Request → FastAPI                                     │
│  ├── Fetch user embedding from Redis (<5ms)                 │
│  ├── FAISS ANN search → top-500 candidates                  │
│  ├── Fetch item features from Redis for candidates          │
│  ├── FFM re-rank → top-20                                   │
│  └── Return ranked list                                     │
│                                                             │
│  User Interaction → Kafka topic (clicks, skips, watches)    │
│  └── Kafka Consumer → FFM online SGD update (incremental)   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      MONITORING                             │
│  Prometheus scrapes FastAPI metrics                         │
│  Grafana dashboards: latency p50/p95/p99, retrieval recall  │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Two-Tower Retrieval Model

### Architecture

Two separate neural networks — one for users, one for items — that map their respective inputs into the **same embedding space**. Similarity in that space = predicted relevance.

```
User features                    Item features
(user_id, history,               (item_id, category,
 demographics, ...)               content features, ...)
       │                                │
       ▼                                ▼
┌─────────────┐                 ┌─────────────┐
│  User Tower │                 │  Item Tower │
│  MLP layers │                 │  MLP layers │
└─────────────┘                 └─────────────┘
       │                                │
       ▼                                ▼
  user_emb ∈ ℝᵈ               item_emb ∈ ℝᵈ
       │                                │
       └────────────┬───────────────────┘
                    ▼
             dot_product(user_emb, item_emb)
                    ▼
              relevance score
```

### Training Objective — In-Batch Negatives (Sampled Softmax)

You don't have explicit negatives. You treat every other item in the batch as a negative for each user. For a batch of B (user, item) pairs:

For user $u$ and its positive item $i^+$:

$$\mathcal{L}_u = -\log \frac{\exp(\mathbf{u} \cdot \mathbf{i}^+ / \tau)}{\sum_{j=1}^{B} \exp(\mathbf{u} \cdot \mathbf{i}_j / \tau)}$$

Where $\tau$ is a temperature hyperparameter. Summed over all users in the batch:

$$\mathcal{L} = -\frac{1}{B} \sum_{u} \log \frac{\exp(\mathbf{u} \cdot \mathbf{i}_u^+ / \tau)}{\sum_{j=1}^{B} \exp(\mathbf{u} \cdot \mathbf{i}_j / \tau)}$$

This is just cross-entropy loss where the "class" is "which item in the batch belongs to this user."

### Why In-Batch Negatives?

- No need to explicitly mine hard negatives (though you can add them)
- Scales naturally — larger batches = more negatives = harder problem = better embeddings
- GPU-efficient: the full B×B similarity matrix is one matrix multiply

### PyTorch Implementation Skeleton

```python
class TwoTowerModel(nn.Module):
    def __init__(self, user_dim, item_dim, embed_dim=128, hidden=256):
        super().__init__()
        self.user_tower = nn.Sequential(
            nn.Linear(user_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, embed_dim),
            nn.LayerNorm(embed_dim)  # normalize before dot product
        )
        self.item_tower = nn.Sequential(
            nn.Linear(item_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def forward(self, user_feats, item_feats):
        u = self.user_tower(user_feats)   # (B, embed_dim)
        v = self.item_tower(item_feats)   # (B, embed_dim)
        # In-batch similarity matrix
        logits = (u @ v.T) / self.temperature  # (B, B)
        labels = torch.arange(len(u)).to(u.device)
        loss = F.cross_entropy(logits, labels)
        return loss, u, v
```

### What Gets Stored After Training

- **Item embeddings**: Run inference on every item in the catalog → store in FAISS index + Redis
- **User embeddings**: Either pre-compute for known users and store in Redis, or compute on-the-fly at serve time for new users
- The user tower weights are kept live for new users; item embeddings are static until the weekly retrain

### Interview Questions You'll Get

**Q: Why separate towers instead of a single model with concatenated features?**
A: Serving efficiency. At inference, item embeddings are pre-computed offline. You only run the user tower in real time, then do a single ANN search. A joint model requires running the full network for every (user, item) pair — infeasible at millions of items.

**Q: What's the danger of in-batch negatives?**
A: Popularity bias. Frequently occurring items appear as negatives more often and get pushed away from all users in embedding space, even if they're genuinely relevant. Mitigation: logQ correction — subtract log of item sampling frequency from the logit.

**Q: How do you handle new items (cold start)?**
A: Content-based features only — the item tower still works without a learned item_id embedding. For new users: use demographic/contextual features in the user tower.

---

## 3. FAISS Approximate Nearest Neighbor Search

### Why ANN Instead of Exact Search?

Exact nearest neighbor in ℝ¹²⁸ over 1M items requires 1M dot products. At serving time this is ~50-100ms. FAISS reduces this to <10ms by trading a small amount of recall for speed.

### Index Types You Need to Know

#### Flat Index (IVFFlat baseline)
Exact search. Use only for small datasets or as a ground truth baseline to measure recall of your approximate index.

#### IVF (Inverted File Index)
The main workhorse for medium-scale (1M-100M items).

**How it works:**
1. Cluster all item embeddings into `nlist` Voronoi cells using k-means
2. Each item is assigned to its nearest centroid
3. At query time: find the `nprobe` nearest centroids to the query vector, then search only within those cells

```
nlist = number of clusters (typically sqrt(N) for N items)
nprobe = how many clusters to search at query time
         higher nprobe → higher recall, higher latency
```

**Recall vs latency tradeoff:**
- nprobe=1: fastest, lowest recall
- nprobe=nlist: equivalent to exact search, slowest

#### HNSW (Hierarchical Navigable Small World)
Graph-based index. Generally higher recall at same latency vs IVF, but higher memory usage and slower index build time. Good choice if you can afford the RAM.

#### IVF-PQ (Product Quantization)
Compresses the stored vectors. Each vector is split into M sub-vectors, each quantized to one of 256 centroids. Reduces memory by ~8-32x at the cost of some recall. Use when your item catalog is large and RAM is constrained.

### Building the Index

```python
import faiss
import numpy as np

# item_embeddings: np.array of shape (N_items, embed_dim), dtype float32
N, d = item_embeddings.shape
nlist = int(np.sqrt(N))  # rule of thumb

# IVF with flat storage (no quantization)
quantizer = faiss.IndexFlatIP(d)  # IP = inner product (dot product)
index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)

# Train: learns the Voronoi centroids
index.train(item_embeddings)

# Add items (item i is at index i)
index.add(item_embeddings)

# Save to disk
faiss.write_index(index, "item_index.faiss")
```

### Querying

```python
index = faiss.read_index("item_index.faiss")
index.nprobe = 32  # tune this for your recall/latency target

user_embedding = np.array([...], dtype=np.float32).reshape(1, -1)
k = 500  # retrieve top-500 candidates

distances, indices = index.search(user_embedding, k)
# indices: shape (1, 500) — item IDs of top candidates
# distances: shape (1, 500) — dot product scores
```

### Zero-Downtime Index Swap (Important for Airflow DAG)

When the weekly retrain produces a new index, you can't just swap the file while serving is live. Pattern:

1. Build new index at `item_index_v2.faiss`
2. Load it into a second FAISS object in memory
3. Atomic swap: update a pointer/reference in your serving code
4. Old index gets garbage collected

In practice with FastAPI you use a module-level variable and reassign it. Python's GIL makes this safe for a single assignment.

### Interview Questions

**Q: Why use inner product instead of L2 distance?**
A: With L2-normalized embeddings, inner product = cosine similarity. Cosine similarity is direction-only (magnitude-invariant), which is what you want — you care about the angle between user and item in embedding space, not the magnitude. Make sure your towers output L2-normalized embeddings (LayerNorm at the end helps, or explicit normalization).

**Q: How do you measure recall of your FAISS index?**
A: Compute exact nearest neighbors on a test set using `IndexFlatIP`, then check what fraction of the true top-K appear in your approximate top-K. This is your index recall, separate from ranking quality.

**Q: What nprobe do you use?**
A: Start at nprobe=32 for nlist=1000, benchmark recall vs latency, tune until you hit your recall target (typically >95%) within your latency budget.

---

## 4. Factorization Machines (FM)

### Motivation

You have sparse, high-cardinality categorical features: `user_id`, `item_id`, `genre`, `device`, `hour_of_day`. One-hot encoding these and feeding to a linear model is fine but **captures no interactions**. A user who likes action movies on mobile in the evening is a specific pattern — a linear model can't see it.

Explicitly modeling all pairwise interactions requires $O(n^2)$ parameters where $n$ is the number of features. Infeasible for high-dimensional sparse inputs.

FM solves this by **factorizing the interaction weight matrix**.

### Model

$$\hat{y} = w_0 + \sum_{i=1}^{n} w_i x_i + \sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j$$

- $w_0$: global bias
- $w_i$: linear weight for feature $i$
- $\mathbf{v}_i \in \mathbb{R}^k$: latent embedding for feature $i$
- $\langle \mathbf{v}_i, \mathbf{v}_j \rangle = \sum_{f=1}^{k} v_{i,f} v_{j,f}$: interaction between features $i$ and $j$

**Parameters**: $1 + n + nk$ instead of $1 + n + n^2$ for explicit pairwise weights.

### The Computational Trick — O(kn) Interaction Sum

Naively computing all pairwise interactions is $O(n^2 k)$. There's an algebraic identity that reduces it to $O(kn)$:

$$\sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2} \sum_{f=1}^{k} \left[ \left( \sum_{i=1}^{n} v_{if} x_i \right)^2 - \sum_{i=1}^{n} v_{if}^2 x_i^2 \right]$$

**Derivation sketch:**

$$\left( \sum_i v_{if} x_i \right)^2 = \sum_i v_{if}^2 x_i^2 + 2\sum_{i<j} v_{if} v_{jf} x_i x_j$$

Rearranging:

$$\sum_{i<j} v_{if} v_{jf} x_i x_j = \frac{1}{2} \left[ \left(\sum_i v_{if} x_i\right)^2 - \sum_i v_{if}^2 x_i^2 \right]$$

Sum over all $k$ factors and you get the result. This is the key reason FMs are practical — linear complexity in the number of features.

### Why FMs Work on Sparse Data

For user $u$ and item $i$ that have never co-occurred, the interaction $\langle \mathbf{v}_u, \mathbf{v}_i \rangle$ is still meaningful because the embeddings are learned from all co-occurrences involving $u$ and $i$ separately. Generalization is built in.

---

## 5. Field-Aware Factorization Machines (FFM)

### The Core Idea

In FM, feature $i$ has a single embedding $\mathbf{v}_i$ used for all interactions. But consider:

- `user_id` interacting with `genre`: the user's preference is a taste vector
- `user_id` interacting with `time_of_day`: the user's behavior is a temporal pattern vector

These are fundamentally different aspects of the user. FM conflates them. FFM separates them.

### Definition

A **field** is a group of features that are semantically related. Example fields:

```
Field 0: user     → {user_id, user_age_bucket, user_country}
Field 1: item     → {item_id, item_category, item_price_bucket}
Field 2: context  → {hour_of_day, day_of_week, device_type, position_in_feed}
```

In FFM, each feature $i$ has one embedding **per field**: $\mathbf{v}_{i,f} \in \mathbb{R}^k$ for each field $f$.

### Model

$$\hat{y} = w_0 + \sum_{i=1}^{n} w_i x_i + \sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_{i, f_j}, \mathbf{v}_{j, f_i} \rangle x_i x_j$$

Where:
- $f_j$ = the field that feature $j$ belongs to
- $f_i$ = the field that feature $i$ belongs to
- Feature $i$ uses its embedding **for field $f_j$** when interacting with feature $j$
- Feature $j$ uses its embedding **for field $f_i$** when interacting with feature $i$

### Concrete Example

Features: `[user_id=u42, item_id=i99, genre=action, hour=evening]`
Fields:   `[user,        item,        item,         context      ]`

Interactions:
- `(user_id, item_id)`: $\langle \mathbf{v}_{u42, \text{item}},\ \mathbf{v}_{i99, \text{user}} \rangle$
- `(user_id, genre)`:   $\langle \mathbf{v}_{u42, \text{item}},\ \mathbf{v}_{\text{action}, \text{user}} \rangle$
- `(user_id, hour)`:    $\langle \mathbf{v}_{u42, \text{context}},\ \mathbf{v}_{\text{evening}, \text{user}} \rangle$
- `(item_id, genre)`:   $\langle \mathbf{v}_{i99, \text{item}},\ \mathbf{v}_{\text{action}, \text{item}} \rangle$  ← same field interaction
- `(item_id, hour)`:    $\langle \mathbf{v}_{i99, \text{context}},\ \mathbf{v}_{\text{evening}, \text{item}} \rangle$
- `(genre, hour)`:      $\langle \mathbf{v}_{\text{action}, \text{context}},\ \mathbf{v}_{\text{evening}, \text{item}} \rangle$

Each interaction uses a different pair of embeddings, even for the same feature.

### Parameter Count

- FM: $nk$ parameters for interaction embeddings
- FFM: $nFk$ parameters where $F$ = number of fields

With $n=10000$ features, $F=10$ fields, $k=4$: FM has 40K params, FFM has 400K params. FFM uses smaller $k$ (typically 4-8) to compensate.

### Why FFM for Re-Ranking Specifically

1. **Latency**: FFM inference is microseconds (just dot products and additions). A neural re-ranker requires a forward pass through an MLP which is 10-100x slower per sample. At 500 candidates this matters.
2. **Field structure is natural for rec systems**: user features, item features, and context features are exactly three fields — a natural fit.
3. **Empirical performance**: Won or placed top-3 in Criteo and Avazu CTR prediction competitions (2016) against neural alternatives.
4. **Online updates**: The update rule is simple SGD on embeddings. You can update incrementally on a single sample without recomputing anything globally.

### FFM vs Neural Re-Ranker Tradeoffs

| | FFM | Neural Re-Ranker |
|---|---|---|
| Latency per sample | ~1µs | ~100µs-1ms |
| Expressivity | Pairwise interactions only | Arbitrary interactions |
| Online learning | Natural (SGD on embeddings) | Difficult (catastrophic forgetting) |
| Interpretability | Moderate | Low |
| Cold start | Handles via field structure | Depends on architecture |

---

## 6. Online FFM — Incremental Updates from Kafka

This is the actual differentiator of your project. Most people skip this or fake it.

### Why Online Learning Here?

The re-ranker operates on user behavior signals (clicks, watches, skips). These are non-stationary:
- A user who just watched three action movies is in a different state than their long-term average
- Time-of-day effects shift preferences within a session
- Trending items create temporary preference spikes

A nightly-retrained model can't adapt to these. Online SGD on the FFM embeddings adapts within the current session.

### Loss Function

Binary cross-entropy (log loss) for CTR prediction:

$$\mathcal{L}(y, \hat{y}) = -y \log \hat{y} - (1-y) \log(1 - \hat{y})$$

Where $y \in \{0, 1\}$ (click=1, skip=0) and $\hat{y} = \sigma(\text{FFM output}) \in (0,1)$.

### Gradient Derivation

Let $s = \hat{y}(\mathbf{x})$ = the raw FFM score (before sigmoid), $p = \sigma(s)$.

The gradient of log loss w.r.t. $s$:

$$\frac{\partial \mathcal{L}}{\partial s} = p - y$$

(This is the beautiful property of log loss + sigmoid: gradient is just prediction error.)

**Gradient w.r.t. linear weights $w_i$:**

$$\frac{\partial \mathcal{L}}{\partial w_i} = (p - y) \cdot x_i$$

**Gradient w.r.t. embedding $\mathbf{v}_{i, f_j}$** (for each interacting pair $(i,j)$ where $j$'s field is $f_j$):

$$\frac{\partial \mathcal{L}}{\partial \mathbf{v}_{i, f_j}} = (p - y) \cdot \mathbf{v}_{j, f_i} \cdot x_i x_j$$

**SGD update rule** (for each parameter $\theta$):

$$\theta \leftarrow \theta - \eta \cdot \frac{\partial \mathcal{L}}{\partial \theta}$$

With L2 regularization added:

$$\theta \leftarrow \theta - \eta \left( \frac{\partial \mathcal{L}}{\partial \theta} + \lambda \theta \right)$$

### Practical Consideration: Sparsity

In rec systems, most features are one-hot encoded, so $x_i = 0$ for most $i$. This means:
- Most gradients are zero (since they're multiplied by $x_i x_j$)
- You only update embeddings for features present in the current sample
- This makes online updates very cheap — typically only a handful of features are non-zero

### Kafka Consumer Architecture

```python
from kafka import KafkaConsumer
import json
import numpy as np

class OnlineFFMUpdater:
    def __init__(self, ffm_model, learning_rate=0.001, reg_lambda=1e-5):
        self.model = ffm_model
        self.lr = learning_rate
        self.reg = reg_lambda
        self.consumer = KafkaConsumer(
            'user-interactions',
            bootstrap_servers=['localhost:9092'],
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            group_id='ffm-updater',
            auto_offset_reset='latest',
            enable_auto_commit=True
        )

    def process_event(self, event):
        # event = {user_id, item_id, label (1=click, 0=skip),
        #          genre, hour, device, position}
        features = self.model.extract_features(event)
        
        # Forward pass
        score = self.model.forward(features)
        pred = sigmoid(score)
        label = event['label']
        
        # Gradient of log loss
        error = pred - label
        
        # Update only non-zero features
        self.model.sgd_update(features, error, self.lr, self.reg)

    def run(self):
        for message in self.consumer:
            self.process_event(message.value)
```

### Handling Duplicate Events (At-Least-Once Delivery)

Kafka guarantees **at-least-once** delivery, not exactly-once. An event may be delivered twice (e.g., consumer crashes after processing but before committing offset).

Mitigations:
1. **Idempotency key**: Each event has a UUID. Keep a short-lived set (Redis `SET` with TTL) of recently processed event IDs. Skip if already seen.
2. **Bounded impact**: For online SGD, a single duplicate causes a minor double-update. With small learning rate, the effect is negligible. For a production system, idempotency key is the right answer.

### Thread Safety

Your FastAPI server reads FFM parameters during ranking, while the Kafka consumer writes them during updates. In Python, this is safe for numpy array element updates due to the GIL, but for correctness you should use a lock:

```python
import threading

class OnlineFFMModel:
    def __init__(self):
        self.lock = threading.RLock()
        # ... initialize embeddings ...

    def predict(self, features):
        with self.lock:
            return self._forward(features)

    def update(self, features, error, lr, reg):
        with self.lock:
            self._sgd_step(features, error, lr, reg)
```

### Periodic Checkpoint to Redis

The online-updated FFM parameters should be periodically snapshotted to Redis so that if the process restarts, you don't lose the online adaptations:

```python
import pickle
import redis

def checkpoint_model(model, redis_client, key="ffm:checkpoint"):
    params = model.get_params()  # dict of numpy arrays
    redis_client.set(key, pickle.dumps(params))
    redis_client.expire(key, 86400)  # 24hr TTL
```

---

## 7. Redis Feature Store

### Why Redis?

- In-memory key-value store → sub-millisecond reads
- Native support for hashes, sorted sets, strings
- Horizontal scaling via Redis Cluster
- TTL support for automatic stale embedding expiry

### What Gets Stored

| Key Pattern | Value | Purpose |
|---|---|---|
| `user:emb:{user_id}` | float32 array (128d), serialized | User embedding for FAISS query |
| `item:emb:{item_id}` | float32 array (128d), serialized | Item embedding (also in FAISS) |
| `item:feat:{item_id}` | Hash of categorical features | FFM input construction |
| `user:feat:{user_id}` | Hash of user features | FFM input construction |
| `ffm:checkpoint` | Pickled FFM params | Online model persistence |

### Data Structures

**Embeddings** — store as raw bytes (most efficient):

```python
import redis
import numpy as np

r = redis.Redis(host='localhost', port=6379, db=0)

# Write
embedding = np.random.randn(128).astype(np.float32)
r.set(f"user:emb:{user_id}", embedding.tobytes())
r.expire(f"user:emb:{user_id}", 604800)  # 1 week TTL

# Read
raw = r.get(f"user:emb:{user_id}")
embedding = np.frombuffer(raw, dtype=np.float32)
```

**Item features** — store as Redis Hash:

```python
# Write
r.hset(f"item:feat:{item_id}", mapping={
    "category": "action",
    "price_bucket": "3",
    "avg_rating": "4.2",
    "release_year": "2023"
})

# Read
feat = r.hgetall(f"item:feat:{item_id}")
```

### Batched Reads for Efficiency

For the re-ranking stage you need features for 500 candidates. Don't do 500 sequential reads — use a pipeline:

```python
def batch_get_features(redis_client, item_ids):
    pipe = redis_client.pipeline()
    for item_id in item_ids:
        pipe.hgetall(f"item:feat:{item_id}")
    results = pipe.execute()
    return {item_id: feat for item_id, feat in zip(item_ids, results)}
```

This batches all 500 reads into one TCP round trip. ~5ms for 500 items instead of 500 × 0.5ms = 250ms.

### TTL Strategy

- User embeddings: 1 week TTL (refreshed by weekly retrain)
- Item embeddings: 1 week TTL
- Item features: no TTL (or very long) — metadata doesn't go stale
- FFM checkpoint: 24hr TTL (refreshed by Kafka consumer every N events)

### Staleness and Consistency

The weekly Airflow DAG retrains the two-tower model and generates new embeddings. The update sequence matters:

1. Write all new embeddings to Redis (with new TTL)
2. Build and swap FAISS index
3. Don't swap FAISS until Redis write is complete

If you swap FAISS first, you'll query new item indices but fetch old embeddings from Redis for the FFM stage — inconsistent. Always update the feature store before the index.

---

## 8. Kafka Event Streaming

### Why Kafka and Not a Simple Queue?

- **Durability**: Events are persisted to disk, replayed if consumer crashes
- **Replay**: You can reprocess historical events for offline evaluation (IPS)
- **Multiple consumers**: Your online FFM updater and your offline evaluation pipeline can both read the same topic independently
- **Backpressure handling**: If the FFM updater falls behind, events queue up without loss

### Core Concepts

**Topic**: Named stream of events. You'll have:
- `user-interactions`: clicks, skips, watch-time events
- `recommendation-served`: what was shown to each user at each timestamp (needed for IPS)

**Partition**: Topic is split into partitions for parallelism. Events with the same key (e.g., user_id) go to the same partition, preserving per-user ordering.

**Consumer Group**: A group of consumers that collectively read all partitions of a topic. Each partition is assigned to exactly one consumer in the group. Your FFM updater is a single-process consumer group.

**Offset**: Position in a partition. Committing an offset means "I've processed up to here." After a crash, the consumer resumes from the last committed offset.

### Event Schema

```json
{
  "event_id": "uuid-v4",
  "user_id": "u42",
  "item_id": "i99",
  "event_type": "click",
  "label": 1,
  "timestamp": 1700000000,
  "context": {
    "hour": 20,
    "day_of_week": 3,
    "device": "mobile",
    "position_in_feed": 2
  },
  "recommendation_id": "rec-uuid"
}
```

The `recommendation_id` links this event back to the `recommendation-served` event — critical for IPS (you need to know what the logging policy served to compute propensity).

### Producer (FastAPI, when serving a recommendation)

```python
from kafka import KafkaProducer
import json

producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    key_serializer=lambda k: k.encode('utf-8')
)

def log_recommendation(user_id, ranked_items, scores):
    event = {
        "event_type": "recommendation_served",
        "user_id": user_id,
        "items": ranked_items,
        "scores": scores,
        "timestamp": time.time()
    }
    producer.send(
        topic='recommendation-served',
        key=user_id,
        value=event
    )
```

### At-Least-Once vs Exactly-Once

- Kafka default is **at-least-once**: consumer commits offsets after processing. If it crashes mid-batch before committing, events are redelivered.
- **Exactly-once** requires Kafka transactions (complex) and idempotent producers.
- For online FFM updates: at-least-once is fine with the duplicate detection trick (event_id in Redis SET).

---

## 9. FastAPI Serving Layer

### Endpoint Design

```
GET /recommend?user_id={id}&n={n}
POST /interact  {event payload}
GET /health
GET /metrics    (Prometheus scrape endpoint)
```

### Full Request Handler

```python
from fastapi import FastAPI
import asyncio
import time

app = FastAPI()

@app.get("/recommend")
async def recommend(user_id: str, n: int = 20):
    start = time.perf_counter()

    # 1. Fetch user embedding from Redis
    user_emb = await redis.get_embedding(f"user:emb:{user_id}")
    if user_emb is None:
        # New user: run user tower with default features
        user_emb = await user_tower.infer_default(user_id)

    # 2. FAISS ANN search — top-500 candidates
    t1 = time.perf_counter()
    candidate_ids, retrieval_scores = faiss_index.search(user_emb, k=500)
    retrieval_latency = time.perf_counter() - t1

    # 3. Fetch item features for all candidates (pipelined Redis)
    item_features = await redis.batch_get_features(candidate_ids)

    # 4. FFM re-rank
    t2 = time.perf_counter()
    with ffm_model.lock:
        rerank_scores = ffm_model.batch_predict(user_id, candidate_ids, item_features)
    rerank_latency = time.perf_counter() - t2

    # 5. Sort by FFM score, return top-n
    ranked = sorted(zip(candidate_ids, rerank_scores), key=lambda x: -x[1])[:n]

    total_latency = time.perf_counter() - start

    # 6. Record metrics
    prometheus_metrics.retrieval_latency.observe(retrieval_latency)
    prometheus_metrics.rerank_latency.observe(rerank_latency)
    prometheus_metrics.total_latency.observe(total_latency)

    # 7. Log to Kafka (for IPS evaluation)
    await kafka_producer.send_recommendation(user_id, ranked)

    return {"user_id": user_id, "recommendations": ranked}
```

### Why Async?

- Redis reads and Kafka writes are I/O-bound — async lets you handle other requests while waiting
- FAISS search and FFM computation are CPU-bound — these are sync but fast
- The overall effect: you can serve multiple concurrent users without blocking

### Latency Budget

| Component | Target |
|---|---|
| Redis user embedding fetch | <2ms |
| FAISS ANN search (nprobe=32, 1M items) | <10ms |
| Redis batch item feature fetch (500 items) | <5ms |
| FFM re-rank (500 candidates) | <2ms |
| Total end-to-end | <20ms |

If you're above budget, tune in this order: nprobe first, then Redis pipeline batching, then FFM vectorization.

---

## 10. Airflow Retraining DAG

### DAG Structure

```
start
  │
  ▼
check_data_freshness          ← fail fast if data not available
  │
  ▼
extract_training_data         ← pull interaction logs from data warehouse / Kafka
  │
  ▼
train_two_tower_model         ← PyTorch training job (GPU)
  │
  ▼
evaluate_retrieval_quality    ← Recall@K on held-out set, fail if below threshold
  │
  ├── pass
  │     ▼
  │   generate_item_embeddings  ← inference pass over full item catalog
  │     │
  │     ▼
  │   build_faiss_index          ← IVF training + item insertion
  │     │
  │     ▼
  │   push_embeddings_to_redis   ← atomic update with TTL
  │     │
  │     ▼
  │   swap_faiss_index           ← in-memory pointer swap
  │     │
  │     ▼
  │   notify_success
  │
  └── fail
        ▼
      notify_failure + keep old model serving
```

### Key Tasks

```python
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

default_args = {
    'owner': 'siddharth',
    'depends_on_past': False,
    'email_on_failure': True,
    'retries': 1,
    'retry_delay': timedelta(minutes=10),
}

with DAG(
    dag_id='rec_system_weekly_retrain',
    default_args=default_args,
    schedule_interval='0 2 * * 1',  # Every Monday at 2am
    start_date=datetime(2024, 1, 1),
    catchup=False,
) as dag:

    train = PythonOperator(
        task_id='train_two_tower',
        python_callable=train_two_tower_fn,
    )

    evaluate = PythonOperator(
        task_id='evaluate_recall',
        python_callable=evaluate_recall_fn,
    )

    push_redis = PythonOperator(
        task_id='push_embeddings_to_redis',
        python_callable=push_embeddings_fn,
    )

    swap_index = PythonOperator(
        task_id='swap_faiss_index',
        python_callable=swap_faiss_fn,
    )

    train >> evaluate >> push_redis >> swap_index
```

### XComs — Passing Metadata Between Tasks

Airflow XComs let tasks pass small values to downstream tasks:

```python
def evaluate_recall_fn(**context):
    recall_at_100 = compute_recall(...)
    # Push to XCom
    context['task_instance'].xcom_push(key='recall_at_100', value=recall_at_100)
    if recall_at_100 < 0.85:
        raise ValueError(f"Recall@100 too low: {recall_at_100}")

def push_embeddings_fn(**context):
    # Pull from XCom
    recall = context['task_instance'].xcom_pull(
        task_ids='evaluate_recall', key='recall_at_100'
    )
    print(f"Deploying model with Recall@100 = {recall}")
```

### Model Versioning

Don't overwrite the old model until the new one passes quality gates. Store models with timestamps:

```
models/
  two_tower_2024_01_01.pt
  two_tower_2024_01_08.pt  ← new
  two_tower_current -> two_tower_2024_01_08.pt  ← symlink updated atomically
```

---

## 11. Inverse Propensity Scoring (IPS)

### The Problem: Offline Evaluation Without A/B Testing

You want to evaluate whether a new ranker would perform better than the current one. But you can't run A/B tests. All you have is a log of:
- What items your current policy $\pi_0$ (the logging policy) showed to users
- Whether users interacted with them

If you just compute click rate on logged data, you're measuring your old policy, not your new one. **Selection bias**: items never shown have no feedback, even if they'd be great.

### IPS Estimator

The key insight is from causal inference. Define:
- $\pi_0(a|x)$: probability that logging policy served item $a$ to user with context $x$
- $\pi_e(a|x)$: probability that evaluation policy serves item $a$
- $r(x, a)$: reward (click=1, skip=0) observed when user $x$ was shown item $a$

The IPS estimator of the evaluation policy's expected reward:

$$\hat{V}(\pi_e) = \frac{1}{|D|} \sum_{(x, a, r) \in D} \frac{\pi_e(a|x)}{\pi_0(a|x)} \cdot r(x, a)$$

**Why this works**: The ratio $\frac{\pi_e(a|x)}{\pi_0(a|x)}$ reweights the logged data. If the evaluation policy would show item $a$ more often than the logging policy did, that item's reward gets upweighted. If less often, it gets downweighted.

This is an **unbiased** estimator of $V(\pi_e)$ assuming:
1. **Coverage**: $\pi_e(a|x) > 0 \Rightarrow \pi_0(a|x) > 0$ (you can only evaluate actions the logging policy took)
2. **Positivity**: $\pi_0(a|x) > 0$ for all $(x,a)$ pairs you care about

### Computing Propensity Scores

For a ranking system, the logging policy serves item $a$ at position $k$ with some probability. A common simplification: items shown at position 1-20 have propensity proportional to their FFM score rank:

$$\pi_0(a|x) \propto \text{softmax}(\text{FFM score}(a|x))$$

You need to log the scores at serve time (in your `recommendation-served` Kafka topic) to compute propensities later.

### Propensity Clipping

IPS has high variance when $\pi_0(a|x)$ is small (rarely-shown items get huge weights). Solution: clip propensities:

$$\hat{V}^{\text{clip}}(\pi_e) = \frac{1}{|D|} \sum_{(x,a,r) \in D} \min\left(\frac{\pi_e(a|x)}{\pi_0(a|x)}, C\right) \cdot r(x,a)$$

Where $C$ is a clipping threshold (typically 10-100). This introduces a small bias but massively reduces variance. This is the **bias-variance tradeoff** of IPS.

### Doubly Robust Estimator (bonus)

Combines IPS with a direct reward model to get both lower bias and lower variance:

$$\hat{V}^{\text{DR}}(\pi_e) = \frac{1}{|D|} \sum_{(x,a,r)} \left[ \hat{r}(x,a) + \frac{\pi_e(a|x)}{\pi_0(a|x)} (r - \hat{r}(x,a)) \right]$$

Where $\hat{r}(x,a)$ is a learned reward model. If the reward model is perfect, the IPS correction term vanishes. If the IPS is perfect, the reward model error is corrected. Being able to mention this in an interview is a significant signal.

### Where IPS Breaks Down

Know these cold:
1. **Coverage violation**: Evaluation policy wants to show items the logging policy never showed → no data → can't evaluate
2. **High variance**: Long-tail items have tiny propensities → huge weights → noisy estimates. Clipping is the fix.
3. **Policy shift**: If $\pi_e$ is very different from $\pi_0$, most weights are near zero or clipped → effectively only a tiny fraction of data is usable
4. **Position bias**: Users are more likely to click position 1 than position 5 regardless of item quality. Your propensity should account for position, not just item identity.

---

## 12. Offline Evaluation — Recall@K and NDCG

### Recall@K

**Definition**: Of all items the user actually interacted with, what fraction appear in your top-K recommendations?

$$\text{Recall@K} = \frac{|\text{relevant items in top-K}|}{|\text{total relevant items}|}$$

**What it measures**: Coverage of the retrieval stage. You want Recall@500 to be high (the right items are in your candidate set) before worrying about ranking quality.

**Typical targets**:
- Retrieval (K=500): Recall@500 > 90%
- Re-ranking evaluation (K=20): Recall@20 > 40-60% depending on domain

### NDCG (Normalized Discounted Cumulative Gain)

**Motivation**: Recall doesn't account for ordering. Showing the best item at position 1 is better than at position 20. NDCG rewards relevant items appearing higher in the list.

**DCG (Discounted Cumulative Gain)**:

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{2^{r_i} - 1}{\log_2(i+1)}$$

Where $r_i$ is the relevance of the item at position $i$ (binary: 1 if relevant, 0 if not).

The $\log_2(i+1)$ denominator discounts the contribution of items lower in the list.

**NDCG**: Normalize by the ideal DCG (what you'd get if all relevant items were ranked first):

$$\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

Where IDCG@K is the DCG of the perfect ranking. NDCG ∈ [0, 1], higher is better.

**Example**:
- Relevant items: {A, B, C}
- Your ranking: [A, X, B, Y, C, ...]
- $r_1=1, r_2=0, r_3=1, r_4=0, r_5=1$
- DCG@5 = 1/log(2) + 0 + 1/log(4) + 0 + 1/log(6) = 1.0 + 0.5 + 0.387 = 1.887
- IDCG@5 = 1/log(2) + 1/log(3) + 1/log(4) = 1.0 + 0.631 + 0.5 = 2.131
- NDCG@5 = 1.887 / 2.131 = 0.885

### Implementation

```python
import numpy as np

def recall_at_k(recommended, relevant, k):
    recommended_k = set(recommended[:k])
    return len(recommended_k & set(relevant)) / len(relevant)

def ndcg_at_k(recommended, relevant, k):
    relevant_set = set(relevant)
    
    dcg = 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant_set:
            dcg += 1.0 / np.log2(i + 2)  # i+2 because i is 0-indexed
    
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    
    return dcg / idcg if idcg > 0 else 0.0
```

---

## 13. Monitoring — Prometheus and Grafana

### What to Instrument

**Latency (histograms)**:
- `rec_retrieval_latency_seconds`: FAISS search time
- `rec_rerank_latency_seconds`: FFM re-rank time
- `rec_total_latency_seconds`: Full endpoint latency
- `rec_redis_latency_seconds`: Redis fetch time

**Throughput (counters)**:
- `rec_requests_total`: Total recommendation requests
- `rec_interactions_total{type="click|skip"}`: Events processed by Kafka consumer

**Quality (gauges)**:
- `rec_ffm_loss_ema`: Exponential moving average of FFM online loss (rising = concept drift)
- `rec_retrieval_recall`: Periodically computed Recall@500 on test set

**System (gauges)**:
- `rec_faiss_index_size`: Number of items in index
- `rec_redis_connected`: Redis connectivity health

### FastAPI + Prometheus Setup

```python
from prometheus_client import Histogram, Counter, Gauge, make_asgi_app
from fastapi import FastAPI

# Metrics
retrieval_latency = Histogram(
    'rec_retrieval_latency_seconds',
    'FAISS retrieval latency',
    buckets=[.001, .005, .01, .025, .05, .1, .25, .5]
)
total_latency = Histogram(
    'rec_total_latency_seconds',
    'End-to-end recommendation latency',
    buckets=[.005, .01, .025, .05, .1, .25, .5, 1.0]
)
requests_total = Counter('rec_requests_total', 'Total recommendation requests')

app = FastAPI()

# Mount Prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

@app.get("/recommend")
async def recommend(user_id: str, n: int = 20):
    requests_total.inc()
    with total_latency.time():
        with retrieval_latency.time():
            candidates = faiss_search(user_id)
        results = ffm_rerank(candidates)
    return results
```

### Key Grafana Panels

1. **Latency p50/p95/p99** over time — alert if p99 > 100ms
2. **Request rate** — spot traffic spikes
3. **FFM online loss EMA** — rising trend = model is no longer fitting well = trigger retrain
4. **Redis connection health** — alert on disconnect
5. **Kafka consumer lag** — if lag grows, FFM updater is falling behind

### Alerting Rules (Prometheus)

```yaml
groups:
  - name: rec_system
    rules:
      - alert: HighP99Latency
        expr: histogram_quantile(0.99, rec_total_latency_seconds_bucket) > 0.1
        for: 5m
        annotations:
          summary: "P99 latency above 100ms"

      - alert: KafkaConsumerLag
        expr: kafka_consumer_lag > 10000
        for: 10m
        annotations:
          summary: "FFM updater falling behind"
```

---

## 14. End-to-End Request Flow

A complete walkthrough of what happens for a single user request:

```
1. GET /recommend?user_id=u42&n=20 arrives at FastAPI

2. FastAPI fetches user embedding from Redis
   Key: "user:emb:u42" → 128-dim float32 vector
   Latency: ~1ms

3. FAISS ANN search
   Input: user_emb (128d)
   nprobe=32, k=500
   Output: [item_id_1, item_id_2, ..., item_id_500] with dot product scores
   Latency: ~5ms

4. Batch Redis fetch for item features
   500 pipelined HGETALL calls
   Output: {item_id: {category, price_bucket, ...}} for all 500 candidates
   Latency: ~3ms

5. FFM re-ranking
   For each of 500 candidates:
     - Construct feature vector: [user_id, item_id, category, hour, device, position]
     - Assign fields: [user, item, item, context, context, context]
     - Compute FFM score (pairwise dot products of field-specific embeddings)
     - Apply sigmoid → CTR probability
   Sort by CTR probability, take top-20
   Latency: ~2ms

6. Log to Kafka topic "recommendation-served"
   {user_id, items, scores, timestamp, rec_id}
   Async, doesn't block response

7. Return top-20 items to user
   Total latency: ~11ms

--- Meanwhile ---

8. User clicks on item_id_7

9. Client sends POST /interact
   {user_id=u42, item_id=i7, label=1, context={...}, rec_id=...}

10. FastAPI produces to Kafka topic "user-interactions"

11. Kafka consumer (FFM updater) receives event
    - Dedup check: event_id not in Redis SET → proceed
    - Forward pass: compute FFM prediction for this (user, item) pair
    - Error: pred - label
    - SGD update: update embeddings for present features
    - Mark event_id in Redis SET (TTL 1hr)
    - Every 1000 events: checkpoint FFM params to Redis

12. Next request for user u42:
    FFM has already updated based on this click
    The re-ranker now slightly favors items similar to item_id_7
```

---

## 15. Interview Cheat Sheet

### "Walk me through your architecture"

> "It's a two-stage system. Offline, I train a two-tower model in PyTorch on interaction data — separate user and item towers that map into the same embedding space using in-batch negative sampling. Item embeddings go into a FAISS IVF index and into Redis. At serve time, I fetch the user embedding from Redis, run an ANN search to get 500 candidates in under 10ms, then use an FFM re-ranker to score and reorder those 500 down to 20. The re-ranker is the interesting part — it's updated incrementally from a Kafka stream of user interactions, so it adapts to behavior within the current session without waiting for a retrain. Weekly, an Airflow DAG retrains the retrieval model, regenerates embeddings, and does a zero-downtime FAISS index swap."

### "Why FFM over a small neural network for re-ranking?"

> "Two reasons: latency and online learnability. FFM inference is microseconds — it's just a set of dot products and additions. A small MLP is 10-100x slower per sample, and at 500 candidates that adds up. More importantly, FFM has a clean per-sample SGD update rule. Online learning with neural nets is hard because of catastrophic forgetting and optimization instability. With FFM you update only the embeddings for features present in the current sample, which is a small, stable update."

### "What is IPS and why do you need it?"

> "When I evaluate whether a new ranker is better, I only have interaction data from the current production ranker — the logging policy. If I just compute click rate on that data, I'm measuring the old policy. IPS reweights logged interactions by the ratio of what the new policy would show versus what the old policy actually showed. It's an unbiased estimator of the new policy's expected reward. The main pitfall is variance — when the logging policy rarely showed an item, the propensity is tiny and the weight explodes. Propensity clipping trades a small bias for lower variance."

### "How do you handle the cold start problem?"

> "Two cases. New item: the item tower still works using content features alone (category, price, etc.) without a learned item_id embedding. New user: the user tower uses demographic and session context features. Embeddings improve as interaction data accumulates, but the system is functional from day one."

### "What's your end-to-end latency and how did you hit it?"

> "Around 11ms total. The biggest wins were: pipelining all 500 Redis reads into a single round trip instead of sequential calls (saved ~250ms), tuning FAISS nprobe to 32 instead of the default (halved retrieval time with negligible recall drop), and keeping FFM embedding dimension at k=4 which keeps the re-ranking computation cheap."

### "What would you change at Netflix-scale (1B items)?"

> "Three things. First, FAISS IVF-PQ for memory compression — 1B float32 128-dim vectors is 512GB, PQ brings it to ~32GB. Second, a multi-stage funnel: add a lightweight pre-filter before FAISS (e.g., category filtering, bloom filter for seen items). Third, sharded Redis Cluster instead of a single node. The FFM online learning architecture actually scales well as-is — each partition of the Kafka topic can have its own consumer updating a shard of the model."

---

*Built to be defended cold. Every number, every equation, every design decision has a reason. Know the reason.*