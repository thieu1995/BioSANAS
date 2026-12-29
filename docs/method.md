# Search method, inputs and accounting

## One observation per canonical architecture

The search engine minimizes a scalar loss. For a validation metric $s$ the
archive keeps both the unmodified score and the loss.

| Metric direction | `Record.score` | `Record.fitness` |
| --- | --- | --- |
| Minimize | $s$ | $s$ |
| Maximize | $s$ | $-s$ |

Only successful records supply training targets. The incumbent is the earliest
successful record with the lowest loss. A tie keeps the earlier model.
`best_score_` and `best_so_far` always use the original metric direction.
Reporting metrics never participate in ranking.

Every space maps a fixed-length vector of unit coordinates to a canonical
specification. The MLP has one depth coordinate followed by a block of four
coordinates for each potential layer. The block represents width, activation,
dropout and a batch-normalization switch in that order. An integer or categorical
choice with $k$ possibilities uses the bin $\min(\lfloor kx\rfloor,k-1)$.
Encoding places discrete values at bin centers. Dropout maps linearly to its
interval with twelve decimal places of precision. Inactive blocks are ignored
when decoding and filled with zeros when encoding.

Depth and width bounds are inclusive positive integers. Dropout lies in
$[0,1)$. Equal endpoints fix a parameter. The activations are `relu`, `gelu`,
`tanh`, `silu`, `sigmoid` and `elu`. Setting `batch_normalization=True` searches
both states per layer. Setting it to false disables the switch. Fixed dropout
allows the space to report its exact finite size.

The ID is the SHA-256 digest of the canonical JSON representation with sorted
keys. The archive stores a representative encoded solution. Optimizer proposals
that only differ in inactive coordinates share the same ID. Surrogate features
use an activity mask, normalized width and dropout, a binary flag and one-hot
activation indicators per potential layer. All entries for inactive layers are
zero. The optimizer's category index never acts as an ordinal surrogate feature.

## The three workflows

1. Random search draws from `space.sample` and rejects duplicates. The default
   sampling distribution is uniform over coordinates. It assigns equal
   probability to each allowed depth, even when deeper architectures have
   many more possible configurations.
2. Conventional search starts a fresh serial MEALPY solve against the true
   objective. The callback trains an unseen valid architecture or returns a
   cached fitness. When a solve ends with budget remaining, the engine can
   restart with a new seed and the same archive.
3. Assisted search spends up to `initial_design_size` real attempts on random
   designs at iteration zero. At each subsequent round it fits the surrogate on
   all successes. If none succeeded it samples one more real candidate until a
   success, exhaustion or termination. Each fresh MEALPY run minimizes the
   acquisition. The objective callback retains predictions only for unique,
   valid, unseen configurations. Repeated proposals use a per-round cache.
   Selection returns up to `evaluations_per_iteration` IDs. The engine checks
   membership, uniqueness and remaining budget before training the batch. The
   cache expires after the round. Refitting occurs before the next proposal
   round, with no unused fit after the last batch.

All three return the best **observed** architecture. There is no ask-and-tell
assumption, population injection or hidden retraining step. This is one
archive-based surrogate-assisted strategy. Population-based model management
and adaptive switching policies are outside this release.

## Acquisition formulas

Let $b$ be the best observed loss, $\mu$ the predicted loss, $\sigma$ the
predictive standard deviation, $d=b-\mu-\xi$ and $z=d/\sigma$. Here $\Phi$
and $\phi$ are the standard normal CDF and density. The optimizer minimizes
every cost below. Parameters $\xi$ and $\kappa$ must be finite and nonnegative.

| Class | Cost minimized | Valid original metric |
| --- | --- | --- |
| `PredictedFitness` | $\mu$ | Either |
| `ExpectedImprovement(xi=0)` | $-[d\Phi(z)+\sigma\phi(z)]$ | Either |
| `ProbabilityImprovement(xi=0)` | $-\Phi(z)$ | Either |
| `LowerConfidenceBound(kappa=2)` | $\mu-\kappa\sigma$ | Minimize |
| `UpperConfidenceBound(kappa=2)` | $\mu-\kappa\sigma$ | Maximize |

For a maximization metric the loss mean is the negative score mean, so the last
cost equals the negative upper confidence bound on the original score. At
$\sigma\leq10^{-12}$, EI is the negative positive part of $d$ and PI is $-1$
for $d>0$, zero otherwise. Larger confidence multipliers favor uncertainty.
The improvement margin sets how far beyond the incumbent a prediction should
be to count as an improvement.

`GaussianProcessSurrogate` defaults to a fixed Matérn kernel with $\nu=2.5$,
length scale one and diagonal regularization `alpha=1e-6`. Supply a scikit-learn
kernel and estimator options to change these choices. `RandomForestSurrogate`
uses 64 trees by default and requires at least two. Its spread is the population
standard deviation of tree predictions. Treat EI and PI using this spread as
heuristics. The tree predictions do not form a Bayesian posterior.

Both support `scale_features=False`, `normalize_y=True` and `random_state=0`.
Training and target transformations are refit on each archive. A near-constant
target uses unit scale. Outputs are converted back to signed metric units
before acquisition evaluation.

Select batches with `AcquisitionSelection()` (default), `BestPredicted()`,
`MostUncertain()` or `DiverseSelection()`. The last starts with the best
acquisition and greedily maximizes the minimum Euclidean feature distance to
the already selected batch. An uncertainty-dependent component rejects a
deterministic surrogate before the initial design.

## Limits and failure policy

| Parameter | Meaning |
| --- | --- |
| `evaluation_budget=50` | Hard cap on all real attempts including the initial design and failures |
| `initial_design_size=5` | Random warm-up for assisted search, clipped to the real budget |
| `evaluations_per_iteration=1` | Maximum new real attempts per assisted round after warm-up |
| `calls_per_iteration=1000` | Hard cap on objective callbacks in one fresh optimizer solve |
| `optimizer_budget=None` | Optional cap on callbacks across the entire search, including duplicates and invalid decodings |

All specified limits must be positive integers. The engine can interrupt a
serial solve even during population initialization. One cheap callback
generates at most one new prediction and one acquisition calculation. The last
admitted callback can still contribute to a final batch. A per-solve cap
starts a new solve if more work is needed. The MEALPY `epoch` and `pop_size`
parameters are additional algorithm settings.

Invalid decodings are rejected before training. The optimizer receives a large
finite cost for an invalid or failed candidate and for already archived points
in assisted search. This penalty is never a surrogate training target.
An evaluator exception, non-finite score or non-finite reporting metric
creates a failed record with an error message, seed and elapsed time. The
attempt consumes one real unit and the ID is never retried. Configuration,
surrogate and selection errors propagate to the caller. If every attempt
fails, `best_score_` and `best_architecture_` are `None`. Inspect `history_`
before trying to predict.

The termination reasons are `evaluation_budget`, `optimizer_budget`,
`space_exhausted` for a known cardinality, and `no_progress` after three
consecutive empty rounds. Random sampling stops a draw sequence after 128
consecutive misses. A no-progress stop does not prove mathematical exhaustion.

## Training and inference

Pass two feature matrices of matching width and their one-dimensional targets
to `fit(X_train, y_train, X_val, y_val)`. Each split needs at least two rows.
Use finite numeric features. Fit any external imputer or encoder only on the
training split. The evaluator learns a StandardScaler and, for classification,
a LabelEncoder from training data alone. Unseen validation labels are invalid.

Each hidden layer uses Linear, optional BatchNorm1d, activation and optional
Dropout. A final linear layer yields one binary logit, a vector of multiclass
logits or a continuous scalar. Binary training uses `bce` with logits.
Multiclass training uses `cross_entropy`. Regression supports `mse` (default),
`mae` and `huber`. The optimizer choices are `adam` (default), `adamw` and
`sgd`. Default settings are 20 epochs, batch size 32, learning rate 0.001 and
zero weight decay. A singleton tail is merged with its preceding batch for
BatchNorm. The minimum configured batch size is two.

With `patience=None` the final epoch is scored. Positive patience restores the
epoch with the lowest validation loss after the specified number of consecutive
non-improving epochs, or at the epoch limit. The configured validation metric
then determines architecture selection. Training time includes construction
and early-stopping checks. Set `measure_inference=True` to time a final
validation forward pass including transfers and output conversion.

The retained predictor runs on CPU. Calling `evaluate` after search returns
the objective and reporting metrics on a separate split and leaves the archive
unchanged. Loading a saved MLP restores the scaler, classes and weights.
Small floating point differences can occur between CUDA validation and CPU
inference.

## Results and recovery

`nas.archive_.lookup(canonical_spec)` returns an attempted record or `None`.
Each record has the ID, representative solution, architecture, iteration,
seed, status, original score, signed fitness, reporting metrics, incumbent,
duration, error, and any available model timings, epoch count and parameter
count. `get_results()` returns a detached dictionary with configuration,
environment, counters, runtime, termination, best record and history. Search
runtime sums the search rounds, excluding data preparation and checkpoint I/O.
JSON preserves the full report. CSV contains one row per attempt with nested
fields encoded as JSON.

For random and assisted runs only, pass `checkpoint_path="run.pkl"` to `fit`
to atomically replace a local checkpoint after each completed round. You can
also call `nas.save_checkpoint("run.pkl")` after a run.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from biosanas import ArchitectureSearch
from biosanas.evaluators import TorchEvaluator
from biosanas.search_spaces import MLPSearchSpace

X, y = load_iris(return_X_y=True)
train, val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=5)
search = ArchitectureSearch(
    MLPSearchSpace(), TorchEvaluator("classification", epochs=1, device="cpu"), evaluation_budget=2
)
search.fit(train, y_train, val, y_val, checkpoint_path="run.pkl")
continued = ArchitectureSearch.resume(
    "run.pkl", evaluation_budget=3, checkpoint_path="continued.pkl"
)
assert len(continued.history_) == 3
```

A checkpoint includes the prepared data, archive, RNG state, serialized
components and retained predictor. Protect these files as you would the input
data. **Only load trusted local checkpoints.** Pickle can execute code. Use
the same Python environment and importable, pickle-compatible components.
Resume starts at the latest completed round. Interrupting a round can lose
its in-flight work, which must be accounted for separately. Increasing a cap
that previously truncated a batch can change the future trajectory. There is
no support for resuming a running MEALPY population. Use `save` for
inference-only artifacts.
