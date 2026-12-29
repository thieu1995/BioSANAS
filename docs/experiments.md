# Running comparable experiments

Install the package from a checkout and run `python benchmarks/run.py --help`.
The runner uses the built-in scikit-learn `breast_cancer`, `iris`, `wine` and
`diabetes` datasets. Diabetes uses raw features and a regression objective.
The other datasets use classification.

## Paired protocol

1. Fix the method settings and real budget before the comparison. Each pair
   of base seed and trial index produces independent split and search seeds
   via NumPy SeedSequence. Repeating an index reproduces its seed pair.
2. Split by row index into approximately 60% training, 20% validation and
   20% test, stratifying by class for classification. Every requested method
   sees the same data, MLP bounds, evaluator settings and validation metric.
3. A local NumPy generator supplies initial samples and MEALPY solve seeds.
   The evaluator's base seed defaults to the search seed. An explicit
   `TorchEvaluator(seed=...)` overrides that base. Each training seed is
   derived from the base and the canonical architecture ID. Identical designs
   in the same trial receive matched initial randomness across methods.
   The CLI also passes the search seed to the surrogate.
4. Record every attempted training run including failures. Compare
   `best_so_far` against real attempt index at common budgets. Report the
   number of successes, early terminations, training cost and parameter count.
   Separate wall-clock measurements from sample efficiency. Startup effects
   and the order of methods can influence timings.
5. Use validation results for model and protocol development. Reserve
   `--evaluate-test` for the final protocol. The test set is scored only once
   per selected model after all requested searches in that trial finish.

Run a regression comparison on CPU with a random forest.

```sh
python benchmarks/run.py --dataset diabetes --method all \
  --optimizer OriginalGWO --optimizer-epochs 5 --pop-size 10 \
  --surrogate RF --acquisition LCB --selection diverse \
  --metric RMSE --report MAE R2 --evaluation-budget 20 \
  --initial-design-size 5 --evaluations-per-iteration 3 \
  --epochs 15 --trials 3 --device cpu --output-dir results
```

Choose `--method random`, `conventional`, `assisted` or `all`. The optimizer
name resolves through MEALPY's class registry. A short name like `PSO`
falls back to `OriginalPSO`. Use `--optimizer-kwargs '{"w": 0.5}'` for
additional compatible parameters. The surrogate choices are `GP` and `RF`.
The acquisitions are `EI`, `PI`, `LCB`, `UCB` and `predicted`. Select
`acquisition`, `predicted`, `uncertainty` or `diverse` for batch management.

Each trial gets a unique subdirectory. The suffix isolates simultaneous jobs
and repeated seeds. `trial.json` contains split indices, seeds and thread count.
Per-method JSON includes the search configuration, environment, best record,
counters and full history. CSV stores the history. Optional `test.json` holds
held-out metrics. Keep copies of the environment lock or package list and
source revision with the results. Do not pool different budgets or drop failed
trials without reporting them.

## SLURM job arrays

Run from the checkout with an activated environment. Adapt resource requests
to your cluster. This example assigns one independent trial to each task.

```sh
#!/bin/sh
#SBATCH --array=0-9
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1
set -eu
export TQDM_DISABLE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python benchmarks/run.py --dataset breast_cancer --method all \
  --optimizer PSO --surrogate GP --acquisition EI \
  --trials 1 --trial-start "$SLURM_ARRAY_TASK_ID" --seed 42 \
  --evaluation-budget 200 --device cuda --threads "$SLURM_CPUS_PER_TASK" \
  --output-dir "results/$SLURM_ARRAY_JOB_ID"
```

The runner leaves CUDA device visibility to the scheduler. CPU runs can omit
the GPU directive and choose `--device cpu`. The evaluator saves and restores
Python, NumPy, PyTorch random states and deterministic flags. Use separate
processes for independent evaluations because these settings are process-wide.
Some deterministic GPU operations require configuration before process startup
or may be unsupported. `--fast` relaxes deterministic mode. Record this choice
and avoid mixing modes in a paired comparison. No distributed evaluation
service or scheduler integration is needed.
