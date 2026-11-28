# Runs the paper's performance experiments, appending one row per trial
# to a csv so any part can be rerun or resumed by deleting its rows:
#   python3 run.py sizes|widths|subsets [results.csv]

# standard library
import csv
import sys
from pathlib import Path

# the package, from a source checkout
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from visselect import (
    Dataset, Loss, Problem, Solver, generate, metric, objective, scalarization
)
from visselect.algorithm import Greedy, Gurobi, Random

COLUMNS = ["test", "loss function", "algorithm", "n", "d", "k",
           "dataset seed", "trial", "time", "loss", "evaluations", "status"]
DATASET_SEEDS = [1234, 4231, 3421]
TRIALS = 3
BINS = 8
INTERVAL = (0.0, 5.0)
CAP = 1000.0 # stop sweeping an exact solve past this many seconds

# each test sweeps one axis of the conditions (n, d, k)
TESTS = {
    "sizes": [(n, 10, 10) for n in
              (10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
               10000, 20000, 50000, 100000)],
    "widths": [(500, d, 10) for d in range(1, 21)],
    "subsets": [(500, 10, k) for k in range(10, 411, 50)],
}


def losses(dataset):
    """The three loss conditions of the experiments, on a dataset whose
    tree holds the 8-bin encoding"""
    coverage = objective.DiscreteCoverage(on="encoded")
    preserves = [objective.Preserve(metric.range),
                 objective.Preserve(metric.mean)]
    return {
        "coverage": Loss([coverage]),
        "range + mean": Loss(preserves, scalarization.WeightedSum([1, 1])),
        "range + mean + coverage": Loss(
            preserves + [coverage], scalarization.WeightedSum([1, 1, 1])),
    }


def run(test, out):
    """Run every missing trial of one test, appending as it goes"""
    done = set()
    if out.exists():
        with open(out) as file:
            for row in csv.DictReader(file):
                done.add((row["test"], row["loss function"],
                          row["algorithm"], row["n"], row["d"], row["k"],
                          row["dataset seed"], row["trial"]))
    fresh = not out.exists()
    file = open(out, "a", newline="")
    writer = csv.writer(file)
    if fresh:
        writer.writerow(COLUMNS)

    def ran(name, algorithm, condition, seed, trial):
        key = (test, name, algorithm, *map(str, condition),
               str(seed), str(trial))
        return key in done

    def record(name, algorithm, condition, seed, trial, results, loss):
        writer.writerow([test, name, algorithm, *condition, seed, trial,
                         results.time, loss, results.evaluations,
                         results.status])
        file.flush()
        print(f"{test} {name} {algorithm} n={condition[0]} d={condition[1]}"
              f" k={condition[2]} seed={seed} trial={trial}"
              f" loss={loss:.4f} time={results.time:.2f}s", flush=True)

    capped = set() # loss names whose exact solve passed the time cap
    for condition in TESTS[test]:
        n, d, k = condition
        for seed in DATASET_SEEDS:
            dataset = None # generated lazily, once per needed condition
            for trial in range(TRIALS):
                for name in ("coverage", "range + mean",
                             "range + mean + coverage"):
                    todo = [algorithm for algorithm in
                            ("greedy", "best random", "average random",
                             "optimization")
                            if not ran(name, algorithm, condition, seed,
                                       trial)]
                    if not todo:
                        continue
                    if dataset is None:
                        dataset = Dataset(
                            generate.uniform((n, d), INTERVAL, seed))
                        dataset.root.discretize(bins=BINS) \
                            .encode(name="encoded")
                    loss = losses(dataset)[name]
                    problem = Problem(dataset, loss, size=k)

                    # greedy first: the random baselines draw as many
                    # samples as it takes evaluations, for comparable time
                    greedy = Solver(Greedy(seed=trial))(
                        problem, calibrate=False)
                    if "greedy" in todo:
                        record(name, "greedy", condition, seed, trial,
                               greedy, greedy.loss)

                    if "best random" in todo or "average random" in todo:
                        random = Solver(Random(greedy.evaluations,
                                               seed=trial))(
                            problem, calibrate=False)
                        average = sum(random.losses) / len(random.losses)
                        if "best random" in todo:
                            record(name, "best random", condition, seed,
                                   trial, random, random.loss)
                        if "average random" in todo:
                            record(name, "average random", condition,
                                   seed, trial, random, average)

                    if "optimization" in todo and name not in capped:
                        exact = Solver(Gurobi(tolerance=1e-4, seed=trial))(
                            problem, calibrate=False)
                        record(name, "optimization", condition, seed,
                               trial, exact, exact.loss)
                        if exact.time > CAP:
                            capped.add(name)
                            print(f"capping optimization on {name}: "
                                  f"{exact.time:.0f}s > {CAP:.0f}s",
                                  flush=True)
    file.close()


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TESTS:
        sys.exit(f"usage: run.py {'|'.join(TESTS)} [results.csv]")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results.csv")
    run(sys.argv[1], out)
