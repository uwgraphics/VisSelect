# Runs the paper's performance experiments, appending one row per trial
# to a csv so any part can be rerun or resumed by deleting its rows:
#   python3 run.py sizes|widths|subsets [results.csv] [--specialized]
#                  [--compiled] [--no-optimization]
# The --specialized and --compiled flags run only that baseline,
# filling its rows into an existing csv after the main runs; compiled
# is the package's own Greedy(compiled=True) path. The
# --no-optimization flag skips the exact solves, so the fast algorithms
# finish the sweep first and a later run fills the exact rows in.

# standard library
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

# the package, from a source checkout
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from visselect import (
    Dataset, Loss, Problem, Solver, generate, metric, objective, scalarization
)
from visselect.algorithm import Greedy, Gurobi, Random
from specializedAlgorithms import Specialized

COLUMNS = ["test", "loss function", "algorithm", "n", "d", "k",
           "dataset seed", "trial", "time", "loss", "evaluations", "status"]
DATASET_SEEDS = [1234, 4231, 3421]
TRIALS = 3
BINS = 8
INTERVAL = (0.0, 5.0)
CAP = 1000.0 # stop sweeping an exact solve past this many seconds

# each test sweeps one axis of the conditions (n, d, k)
TESTS = {
    "sizes": [(n, 5, 10) for n in
              (20, 50, 100, 200, 500, 1000, 2000, 5000,
               10000, 20000, 50000, 100000)], # k = n is degenerate at 10
    "widths": [(500, d, 10) for d in range(1, 21)],
    "subsets": [(2000, 5, k) for k in range(10, 1611, 200)],
}


def losses(dataset):
    """The three loss conditions of the experiments, on a dataset whose
    tree holds the 8-bin encoding"""
    coverage = objective.DiscreteCoverage(on="encoded")
    preserves = [objective.Preserve(metric.range),
                 objective.Preserve(metric.mean)]
    # equal weights summing to one, so every calibrated loss reads as
    # the mean normalized shortfall, comparable across the conditions
    return {
        "coverage": Loss([coverage]),
        "range + mean": Loss(preserves,
                             scalarization.WeightedSum([1 / 2, 1 / 2])),
        "range + mean + coverage": Loss(
            preserves + [coverage],
            scalarization.WeightedSum([1 / 3, 1 / 3, 1 / 3])),
    }


def calibrated(dataset, size):
    """Calibrate every loss condition's utopia-nadir bounds ahead of
    the timed runs, so each algorithm solves the same normalized loss:
    the blends first, so the lone coverage reuses its measured utopia"""
    calibrator = Solver(Greedy(seed=0))
    plain = losses(dataset)
    bounded = {}
    for name in ("range + mean + coverage", "range + mean", "coverage"):
        loss = plain[name]
        utopia, nadir, _ = calibrator.calibrate(
            dataset, loss.objectives, size)
        bounded[name] = Loss(loss.objectives, loss.scalarization,
                             utopia=utopia, nadir=nadir)
        print(f"calibrated {name}:"
              f" utopia {[round(value, 4) for value in utopia]}"
              f" nadir {[round(value, 4) for value in nadir]}",
              flush=True)
    return bounded


def run(test, out, specialized=False, optimization=True, compiled=False):
    """Run every missing trial of one test, appending as it goes"""
    algorithms = (("specialized",) if specialized else
                  ("compiled",) if compiled else
                  ("greedy", "best random", "average random")
                  + (("optimization",) if optimization else ()))
    done = set()
    capped = set() # loss names whose exact solve passed the time cap,
    if out.exists(): # rebuilt from the csv so restarts remember it
        with open(out) as file:
            for row in csv.DictReader(file):
                done.add((row["test"], row["loss function"],
                          row["algorithm"], row["n"], row["d"], row["k"],
                          row["dataset seed"], row["trial"]))
                if (row["test"] == test and row["algorithm"] == "optimization"
                        and float(row["time"]) > CAP):
                    capped.add(row["loss function"])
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

    for condition in TESTS[test]:
        n, d, k = condition
        for seed in DATASET_SEEDS:
            dataset = None # generated lazily, once per needed condition
            bounded = None # its losses, calibrated before any timed run
            for trial in range(TRIALS):
                for name in ("coverage", "range + mean",
                             "range + mean + coverage"):
                    todo = [algorithm for algorithm in algorithms
                            if not ran(name, algorithm, condition, seed,
                                       trial)]
                    if not todo:
                        continue
                    if dataset is None:
                        dataset = Dataset(
                            generate.uniform((n, d), INTERVAL, seed))
                        dataset.root.discretize(bins=BINS) \
                            .encode(name="encoded")
                        bounded = calibrated(dataset, k)
                    problem = Problem(dataset, bounded[name], size=k)

                    if "compiled" in todo:
                        results = Solver(Greedy(seed=trial,
                                                compiled=True))(
                            problem, calibrate=False)
                        record(name, "compiled", condition, seed, trial,
                               results, results.loss)

                    if "specialized" in todo:
                        results = Solver(Specialized(seed=trial))(
                            problem, calibrate=False)
                        record(name, "specialized", condition, seed,
                               trial, results, results.loss)

                    # greedy first: the random baselines draw as many
                    # samples as it takes evaluations, for comparable time
                    if {"greedy", "best random",
                        "average random"} & set(todo):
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
                        exact = Solver(Gurobi(tolerance=1e-4, timeLimit=CAP,
                                              seed=trial))(
                            problem, calibrate=False)
                        # a timed out solve is not an optimization result:
                        # its row is only the cap's record, and the figure
                        # plots finished rows alone
                        timedOut = exact.time > CAP
                        record(name, "optimization", condition, seed,
                               trial,
                               SimpleNamespace(
                                   time=exact.time,
                                   evaluations=exact.evaluations,
                                   status="capped")
                               if timedOut else exact,
                               exact.loss)
                        if timedOut:
                            capped.add(name)
                            print(f"capping optimization on {name}: "
                                  f"{exact.time:.0f}s > {CAP:.0f}s",
                                  flush=True)
    file.close()


if __name__ == "__main__":
    picked = [part for part in sys.argv[1:] if not part.startswith("-")]
    if not picked or picked[0] not in TESTS:
        sys.exit(f"usage: run.py {'|'.join(TESTS)} [results.csv]"
                 " [--specialized]")
    out = Path(picked[1] if len(picked) > 1 else "results.csv")
    run(picked[0], out, "--specialized" in sys.argv,
        "--no-optimization" not in sys.argv, "--compiled" in sys.argv)
