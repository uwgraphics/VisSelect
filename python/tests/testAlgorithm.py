# --- Imports ------------------------------------------------------------------

# standard library
import importlib
import itertools
import sys
import threading
import unittest
from unittest import mock

# third party
import numpy as np

# local files
from visselect import (
    Dataset, 
    Loss, 
    Problem, 
    Solver, 
    Subset, 
    algorithm,
    metric, 
    objective, 
    scalarization
)
from visselect.algorithm import Annealing, Genetic, Greedy, Gurobi, Random

# optional dependencies
try:
    import gurobipy
    GUROBI = True
except ImportError:
    GUROBI = False


# --- Test Classes -------------------------------------------------------------

class AlgorithmTestCase(unittest.TestCase):
    """
    Common base class for algorithm test classes
    """

    def setUp(self):
        """Create a test problem large enough for selected subsets to differ"""
        data = np.arange(60.0).reshape(20, 3)
        self.dataset = Dataset(data)
        self.loss = Loss([objective.Preserve(metric.mean)])
        self.problem = Problem(self.dataset, self.loss, size=5)

class TestRandomSelection(AlgorithmTestCase):
    """
    Test the random selection algorithm
    """

    def testSamples(self):
        """Test that a run reports samples number of subsets of problem size"""
        losses = []
        def check(subset, loss):
            self.assertEqual(len(subset), self.problem.size)
            self.assertEqual(loss, float(self.problem.loss(subset)))
            losses.append(loss)
            return True
        Random(samples=7, seed=0)(self.problem, check)
        self.assertEqual(len(losses), 7)

    def testSamplesBoundary(self):
        """Test that setting samples < 1 raises a ValueError"""
        with self.assertRaises(ValueError):
            Random(samples=0)

    def testSeed(self):
        """Test that a seed reproduces a run and different seeds differ"""
        algorithm = Random(samples=5, seed=3)
        first, repeat, other = [], [], []
        algorithm(self.problem, lambda _, loss: first.append(loss) or True)
        algorithm(self.problem, lambda _, loss: repeat.append(loss) or True)
        Random(samples=5, seed=4)(
            self.problem, lambda _, loss: other.append(loss) or True
        )
        self.assertEqual(first, repeat)
        self.assertNotEqual(first, other)

    def testDeclaredEvaluations(self):
        """Test that the declared evaluations match a run's actual count"""
        algorithm = Random(samples=7, seed=0)
        losses = []
        algorithm(self.problem, lambda _, loss: losses.append(loss) or True)
        self.assertEqual(algorithm.evaluations, len(losses))

    def testStop(self):
        """Test that the run ends as soon as the callback returns False"""
        losses = []
        Random(samples=20, seed=0)(
            self.problem, lambda _, loss: losses.append(loss) or len(losses) < 3
        )
        self.assertEqual(len(losses), 3)

    def testFreeze(self):
        """Test that the live subset changes and a frozen copy does not"""
        seen = []
        def freezeFirst(subset, loss):
            if not seen:
                seen.append((subset, subset.freeze()))
            return True
        Random(samples=2, seed=0)(self.problem, freezeFirst)
        subset, frozen = seen[0]
        self.assertFalse(np.array_equal(subset._indicator, frozen._indicator))

class TestGreedy(AlgorithmTestCase):
    """
    Test the greedy swap algorithm
    """

    def testEvaluations(self):
        """Test that a run tries every swap once, keeping the problem size"""
        losses = []
        def check(subset, loss):
            self.assertEqual(len(subset), self.problem.size)
            self.assertEqual(loss, float(self.problem.loss(subset)))
            losses.append(loss)
            return True
        Greedy(seed=0)(self.problem, check)
        self.assertEqual(len(losses), 1 + (20 - 5) * 5)

    def testDeclaredEvaluations(self):
        """Test that the declared evaluations match a run's actual count"""
        algorithm = Greedy(seed=0)
        losses = []
        algorithm(self.problem, lambda _, loss: losses.append(loss) or True)
        self.assertEqual(algorithm.evaluations(self.problem), len(losses))

    def testBestSwap(self):
        """Test that trying every swap finds the best size one subset exactly"""
        dataset = Dataset(np.array([[0.0], [1.0], [10.0]]))
        problem = Problem(dataset, self.loss, size=1)
        results = Solver(Greedy(seed=0))(problem, calibrate=False)
        # the item closest to the mean of 11/3 is item 1, with loss 8/3
        np.testing.assert_array_equal(results.subset.indicator,
                                      [False, True, False])
        self.assertAlmostEqual(results.loss, 8.0 / 3.0)

    def testImproves(self):
        """Test that the result is no worse than the random starting subset"""
        start = []
        Random(seed=0)(self.problem, lambda _, loss: start.append(loss) or True)
        greedy = Solver(Greedy(seed=0))(self.problem)
        self.assertLessEqual(greedy._loss, start[0])

    def testSeed(self):
        """Test that a seed reproduces a run"""
        algorithm = Greedy(seed=3)
        first, repeat = [], []
        algorithm(self.problem, lambda _, loss: first.append(loss) or True)
        algorithm(self.problem, lambda _, loss: repeat.append(loss) or True)
        self.assertEqual(first, repeat)

    def testStop(self):
        """Test that the run ends as soon as the callback returns False"""
        for limit in (1, 3): # stop on the start subset, then inside a swap
            losses = []
            Greedy(seed=0)(
                self.problem,
                lambda _, loss: losses.append(loss) or len(losses) < limit
            )
            self.assertEqual(len(losses), limit)

    def scriptedProblem(self):
        """A variable size problem built as a funnel: from any start, the
        only improving moves walk adds, then a swap, then a drop"""
        losses = {frozenset({0}): 90.0, frozenset({0, 1}): 80.0,
                  frozenset({0, 1, 2}): 70.0, frozenset({0, 1, 2, 3}): 60.0,
                  frozenset({1, 2, 3, 4}): 55.0, frozenset({2, 3, 4}): 50.0}
        def scripted(subset):
            members = frozenset(np.flatnonzero(subset.indicator).tolist())
            return losses.get(members, 100.0)
        dataset = Dataset(np.zeros((5, 1)))
        return Problem(dataset, Loss([scripted]), sizeWeight=1.0)

    def testResizePath(self):
        """Test that adds, a swap and a drop chain to a scripted optimum"""
        results = Solver(Greedy(seed=0))(self.scriptedProblem())
        self.assertEqual(results.loss, 50.0 + 3 * 1.0) # loss plus its size
        self.assertEqual(results.subset.indicator.tolist(),
                         [False, False, True, True, True])

    def testResizeEpsilon(self):
        """Test that an epsilon run settles on a single feasible item"""
        dataset = Dataset(np.array([[0.0], [1.0], [2.0]]))
        problem = Problem(dataset, Loss([objective.Preserve(metric.mean)]),
                          epsilon=1.0)
        results = Solver(Greedy(seed=0))(problem)
        self.assertEqual(results.loss, 1.0) # the size once feasible
        self.assertEqual(results.subset.indicator.sum(), 1)

    def testResizeStart(self):
        """Test that a variable run grows from the starting size, which
        carries it over a loss plateau at the smallest subsets"""
        rng = np.random.default_rng(0)
        dataset = Dataset(rng.random((30, 2)))
        problem = Problem(dataset, Loss([objective.Preserve(metric.hull)]),
                          epsilon=1e-6)
        results = Solver(Greedy(seed=0, start=3))(problem)
        self.assertLessEqual(float(problem.loss(results.subset)), 1e-6)
        with self.assertRaises(ValueError):
            Greedy(start=0)

    def testResizeStop(self):
        """Test that returning False stops a variable run at any point"""
        problem = self.scriptedProblem()
        full = Solver(Greedy(seed=0))(problem)
        for limit in range(1, len(full.losses)):
            stopped = []
            def callback(results):
                stopped.append(results.losses[-1])
                return len(stopped) < limit
            Solver(Greedy(seed=0))(problem, callback=callback)
            self.assertEqual(len(stopped), limit)

    def testVariableEvaluations(self):
        """Test that a variable size run declares no evaluation count"""
        self.assertIsNone(Greedy().evaluations(self.scriptedProblem()))

class TestAnnealing(AlgorithmTestCase):
    """
    Test the simulated annealing algorithm
    """

    def testBoundaries(self):
        """Test that a cooling share outside 0 to 1 raises a ValueError"""
        for cooling in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                Annealing(cooling=cooling)

    def testDeclaredEvaluations(self):
        """Test that the declared evaluations match a run's actual count"""
        algorithm = Annealing(cooling=0.5, seed=0)
        losses = []
        algorithm(self.problem, lambda _, loss: losses.append(loss) or True)
        self.assertEqual(algorithm.evaluations(self.problem), len(losses))

    def testScales(self):
        """Test that the temperature schedule scales with the problem size"""
        algorithm = Annealing(cooling=0.5)
        double = Problem(Dataset(np.zeros((40, 3))), self.loss, size=5)
        self.assertGreater(algorithm.evaluations(double),
                           algorithm.evaluations(self.problem))

    def testSeed(self):
        """Test that a seed reproduces a run and different seeds differ"""
        algorithm = Annealing(cooling=0.5, seed=3)
        first, repeat, other = [], [], []
        algorithm(self.problem, lambda _, loss: first.append(loss) or True)
        algorithm(self.problem, lambda _, loss: repeat.append(loss) or True)
        Annealing(cooling=0.5, seed=4)(
            self.problem, lambda _, loss: other.append(loss) or True
        )
        self.assertEqual(first, repeat)
        self.assertNotEqual(first, other)

    def testStop(self):
        """Test that the run ends as soon as the callback returns False"""
        for limit in (1, 3): # stop on the start subset, then inside a swap
            losses = []
            Annealing(cooling=0.5, seed=0)(
                self.problem,
                lambda _, loss: losses.append(loss) or len(losses) < limit
            )
            self.assertEqual(len(losses), limit)

    def testImproves(self):
        """Test that the best subset found beats the random starting subset"""
        results = Solver(Annealing(cooling=0.5, seed=0))(self.problem)
        self.assertLess(results.loss, results.losses[0])
        self.assertEqual(len(results.subset), self.problem.size)

class TestGenetic(AlgorithmTestCase):
    """
    Test the genetic algorithm
    """

    def testBoundaries(self):
        """Test that too few subsets or generations raise a ValueError"""
        with self.assertRaises(ValueError):
            Genetic(population=1)
        with self.assertRaises(ValueError):
            Genetic(generations=0)

    def testDeclaredEvaluations(self):
        """Test that the declared evaluations match a run's actual count"""
        algorithm = Genetic(population=5, generations=3, seed=0)
        losses = []
        algorithm(self.problem, lambda _, loss: losses.append(loss) or True)
        self.assertEqual(algorithm.evaluations, len(losses))

    def testSeed(self):
        """Test that a seed reproduces a run and different seeds differ"""
        algorithm = Genetic(population=5, generations=3, seed=3)
        first, repeat, other = [], [], []
        algorithm(self.problem, lambda _, loss: first.append(loss) or True)
        algorithm(self.problem, lambda _, loss: repeat.append(loss) or True)
        Genetic(population=5, generations=3, seed=4)(
            self.problem, lambda _, loss: other.append(loss) or True
        )
        self.assertEqual(first, repeat)
        self.assertNotEqual(first, other)

    def testStop(self):
        """Test that the run ends as soon as the callback returns False"""
        for limit in (1, 8): # stop in the start population, then on a child
            losses = []
            Genetic(population=5, generations=3, seed=0)(
                self.problem,
                lambda _, loss: losses.append(loss) or len(losses) < limit
            )
            self.assertEqual(len(losses), limit)

    def testImproves(self):
        """Test that breeding beats the best of the starting population"""
        results = Solver(Genetic(population=10, generations=20, seed=0))(
            self.problem
        )
        self.assertLess(results.loss, min(results.losses[:10]))
        self.assertEqual(len(results.subset), self.problem.size)

@unittest.skipUnless(GUROBI, "gurobipy is not installed")
class TestGreedyCompiled(unittest.TestCase):
    """
    Test the compiled path of the greedy algorithm
    """

    def setUp(self):
        """Create a one hot problem the C coverage objective can bind"""
        rng = np.random.default_rng(3)
        self.dataset = Dataset((rng.random((40, 8)) < 0.2).astype(float))
        self.loss = Loss([objective.DiscreteCoverage()])
        self.problem = Problem(self.dataset, self.loss, size=6)

    def testParity(self):
        """Test that the compiled sweep makes the Python sweep's choices"""
        for seed in range(3):
            python = Solver(Greedy(seed=seed))(self.problem, log=False,
                                               calibrate=False)
            compiled = Solver(Greedy(seed=seed, compiled=True))(
                self.problem, log=False, calibrate=False)
            self.assertEqual(compiled.loss, python.loss)
            np.testing.assert_array_equal(compiled.subset.indicator,
                                          python.subset.indicator)

    def testScalarized(self):
        """Test weighted, bounded Chebyshev blends against the Loss"""
        loss = Loss([objective.DiscreteCoverage(),
                     objective.DiscreteCoverage()],
                    scalarization.Chebyshev([2.0, 0.5]),
                    utopia=[0.0, 0.0], nadir=[1.0, 2.0])
        problem = Problem(self.dataset, loss, size=6)
        results = Solver(Greedy(seed=7, compiled=True))(
            problem, log=False, calibrate=False)
        self.assertAlmostEqual(results.loss, float(loss(results.subset)),
                               places=12)

    def testBlend(self):
        """Test the experiments' three term blend against the Python
        sweep: preserve range and mean on the data, coverage one hot"""
        rng = np.random.default_rng(11)
        dataset = Dataset(rng.uniform(0.0, 5.0, size=(50, 3)))
        encoded = np.zeros((50, 6))
        bins = np.minimum((dataset["data"][:, 0] * 1.2).astype(int), 5)
        encoded[np.arange(50), bins] = 1.0
        dataset["encoded"] = encoded
        loss = Loss([objective.Preserve(metric.range),
                     objective.Preserve(metric.mean),
                     objective.DiscreteCoverage(on="encoded")],
                    scalarization.WeightedSum([1.0, 1.0, 1.0]))
        problem = Problem(dataset, loss, size=6)
        python = Solver(Greedy(seed=2))(problem, log=False,
                                        calibrate=False)
        compiled = Solver(Greedy(seed=2, compiled=True))(
            problem, log=False, calibrate=False)
        self.assertAlmostEqual(compiled.loss, python.loss, places=10)

    def testVariableRaises(self):
        """Test that a variable size problem refuses the compiled path"""
        problem = Problem(self.dataset, self.loss, epsilon=0.5)
        with self.assertRaisesRegex(ValueError, "fixed size"):
            Greedy(compiled=True)(problem, lambda subset, loss: True)


class TestGurobi(unittest.TestCase):
    """
    Test the Gurobi optimization algorithm
    """

    def setUp(self):
        """Create a test problem small enough to brute force every subset"""
        rng = np.random.default_rng(0)
        self.dataset = Dataset(rng.normal(size=(10, 2)))
        self.loss = Loss([objective.Preserve(metric.mean)])
        self.problem = Problem(self.dataset, self.loss, size=3)

    def bruteForce(self, problem):
        """The minimum loss over every possible subset, by exhaustive search"""
        length = len(problem.dataset)
        best = np.inf
        for members in itertools.combinations(range(length), problem.size):
            indicator = np.isin(np.arange(length), members)
            loss = float(problem.loss(Subset(problem.dataset, indicator)))
            best = min(best, loss)
        return best

    def testOptimal(self):
        """Test that the solve finds the exact brute force minimum loss"""
        results = Solver(Gurobi(tolerance=0, seed=0))(
            self.problem, calibrate=False)
        self.assertAlmostEqual(results.loss, self.bruteForce(self.problem))

    def testTimeLimit(self):
        """Test that a time limited solve still reports a valid subset"""
        results = Solver(Gurobi(timeLimit=10, seed=0))(self.problem)
        self.assertEqual(int(results.subset.indicator.sum()),
                         self.problem.size)

    def testTimeLimitPositive(self):
        """Test that a non positive time limit is rejected"""
        with self.assertRaises(ValueError):
            Gurobi(timeLimit=0)

    def testWeighted(self):
        """Test that weighted objectives solve to the brute force minimum"""
        loss = Loss(
            [objective.Preserve(metric.mean), objective.Preserve(metric.mean)],
            scalarization.WeightedSum([2.0, 0.5])
        )
        problem = Problem(self.dataset, loss, size=3)
        results = Solver(Gurobi(tolerance=0))(problem, calibrate=False)
        self.assertAlmostEqual(results.loss, self.bruteForce(problem))

    def testChebyshev(self):
        """Test that a Chebyshev blend solves to the brute force minimum"""
        loss = Loss(
            [objective.Preserve(metric.mean), objective.Preserve(metric.mean)],
            scalarization.Chebyshev([2.0, 0.5])
        )
        problem = Problem(self.dataset, loss, size=3)
        results = Solver(Gurobi(tolerance=0))(problem, calibrate=False)
        self.assertAlmostEqual(results.loss, self.bruteForce(problem))

    def testRange(self):
        """Test that preserving the range solves to the brute force minimum"""
        loss = Loss([objective.Preserve(metric.range)])
        problem = Problem(self.dataset, loss, size=3)
        results = Solver(Gurobi(tolerance=0))(problem, calibrate=False)
        self.assertAlmostEqual(results.loss, self.bruteForce(problem))

    def testLinearMetrics(self):
        """Test that preserving sum, max and min solve to the brute force
        minimum"""
        for preserved in (metric.sum, metric.max, metric.min):
            loss = Loss([objective.Preserve(preserved)])
            problem = Problem(self.dataset, loss, size=3)
            results = Solver(Gurobi(tolerance=0))(problem, calibrate=False)
            self.assertAlmostEqual(results.loss, self.bruteForce(problem),
                                   msg=preserved.__name__)

    def testVariance(self):
        """Test that preserving the variance solves to the brute force
        minimum"""
        loss = Loss([objective.Preserve(metric.variance)])
        problem = Problem(self.dataset, loss, size=3)
        results = Solver(Gurobi(tolerance=0))(problem, calibrate=False)
        self.assertAlmostEqual(results.loss, self.bruteForce(problem))

    def testCrossings(self):
        """Test that minimizing crossings solves to the brute force minimum"""
        loss = Loss([objective.Crossings()])
        problem = Problem(self.dataset, loss, size=3)
        results = Solver(Gurobi(tolerance=0))(problem, calibrate=False)
        self.assertAlmostEqual(results.loss, self.bruteForce(problem))

    def testRangeSigns(self):
        """Test the range encoding on negative, straddling and positive
        data, where naive selected-extreme encodings break on signs"""
        rng = np.random.default_rng(2)
        for shift in (-10.0, 0.0, 10.0):
            data = rng.normal(size=(10, 2)) + shift
            problem = Problem(Dataset(data),
                              Loss([objective.Preserve(metric.range)]),
                              size=3)
            results = Solver(Gurobi(tolerance=0))(
                problem, calibrate=False)
            self.assertAlmostEqual(results.loss, self.bruteForce(problem),
                                   msg=f"shifted by {shift}")

    def testCoverage(self):
        """Test that discrete coverage solves to the brute force minimum"""
        rng = np.random.default_rng(0)
        dataset = Dataset(rng.normal(size=(10, 2)))
        dataset.root.discretize(bins=3).encode(name="bins")
        loss = Loss([objective.DiscreteCoverage(on="bins")])
        problem = Problem(dataset, loss, size=3)
        results = Solver(Gurobi(tolerance=0))(problem, calibrate=False)
        self.assertAlmostEqual(results.loss, self.bruteForce(problem))

    def testExperimentBlend(self):
        """Test the experiments' mean, range and coverage blend solves
        to the brute force minimum"""
        rng = np.random.default_rng(1)
        dataset = Dataset(rng.normal(size=(10, 2)))
        dataset.root.discretize(bins=3).encode(name="bins")
        loss = Loss([objective.Preserve(metric.mean),
                     objective.Preserve(metric.range),
                     objective.DiscreteCoverage(on="bins")],
                    scalarization.WeightedSum([1.0, 1.0, 1.0]))
        problem = Problem(dataset, loss, size=3)
        results = Solver(Gurobi(tolerance=0))(problem, calibrate=False)
        self.assertAlmostEqual(results.loss, self.bruteForce(problem))

    def testNormalized(self):
        """Test that a normalized loss solves to the brute force minimum,
        including through the negative values a tight utopia allows"""
        loss = Loss(
            [objective.Preserve(metric.mean), objective.Preserve(metric.mean)],
            scalarization.Chebyshev(),
            utopia=[0.1, 0.5], # above the true optima: fractions go negative
            nadir=[2.0, 4.0]
        )
        problem = Problem(self.dataset, loss, size=3)
        results = Solver(Gurobi(tolerance=0))(problem)
        self.assertAlmostEqual(results.loss, self.bruteForce(problem))

    def testChebyshevNegative(self):
        """Test that the Chebyshev bound admits a negative optimum"""
        with gurobipy.Env(params={"OutputFlag": 0}) as environment, \
             gurobipy.Model(env=environment) as model:
            expression = model.addVar(lb=-4.0, ub=-2.0) # a negative loss
            bound = scalarization.Chebyshev().mip(model, [expression])
            model.setObjective(bound)
            model.optimize()
            self.assertEqual(model.ObjVal, -4.0)

    def testNoEncoding(self):
        """Test that every objective without an encoding is named in the error"""
        loss = Loss([objective.Distinctness(), objective.EnergyDistance()])
        problem = Problem(self.dataset, loss, 3)
        with self.assertRaisesRegex(ValueError, "Distinctness, EnergyDistance"):
            Solver(Gurobi())(problem, calibrate=False)

    def testToleranceBoundary(self):
        """Test that a negative tolerance raises a ValueError"""
        with self.assertRaises(ValueError):
            Gurobi(tolerance=-1.0)

    def testStop(self):
        """Test that the solve terminates when the callback returns False"""
        results = Solver(Gurobi(seed=0))(self.problem, callback=lambda _: False)
        self.assertEqual(results._status, "stopped")
        self.assertGreaterEqual(len(results.losses), 1)

    def testStopMidSolve(self):
        """Test that stop interrupts a grinding solve from another thread"""
        rng = np.random.default_rng(0)
        problem = Problem(Dataset(rng.normal(size=(1000, 2))),
                          Loss([objective.Preserve(metric.mean)]), 10)
        gurobi = Gurobi(tolerance=0, seed=0) # grinds its zero proof bound

        started = threading.Event()
        def onStep(results):
            started.set()
            return True # the stop arrives from the side, not the callback
        worker = threading.Thread(target=Solver(gurobi), args=(problem,),
                                  kwargs={"callback": onStep}, daemon=True)
        worker.start()
        self.assertTrue(started.wait(timeout=10)) # the first incumbent
        gurobi.stop()
        worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        gurobi.stop() # after the solve, with no model, stop is a no-op

    def testStopBeforeSolve(self):
        """Test that a stop before optimization begins is safely ignored:
        gurobi drops a terminate request that arrives before optimize"""
        gurobi = Gurobi(tolerance=0, seed=0)
        mean = objective.Preserve(metric.mean)
        class StopsDuringMip:
            """Stops the solve while building, before optimization begins"""
            def __call__(self, subset):
                return mean(subset)
            def mip(self, model, z, dataset, size):
                gurobi.stop()
                return mean.mip(model, z, dataset, size)
        problem = Problem(self.dataset, Loss([StopsDuringMip()]), 3)
        results = Solver(gurobi)(problem)
        self.assertEqual(results._status, "finished")
        self.assertAlmostEqual(results.loss, self.bruteForce(problem))

class TestGurobiMissing(unittest.TestCase):
    """
    Test the Gurobi algorithm when gurobipy is not installed
    """

    def testRequiresGurobipy(self):
        """Test that the module and constructor degrade without gurobipy"""
        state = dict(vars(algorithm)) # the original classes, restored so that
        self.addCleanup(vars(algorithm).update, state) # identities also hold
        with mock.patch.dict(sys.modules, {"gurobipy": None}):
            importlib.reload(algorithm) # import falls back to gp = None
            with self.assertRaises(ImportError):
                algorithm.Gurobi()


if __name__ == "__main__":
    unittest.main()
