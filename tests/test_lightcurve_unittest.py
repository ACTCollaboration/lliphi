import concurrent.futures as cf
import time
import unittest
from pathlib import Path
import sys
import copy

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
import lliphi


class LightCurveEnsembleNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Replace path with the actual path to your data directory
        parent_dir = Path(__file__).resolve().parent.parent
        cls.data_dir = parent_dir / "tests" / "test_curves"
        
    def _measure_execution_time(self, executor_cls, func):
        start_time = time.perf_counter()
        with executor_cls(max_workers=16) as executor:
            result = func(executor)
        elapsed = time.perf_counter() - start_time
        self.assertGreater(elapsed, 0.0)
        return result, elapsed

    
    # Non-parallel tests
    def test_from_path_and_simulate_without_parallelization(self):
        """Test loading lightcurves from a directory and simulating them without 
        parallelization.
        """
        start_time = time.perf_counter()
        ensemble = lliphi.LightCurveEnsemble.from_path(self.data_dir,
                                                       align=False)
        simulated = ensemble.simulate(rseed_hash=42)
        elapsed = time.perf_counter() - start_time

        # Make sure the lightcurves are loaded correctly
        self.assertGreater(len(ensemble.lightcurve), 1)
        self.assertTrue(all(isinstance(lc_obj, lliphi.LightCurve) or lc_obj is None for lc_obj in 
                            ensemble.lightcurve))
        self.assertIsInstance(simulated, lliphi.LightCurveEnsemble)

        # Check shape of simulated lightcurves
        self.assertLessEqual(len(simulated.lightcurve), len(ensemble.lightcurve))
        # Should this be Equal or LessEqual? Do we add toggle so that simulate() 
        # doesn't drop lightcurves with None? 
        for i in range(len(simulated.lightcurve)):
            # self.assertEqual(simulated.lightcurve[i].t.shape, 
            #                  ensemble.lightcurve[i].t.shape)
            # self.assertEqual(simulated.lightcurve[i].f.shape, 
            #                  ensemble.lightcurve[i].f.shape)
            if simulated.lightcurve[i] is None:
                continue
            self.assertEqual(simulated.lightcurve[i].t.shape, 
                             simulated.lightcurve[i].f.shape)
            if ensemble.lightcurve[i].t.shape[0] <= 5:
                continue
            self.assertGreaterEqual(simulated.lightcurve[i].t.shape[0], 1)
            self.assertGreaterEqual(ensemble.lightcurve[i].t.shape[0], 1)

        print(f"Non-parallel from_path + simulate elapsed: {elapsed:.3f}s")
        
    def test_simulate_in_place_updates_the_original_ensemble(self):
        """Test that simulating in place modifies the original ensemble's 
        lightcurves.
        """
        start_time = time.perf_counter()
        ensemble = lliphi.LightCurveEnsemble.from_path(self.data_dir, align=False)
        original_flux = ensemble.lightcurve[0].f.copy()

        returned = ensemble.simulate(rseed_hash=42, in_place=True)
        elapsed = time.perf_counter() - start_time

        self.assertIs(returned, ensemble)
        self.assertEqual(ensemble.lightcurve[0].f.shape, original_flux.shape)
        self.assertFalse(np.allclose(ensemble.lightcurve[0].f, original_flux))
        print(f"Non-parallel in-place simulate elapsed: {elapsed:.3f}s")
    
    def test_simulate_n_realisations(self):
        """Test simulating multiple realisations of lightcurves in the ensemble 
        without parallelization.
        """
        start_time = time.perf_counter()
        ensemble = lliphi.LightCurveEnsemble.from_path(self.data_dir, align=False)

        n_realisations = 3
        simulated = ensemble.simulate(rseed_hash=42, n_realisation=n_realisations)
        elapsed = time.perf_counter() - start_time

        self.assertIsInstance(simulated, list)
        self.assertEqual(len(simulated), n_realisations)
        for ens in simulated:
            self.assertIsInstance(ens, lliphi.LightCurveEnsemble)
            self.assertEqual(len(ens.lightcurve), len(ensemble.lightcurve))
            for i in range(len(ens.lightcurve)):
                if ens.lightcurve[i] is None:
                    continue
                if ens.lightcurve[i].t.shape[0] == 0:
                    continue
                self.assertEqual(ens.lightcurve[i].t.shape[0], 
                                 ensemble.lightcurve[i].t.shape[0])
                self.assertEqual(ens.lightcurve[i].f.shape[0], 
                                 ensemble.lightcurve[i].f.shape[0])
                self.assertFalse(np.allclose(ens.lightcurve[i].f, 
                                             ensemble.lightcurve[i].f))
        self.assertFalse(np.allclose(simulated[0].lightcurve[0].f,
                                     simulated[1].lightcurve[0].f))
            
        print(f"Non-parallel simulate with {n_realisations} realisations elapsed: {elapsed:.3f}s")
    
    def test_bin(self):
        """Test binning of lightcurves in the ensemble without parallelization.
        """
        start_time = time.perf_counter()
        ensemble = lliphi.LightCurveEnsemble.from_path(self.data_dir, align=False)

        binned = ensemble.bin(bin_width=10)
        elapsed = time.perf_counter() - start_time

        self.assertIsInstance(binned, lliphi.LightCurveEnsemble)
        for i in range(len(binned.lightcurve)):
            # if binned.lightcurve[i] is None:
            #     continue
            self.assertLessEqual(binned.lightcurve[i].t.size, 
                                 ensemble.lightcurve[i].t.size)
        print(f"Non-parallel bin elapsed: {elapsed:.3f}s")

    def test_bin_in_place(self):
        """Test that binning in place modifies the original ensemble's 
        lightcurves."""

        start_time = time.perf_counter()
        ensemble = lliphi.LightCurveEnsemble.from_path(self.data_dir, align=False)
        original_flux = copy.deepcopy(ensemble)
        returned = ensemble.bin(bin_width=10, in_place=True)
        elapsed = time.perf_counter() - start_time

        self.assertIs(returned, ensemble)
        for i in range(len(ensemble.lightcurve)):
            if ensemble.lightcurve[i] is None:
                continue
            self.assertLessEqual(ensemble.lightcurve[i].t.size, 
                                 original_flux.lightcurve[i].t.size)
        print(f"Non-parallel in-place bin elapsed: {elapsed:.3f}s")

    def test_spline_filter(self):
        """Test spline filtering of lightcurves in the ensemble without 
        parallelization."""
        start_time = time.perf_counter()
        ensemble = lliphi.LightCurveEnsemble.from_path(self.data_dir, align=False)

        filtered = ensemble.spline_filter(1)
        elapsed = time.perf_counter() - start_time
        self.assertIsInstance(filtered, lliphi.LightCurveEnsemble)
        self.assertLessEqual(len(filtered.lightcurve), len(ensemble.lightcurve))
            
        print(f"Non-parallel spline_filter elapsed: {elapsed:.3f}s")
    

    # ProcessPoolExecutor and ThreadPoolExecutor tests
    def test_from_path_with_process_pool_executor(self):
        """Test loading lightcurves from a directory using ProcessPoolExecutor 
        and measure the execution time."""
        def load_with_executor(executor):
            return lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )

        ensemble, elapsed = self._measure_execution_time(
            cf.ProcessPoolExecutor, load_with_executor
        )
        self.assertGreater(len(ensemble.lightcurve), 1)
        self.assertTrue(all(isinstance(item, lliphi.LightCurve) for item in ensemble.lightcurve))
        print(f"ProcessPoolExecutor from_path elapsed: {elapsed:.3f}s")
    
    def test_from_path_with_thread_pool_executor(self):
        """Test loading lightcurves from a directory using ThreadPoolExecutor
        and measure the execution time."""
        def load_with_executor(executor):
            return lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )

        ensemble, elapsed = self._measure_execution_time(
            cf.ThreadPoolExecutor, load_with_executor
        )
        self.assertGreater(len(ensemble.lightcurve), 1)
        self.assertTrue(all(isinstance(item, lliphi.LightCurve) for item in ensemble.lightcurve))
        print(f"ThreadPoolExecutor from_path elapsed: {elapsed:.3f}s")
    
    def test_simulate_with_process_pool_executor(self):
        """Test simulating lightcurves using ProcessPoolExecutor and measure the
        execution time."""
        def simulate_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.simulate(rseed_hash=42), len(ensemble.lightcurve)

        simulated_and_count, elapsed = self._measure_execution_time(
            cf.ProcessPoolExecutor, simulate_with_executor
        )
        simulated, initial_count = simulated_and_count
        self.assertIsInstance(simulated, lliphi.LightCurveEnsemble)
        self.assertGreater(len(simulated.lightcurve), 0)
        self.assertLessEqual(len(simulated.lightcurve), initial_count)
        print(f"ProcessPoolExecutor simulate elapsed: {elapsed:.3f}s")

    def test_simulate_with_thread_pool_executor(self):
        """Test simulating lightcurves using ThreadPoolExecutor and measure the
        execution time."""
        def simulate_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.simulate(rseed_hash=42), len(ensemble.lightcurve)

        simulated_and_count, elapsed = self._measure_execution_time(
            cf.ThreadPoolExecutor, simulate_with_executor
        )
        simulated, initial_count = simulated_and_count
        self.assertIsInstance(simulated, lliphi.LightCurveEnsemble)
        self.assertGreater(len(simulated.lightcurve), 0)
        self.assertLessEqual(len(simulated.lightcurve), initial_count)
        print(f"ThreadPoolExecutor simulate elapsed: {elapsed:.3f}s")

    def test_simulate_in_place_with_process_pool_executor(self):
        """Test simulating lightcurves in place using ProcessPoolExecutor and 
        measure the execution time."""
        def simulate_in_place_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.simulate(rseed_hash=42, in_place=True)

        simulated, elapsed = self._measure_execution_time(
            cf.ProcessPoolExecutor, simulate_in_place_with_executor
        )
        self.assertIsInstance(simulated, lliphi.LightCurveEnsemble)
        self.assertGreater(len(simulated.lightcurve), 0)
        print(f"ProcessPoolExecutor in-place simulate elapsed: {elapsed:.3f}s")

    def test_simulate_in_place_with_thread_pool_executor(self):
        """Test simulating lightcurves in place using ThreadPoolExecutor and 
        measure the execution time."""
        def simulate_in_place_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.simulate(rseed_hash=42, in_place=True)

        simulated, elapsed = self._measure_execution_time(
            cf.ThreadPoolExecutor, simulate_in_place_with_executor
        )
        self.assertIsInstance(simulated, lliphi.LightCurveEnsemble)
        self.assertGreater(len(simulated.lightcurve), 0)
        print(f"ThreadPoolExecutor in-place simulate elapsed: {elapsed:.3f}s")
    
    def test_simulate_n_realisations_with_process_pool_executor(self):
        """Test simulating multiple realisations of lightcurves using 
        ProcessPoolExecutor and measure the execution time."""
        n_realisations = 3
        def simulate_n_realisations_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.simulate(rseed_hash=42, n_realisation=n_realisations)

        simulated, elapsed = self._measure_execution_time(
            cf.ProcessPoolExecutor, simulate_n_realisations_with_executor
        )

        self.assertIsInstance(simulated, list)
        self.assertEqual(len(simulated), n_realisations)
        for ens in simulated:
            self.assertIsInstance(ens, lliphi.LightCurveEnsemble)
        print(f"ProcessPoolExecutor simulate with n_realisations elapsed: {elapsed:.3f}s")
    
    def test_simulate_n_realisations_with_thread_pool_executor(self):
        """Test simulating multiple realisations of lightcurves using 
        ThreadPoolExecutor and measure the execution time."""
        n_realisations = 3
        def simulate_n_realisations_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.simulate(rseed_hash=42, n_realisation=n_realisations)

        simulated, elapsed = self._measure_execution_time(
            cf.ThreadPoolExecutor, simulate_n_realisations_with_executor
        )

        self.assertIsInstance(simulated, list)
        self.assertEqual(len(simulated), n_realisations)
        for ens in simulated:
            self.assertIsInstance(ens, lliphi.LightCurveEnsemble)
        print(f"ThreadPoolExecutor simulate with n_realisations elapsed: {elapsed:.3f}s")

    
    def test_bin_with_process_pool_executor(self):
        """Test binning lightcurves using ProcessPoolExecutor and measure the
        execution time."""
        def bin_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.bin(bin_width=10)

        binned, elapsed = self._measure_execution_time(
            cf.ProcessPoolExecutor, bin_with_executor
        )
        self.assertIsInstance(binned, lliphi.LightCurveEnsemble)
        self.assertGreater(len(binned.lightcurve), 0)
        self.assertTrue(all(isinstance(item, lliphi.LightCurve) for \
                        item in binned.lightcurve))
        print(f"ProcessPoolExecutor bin elapsed: {elapsed:.3f}s")
    
    def test_bin_with_thread_pool_executor(self):
        """Test binning lightcurves using ThreadPoolExecutor and measure the
        execution time.""" 
        def bin_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.bin(bin_width=10)

        binned, elapsed = self._measure_execution_time(
            cf.ThreadPoolExecutor, bin_with_executor
        )
        self.assertIsInstance(binned, lliphi.LightCurveEnsemble)
        self.assertGreater(len(binned.lightcurve), 0)
        self.assertTrue(all(isinstance(item, lliphi.LightCurve) \
                        for item in binned.lightcurve))
        print(f"ThreadPoolExecutor bin elapsed: {elapsed:.3f}s")
    
    def test_spline_filter_with_process_pool_executor(self):
        def spline_filter_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.spline_filter(1)

        filtered, elapsed = self._measure_execution_time(
            cf.ProcessPoolExecutor, spline_filter_with_executor
        )
        self.assertIsInstance(filtered, lliphi.LightCurveEnsemble)
        self.assertGreater(len(filtered.lightcurve), 0)
        self.assertTrue(all(item is None or isinstance(item, lliphi.LightCurve) for item in filtered.lightcurve))
        print(f"ProcessPoolExecutor spline_filter elapsed: {elapsed:.3f}s")

    def test_spline_filter_with_thread_pool_executor(self):
        def spline_filter_with_executor(executor):
            ensemble = lliphi.LightCurveEnsemble.from_path(
                self.data_dir, align=False, executor=executor
            )
            return ensemble.spline_filter(1)

        filtered, elapsed = self._measure_execution_time(
            cf.ThreadPoolExecutor, spline_filter_with_executor
        )
        self.assertIsInstance(filtered, lliphi.LightCurveEnsemble)
        self.assertGreater(len(filtered.lightcurve), 0)
        self.assertTrue(all(item is None or isinstance(item, lliphi.LightCurve) for item in filtered.lightcurve))
        print(f"ThreadPoolExecutor spline_filter elapsed: {elapsed:.3f}s")

    def test_executors_are_supported_for_parallel_loading_and_simulation(self):
        for executor_cls in (cf.ThreadPoolExecutor, cf.ProcessPoolExecutor):
            with self.subTest(executor=executor_cls.__name__):
                with executor_cls(max_workers=2) as executor:
                    ensemble = lliphi.LightCurveEnsemble.from_path(
                        self.data_dir, align=False, executor=executor
                    )
                    simulated = ensemble.simulate(rseed_hash=42)

                    self.assertLessEqual(len(simulated.lightcurve),
                                         len(ensemble.lightcurve))
                    self.assertTrue(all(item is None or \
                                    isinstance(item, lliphi.LightCurve) \
                                    for item in simulated.lightcurve))
    


if __name__ == "__main__":
    unittest.main()
