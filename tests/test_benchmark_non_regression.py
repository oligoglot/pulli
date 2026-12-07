#!/usr/bin/env python3
"""
Automated Non-Regression Unit Test Suite for Project Pulli & ValiMeli
====================================================================
Integrates the Golden-216 In-The-Wild benchmark into unittest discovery,
guaranteeing that every build and test pass strictly preserves accuracy
on established words, vocatives, idioms, and phrases across all 8 Indic languages.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import unittest
import time

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(WORKSPACE_DIR, "src")
SCRIPTS_DIR = os.path.join(WORKSPACE_DIR, "scripts")

sys.path.insert(0, SRC_DIR)
sys.path.insert(0, SCRIPTS_DIR)

from pulli.pipeline import PulliProductionEngine
from run_automated_regression_gate import (
    load_golden_216_suite,
    load_pulli_5k_suite,
    run_evaluation,
    load_baseline_data,
    save_baseline_data
)

class TestBenchmarkNonRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Initialise production engine (Tier-1 + Morph + Overlay)
        t0 = time.perf_counter()
        cls.engine = PulliProductionEngine(enable_neural=False)
        cls.init_ms = (time.perf_counter() - t0) * 1000.0

        # Load Golden-216 suite
        cls.golden_items = load_golden_216_suite()
        cls.baseline = load_baseline_data("golden", "tier1")

        # If no baseline exists yet, generate and save the current state
        if not cls.baseline:
            initial_summary = run_evaluation(cls.engine, cls.golden_items, {})
            save_baseline_data("golden", "tier1", initial_summary)
            cls.baseline = load_baseline_data("golden", "tier1")

    def test_golden_216_no_regressions(self):
        """
        Validates that NO word or phrase that was previously working in the
        Golden-216 benchmark has broken or degraded.
        """
        summary = run_evaluation(self.engine, self.golden_items, self.baseline)
        regressions = summary["regressions"]

        if regressions:
            error_details = []
            for r in regressions:
                error_details.append(
                    f"[{r['lang_code']}] '{r['roman']}': expected '{r['target']}', "
                    f"baseline '{r['baseline_pred']}', corrupted to '{r['current_pred']}'"
                )
            reg_msg = "\n  • ".join(error_details)
            self.fail(f"Detected {len(regressions)} regressions on Golden-216 benchmark:\n  • {reg_msg}")

        self.assertEqual(
            len(regressions), 0,
            f"Zero regressions allowed. Found {len(regressions)} broken items."
        )
        self.assertGreaterEqual(
            summary["delta_accuracy"], 0.0,
            f"Accuracy must not degrade (Δ = {summary['delta_accuracy']:+.2f} pp)"
        )

    def test_execution_speed_under_budget(self):
        """Ensures evaluating the 216 benchmark items takes under 500ms on CPU."""
        t0 = time.perf_counter()
        _ = run_evaluation(self.engine, self.golden_items, self.baseline)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 500.0, f"Benchmark evaluation too slow: {elapsed_ms:.1f}ms")

if __name__ == "__main__":
    unittest.main()
