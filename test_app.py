"""Basic tests for the two separate analysis pipelines.
Run with: py -m unittest test_app.py
"""
import unittest
import numpy as np
from app import analyze_single_condition, analyze_interleaved_conditions


def make_trial(number, condition=None):
    # Small artificial trial: 1 ms samples, odor ON at 1000 ms,
    # odor OFF at 3000 ms, trial end at 12000 ms.
    signal = np.zeros(12001, dtype=int)
    signal[[1100, 2500, 3500, 5000]] = 1
    signal[[1101, 2501, 3501, 5001]] = 0
    trial = {
        "AnalogData": {"SampleInterval": 1.0, "Button": {"Btn1": signal}},
        "BehavioralCodes": {
            "CodeNumbers": np.array([23, 24, 27, 18]),
            "CodeTimes": np.array([1000, 3000, 3200, 12000]),
        },
    }
    if condition is not None:
        trial["Condition"] = condition
    return trial


class TestAnalysisPipelines(unittest.TestCase):
    def test_single_condition_pipeline(self):
        data = {"Trial1": make_trial(1), "Trial2": make_trial(2)}
        trials = analyze_single_condition(data, ["Trial1", "Trial2"], 1, 2)
        self.assertEqual(len(trials), 2)
        self.assertEqual(trials[0]["lick_count"], 4)  # ON to trial end minus 2 s ITI
        self.assertEqual(trials[0]["anticipatory_count"], 2)  # ON to OFF
        self.assertEqual(trials[0]["reward_count"], 1)

    def test_interleaved_pipeline(self):
        data = {"Trial1": make_trial(1, 1), "Trial2": make_trial(2, 2)}
        trials = analyze_interleaved_conditions(data, ["Trial1", "Trial2"], [1, 2], 2)
        self.assertEqual([t["condition"] for t in trials], [1, 2])
        self.assertEqual(trials[0]["anticipatory_count"], 2)
        self.assertEqual(trials[0]["lick_count"], 2)  # OFF to trial end minus ITI
        self.assertEqual(trials[0]["reward_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
