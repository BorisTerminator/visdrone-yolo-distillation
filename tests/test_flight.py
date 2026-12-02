import math
import unittest

from flight.simulate import controller, simulate


class FlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stabilize = staticmethod(cls.enterClassContext(controller()))

    def test_roll_correction_is_in_the_right_direction(self):
        front_left, front_right, rear_right, rear_left = self.stabilize(
            (0.2, 0, 0, 0, 0, 0), 0.5,
        )
        self.assertAlmostEqual(front_left, rear_left)
        self.assertAlmostEqual(front_right, rear_right)
        self.assertLess(front_left, front_right)

    def test_bad_sensor_sample_or_disarm_produces_zero_thrust(self):
        for state, enabled in (((math.nan, 0, 0, 0, 0, 0), True), ((0,) * 6, False)):
            with self.subTest(state=state, enabled=enabled):
                self.assertEqual(self.stabilize(state, 0.5, enabled), (0,) * 4)

    def test_sim_relevels_after_perturbation_and_holds_height(self):
        summary, _ = simulate(self.stabilize)
        self.assertGreater(summary["post_disturbance_peak_tilt_deg"], 6)
        self.assertLess(summary["final_tilt_deg"], 1)
        self.assertLess(summary["height_rmse_m"], 0.1)
        self.assertGreaterEqual(summary["min_motor_command"], 0)
        self.assertLessEqual(summary["max_motor_command"], 1)
