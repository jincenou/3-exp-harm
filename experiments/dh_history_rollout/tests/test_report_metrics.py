"""CPU-only reporting checks; synthetic values, no model or research outputs."""
import math
import unittest

import report_metrics as report


class ReportStatisticsTests(unittest.TestCase):
    def test_effective_log_counts_zero_one_three_and_equal_log_weight(self):
        rows = []
        for log, values in [("log0", [0.0, 0.0]), ("log1", [2.0]), ("log2", [4.0])]:
            for value in values:
                row = dict(research_split="val", reconstruction_step=5000, edit_mode="multi",
                           comparison="A3_minus_A0", region="full", phase="early",
                           burn_in_finished=True, log_token=log)
                row.update({metric: None for metric in report.METRICS})
                row.update(lpips=value, ssim=0.0 if log == "log0" else None,
                           mae=math.nan if log == "log2" else None)
                rows.append(row)
        for result in report.paired_log_statistics(rows):
            self.assertEqual(result["independent_logs"], 3)
            self.assertEqual(result["psnr_independent_logs"], 0)
            self.assertIsNone(result["psnr"])
            self.assertIsNone(result["psnr_low"])
            self.assertEqual(result["psnr_inference_status"], "no_valid_metric_values")
            self.assertEqual(result["ssim_independent_logs"], 1)
            self.assertEqual(result["ssim_paired_frames"], 2)
            self.assertEqual(result["ssim"], 0.0)  # genuine zero is not missing
            self.assertIsNone(result["ssim_low"])
            self.assertEqual(result["ssim_inference_status"], "single_log_descriptive_no_interval")
            self.assertEqual(result["lpips_independent_logs"], 3)
            self.assertEqual(result["lpips_paired_frames"], 4)
            self.assertEqual(result["lpips"], 2.0)  # equal log weights, not frame mean 1.5
            self.assertIsNotNone(result["lpips_low"])
            self.assertEqual(result["mae_independent_logs"], 0)

    def test_missing_and_empty_masks_are_not_zero_errors(self):
        self.assertIsNone(report.region_metric({"available": False, "lpips": 0.0}, "lpips"))
        self.assertIsNone(report.region_metric({"available": False, "pixels": 0, "mae": 0.0}, "mae"))
        self.assertEqual(report.region_metric({"available": True, "mae": 0.0}, "mae"), 0.0)
        missing = {"available": False, "valid_fraction_of_frame": 0.0}
        self.assertIsNone(report.region_metric(missing, "valid_fraction_of_frame"))
        no_valid_flow = {"available": False, "region_pixels": 100, "valid_pixels": 0,
                         "valid_fraction_of_frame": 0.0, "twe_l1": 0.0}
        self.assertEqual(report.region_metric(no_valid_flow, "valid_fraction_of_frame"), 0.0)
        self.assertIsNone(report.region_metric(no_valid_flow, "twe_l1"))

    def test_unavailable_regions_stay_missing_in_paired_and_summary(self):
        base = dict(sequence_id="synthetic", frame_index=4, scene="scene", log_token="log",
                    research_split="val", reconstruction_step=5000, edit_mode="multi",
                    sample_data_token="token", relative_time_s=.4, phase="early", inserted_count=0,
                    feedback_count=1)
        rows = [{**base, "method": method, "metrics": {
            "missing": {"available": False, "mae": 0.0},
            "valid": {"available": True, "mae": 0.0}}} for method in ["A0", "A3"]]
        paired = report.paired_quality(rows)
        self.assertIsNone(next(r for r in paired if r["region"] == "missing")["mae"])
        self.assertEqual(next(r for r in paired if r["region"] == "valid")["mae"], 0.0)
        for result in report.summarize_regions(rows, ["mae"]):
            self.assertEqual(result["mae_count"], 0 if result["region"] == "missing" else 1)
            if result["region"] == "missing":
                self.assertIsNone(result["mae"])


if __name__ == "__main__":
    unittest.main()
