"""Check clustering ingestion, encoding, and isolation of held-out records."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cluster_demo_outc as clustering


class DemoOutcomeClusteringTests(unittest.TestCase):
    def test_date_splits_and_unusable_dates(self):
        dates = ["2024-12-31", "2025-01-01", "2025-03-31", "2025-04-01", "2025-06-30", "2025-07-01", ""]
        splits, audit = clustering.split_reports(pd.DataFrame({"fda_dt": dates}))
        self.assertEqual([list(split.index) for split in splits.values()], [[0], [1, 2], [3, 4]])
        self.assertEqual(audit["after_test_window"], 1)
        self.assertEqual(audit["missing_or_invalid_date"], 1)

    def test_legacy_ages_and_literal_country(self):
        values = dict.fromkeys(clustering.REQUIRED, "")
        values.update(primaryid="0011", caseid="001", reporter_country="NA", age="18", age_cod="MON")
        frame = clustering.load_reports(StringIO(pd.DataFrame([values]).to_csv(index=False)))
        self.assertEqual(frame.loc[0, "primaryid"], "0011")
        self.assertEqual(frame.loc[0, "reporter_country"], "NA")
        self.assertAlmostEqual(frame.loc[0, "age_years"], 1.5)

    def test_unseen_and_missing_categories_have_distinct_bounded_encodings(self):
        fit = pd.DataFrame({"reporter_country": pd.Series(["US", "NA"], dtype="string")})
        encoder = clustering.ReportFeatures(fit, ["reporter_country"])
        held_out = pd.DataFrame({"reporter_country": pd.Series(["CA", None, "NA"], dtype="string")})
        result = encoder.transform(held_out)
        indices = [encoder.levels["reporter_country"].index(level) for level in [clustering.OTHER, clustering.MISSING, "NA"]]
        np.testing.assert_array_equal(result.argmax(axis=1), indices)
        self.assertAlmostEqual(float(np.linalg.norm(result[0] - result[1])), 1, places=6)

    def test_holdout_and_outcomes_cannot_affect_fit_or_selection(self):
        rows = []
        for date in ("2024-12-31", "2025-01-01", "2025-04-01"):
            for i in range(24):
                rows.append({
                    "fda_dt": date, "age_years": float(30 + i),
                    "sex": ("F", "M")[i % 2], "occp_cod": ("CN", "MD")[i % 2],
                    "reporter_country": ("US", "CA")[i % 2], "n_outcomes": "0",
                    **dict.fromkeys(clustering.OUTCOMES, pd.NA),
                })
        reports = pd.DataFrame(rows).astype({column: "string" for column in clustering.OUTCOMES})
        changed = reports.copy()
        held_out = changed["fda_dt"].eq("2025-04-01")
        changed.loc[held_out, "reporter_country"] = "JP"
        changed.loc[held_out, "age_years"] = 120
        changed["n_outcomes"] = "1"
        changed[list(clustering.OUTCOMES)] = "False"
        changed["outc_HO"] = "True"

        def run(frame):
            with (
                patch.object(clustering, "load_reports", return_value=frame),
                patch.object(clustering, "COUNTS", (2,)),
                patch.object(clustering, "plot_profiles"),
                patch.object(Path, "mkdir"),
                patch.object(Path, "write_text"),
                patch.object(pd.DataFrame, "to_csv"),
                redirect_stdout(StringIO()),
                threadpool_limits(limits=1),
            ):
                return clustering.run_experiment("DEMO_OUTC.csv", Path("exports"), Path("figs"))

        original, perturbed = run(reports), run(changed)
        for key in ("training_age_median", "refit_age_median", "training_categories", "refit_categories"):
            self.assertEqual(original[key], perturbed[key])
        for model in original["models"]:
            self.assertEqual(original["models"][model]["validation"], perturbed["models"][model]["validation"])
        self.assertEqual(original["test_documented_outcomes"], 0)
        self.assertEqual(perturbed["test_documented_outcomes"], 24)


if __name__ == "__main__":
    unittest.main()
