import unittest
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from campus import HOUR, NAMES, evaluate


class DashboardTests(unittest.TestCase):
    def test_scoring(self):
        start = pd.Timestamp("2026-12-01", tz="UTC")
        idx = pd.date_range(start + 6*HOUR, periods=3, freq="h")
        obs = pd.DataFrame({b+"_kw": [100, 200, 300] for b in NAMES}, index=idx)
        obs["scorable"] = [True, True, False]
        accepted = pd.DataFrame({"building": ["classroom"]*2, "hours": [6,6],
                                 "origin": [start,start+2*HOUR], "forecast": [90,999]})
        scores = evaluate(obs, accepted, start, start+4*HOUR)
        self.assertEqual(scores.iloc[0].tolist()[2:], [2,1,0.5,10,10])
        self.assertEqual(scores.iloc[1].Eligible, 0)
        self.assertTrue(pd.isna(scores.iloc[1].Coverage))

    def test_controls(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.selectbox[0].select("library")
        app.radio[0].set_value("Custom")
        app.radio[1].set_value(24)
        for hours in (168, 1):
            app.slider[0].set_value(hours).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value), hours)
