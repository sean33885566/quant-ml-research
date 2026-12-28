"""Focused tests for synthetic monitoring, including invariance to future labels."""
from io import StringIO
from pathlib import Path
import sys
import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import model_monitor as monitor
from rank_signals import rank_signals

HAS_OPTIONAL = find_spec("lightgbm") is not None and tuple(
    int(x) for x in pd.__version__.split(".")[:2]) >= (2, 2)


@unittest.skipUnless(HAS_OPTIONAL, "requires optional LightGBM and pandas>=2.2")
class SyntheticScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = monitor.make_synthetic_panel(periods=25, stocks=40, seed=3)
        cls.t = pd.Timestamp(sorted(cls.panel.signal_date.unique())[-4])
        cls.scores = monitor.predict(cls.panel, cls.t)
        cls.labels = cls.panel[cls.panel.signal_date.eq(cls.t)].set_index("stock_id")
        cls.tomorrow = cls.t + pd.Timedelta(days=1)

    def marks(self):
        return pd.DataFrame({"observed_at": self.tomorrow,
                             "daily_return": np.linspace(-.02, .03, len(self.scores))},
                            index=self.scores.index)

    def test_future_labels_and_snapshots_cannot_change_scores(self):
        changed = self.panel.copy()
        changed.loc[~(changed.label_end_date < self.t), "future_return"] = 10_000.
        changed.loc[changed.signal_date > self.t, "feature_quality"] = np.nan
        pd.testing.assert_frame_equal(self.scores, monitor.predict(changed, self.t))

    def test_stopped_input(self):
        with self.assertRaisesRegex(ValueError, "no snapshot"):
            monitor.predict(self.panel[self.panel.signal_date < self.t], self.t)

    def test_prediction_rejects_text_before_selecting_history(self):
        with self.assertRaises(ValueError):
            monitor.predict(self.panel, self.t.isoformat())
        with self.assertRaises(ValueError):
            monitor.predict(self.panel.astype({"signal_date": "string"}), self.t)

    def test_late_feature(self):
        panel = self.panel.copy()
        panel.loc[panel.signal_date == self.t, "feature_available_at"] = self.tomorrow
        with self.assertRaisesRegex(ValueError, "late"):
            monitor.predict(panel, self.t)

    def test_missing_and_blank_ids_are_rejected_before_prediction(self):
        with self.assertRaisesRegex(ValueError, "stock_id"):
            monitor.predict(self.panel.drop(columns="stock_id"), self.t)
        for date in (self.panel.signal_date.min(), self.t):
            panel = self.panel.copy()
            panel.loc[panel.index[panel.signal_date.eq(date)][0], "stock_id"] = "  "
            with self.assertRaisesRegex(ValueError, "blank"):
                monitor.predict(panel, self.t)
        future = self.panel.copy()
        future.loc[future.signal_date > self.t, "stock_id"] = " "
        pd.testing.assert_frame_equal(self.scores, monitor.predict(future, self.t))

    def test_duplicate_signal(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            monitor.predict(pd.concat([self.panel, self.panel.iloc[:1]]), self.t)

    def test_collapsed_snapshot(self):
        with self.assertRaisesRegex(ValueError, "collapsed"):
            monitor.check(self.scores.assign(score=.2), self.t)

    def test_rankic_requires_every_label_strictly_before_report(self):
        def evaluate(labels, day):
            return monitor.matured_rankic(self.scores, labels, decision=self.t, as_of=day)
        end = self.labels.label_end_date.max()
        later = end + pd.Timedelta(days=1)
        self.assertIsNone(evaluate(self.labels, end))
        pending = self.labels.copy()
        pending.iloc[0, pending.columns.get_loc("label_end_date")] = pd.NaT
        self.assertIsNone(evaluate(pending, later))
        self.assertTrue(np.isfinite(evaluate(self.labels, later)))
        with self.assertRaisesRegex(ValueError, "cohort"):
            evaluate(self.labels.assign(signal_date=self.tomorrow), later)

    def test_interim_decomposition_and_alignment(self):
        def parts(scores, marks):
            return monitor.interim(scores, marks, decision=self.t, as_of=self.tomorrow)
        a = parts(self.scores, self.marks().iloc[::-1])
        self.assertAlmostEqual(a["spread"], a["size"] + a["residual"])
        ties = self.scores.copy()
        ties.iloc[:6, ties.columns.get_loc("score")] = 100.
        b = parts(ties, self.marks())
        self.assertAlmostEqual(b["spread"], self.marks().daily_return.iloc[:6].mean()
                               - self.marks().daily_return.mean())
        self.assertAlmostEqual(b["spread"], parts(ties.iloc[::-1], self.marks())["spread"])

    def test_nullable_pandas_fields_fail_closed(self):
        def missing(frame, column):
            changed = frame.astype({column: "Float64"})
            changed.iloc[0, changed.columns.get_loc(column)] = pd.NA
            return changed
        labels = missing(self.labels, "future_return")
        later = labels.label_end_date.max() + pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "invalid mature labels"):
            monitor.matured_rankic(self.scores, labels, decision=self.t, as_of=later)
        with self.assertRaisesRegex(ValueError, "invalid observation"):
            monitor.check(missing(self.scores, "score"), self.t)
        train_gap = self.panel.astype({"future_return": "Float64"})
        last_mature = train_gap.loc[train_gap.label_end_date < self.t, "signal_date"].max()
        train_gap.loc[train_gap.signal_date == last_mature, "future_return"] = pd.NA
        with self.assertRaisesRegex(ValueError, "training data"):
            monitor.predict(train_gap, self.t)
        with self.assertRaisesRegex(ValueError, "invalid mark"):
            monitor.interim(self.scores, missing(self.marks(), "daily_return"),
                            decision=self.t, as_of=self.tomorrow)

    def test_bad_daily_snapshot(self):
        for bad in [self.marks().iloc[1:], self.marks().assign(observed_at=self.t),
                    self.marks().assign(observed_at=self.tomorrow + pd.Timedelta(days=1)),
                    self.marks().assign(daily_return=np.nan)]:
            with self.assertRaises(ValueError):
                monitor.interim(self.scores, bad, decision=self.t, as_of=self.tomorrow)


class RankDataTypes(unittest.TestCase):
    def test_stock_ids_survive_independent_row_reordering(self):
        t = pd.Timestamp("2024-01-31")
        close = t + pd.Timedelta(days=1)
        end = t + pd.Timedelta(days=22)
        x = np.arange(1, 11, dtype=float)
        scores = pd.DataFrame({"stock_id": list("ABCDEFGHIJ"), "signal_date": t,
                               "score": x, "market_cap": x})
        obs = scores[["stock_id", "signal_date"]].assign(
            label_end_date=end, future_return=-x / 100, observed_at=close, daily_return=x / 100)
        shuffled = obs.iloc[::-1].reset_index(drop=True)

        def release(outcomes):
            return monitor.matured_rankic(scores, outcomes, decision=t, as_of=end + pd.Timedelta(days=1))

        self.assertAlmostEqual(release(shuffled), -1.0)
        self.assertAlmostEqual(release(shuffled.set_index("stock_id")), -1.0)
        result = monitor.interim(scores, shuffled, decision=t, as_of=close)
        self.assertAlmostEqual(result["spread"], .10 - .055)
        for wrong in (shuffled.drop(columns="stock_id"), shuffled.assign(stock_id="A"),
                      shuffled.assign(stock_id=list("ABCDEFGHIQ"))):
            with self.assertRaises(ValueError):
                release(wrong)

    def test_numeric_rank_and_refusal_of_lexical_ranking(self):
        decision = pd.Timestamp("2024-01-31")
        end = decision + pd.Timedelta(days=22)
        x = np.arange(1, 11, dtype=float)
        scores = pd.DataFrame({"signal_date": decision, "score": x, "market_cap": x},
                              index=pd.Index(list("ABCDEFGHIJ"), name="stock_id"))
        labels = pd.DataFrame({"signal_date": decision, "label_end_date": end,
                               "future_return": -x / 100}, index=scores.index)

        def evaluate(s, y):
            return monitor.matured_rankic(s, y, decision=decision, as_of=end + pd.Timedelta(days=1))

        self.assertAlmostEqual(evaluate(scores, labels.iloc[::-1]), -1.0)
        for kind in ("string", "bool", "complex128"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "mature labels"):
                evaluate(scores, labels.astype({"future_return": kind}))
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "invalid observation"):
                evaluate(scores.astype({"score": kind}), labels)


class TimingAndAttribution(unittest.TestCase):
    def setUp(self):
        self.t = pd.Timestamp("2024-01-31T15:00:00+08:00")
        self.end = pd.Timestamp("2024-02-29T10:00:00Z")
        self.early = pd.Timestamp("2024-02-29T16:00:00+08:00")  # 08:00 UTC
        self.later = self.end + pd.Timedelta(seconds=1)
        x = np.arange(1, 11, dtype=float)
        self.s = pd.DataFrame({"stock_id": list("ABCDEFGHIJ"), "signal_date": self.t,
                               "score": x, "market_cap": x})
        self.y = self.s[["stock_id", "signal_date"]].assign(
            label_end_date=self.end, future_return=np.exp(x))

    def ic(self, y, as_of):
        return monitor.matured_rankic(self.s, y, decision=self.t, as_of=as_of)

    def test_as_of_uses_the_instant_not_local_clock_order(self):
        self.assertIsNone(self.ic(self.y, self.early))
        self.assertIsNone(self.ic(self.y, self.end.tz_convert("Asia/Taipei")))
        self.assertAlmostEqual(self.ic(self.y, self.later), 1)
        for bad in (pd.NaT, self.early.isoformat(), self.later.tz_localize(None)):
            with self.assertRaises(ValueError):
                self.ic(self.y, bad)
        with self.assertRaises(ValueError):
            self.ic(self.y.assign(label_end_date=self.end.isoformat()), self.early)
        with self.assertRaises(ValueError):
            monitor.matured_rankic(
                self.s.assign(signal_date=self.t.isoformat()),
                self.y.assign(signal_date=self.t.isoformat(), label_end_date=self.end.isoformat()),
                decision=self.t.isoformat(), as_of=self.early.isoformat())

    def test_earlier_close_rejected_for_typed_and_text_clocks(self):
        for t, close in [(self.end, self.early), (self.end.isoformat(), self.early.isoformat())]:
            marks = self.s[["stock_id"]].assign(observed_at=close, daily_return=self.s.score / 100)
            with self.assertRaises(ValueError):
                monitor.interim(self.s.assign(signal_date=t), marks, decision=t, as_of=close)

    def test_conflicting_stock_id_index_and_column(self):
        labels = self.y.copy()
        labels.index = pd.Index(labels.stock_id.iloc[::-1], name="stock_id")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.ic(labels, self.later)

    def test_independent_row_numbers_are_not_stock_ids(self):
        s = self.s.drop(columns="stock_id")
        y = self.y.drop(columns="stock_id").iloc[::-1].reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "stock_id"):
            monitor.matured_rankic(s, y, decision=self.t, as_of=self.later)
        with self.assertRaises(ValueError):
            self.ic(self.y.assign(stock_id=[" "] + list("BCDEFGHIJ")), self.later)

    def test_ic_uses_average_ranks_for_nonlinear_and_tied_outcomes(self):
        self.assertAlmostEqual(self.ic(self.y, self.later), 1)
        tied = self.y.assign(future_return=[1, 1, 1, 2, 3, 4, 5, 6, 7, 8])
        self.assertAlmostEqual(self.ic(tied, self.later), np.sqrt(80.5 / 82.5))

    def test_intercept_and_log_size_explain_a_known_spread(self):
        values = 0.01 + 0.02 * np.log(self.s.market_cap)
        marks = self.s[["stock_id"]].assign(observed_at=self.early, daily_return=values)
        got = monitor.interim(self.s, marks, decision=self.t, as_of=self.early)
        self.assertAlmostEqual(got["spread"], values.iloc[-1] - values.mean())
        self.assertAlmostEqual(got["size"], got["spread"])
        self.assertAlmostEqual(got["residual"], 0)


class ExternalScores(unittest.TestCase):
    header = "asof_at,available_at,decision_at,asset_id,horizon,score\n"
    ready = "2024-01-02T08:00+08:00,2024-01-02T08:30+08:00,2024-01-02T01:00+00:00,"

    def test_equal_scores(self):
        data = self.header + self.ready + "A,22,2\n" + self.ready + "B,22,2\n"
        self.assertEqual([r[-1] for r in rank_signals(StringIO(data))], [1.5, 1.5])

    def test_best_score_ranks_first_within_one_snapshot(self):
        data = self.header + self.ready + "A,22,1\n" + self.ready + "B,22,2\n"
        self.assertEqual([(r[2], r[-1]) for r in rank_signals(StringIO(data))], [("B", 1.0), ("A", 2.0)])
        older = self.ready.replace("2024-01-02T08:00", "2021-01-02T08:00")
        with self.assertRaises(ValueError):
            rank_signals(StringIO(self.header + self.ready + "A,22,1\n" + older + "B,22,2\n"))

    def test_bad_timestamp_or_schema(self):
        line = self.ready + "A,22,2\n"
        for payload in (line.replace("08:30", "09:30"), line.replace("+08:00", ""),
                        line + line, line.strip() + ",extra\n", self.ready + "A,22,nan\n"):
            with self.assertRaises(ValueError):
                rank_signals(StringIO(self.header + payload))

    def test_snapshot_compares_instants_not_local_clock_strings(self):
        utc = self.ready.replace("08:00+08:00", "00:00+00:00")
        data = self.header + self.ready + "A,22,1\n" + utc + "B,22,2\n"
        self.assertEqual([r[2] for r in rank_signals(StringIO(data))], ["B", "A"])

    def test_utc_and_fractional_seconds_preserve_the_same_instant(self):
        a = "2024-01-02T08:00:00.1+08:00"
        b = "2024-01-02T00:00:00.100000Z"
        data = self.header + f"{a},{a},{b},A,22,1\n{b},{b},{a},B,22,2\n"
        result = rank_signals(StringIO(data))
        self.assertEqual([r[2] for r in result], ["B", "A"])
        self.assertEqual(result[0][0], "2024-01-02T00:00:00.100000+00:00")

    def test_submicrosecond_times_cannot_hide_late_or_mixed_inputs(self):
        early = "2024-01-02T08:30:00.123456100+08:00"
        late = "2024-01-02T08:30:00.123456900+08:00"
        start, _, end, _ = self.ready.split(",")
        for rows in (
            f"{start},{late},{early},A,22,1\n",
            f"{early},{end},{end},A,22,1\n{late},{end},{end},B,22,2\n",
            f"{start},{start},2024-01-02T09:00:00.1234567+08:00,A,22,1\n",
            f"{start},{start},2024-01-02T09:00:00+07:60,A,22,1\n",
            f"{start},{start},2024-01-02T09:00:00+07:59:00.1,A,22,1\n",
        ):
            with self.assertRaises(ValueError):
                rank_signals(StringIO(self.header + rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
