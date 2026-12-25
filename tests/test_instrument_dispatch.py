"""STAN file exchange in a temporary directory. No real instruments or sockets."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import nimo


class InstrumentDispatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.inputs = root / "input"
        self.outputs = root / "output"
        self.inputs.mkdir()
        self.outputs.mkdir()
        self.pool = root / "candidates.csv"
        self.batch = root / "proposals.csv"
        self.results = self.outputs / "results.csv"
        self.marker = self.outputs / "outputend.txt"
        self.pool.write_text("x,z,a,b\n2,3,1,2\n4,5,,10\n6,7,,\n")
        self.batch.write_text("actions,x,z\n1,4,5\n")
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        # Never wait indefinitely if the completion protocol regresses.
        wait = patch("nimo.output_tools.analysis_output_standard.time.sleep",
                     side_effect=AssertionError("Unexpected wait for a marker"))
        wait.start()
        self.addCleanup(wait.stop)

    def register(self, data, count=2):
        self.results.write_text(data, encoding="utf-8")
        self.marker.touch()
        result = nimo.analysis_output(machine="STAN", input_file=self.batch, output_file=self.pool,
                                      num_objectives=count, output_folder=self.outputs)
        self.assertIsInstance(result, nimo.analysis_output)
        self.assertFalse(self.marker.exists())
        with self.pool.open(newline="") as stream:
            return list(csv.reader(stream))

    def test_stan_round_trip(self):
        for count in (1, 2):
            with self.subTest(count=count):
                self.pool.write_text("x,z,a\n2,3,1\n4,5,\n6,7,\n" if count == 1 else
                                     "x,z,a,b\n2,3,1,2\n4,5,,\n6,7,,\n")
                nimo.selection("ES", self.pool, self.batch, count, 1)
                prep = nimo.preparation_input(machine="STAN", input_file=self.batch,
                                              input_folder=str(self.inputs))
                self.assertIsInstance(prep, nimo.preparation_input)
                self.assertTrue((self.inputs / "inputend.txt").is_file())
                file, = self.inputs.glob("*.csv")
                self.assertEqual(file.read_text().splitlines(), ["input file for machine", "4.0,5.0"])
                file.unlink()
                (self.inputs / "inputend.txt").unlink()
                values = ["15", "25"][:count]
                rows = self.register(",".join(values) + "\n", count)
                self.assertEqual(rows[2], ["4", "5"] + values)
                nimo.selection("ES", self.pool, self.batch, count, 1)
                self.assertEqual(nimo.proposed_conditions(self.batch), [[6, 7]])

    def test_stan_missing_value_keeps_measurement(self):
        prep = nimo.preparation_input("STAN", self.batch, self.inputs)
        self.assertIsInstance(prep, nimo.preparation_input)
        rows = self.register("15,\n")
        self.assertEqual(rows[2], ["4", "5", "15", "10"])

    def test_stan_rejects_incomplete_or_invalid_batches_before_saving(self):
        original = self.pool.read_bytes()
        for action, data in [(2, "1,2\n3\n"), (2, "1,2\n"), (2, "1,2\n3,4\n5,6\n"),
                             (1, "1,2\n3,4\n"), (-1, "1,2\n3,4\n"), (99, "1,2\n3,4\n")]:
            with self.subTest(action=action, data=data):
                self.batch.write_text(f"actions,x,z\n1,4,5\n{action},6,7\n")
                with self.assertRaises(ValueError):
                    self.register(data)
                self.assertEqual(self.pool.read_bytes(), original)

    def test_only_stan_is_available(self):
        original = self.pool.read_bytes()
        self.marker.touch()
        for machine in ("NAREE", "COMBAT", "CERTUS", "CERTUS_SC", "SD8", "unknown", None):
            with self.subTest(machine=machine):
                with self.assertRaisesRegex(ValueError, "STAN.*examples/instruments"):
                    nimo.preparation_input(machine, self.batch, self.inputs)
                with self.assertRaisesRegex(ValueError, "STAN.*examples/instruments"):
                    nimo.analysis_output(machine, self.batch, self.pool, 2, self.outputs,
                                         objectives_info={})
        self.assertFalse(list(self.inputs.iterdir()))
        self.assertTrue(self.marker.exists())
        self.assertEqual(self.pool.read_bytes(), original)

    def test_reference_modules_are_outside_package(self):
        for name in ("naree", "combat", "certus", "certus_sc"):
            self.assertIsNone(find_spec(f"nimo.input_tools.preparation_input_{name}"))
        for name in ("naree", "combat", "sd8"):
            self.assertIsNone(find_spec(f"nimo.output_tools.analysis_output_{name}"))
