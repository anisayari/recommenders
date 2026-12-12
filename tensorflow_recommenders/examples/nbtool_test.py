# Copyright 2020 The TensorFlow Recommenders Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Offline tests for notebook maintenance."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock


@unittest.skipUnless(importlib.util.find_spec("nbformat"), "Install docs extras")
class NotebookTest(unittest.TestCase):

  def setUp(self):
    from tensorflow_recommenders.examples import nbtool
    self.nbtool = nbtool
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.path = Path(folder.name) / "example.ipynb"
    self.tool = nbtool.NBTool()
    v4 = nbtool.nbformat.v4
    cell = v4.new_code_cell("print('café')", execution_count=2,
                            metadata={"outputId": "old", "keep": True},
                            outputs=[v4.new_output("stream", text="café")])
    notebook = v4.new_notebook(cells=[cell])
    self.path.write_text(nbtool.nbformat.writes(notebook), encoding="utf-8")

  def test_clean_without_colab_is_idempotent(self):
    self.tool.format(self.path)
    self.assertIn("stream", self.path.read_text(encoding="utf-8"))
    self.tool.clean(self.path.parent)
    clean = self.path.read_bytes()
    self.tool.clean(self.path)
    self.assertEqual(clean, self.path.read_bytes())
    cell = self.nbtool.nbformat.reads(clean.decode(), as_version=4).cells[0]
    self.assertEqual(cell.source, "print('café')")
    self.assertEqual(cell.metadata, {"keep": True})
    self.assertEqual(cell.outputs, [])
    self.assertIsNone(cell.execution_count)

  def test_failed_write_preserves_source_and_cleans_up(self):
    before = self.path.read_bytes()
    with mock.patch.object(self.nbtool.nbformat, "write", side_effect=OSError):
      with self.assertRaises(OSError):
        self.tool.clean(self.path)
    self.assertEqual(before, self.path.read_bytes())
    self.assertEqual(list(self.path.parent.iterdir()), [self.path])

  def test_check_uses_disposable_output_directory(self):
    with mock.patch.object(self.nbtool.subprocess, "check_output") as run:
      self.tool.check(self.path)
    args = run.call_args[0][0]
    self.assertFalse(Path(args[args.index("--output-dir") + 1]).exists())
