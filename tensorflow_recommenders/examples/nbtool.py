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

# Lint-as: python3
"""Tools for cleaning and testing notebooks."""

import os
from pathlib import Path
import stat
import subprocess
import tempfile

from typing import Text

import nbformat


def clean_cell(cell):
  """Cleans a cell."""
  metadata = cell.metadata

  for key in ("pinned", "imported_from", "executionInfo", "outputId"):
    if key in metadata:
      del metadata[key]

  if cell["cell_type"] == "code":
    cell["execution_count"] = None
    cell["outputs"] = []


def clean_notebook(notebook):
  """Cleans a notebook."""
  colab = notebook["metadata"].get("colab", {})

  for key in ("defaultview", "views", "last_runtime", "provenance"):
    if key in colab:
      del colab[key]

  for cell in notebook.cells:
    clean_cell(cell)

  return notebook


def _notebooks(path):
  """Yield notebook files in deterministic order."""
  path = Path(path)
  if path.is_file() and path.suffix == ".ipynb":
    return [path]
  if not path.is_dir():
    raise ValueError("Expected a notebook or a directory: {}".format(path))
  return sorted(p for p in path.glob("*.ipynb") if p.is_file())


def _rewrite(path, clean):
  """Validate and stage the full notebook before replacing the original."""
  path = path.resolve()
  with path.open(encoding="utf-8") as source:
    notebook = nbformat.read(source, as_version=4)
  if clean:
    clean_notebook(notebook)
  nbformat.validate(notebook)
  temporary = None
  try:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(path.parent), delete=False
    ) as output:
      temporary = output.name
      nbformat.write(notebook, output)
    os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
    os.replace(temporary, str(path))
    temporary = None
  finally:
    if temporary is not None:
      os.remove(temporary)


class NBTool:
  """Tool for checking and cleaning notebooks."""

  def format(self, path: Text):
    """Formats notebooks while retaining saved output."""
    for notebook_path in _notebooks(path):
      print(f"Formatting {notebook_path}")
      _rewrite(notebook_path, clean=False)

  def clean(self, path: Text):
    """Clears execution counts, outputs and transient Colab metadata."""
    for notebook_path in _notebooks(path):
      print(f"Cleaning {notebook_path}")
      _rewrite(notebook_path, clean=True)

  def check(self, path: Text):
    """Executes a notebook without writing results into the source tree."""
    with tempfile.TemporaryDirectory() as output:
      args = ["jupyter", "nbconvert", "--to", "notebook", "--execute",
              "--ExecutePreprocessor.timeout=600",
              "--ExecutePreprocessor.kernel_name=python3",
              "--output-dir", output, "--output", "checked.ipynb", str(path)]
      try:
        subprocess.check_output(args, stderr=subprocess.STDOUT)
      except subprocess.CalledProcessError as error:
        details = (error.output or b"").decode("utf-8", errors="replace")
        raise RuntimeError(f"Execution of notebook {path} failed: {details}") from error

  def check_all(self, path: Text):
    """Runs all notebooks under path."""
    for notebook_path in _notebooks(path):
      print(f"Executing {notebook_path}")
      self.check(notebook_path)


if __name__ == "__main__":
  import fire
  fire.Fire(NBTool, name="nbtool")
