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


"""Evaluation checks using small in-memory MovieLens rows."""

import unittest

import numpy as np

from tensorflow_recommenders.examples import movielens


class Movies:
  """A catalog that can be consumed only once."""

  def __init__(self, ids):
    self.ids = ids

  def batch(self, batch_size):
    if self.ids is None:
      raise AssertionError("Catalog iterated a second time.")
    yield {"movie_id": np.array(self.ids)}
    self.ids = None


class Watches:

  def __init__(self, ids):
    self.ids = ids

  def as_numpy_iterator(self):
    return ({"user_id": b"user", "movie_id": item} for item in self.ids)


class EvaluationTest(unittest.TestCase):

  def _evaluate(self, test, catalog=(1, 2, 3), train=(), k=1):
    return movielens.evaluate(
        user_model=lambda _: np.array([[-2e6]]),
        movie_model=lambda batch: batch["movie_id"][:, None],
        test=Watches(test), movies=Movies(catalog), train=Watches(train), k=k)

  def test_excludes_watches_even_for_extreme_negative_scores(self):
    result = self._evaluate([1, 2, 2, 3], train=[1])
    self.assertEqual(result, {"precision_at_k": 1., "recall_at_k": .5})

  def test_duplicate_watches_are_single_hits(self):
    result = self._evaluate([3, 3], train=[1, 2], k=4)
    self.assertEqual(result, {"precision_at_k": .25, "recall_at_k": 1.})

  def test_rejects_undefined_metrics(self):
    for cutoff in (True, 0, -1, 1.5):
      with self.assertRaises(ValueError):
        self._evaluate([1], k=cutoff)
    with self.assertRaises(ValueError):
      self._evaluate([1], train=[1])
    with self.assertRaises(ValueError):
      self._evaluate([4])
    with self.assertRaises(ValueError):
      self._evaluate([1], catalog=[1, 1])
    with self.assertRaises(ValueError):
      self._evaluate([])
