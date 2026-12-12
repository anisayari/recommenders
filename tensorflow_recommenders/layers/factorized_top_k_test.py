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
"""Tests for factorized top K layers."""
from concurrent import futures
import itertools
import threading

from absl.testing import parameterized

import numpy as np
import tensorflow as tf

from tensorflow_recommenders.layers import factorized_top_k


class FactorizedTopKTestBase(tf.test.TestCase, parameterized.TestCase):

  def run_top_k_test(self, layer_class, k, batch_size, num_queries,
                     num_candidates, random_seed, indices_dtype):

    layer = layer_class(k=k)

    rng = np.random.RandomState(random_seed)
    candidates = rng.normal(size=(num_candidates, 4)).astype(np.float32)
    query = rng.normal(size=(num_queries, 4)).astype(np.float32)

    if indices_dtype is not None:
      candidate_indices = rng.normal(
          size=(num_candidates)).astype(indices_dtype)
    else:
      candidate_indices = np.arange(num_candidates).astype(np.int64)

    scores = np.dot(query, candidates.T)
    expected_top_scores = -np.sort(-scores, axis=1)[:, :k]
    indices = np.argsort(-scores, axis=1)[:, :k]
    expected_top_indices = candidate_indices[indices]

    candidates = tf.data.Dataset.from_tensor_slices(candidates).batch(
        batch_size)

    if indices_dtype is not None:
      identifiers = tf.data.Dataset.from_tensor_slices(candidate_indices).batch(
          batch_size)
    else:
      identifiers = None

    # Call twice to ensure the results are repeatable.
    for _ in range(2):
      top_scores, top_indices = (layer.index(candidates, identifiers)(query))

    self.assertAllEqual(top_scores.shape, expected_top_scores.shape)
    self.assertAllEqual(top_indices.shape, expected_top_indices.shape)
    self.assertAllClose(top_scores, expected_top_scores)

    self.assertAllEqual(top_indices.numpy().astype(indices_dtype),
                        expected_top_indices)

  def test_requires_index_before_query(self):
    for layer in (factorized_top_k.Streaming(), factorized_top_k.BruteForce()):
      with self.assertRaisesRegex(ValueError, "index"):
        layer(tf.constant([[1.]]))

  def test_invalid_reindex_preserves_previous_results(self):
    candidates = tf.constant([[1.], [2.]])
    layer = factorized_top_k.BruteForce(k=1)
    layer.index(candidates, tf.constant(["first", "second"]))
    for labels in (["one"], ["a", "b", "c"], "scalar"):
      with self.assertRaisesRegex(ValueError, "identifier per candidate"):
        layer.index(candidates, tf.constant(labels))
    scores, ids = layer(tf.constant([[1.]]))
    self.assertAllEqual(scores, [[2.]])
    self.assertAllEqual(ids, [[b"second"]])

  def test_rejects_misaligned_batches_with_unknown_cardinality(self):
    # The cardinality after filtering is not known at index construction.
    def dataset(rows, batch_size):
      return (tf.data.Dataset.from_tensor_slices(rows)
              .filter(lambda x: tf.constant(True))
              .batch(batch_size))

    candidates = dataset([[1.], [2.], [3.], [4.]], 2)
    for count, size in [(2, 2), (6, 2), (4, 3), (3, 2)]:
      layer = factorized_top_k.Streaming(k=1)
      layer.index(candidates, dataset(tf.range(count), size))
      with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                  "matching batch sizes"):
        layer(tf.constant([[1.]]))

  def test_matching_empty_batches_are_not_end_markers(self):
    rows = tf.constant([[1.], [2.]])
    labels = tf.constant(["a", "b"])

    def with_empty_batch(x):
      return tf.data.Dataset.from_tensors(x[:0]).concatenate(
          tf.data.Dataset.from_tensors(x))

    layer = factorized_top_k.Streaming(k=2)
    layer.index(with_empty_batch(rows), with_empty_batch(labels))
    scores, ids = layer(tf.constant([[1.]]))
    self.assertAllEqual(scores, [[2., 1.]])
    self.assertAllEqual(ids, [[b"b", b"a"]])

  def test_concurrent_graph_queries_keep_each_iterators_row_numbers(self):
    candidates = tf.reshape(tf.range(130, dtype=tf.float32), (-1, 1))
    dataset = tf.data.Dataset.from_tensor_slices(candidates).batch(3)
    layer = factorized_top_k.Streaming(k=2).index(dataset)
    query = tf.constant([[1.]])
    rank = tf.function(layer).get_concrete_function(query)
    start = threading.Barrier(2)

    def retrieve(_):
      start.wait(timeout=30)
      return rank(query)

    with futures.ThreadPoolExecutor(2) as pool:
      for scores, ids in pool.map(retrieve, range(2)):
        self.assertAllEqual(scores, [[129., 128.]])
        self.assertAllEqual(ids, [[129, 128]])

  def test_candidate_errors_are_not_replaced_by_an_unbound_result(self):
    def invalid(rows):
      check = tf.debugging.assert_positive(-rows, message="bad features")
      with tf.control_dependencies([check]):
        return tf.identity(rows)

    dataset = tf.data.Dataset.from_tensors([[1.], [2.]]).map(invalid)
    layer = factorized_top_k.Streaming(k=1).index(dataset)
    with self.assertRaisesRegex(tf.errors.InvalidArgumentError, "bad features"):
      layer(tf.constant([[1.]]))

  @parameterized.parameters(
      itertools.product(
          (5, 10),
          (3, 16),
          (3, 15, 16),
          # A batch size of 3 ensures the batches are smaller than k.
          (1024, 3),
          (42, 123, 256),
          (np.int64, str, None),
      ))
  def test_streaming(self, *args, **kwargs):
    self.run_top_k_test(factorized_top_k.Streaming, *args, **kwargs)

  @parameterized.parameters(
      itertools.product((5, 10), (3, 16), (3, 15, 16), (1024, 128),
                        (42, 123, 256), (np.int64, str, None)))
  def test_brute_force(self, *args, **kwargs):
    self.run_top_k_test(factorized_top_k.BruteForce, *args, **kwargs)


if __name__ == "__main__":
  tf.test.main()
