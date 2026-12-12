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

# Lint as: python3
"""Functions supporting Movielens examples."""

import collections
import numbers

from typing import Dict, List, Optional, Text, Tuple

import numpy as np
import tensorflow as tf


def evaluate(user_model: tf.keras.Model,
             movie_model: tf.keras.Model,
             test: tf.data.Dataset,
             movies: tf.data.Dataset,
             train: Optional[tf.data.Dataset] = None,
             k: int = 10) -> Dict[Text, float]:
  """Evaluates a Movielens model on the supplied datasets.

  Args:
    user_model: User representation model.
    movie_model: Movie representation model.
    test: Test dataset.
    movies: Dataset of movies.
    train: Training dataset. If supplied, recommendations for training watches
      will be removed.
    k: Positive cutoff. Precision always uses k as the denominator, even
      when fewer than k unseen movies are available.

  Returns:
    Macro-averaged precision and recall over users with unseen test movies.
    Duplicate interactions count once. Tied scores follow the catalog order.

  Raises:
    ValueError: If there are no eligible test movies or the catalog, scores
      or cutoff are invalid.
  """

  if isinstance(k, bool) or not isinstance(k, numbers.Integral) or k <= 0:
    raise ValueError("k must be a positive integer.")

  # A shuffled dataset may have a different order each time it is iterated.
  # Build the id index and its embedding matrix from the exact same batches.
  movie_vocabulary = {}
  batches = []
  for batch in movies.batch(4096):
    ids = batch["movie_id"]
    embeddings = np.asarray(movie_model({"movie_id": ids}))
    if embeddings.ndim != 2 or len(embeddings) != len(ids):
      raise ValueError("Expected one embedding vector per movie.")
    for movie_id in np.asarray(ids).tolist():
      if movie_id in movie_vocabulary:
        raise ValueError("Movie ids must be unique.")
      movie_vocabulary[movie_id] = len(movie_vocabulary)
    batches.append(embeddings)
  if not batches:
    raise ValueError("The movie catalog is empty.")
  movie_embeddings = np.concatenate(batches, axis=0)

  train_user_to_movies = collections.defaultdict(set)
  test_user_to_movies = collections.defaultdict(set)
  if train is not None:
    for row in train.as_numpy_iterator():
      movie_id = movie_vocabulary.get(row["movie_id"])
      if movie_id is not None:
        train_user_to_movies[row["user_id"]].add(movie_id)

  for row in test.as_numpy_iterator():
    user_id = row["user_id"]
    movie_id = movie_vocabulary.get(row["movie_id"])
    if movie_id is None:
      raise ValueError("Test movie id is missing from the catalog.")
    if movie_id not in train_user_to_movies[user_id]:
      test_user_to_movies[user_id].add(movie_id)

  if not test_user_to_movies:
    raise ValueError("No unseen test movies to evaluate.")
  precision_values = []
  recall_values = []
  for user_id, relevant in test_user_to_movies.items():
    user_embedding = np.asarray(user_model({"user_id": np.array([user_id])}))
    scores = (user_embedding @ movie_embeddings.T).ravel()
    if scores.size != len(movie_vocabulary) or not np.isfinite(scores).all():
      raise ValueError("Expected one finite score per movie.")
    eligible = np.ones(len(movie_vocabulary), dtype=bool)
    eligible[list(train_user_to_movies[user_id])] = False
    candidates = np.flatnonzero(eligible)
    order = np.argsort(-scores[candidates], kind="mergesort")
    hits = len(relevant.intersection(candidates[order[:k]]))
    precision_values.append(hits / k)
    recall_values.append(hits / len(relevant))

  return {
      "precision_at_k": np.mean(precision_values),
      "recall_at_k": np.mean(recall_values)
  }


def _create_feature_dict() -> Dict[Text, List[tf.Tensor]]:
  """Helper function for creating an empty feature dict for defaultdict."""
  return {"movie_title": [], "user_rating": []}


def _sample_list(
    feature_lists: Dict[Text, List[tf.Tensor]],
    num_examples_per_list: int,
    random_state: Optional[np.random.RandomState] = None,
) -> Tuple[tf.Tensor, tf.Tensor]:
  """Function for sampling a list example from given feature lists."""
  if random_state is None:
    random_state = np.random.RandomState()

  sampled_indices = random_state.choice(
      range(len(feature_lists["movie_title"])),
      size=num_examples_per_list,
      replace=False,
  )
  sampled_movie_titles = [
      feature_lists["movie_title"][idx] for idx in sampled_indices
  ]
  sampled_ratings = [
      feature_lists["user_rating"][idx]
      for idx in sampled_indices
  ]

  return (
      tf.stack([tf.reshape(value, []) for value in sampled_movie_titles]),
      tf.stack([tf.reshape(value, []) for value in sampled_ratings]),
  )


def sample_listwise(
    rating_dataset: tf.data.Dataset,
    num_list_per_user: int = 10,
    num_examples_per_list: int = 10,
    seed: Optional[int] = None,
) -> tf.data.Dataset:
  """Function for converting the MovieLens 100K dataset to a listwise dataset.

  Args:
      rating_dataset:
        The MovieLens ratings dataset loaded from TFDS with features
        "movie_title", "user_id", and "user_rating".
      num_list_per_user:
        An integer representing the number of lists that should be sampled for
        each user in the training dataset.
      num_examples_per_list:
        An integer representing the number of movies to be sampled for each list
        from the list of movies rated by the user.
      seed:
        An integer for creating `np.random.RandomState`.

  Returns:
      A tf.data.Dataset containing list examples.

      Each example contains three keys: "user_id", "movie_title", and
      "user_rating". "user_id" maps to a string tensor that represents the user
      id for the example. "movie_title" maps to a tensor of shape
      [num_examples_per_list] with dtype tf.string. It represents the list
      of candidate movie ids. "user_rating" maps to a tensor of shape
      [num_examples_per_list] with dtype tf.float32. It represents the
      rating of each movie in the candidate list.
  """
  for count in (num_list_per_user, num_examples_per_list):
    if isinstance(count, bool) or not isinstance(count, numbers.Integral) or count <= 0:
      raise ValueError("List counts and sizes must be positive integers.")
  random_state = np.random.RandomState(seed)

  example_lists_by_user = collections.defaultdict(_create_feature_dict)
  for example in rating_dataset:
    user_id = tf.reshape(example["user_id"], []).numpy()
    features = example_lists_by_user[user_id]
    features["movie_title"].append(example["movie_title"])
    features["user_rating"].append(example["user_rating"])

  tensor_slices = {"user_id": [], "movie_title": [], "user_rating": []}

  for user_id, feature_lists in example_lists_by_user.items():
    if len(feature_lists["movie_title"]) < num_examples_per_list:
      continue
    for _ in range(num_list_per_user):
      sampled_movie_titles, sampled_ratings = _sample_list(
          feature_lists,
          num_examples_per_list,
          random_state=random_state,
      )
      tensor_slices["user_id"].append(user_id)
      tensor_slices["movie_title"].append(sampled_movie_titles)
      tensor_slices["user_rating"].append(sampled_ratings)

  if not tensor_slices["user_id"]:
    # Preserve the element signature when no user has enough ratings.
    shape = [0, num_examples_per_list]
    tensor_slices = {
        "user_id": tf.constant([], dtype=tf.string),
        "movie_title": tf.constant([], shape=shape, dtype=tf.string),
        "user_rating": tf.constant([], shape=shape, dtype=tf.float32),
    }
  return tf.data.Dataset.from_tensor_slices(tensor_slices)
