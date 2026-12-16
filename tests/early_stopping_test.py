# Copyright 2024 The Flax Authors.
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

"""Tests for flax.training.early_stopping."""


import jax
from absl.testing import absltest

from flax.training import early_stopping

# Parse absl flags test_srcdir and test_tmpdir.
jax.config.parse_flags_with_absl()


class EarlyStoppingTests(absltest.TestCase):
  def test_update(self):
    es = early_stopping.EarlyStopping(min_delta=0, patience=0)

    for i in range(2):
      improve_steps = 0
      for step in range(10):
        metric = 1.0
        es = es.update(metric)
        if not es.has_improved:
          improve_steps += 1
        if es.should_stop:
          break

      self.assertEqual(improve_steps, 1)
      self.assertEqual(step, 1)

      es = es.reset()  # ensure object is reusable if reset.

  def test_patience(self):
    es = early_stopping.EarlyStopping(min_delta=0, patience=0)
    patient_es = early_stopping.EarlyStopping(min_delta=0, patience=6)
    for step in range(10):
      metric = 1.0
      es = es.update(metric)
      if es.should_stop:
        break

    self.assertEqual(step, 1)

    for patient_step in range(10):
      metric = 1.0
      patient_es = patient_es.update(metric)
      if patient_es.should_stop:
        break

    self.assertEqual(patient_step, 7)

  def test_delta(self):
    es = early_stopping.EarlyStopping(min_delta=0, patience=0)
    delta_es = early_stopping.EarlyStopping(min_delta=1e-3, patience=0)
    delta_patient_es = early_stopping.EarlyStopping(min_delta=1e-3, patience=1)
    metric = 1.0
    for step in range(100):
      metric -= 1e-4
      es = es.update(metric)
      if es.should_stop:
        break

    self.assertEqual(step, 99)

    metric = 1.0
    for step in range(100):
      metric -= 1e-4
      delta_es = delta_es.update(metric)
      if delta_es.should_stop:
        break

    self.assertEqual(step, 1)

    metrics = [
      0.01,
      0.005,
      0.0033,
      0.0025,
      0.002,
      0.0017,
      0.0014,
      0.0012,
      0.0011,
      0.001,
    ]
    improvement_steps = 0
    for step in range(10):
      metric = metrics[step]
      delta_patient_es = delta_patient_es.update(metric)
      if delta_patient_es.has_improved:
        improvement_steps += 1
      if delta_patient_es.should_stop:
        break

    self.assertEqual(improvement_steps, 4)  # steps 0, 1, 2, 4
    self.assertEqual(step, 6)

  def test_non_finite_metric_is_not_an_improvement(self):
    for metric in (float('nan'), float('inf'), jax.numpy.nan, jax.numpy.inf):
      with self.subTest(metric=metric):
        es = early_stopping.EarlyStopping(patience=1)
        es = es.update(metric)
        self.assertFalse(es.has_improved)
        self.assertFalse(es.should_stop)
        self.assertEqual(es.best_metric, float('inf'))

        # A later finite metric is still an improvement.
        recovered_es = es.update(2.0)
        self.assertTrue(recovered_es.has_improved)
        self.assertEqual(recovered_es.best_metric, 2.0)
        self.assertEqual(recovered_es.patience_count, 0)

        es = es.update(metric)
        self.assertTrue(es.should_stop)

  def test_negative_infinity_is_the_best_metric(self):
    es = early_stopping.EarlyStopping(patience=1)
    es = es.update(float('-inf'))
    self.assertTrue(es.has_improved)
    es = es.update(1.0)
    self.assertFalse(es.has_improved)
    self.assertEqual(es.best_metric, float('-inf'))


if __name__ == '__main__':
  absltest.main()
