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

"""Tests for flax.training.common_utils."""

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from flax.training import common_utils


class OnehotTest(parameterized.TestCase):

  @parameterized.parameters((0.9, 0.0), (0.9, 0), (2, 0.0), (1, 0))
  def test_fill_value_types(self, on_value, off_value):
    actual = common_utils.onehot(jnp.array([0, 1]), 2, on_value, off_value)
    expected = [[on_value, off_value], [off_value, on_value]]
    self.assertEqual(actual.dtype, jnp.float32)
    np.testing.assert_array_equal(actual, np.array(expected, np.float32))


if __name__ == '__main__':
  absltest.main()
