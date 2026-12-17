# Copyright 2026 The Flax Authors.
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

"""Tests for flax.training.dynamic_scale."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np

from flax.training import dynamic_scale


class DynamicScaleTest(absltest.TestCase):

  def test_reuse_vmapped_state(self):
    samples = jnp.array([1.0, 2.0])
    initial_scale = dynamic_scale.DynamicScale()
    state = jax.vmap(initial_scale.value_and_grad(jnp.square))(
      samples
    ).dynamic_scale

    with self.assertRaisesRegex(ValueError, 'scale and fin_steps must be scalars'):
      jax.vmap(state.value_and_grad(jnp.square))(samples)

    def step(ds, sample):
      return ds.value_and_grad(jnp.square)(sample)

    result = jax.vmap(step)(state, samples)
    np.testing.assert_array_equal(result.grad, 2 * samples)
    np.testing.assert_array_equal(result.dynamic_scale.fin_steps, [2, 2])


if __name__ == '__main__':
  absltest.main()
