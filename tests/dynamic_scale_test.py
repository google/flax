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

"""Tests for distributed dynamic loss scaling."""

from absl.testing import absltest
from absl.testing import parameterized
from flax.training.dynamic_scale import DynamicScale
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, PartitionSpec as P
import numpy as np


class DynamicScaleTest(parameterized.TestCase):

  @parameterized.product(
    mapping=('shard_map', 'shard_map_unchecked', 'pmap'),
    device_count=(2, 4),
    dtype=(jnp.float32, jnp.bfloat16),
  )
  def test_replicated_gradients_are_averaged(self, mapping, device_count, dtype):
    if jax.local_device_count() < device_count:
      self.skipTest(f'At least {device_count} local devices required')
    devices = jax.local_devices()[:device_count]
    x = jnp.arange(24, dtype=dtype).reshape(8, 3) / 8
    y = jnp.arange(16, dtype=dtype).reshape(8, 2) / 4
    params = {
      'kernel': jnp.zeros((3, 2), dtype=jnp.float32),
      'bias': jnp.zeros((2,), dtype=jnp.float32),
    }

    def loss(params, x, y):
      prediction = x @ params['kernel'].astype(dtype)
      prediction = prediction + params['bias'].astype(dtype)
      return jnp.mean((prediction - y) ** 2)

    expected = jax.grad(loss)(params, x, y)

    def body(params, x, y):
      result = DynamicScale(scale=16.).value_and_grad(
        loss, axis_name='data'
      )(params, x, y)
      return result.grad, result.finite

    if mapping == 'pmap':
      actual, finite = jax.pmap(
        body, axis_name='data', in_axes=(None, 0, 0), devices=devices
      )(
        params,
        x.reshape(device_count, -1, 3),
        y.reshape(device_count, -1, 2),
      )
      actual = jax.tree.map(lambda g: g[0], actual)
    else:
      mesh = Mesh(np.array(devices), ('data',), axis_types=(AxisType.Auto,))
      actual, finite = jax.jit(
        jax.shard_map(
          body,
          mesh=mesh,
          in_specs=(P(), P('data'), P('data')),
          out_specs=(P(), P()),
          check_vma=mapping == 'shard_map',
        )
      )(params, x, y)

    self.assertTrue(np.all(finite))
    for actual_leaf, expected_leaf in zip(
      jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
      np.testing.assert_allclose(
        actual_leaf,
        expected_leaf,
        rtol=max(1e-6, float(jnp.finfo(dtype).eps)),
      )

  @parameterized.parameters(
    {'argnums': 0},
    {'argnums': (0, 1)},
    {'argnums': -3},
    {'argnums': np.int64(0)},
  )
  def test_argnums_and_auxiliary_values(self, argnums):
    if jax.local_device_count() < 4:
      self.skipTest('At least 4 local devices required')
    mesh = Mesh(
      np.array(jax.local_devices()[:4]),
      ('data',),
      axis_types=(AxisType.Auto,),
    )
    x = jnp.arange(8, dtype=jnp.float32)

    def loss(weight, bias, x):
      return jnp.mean((weight * x + bias) ** 2), x + 1

    def body(weight, bias, x):
      result = DynamicScale(scale=16.).value_and_grad(
        loss, argnums=argnums, has_aux=True, axis_name='data'
      )(weight, bias, x)
      return result.grad, result.aux[1]

    actual, auxiliary = jax.jit(
      jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(P(), P(), P('data')),
        out_specs=(P(), P('data')),
      )
    )(jnp.array(2.), jnp.array(1.), x)
    (_, _), expected = jax.value_and_grad(
      loss, argnums=argnums, has_aux=True
    )(jnp.array(2.), jnp.array(1.), x)
    for actual_leaf, expected_leaf in zip(
      jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
      np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=1e-6)
    np.testing.assert_array_equal(auxiliary, x + 1)

  @parameterized.product(distributed=(False, True), overflow=(False, True))
  def test_loss_scale_state(self, distributed, overflow):
    x = jnp.arange(8, dtype=jnp.float32)
    if overflow:
      x = x.at[0].set(jnp.inf)

    def body(weight, x):
      result = DynamicScale(scale=16.).value_and_grad(
        lambda weight, x: jnp.mean(weight * x),
        axis_name='data' if distributed else None,
      )(weight, x)
      return (
        result.grad,
        result.finite,
        result.dynamic_scale.scale,
        result.dynamic_scale.fin_steps,
      )

    if distributed:
      if jax.local_device_count() < 4:
        self.skipTest('At least 4 local devices required')
      mesh = Mesh(
        np.array(jax.local_devices()[:4]),
        ('data',),
        axis_types=(AxisType.Auto,),
      )
      body = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(P(), P('data')),
        out_specs=(P(), P(), P(), P()),
      )
    grad, finite, scale, fin_steps = jax.jit(body)(jnp.array(2.), x)
    self.assertEqual(bool(finite), not overflow)
    self.assertEqual(float(scale), 8. if overflow else 16.)
    self.assertEqual(int(fin_steps), 0 if overflow else 1)
    if overflow:
      self.assertTrue(bool(jnp.isinf(grad)))
    else:
      np.testing.assert_allclose(grad, jnp.mean(x))


if __name__ == '__main__':
  absltest.main()
