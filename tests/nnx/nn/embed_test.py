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

import typing as tp

import jax
from absl.testing import absltest
from absl.testing import parameterized
from jax import numpy as jnp
import numpy as np

from flax import linen
from flax import nnx
from flax.typing import Dtype


class TestLinenConsistency(parameterized.TestCase):
  @parameterized.product(
    input_dtype=[jnp.int16, jnp.int32],
    num_embeddings=[1, 7],
    dtype=[jnp.float32, jnp.float16],
    param_dtype=[jnp.float32, jnp.float16],
  )
  def test_nnx_linen_equivalence(
    self,
    input_dtype: tp.Optional[Dtype],
    num_embeddings: int,
    dtype: tp.Optional[Dtype],
    param_dtype: Dtype,
  ):
    key = jax.random.key(42)
    rngs = nnx.Rngs(42)
    IN_FEATURES = 32
    NUM_EMBEDDINGS = num_embeddings

    x = jax.numpy.arange(NUM_EMBEDDINGS, dtype=input_dtype)
    model_nnx = nnx.eval_shape(
      lambda rngs: nnx.Embed(
        NUM_EMBEDDINGS,
        IN_FEATURES,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
      ),
      rngs,
    )
    model = linen.Embed(
      NUM_EMBEDDINGS, IN_FEATURES, dtype=dtype, param_dtype=param_dtype
    )
    variables = model.init(key, x)
    model_nnx.embedding.set_value(variables['params']['embedding'])

    out_nnx = model_nnx(x)
    out = model.apply(variables, x)
    assert isinstance(out, jax.Array)
    np.testing.assert_array_equal(out, out_nnx)

    x = jax.numpy.ones((10,), dtype=input_dtype) * 10
    out_nnx = model_nnx(x)
    out = model.apply(variables, x)
    assert isinstance(out, jax.Array)
    np.testing.assert_array_equal(out, out_nnx)

  def test_embed_promotes_dtype_after_take(self):
    def _convert_shapes(jaxpr, src_dtype, dst_dtype):
      return [
        eqn.outvars[0].aval.shape
        for eqn in jaxpr.eqns
        if eqn.primitive.name == 'convert_element_type'
        and eqn.invars[0].aval.dtype == src_dtype
        and eqn.outvars[0].aval.dtype == dst_dtype
      ]

    model = nnx.Embed(
      num_embeddings=64,
      features=8,
      dtype=jnp.bfloat16,
      param_dtype=jnp.float32,
      rngs=nnx.Rngs(0),
    )
    x = jnp.array([[1, -1, 3, 100]])
    graphdef, state = nnx.split(model)

    fwd_jaxpr = jax.make_jaxpr(lambda s, idx: nnx.merge(graphdef, s)(idx))(
      state, x
    ).jaxpr
    self.assertEqual(
      _convert_shapes(fwd_jaxpr, jnp.float32, jnp.bfloat16), [(1, 4, 8)]
    )

    out = model(x)
    expected = jnp.take(model.embedding[...].astype(jnp.bfloat16), x, axis=0)
    self.assertEqual(out.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
      np.asarray(out, dtype=np.float32),
      np.asarray(expected, dtype=np.float32),
      rtol=0,
      atol=0,
      equal_nan=True,
    )

    # out_sharding path (auto_axes) matches standard path and output dtype.
    mesh = jax.sharding.Mesh(
      np.array(jax.devices()[:1]),
      ('data',),
      axis_types=(jax.sharding.AxisType.Explicit,),
    )
    with jax.set_mesh(mesh):
      sharded_out = model(x, out_sharding=jax.sharding.PartitionSpec(None))
    self.assertEqual(sharded_out.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
      np.asarray(sharded_out, dtype=np.float32),
      np.asarray(expected, dtype=np.float32),
      rtol=0,
      atol=0,
      equal_nan=True,
    )

    # When num_embeddings == 1, casting before broadcast converts only 1 row.
    single_model = nnx.Embed(
      num_embeddings=1,
      features=8,
      dtype=jnp.bfloat16,
      param_dtype=jnp.float32,
      rngs=nnx.Rngs(0),
    )
    single_gdef, single_state = nnx.split(single_model)
    single_jaxpr = jax.make_jaxpr(
      lambda s, idx: nnx.merge(single_gdef, s)(idx)
    )(single_state, jnp.zeros((2, 4), jnp.int32)).jaxpr
    self.assertEqual(
      _convert_shapes(single_jaxpr, jnp.float32, jnp.bfloat16), [(1, 8)]
    )

    # Mixed integer-to-floating preserves NaN out-of-bounds fill semantics.
    int_model = nnx.Embed(
      num_embeddings=4,
      features=3,
      dtype=jnp.float32,
      param_dtype=jnp.int32,
      embedding_init=nnx.initializers.ones,
      rngs=nnx.Rngs(0),
    )
    oob_out = int_model(jnp.array([0, 100]))
    self.assertEqual(oob_out.dtype, jnp.float32)
    np.testing.assert_array_equal(oob_out[0], np.ones((3,), dtype=np.float32))
    self.assertTrue(np.all(np.isnan(np.asarray(oob_out[1]))))

    # Widening casts (bf16 params -> fp32 compute) keep fp32 gradient
    # accumulation for repeated indices.
    widen_model = nnx.Embed(
      num_embeddings=4,
      features=2,
      dtype=jnp.float32,
      param_dtype=jnp.bfloat16,
      rngs=nnx.Rngs(0),
    )
    widen_x = jnp.array([0, 0])
    weights = jnp.array([1.0, -0.9990234375], dtype=jnp.float32)

    def widen_loss(m):
      return jnp.sum(m(widen_x) * weights[:, None])

    widen_grad = nnx.grad(widen_loss)(widen_model)['embedding'][...]
    self.assertEqual(widen_grad.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
      np.asarray(widen_grad[0], dtype=np.float32),
      np.full((2,), 0.0009765625, dtype=np.float32),
      rtol=0,
      atol=0,
    )


if __name__ == '__main__':
  absltest.main()
