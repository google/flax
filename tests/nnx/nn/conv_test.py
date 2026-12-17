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

from collections.abc import Sequence
from functools import partial
import typing as tp

import jax
from absl.testing import absltest
from absl.testing import parameterized
from jax import numpy as jnp
from jax.lax import Precision
import numpy as np

from flax import linen
from flax import nnx
from flax.typing import PaddingLike, Dtype, PrecisionLike


class TestConvLinenConsistency(parameterized.TestCase):
  @parameterized.product(
    strides=[None, (2, 3)],
    padding=['VALID', 'CIRCULAR', 'REFLECT', (4, 2)],
    input_dilation=[(2, 3)],
    kernel_dilation=[(2, 3)],
    feature_group_count=[3],
    use_bias=[True, False],
    use_mask=[False, True],
    dtype=[jnp.float32],
    param_dtype=[jnp.float16],
    precision=[Precision.HIGHEST],
    preferred_element_type=[None, jnp.float32],
  )
  def test_nnx_linen_conv_equivalence(
    self,
    strides: tp.Union[None, int, tp.Sequence[int]],
    padding: PaddingLike,
    input_dilation: tp.Union[None, int, tp.Sequence[int]],
    kernel_dilation: tp.Union[None, int, tp.Sequence[int]],
    feature_group_count: int,
    use_bias: bool,
    use_mask: bool,
    dtype: tp.Optional[Dtype],
    param_dtype: Dtype,
    precision: PrecisionLike,
    preferred_element_type: tp.Optional[Dtype],
  ):
    key = jax.random.key(42)
    rngs = nnx.Rngs(42)
    IN_FEATURES = 3
    OUT_FEATURES = 6
    INPUT_SHAPE = (24, 9, IN_FEATURES)
    kernel_size = (7, 4)
    if use_mask:
      mask = jnp.tril(jnp.ones((7, 4, 1, 6)))
    else:
      mask = None

    # Cannot use string padding specification for transpose conv
    if isinstance(input_dilation, Sequence) or (
      isinstance(input_dilation, int) and input_dilation > 1
    ):
      padding = (4, 2)

    x = jax.numpy.ones(INPUT_SHAPE)
    model_nnx = nnx.Conv(
      IN_FEATURES,
      OUT_FEATURES,
      kernel_size,
      strides,
      padding=padding,
      input_dilation=input_dilation,
      kernel_dilation=kernel_dilation,
      feature_group_count=feature_group_count,
      use_bias=use_bias,
      mask=mask,
      dtype=dtype,
      param_dtype=param_dtype,
      precision=precision,
      preferred_element_type=preferred_element_type,
      rngs=rngs,
    )
    if preferred_element_type is not None:
      conv_general_dilated = partial(
        jax.lax.conv_general_dilated,
        preferred_element_type=preferred_element_type,
      )
    else:
      conv_general_dilated = None
    model = linen.Conv(
      OUT_FEATURES,
      kernel_size=kernel_size,
      strides=strides,
      padding=padding,
      input_dilation=input_dilation,
      kernel_dilation=kernel_dilation,
      feature_group_count=feature_group_count,
      use_bias=use_bias,
      mask=mask,
      dtype=dtype,
      param_dtype=param_dtype,
      precision=precision,
      conv_general_dilated=conv_general_dilated,
    )
    variables = model.init(key, x)
    model_nnx.kernel[...] = variables['params']['kernel']
    if use_bias:
      model_nnx.bias[...] = variables['params']['bias']

    out_nnx = model_nnx(x)
    out = model.apply(variables, x)
    assert isinstance(out, jax.Array)
    np.testing.assert_array_equal(out, out_nnx)

  @parameterized.product(
    strides=[None, (2, 3)],
    padding=['VALID', 'CIRCULAR', (4, 2)],
    kernel_dilation=[(2, 3)],
    use_bias=[True, False],
    use_mask=[False, True],
    dtype=[jnp.float32],
    param_dtype=[jnp.float16],
    precision=[Precision.HIGHEST],
    preferred_element_type=[None, jnp.float32],
  )
  def test_nnx_linen_convtranspose_equivalence(
    self,
    strides: tp.Union[None, tp.Sequence[int]],
    padding: PaddingLike,
    kernel_dilation: tp.Union[None, tp.Sequence[int]],
    use_bias: bool,
    use_mask: bool,
    dtype: tp.Optional[Dtype],
    param_dtype: Dtype,
    precision: PrecisionLike,
    preferred_element_type: tp.Optional[Dtype],
  ):
    key = jax.random.key(42)
    rngs = nnx.Rngs(42)
    IN_FEATURES = 3
    OUT_FEATURES = 6
    INPUT_SHAPE = (24, 9, IN_FEATURES)
    kernel_size = (7, 4)
    if use_mask:
      mask = jnp.tril(jnp.ones((7, 4, 3, 6)))
    else:
      mask = None

    x = jax.numpy.ones(INPUT_SHAPE)
    model_nnx = nnx.ConvTranspose(
      IN_FEATURES,
      OUT_FEATURES,
      kernel_size,
      strides,
      padding=padding,
      kernel_dilation=kernel_dilation,
      use_bias=use_bias,
      mask=mask,
      dtype=dtype,
      param_dtype=param_dtype,
      precision=precision,
      preferred_element_type=preferred_element_type,
      rngs=rngs,
    )
    model = linen.ConvTranspose(
      OUT_FEATURES,
      kernel_size=kernel_size,
      strides=strides,
      padding=padding,
      kernel_dilation=kernel_dilation,
      use_bias=use_bias,
      mask=mask,
      dtype=dtype,
      param_dtype=param_dtype,
      precision=precision,
      preferred_element_type=preferred_element_type,
    )
    variables = model.init(key, x)
    model_nnx.kernel[...] = variables['params']['kernel']
    if use_bias:
      assert model_nnx.bias is not None
      model_nnx.bias[...] = variables['params']['bias']

    out_nnx = model_nnx(x)
    out = model.apply(variables, x)
    assert isinstance(out, jax.Array)
    np.testing.assert_array_equal(out, out_nnx)


class TestConvValidation(parameterized.TestCase):

  @parameterized.parameters(
    (3, 2, r'in_features \(3\) must be divisible by feature_group_count \(2\)'),
    (8, 3, r'in_features \(8\) must be divisible by feature_group_count \(3\)'),
    (4, 0, 'feature_group_count must be a positive integer, but got 0'),
    (4, -2, 'feature_group_count must be a positive integer, but got -2'),
  )
  def test_invalid_feature_group_count(
    self, in_features, feature_group_count, match
  ):
    with self.assertRaisesRegex(ValueError, match):
      nnx.Conv(
        in_features,
        6,
        kernel_size=(3,),
        feature_group_count=feature_group_count,
        rngs=nnx.Rngs(0),
      )

  def test_valid_feature_group_count(self):
    model = nnx.Conv(
      4, 6, kernel_size=(3,), feature_group_count=2, rngs=nnx.Rngs(0)
    )
    self.assertEqual(model.kernel.shape, (3, 2, 6))
    y = model(jnp.ones((1, 8, 4)))
    self.assertEqual(y.shape, (1, 8, 6))


class TestConvTranspose(parameterized.TestCase):
  @parameterized.product(
    strides=[1, 2, 3, 4], kernel_size=[2, 3, 4, 5], kernel_dilation=[1, 2]
  )
  def test_circular_transpose_kernel_is_conv_transpose(
    self, strides: int, kernel_size: int, kernel_dilation: int
  ):
    # With the same kernel, <g, Conv(x)> == <ConvTranspose(g), x>.
    kwargs = dict(
      kernel_size=(kernel_size, kernel_size),
      strides=strides,
      kernel_dilation=kernel_dilation,
      padding='CIRCULAR',
      use_bias=False,
      precision=Precision.HIGHEST,
      rngs=nnx.Rngs(0),
    )
    conv = nnx.Conv(2, 3, **kwargs)
    conv_transpose = nnx.ConvTranspose(3, 2, transpose_kernel=True, **kwargs)
    conv_transpose.kernel[...] = conv.kernel[...]
    x = jax.random.normal(jax.random.key(1), (1, 12, 12, 2))
    y = conv(x)
    g = jax.random.normal(jax.random.key(2), y.shape)
    np.testing.assert_allclose(
      jnp.vdot(g, y), jnp.vdot(conv_transpose(g), x), atol=1e-4
    )


if __name__ == '__main__':
  absltest.main()