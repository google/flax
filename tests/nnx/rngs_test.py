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

from functools import partial
from typing import Any
import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from flax import nnx
from flax import errors


class TestRngs(parameterized.TestCase):
  def test_call(self):
    rngs = nnx.Rngs(0)
    key = rngs()

  def test_fallback(self):
    rngs = nnx.Rngs(0)
    key = rngs.dropout()

  def test_fallback_error_no_default(self):
    rngs = nnx.Rngs(some_name=0)
    with self.assertRaisesRegex(AttributeError, 'No RngStream named'):
      key = rngs.dropout()

  def test_rng_stream(self):
    key0 = jax.random.key(0)
    rngs = nnx.Rngs(params=key0)
    self.assertEqual(rngs.params.count[...], 0)

    key1 = rngs.params()
    self.assertEqual(rngs.params.count[...], 1)
    self.assertIs(rngs.params.key[...], key0)
    self.assertFalse(jnp.allclose(key0, key1))

    key2 = rngs.params()
    self.assertEqual(rngs.params.count[...], 2)
    self.assertIs(rngs.params.key[...], key0)
    self.assertFalse(jnp.allclose(key1, key2))

  def test_rng_trace_level_constraints(self):
    rngs = nnx.Rngs(0)

    @jax.jit
    def f():
      with self.assertRaisesRegex(
        errors.TraceContextError,
        'Cannot mutate RngCount from a different trace level',
      ):
        rngs.params()

    f()

    rngs1: Any = None

    @jax.jit
    def h():
      nonlocal rngs1
      rngs1 = nnx.Rngs(1)

    h()

    self.assertIsInstance(rngs1, nnx.Rngs)
    with self.assertRaisesRegex(
      errors.TraceContextError,
      'Cannot mutate RngCount from a different trace level',
    ):
      rngs1.params()

  def test_jit_updates(self):
    class Foo(nnx.Module):
      def __init__(self, not_rngs):
        rngs = not_rngs
        self.linear = nnx.Linear(2, 2, rngs=rngs)
        self.dropout = nnx.Dropout(0.5, deterministic=False)

      def __call__(self, x, rngs):
        x = self.linear(x)
        x = self.dropout(x, rngs=rngs)
        return x

    rngs = nnx.Rngs(0)
    m = Foo(rngs)

    # +1 for the Linear kernel, +1 for the Linear bias
    self.assertEqual(rngs['default'].count[...], 2)

    @nnx.jit
    def f(m: Foo, x: jax.Array, not_rngs: nnx.Rngs):
      rngs = not_rngs
      x = m(x, rngs)
      x = m(x, rngs)
      return x

    x = jnp.ones((2, 2))
    x = f(m, x, rngs)

    # +1 for the Dropout mask
    self.assertEqual(rngs['default'].count[...], 4)

  def test_lifting_rng_state(self):
    class Foo(nnx.Module):
      def __init__(self, rngs):
        self.rngs = rngs
        self.dropout = nnx.Dropout(0.5, deterministic=False)
        self.linear = nnx.Linear(2, 3, rngs=rngs)

      def __call__(self, x):
        x = self.linear(x)
        x = self.dropout(x, rngs=self.rngs)
        return x

    rngs = nnx.Rngs(params=0, dropout=1)
    m = Foo(rngs)
    graphdef, params, rng_counts, dropout_keys, param_keys = nnx.split(
      m, nnx.Param, nnx.RngCount, 'dropout', 'params'
    )

    self.assertEqual(m.rngs.params.count[...], 2)
    self.assertEqual(m.rngs['dropout'].count[...], 0)
    self.assertLen(nnx.to_flat_state(dropout_keys), 1)
    self.assertLen(nnx.to_flat_state(param_keys), 1)
    self.assertLen(nnx.to_flat_state(rng_counts), 2)

    # split dropout keys
    split_dropout_keys = jax.tree.map(
      lambda x: jax.random.split(x, 4), dropout_keys
    )
    # replicate params
    params = jax.tree.map(lambda x: jnp.stack([x] * 4, axis=0), params)

    @partial(
      jax.vmap,
      in_axes=(0, 0, None, None, 0),
      out_axes=(0, 0, None),
    )
    def f(params, dropout_keys, param_keys, rng_counts, x):
      m = nnx.merge(graphdef, params, dropout_keys, param_keys, rng_counts)
      y = m(x)
      _, params, rng_counts, dropout_keys, param_keys = nnx.split(
        m, nnx.Param, nnx.RngCount, 'dropout', 'params'
      )
      return y, params, rng_counts

    x = jnp.ones((4, 1, 2))
    y, params, rng_counts = f(
      params,
      split_dropout_keys,
      param_keys,
      rng_counts,
      x,
    )

    nnx.update(m, params, dropout_keys, param_keys, rng_counts)

    self.assertEqual(y.shape, (4, 1, 3))
    self.assertEqual(m.rngs.params.count[...], 2)
    self.assertEqual(m.rngs['dropout'].count[...], 1)

  @parameterized.parameters(True, False)
  def test_reseed(self, graph):
    class Model(nnx.Module):
      def __init__(self, rngs):
        self.linear = nnx.Linear(2, 3, rngs=rngs)
        self.dropout = nnx.Dropout(0.5, deterministic=False, rngs=rngs)

      def __call__(self, x):
        return self.dropout(self.linear(x))

    model = Model(nnx.Rngs(params=0, dropout=42))
    x = jnp.ones((1, 2))

    y1 = model(x)

    nnx.reseed(model, graph=graph, dropout=42)
    y2 = model(x)

    np.testing.assert_allclose(y1, y2)

  @parameterized.product(
      graph=[True, False],
      graph_updates=[True, False],
  )
  def test_split_rngs(self, graph: bool, graph_updates: bool):
    rngs = nnx.Rngs(params=0, dropout=1)
    result = nnx.split_rngs(
        rngs, splits=5, graph=graph, graph_updates=graph_updates
    )
    if graph and graph_updates:
      self.assertEqual(rngs.params.key.shape, (5,))
      self.assertEqual(rngs['dropout'].key.shape, (5,))
      nnx.restore_rngs(result)
      self.assertEqual(rngs.params.key.shape, ())
      self.assertEqual(rngs['dropout'].key.shape, ())
    else:
      self.assertEqual(rngs.params.key.shape, ())
      self.assertEqual(rngs['dropout'].key.shape, ())
      self.assertEqual(result.params.key.shape, (5,))
      self.assertEqual(result['dropout'].key.shape, (5,))

  @parameterized.product(
      graph=[True, False],
      graph_updates=[True, False],
  )
  def test_fork_rngs(self, graph: bool, graph_updates: bool):
    rngs = nnx.Rngs(params=0, dropout=1)
    original_key = rngs.params.key[...].copy()

    result = nnx.fork_rngs(rngs, graph=graph, graph_updates=graph_updates)

    # jax.random.key_data is needed because np.allclose raises a TypeError
    # when implicitly converting PRNGKey dtypes to NumPy arrays.
    def _get_data(x):
      arr = (
          x[...]
          if hasattr(x, '__getitem__') and not isinstance(x, jax.Array)
          else x
      )
      return jax.random.key_data(arr)

    if graph and graph_updates:
      self.assertFalse(
          np.allclose(_get_data(rngs.params.key[...]), _get_data(original_key))
      )
      nnx.restore_rngs(result)
      np.testing.assert_allclose(
          _get_data(rngs.params.key[...]), _get_data(original_key)
      )
    else:
      np.testing.assert_allclose(
          _get_data(rngs.params.key[...]), _get_data(original_key)
      )
      self.assertFalse(
          np.allclose(
              _get_data(result.params.key[...]), _get_data(original_key)
          )
      )

  def test_random_helpers(self):
    rngs = nnx.Rngs(0, params=1)

    x_nnx = rngs.normal((2, 3))
    x_jax = jax.random.normal(jax.random.fold_in(jax.random.key(0), 0), (2, 3))
    np.testing.assert_allclose(x_nnx, x_jax)

    x_nnx = rngs.params.uniform((2, 3))
    x_jax = jax.random.uniform(jax.random.fold_in(jax.random.key(1), 0), (2, 3))
    np.testing.assert_allclose(x_nnx, x_jax)

    x_nnx = rngs.lecun_normal()((2, 3))
    x_jax = jax.nn.initializers.lecun_normal()(
        jax.random.fold_in(jax.random.key(0), 1), (2, 3)
    )
    np.testing.assert_allclose(x_nnx, x_jax)

    x_nnx = rngs.params.lecun_uniform()((2, 3))
    x_jax = jax.nn.initializers.lecun_uniform()(
        jax.random.fold_in(jax.random.key(1), 1), (2, 3)
    )
    np.testing.assert_allclose(x_nnx, x_jax)

  @parameterized.parameters(True, False)
  def test_split_int_splits_all_streams(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1)
    new_rngs = nnx.with_rngs(rngs, split=4, graph=graph, graph_updates=False)

    self.assertEqual(new_rngs.params.key.shape, (4,))
    self.assertEqual(new_rngs['dropout'].key.shape, (4,))

  @parameterized.parameters(True, False)
  def test_split_tuple_splits_all_streams(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1)
    new_rngs = nnx.with_rngs(
        rngs, split=(2, 3), graph=graph, graph_updates=False
    )

    self.assertEqual(new_rngs.params.key.shape, (2, 3))
    self.assertEqual(new_rngs['dropout'].key.shape, (2, 3))

  @parameterized.parameters(True, False)
  def test_fork_forks_all_streams(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1)
    original_params_key = rngs.params.key[...]
    original_dropout_key = rngs['dropout'].key[...]

    new_rngs = nnx.with_rngs(rngs, fork=..., graph=graph, graph_updates=False)

    # Forked keys are scalar and differ from originals
    self.assertEqual(new_rngs.params.key.shape, ())
    self.assertEqual(new_rngs['dropout'].key.shape, ())
    self.assertFalse(
        jnp.array_equal(new_rngs.params.key[...], original_params_key)
    )
    self.assertFalse(
        jnp.array_equal(new_rngs['dropout'].key[...], original_dropout_key)
    )

  @parameterized.parameters(True, False)
  def test_split_mapping_applies_per_filter(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1, noise=2)
    new_rngs = nnx.with_rngs(
        rngs, split={'params': 4, ...: (2, 3)}, graph=graph, graph_updates=False
    )

    self.assertEqual(new_rngs.params.key.shape, (4,))
    self.assertEqual(new_rngs['dropout'].key.shape, (2, 3))
    self.assertEqual(new_rngs.noise.key.shape, (2, 3))

  @parameterized.parameters(True, False)
  def test_split_mapping_first_matching_filter_wins(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1)
    # 'params' filter comes before '...' so it should match first
    new_rngs = nnx.with_rngs(
        rngs, split={'params': 4, ...: 8}, graph=graph, graph_updates=False
    )

    self.assertEqual(new_rngs.params.key.shape, (4,))
    self.assertEqual(new_rngs['dropout'].key.shape, (8,))

  @parameterized.parameters(True, False)
  def test_split_some_fork_rest(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1)
    new_rngs = nnx.with_rngs(
        rngs, split={'params': 4}, fork=..., graph=graph, graph_updates=False
    )

    self.assertEqual(new_rngs.params.key.shape, (4,))
    # dropout not matched by split → forked (scalar)
    self.assertEqual(new_rngs['dropout'].key.shape, ())

  @parameterized.parameters(True, False)
  def test_original_base_key_not_replaced(self, graph):
    # nnx.with_rngs advances the original stream's counter (consuming one step to
    # derive the new keys) but does not replace the original's base key.
    rngs = nnx.Rngs(params=0, dropout=1)
    original_key_var = rngs.params.key

    nnx.with_rngs(rngs, split=4, graph=graph, graph_updates=False)

    self.assertIs(rngs.params.key, original_key_var)
    self.assertEqual(rngs.params.key.shape, ())

  @parameterized.parameters(True, False)
  def test_unmatched_streams_returned_unchanged(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1)
    # Only fork 'params'; 'dropout' matches neither split nor fork
    new_rngs = nnx.with_rngs(
        rngs, fork='params', graph=graph, graph_updates=False
    )

    self.assertIsNot(new_rngs['dropout'], rngs['dropout'])  # new tree, but...
    self.assertTrue(
        jnp.array_equal(new_rngs['dropout'].key[...], rngs['dropout'].key[...])
    )
    self.assertEqual(new_rngs['dropout'].key.shape, ())

  @parameterized.parameters(True, False)
  def test_split_and_fork_same_stream_raises(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1)
    with self.assertRaisesRegex(ValueError, re.compile(r'multiple rules')):
      nnx.with_rngs(
          rngs,
          split={'params': 4},
          fork='params',
          graph=graph,
          graph_updates=False,
      )

  @parameterized.parameters(True, False)
  def test_works_on_plain_pytree(self, graph):
    params_stream = nnx.RngStream(0, tag='params')
    dropout_stream = nnx.RngStream(1, tag='dropout')
    tree = {'a': params_stream, 'b': dropout_stream}

    new_tree = nnx.with_rngs(tree, split=4, graph=graph, graph_updates=False)

    self.assertEqual(new_tree['a'].key.shape, (4,))
    self.assertEqual(new_tree['b'].key.shape, (4,))
    # Originals unchanged
    self.assertEqual(params_stream.key.shape, ())

  def test_rng_stream_broadcast(self):
    rng_stream = nnx.RngStream(jax.random.key(0), tag='params')

    # Test int broadcast
    broadcasted_stream = rng_stream.broadcast(5)
    self.assertEqual(broadcasted_stream.key.shape, (5,))
    self.assertEqual(broadcasted_stream.count.shape, (5,))

    # Test tuple broadcast
    broadcasted_stream_tuple = rng_stream.broadcast((2, 3))
    self.assertEqual(broadcasted_stream_tuple.key.shape, (2, 3))
    self.assertEqual(broadcasted_stream_tuple.count.shape, (2, 3))

  def test_rngs_broadcast(self):
    rngs = nnx.Rngs(params=1, dropout=2)

    # Test int broadcast
    broadcasted_rngs = rngs.broadcast(5)
    self.assertEqual(broadcasted_rngs.params.key.shape, (5,))
    self.assertEqual(broadcasted_rngs.dropout.key.shape, (5,))

    # Test mapping broadcast
    broadcasted_rngs_mapped = rngs.broadcast({'params': 5, 'dropout': None})
    self.assertEqual(broadcasted_rngs_mapped.params.key.shape, (5,))
    self.assertEqual(broadcasted_rngs_mapped.dropout.key.shape, ())

  def test_split_none_preserves_count(self):
    # Streams passed through split (value None / unmatched) must keep their
    # counter so already-consumed keys are not re-emitted.
    rngs = nnx.Rngs(params=1, dropout=2)
    consumed_key1 = rngs.dropout()
    consumed_key2 = rngs.dropout()

    new_rngs = rngs.split({'params': 5, 'dropout': None})

    self.assertEqual(new_rngs.params.key.shape, (5,))
    self.assertEqual(new_rngs.dropout.count[...], 2)
    self.assertFalse(jnp.array_equal(new_rngs.dropout(), consumed_key1))
    self.assertFalse(jnp.array_equal(new_rngs.dropout(), consumed_key2))

  def test_broadcast_none_preserves_count(self):
    rngs = nnx.Rngs(params=1, dropout=2)
    consumed_key = rngs.dropout()

    new_rngs = rngs.broadcast({'params': 5, 'dropout': None})

    self.assertEqual(new_rngs.params.key.shape, (5,))
    self.assertEqual(new_rngs.dropout.count[...], 1)
    self.assertFalse(jnp.array_equal(new_rngs.dropout(), consumed_key))

  @parameterized.parameters(True, False)
  def test_with_rngs_decorator(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1)

    @nnx.with_rngs(split=4, graph=graph, graph_updates=False)
    def f(r):
      return r.params.key.shape, r['dropout'].key.shape

    params_shape, dropout_shape = f(rngs)
    self.assertEqual(params_shape, (4,))
    self.assertEqual(dropout_shape, (4,))

  @parameterized.parameters(True, False)
  def test_with_rngs_broadcast(self, graph):
    rngs = nnx.Rngs(params=0, dropout=1)

    # Test int broadcast
    new_rngs = nnx.with_rngs(
        rngs, broadcast=5, graph=graph, graph_updates=False
    )
    self.assertEqual(new_rngs.params.key.shape, (5,))
    self.assertEqual(new_rngs.dropout.key.shape, (5,))

    # Test mapping broadcast
    new_rngs_mapped = nnx.with_rngs(
        rngs, broadcast={'params': 5}, graph=graph, graph_updates=False
    )
    self.assertEqual(new_rngs_mapped.params.key.shape, (5,))
    self.assertEqual(new_rngs_mapped['dropout'].key.shape, ())

  @parameterized.parameters(True, False)
  def test_with_rngs_specific_rule_overrides_wildcard(self, graph):
    # Wildcard split + specific fork
    rngs = nnx.Rngs(params=0, dropout=1)
    orig_dropout_key = rngs['dropout'].key[...].copy()
    r1 = nnx.with_rngs(
        rngs, split=4, fork='dropout', graph=graph, graph_updates=False
    )
    self.assertEqual(r1.params.key.shape, (4,))
    self.assertEqual(r1['dropout'].key.shape, ())
    self.assertFalse(jnp.array_equal(r1['dropout'].key[...], orig_dropout_key))

    # Wildcard split + specific broadcast
    rngs = nnx.Rngs(params=0, dropout=1)
    r2 = nnx.with_rngs(
        rngs,
        split=4,
        broadcast={'dropout': 4},
        graph=graph,
        graph_updates=False,
    )
    self.assertEqual(r2.params.key.shape, (4,))
    self.assertEqual(r2['dropout'].key.shape, (4,))
    # Split keys are distinct; broadcasted keys are all identical.
    self.assertFalse(jnp.all(r2.params.key[...] == r2.params.key[...][0]))
    self.assertTrue(jnp.all(r2['dropout'].key[...] == r2['dropout'].key[...][0]))

    # Wildcard broadcast + specific fork
    rngs = nnx.Rngs(params=0, dropout=1)
    orig_dropout_key = rngs['dropout'].key[...].copy()
    r3 = nnx.with_rngs(
        rngs, broadcast=4, fork='dropout', graph=graph, graph_updates=False
    )
    self.assertEqual(r3.params.key.shape, (4,))
    self.assertTrue(jnp.all(r3.params.key[...] == r3.params.key[...][0]))
    self.assertEqual(r3['dropout'].key.shape, ())
    self.assertFalse(jnp.array_equal(r3['dropout'].key[...], orig_dropout_key))

    # Mapping with fallback wildcard + specific broadcast on another stream
    rngs = nnx.Rngs(params=0, dropout=1, noise=2)
    r4 = nnx.with_rngs(
        rngs,
        split={'params': 4, ...: 8},
        broadcast={'dropout': 2},
        graph=graph,
        graph_updates=False,
    )
    self.assertEqual(r4.params.key.shape, (4,))
    self.assertEqual(r4['dropout'].key.shape, (2,))
    self.assertTrue(jnp.all(r4['dropout'].key[...] == r4['dropout'].key[...][0]))
    self.assertEqual(r4.noise.key.shape, (8,))

  @parameterized.parameters(True, False)
  def test_with_rngs_conflicting_wildcards_raise(self, graph):
    for kwargs in (
        dict(split=4, fork=...),
        dict(split=4, broadcast=4),
        dict(broadcast=4, fork=...),
        dict(split={nnx.Everything(): 4}, fork=True),
    ):
      rngs = nnx.Rngs(params=0, dropout=1)
      with self.assertRaisesRegex(ValueError, re.compile(r'multiple rules')):
        nnx.with_rngs(rngs, graph=graph, graph_updates=False, **kwargs)

  @parameterized.product(
      graph=[True, False],
      graph_updates=[True, False],
  )
  def test_fork_rngs_mapping_first_match_wins(
      self, graph: bool, graph_updates: bool
  ):
    with warnings.catch_warnings():
      warnings.simplefilter('ignore', DeprecationWarning)
      # First matching filter has split=None, fallback wildcard has split=4.
      rngs = nnx.Rngs(params=0, dropout=1)
      orig_params_key = rngs.params.key[...].copy()
      orig_dropout_key = rngs['dropout'].key[...].copy()
      res = nnx.fork_rngs(
          rngs,
          split={'params': None, ...: 4},
          graph=graph,
          graph_updates=graph_updates,
      )
      if graph and graph_updates:
        self.assertEqual(rngs.params.key.shape, ())
        self.assertEqual(rngs['dropout'].key.shape, (4,))
        nnx.restore_rngs(res)
        self.assertTrue(jnp.array_equal(rngs.params.key[...], orig_params_key))
        self.assertTrue(
            jnp.array_equal(rngs['dropout'].key[...], orig_dropout_key)
        )
      else:
        self.assertEqual(res.params.key.shape, ())
        self.assertEqual(res['dropout'].key.shape, (4,))

      # First matching filter has split=4, fallback wildcard has split=None.
      rngs2 = nnx.Rngs(params=0, dropout=1)
      orig_params_key2 = rngs2.params.key[...].copy()
      orig_dropout_key2 = rngs2['dropout'].key[...].copy()
      res2 = nnx.fork_rngs(
          rngs2,
          split={'params': 4, ...: None},
          graph=graph,
          graph_updates=graph_updates,
      )
      if graph and graph_updates:
        self.assertEqual(rngs2.params.key.shape, (4,))
        self.assertEqual(rngs2['dropout'].key.shape, ())
        nnx.restore_rngs(res2)
        self.assertTrue(
            jnp.array_equal(rngs2.params.key[...], orig_params_key2)
        )
        self.assertTrue(
            jnp.array_equal(rngs2['dropout'].key[...], orig_dropout_key2)
        )
      else:
        self.assertEqual(res2.params.key.shape, (4,))
        self.assertEqual(res2['dropout'].key.shape, ())


  def test_dunder_raises_attribute_error(self):
    rngs = nnx.Rngs(default=42)
    with self.assertRaises(AttributeError):
      _ = rngs.__pydantic_serializer__
    with self.assertRaises(AttributeError):
      _ = rngs.__totally_fake__
    with self.assertRaises(AttributeError):
      _ = rngs.__json__


if __name__ == '__main__':
  absltest.main()
