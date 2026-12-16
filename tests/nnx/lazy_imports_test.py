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

"""Tests that `flax.nnx` defers heavy optional imports until they are used."""

import json
import os
import subprocess
import sys
import types
from unittest import mock
import warnings

from absl.testing import absltest
from flax import nnx
from flax.nnx import graphlib
from flax.nnx import reprlib
from flax.nnx import summary
from flax.nnx import tracers
from flax.nnx import visualization
import jax
import jax.numpy as jnp

# `rich` and `yaml` are deferred inside `flax.nnx.summary`, though importing
# `flax` still loads them via `flax.linen.summary`; assert their absence from
# `flax.nnx.summary`'s module namespace separately below.
_LAZY_MODULES = (
    'IPython',
    'flax.training',
    'optax',
    'treescope',
)
_LOADED_AFTER_NNX_IMPORT = tuple(m for m in _LAZY_MODULES if m in sys.modules)


class _Model(nnx.Module):

  def __init__(self, rngs: nnx.Rngs):
    self.linear = nnx.Linear(2, 3, rngs=rngs)
    self.bn = nnx.BatchNorm(3, rngs=rngs)

  def __call__(self, x):
    return self.bn(self.linear(x))


class LazyImportsTest(absltest.TestCase):

  def test_import_nnx_does_not_import_heavy_modules(self):
    if sys.executable:
      code = (
          'import json, sys\nfrom flax import nnx\nprint(json.dumps([m for m in'
          f' {_LAZY_MODULES!r} if m in sys.modules]))\n'
      )
      env = dict(os.environ)
      env['PYTHONPATH'] = os.pathsep.join(p for p in sys.path if p)
      result = subprocess.run(
          [sys.executable, '-c', code],
          check=True,
          capture_output=True,
          env=env,
          text=True,
      )
      loaded = json.loads(result.stdout.strip().splitlines()[-1])
      self.assertEmpty(loaded)
    else:
      self.assertEmpty(_LOADED_AFTER_NNX_IMPORT)

  def test_summary_does_not_bind_rich_or_yaml(self):
    for attr in ('NoneDumper', 'rich', 'yaml'):
      self.assertFalse(hasattr(summary, attr), f'summary bound {attr!r}')

  def test_treescope_repr(self):
    import treescope  # pylint: disable=g-import-not-at-top

    model = _Model(nnx.Rngs(0))
    graphdef, state = nnx.split(model)
    with warnings.catch_warnings():
      warnings.filterwarnings(
          'ignore', category=DeprecationWarning, module=r'^treescope(\.|$)'
      )
      for obj in (
          model,
          graphdef,
          state,
          model.linear.kernel,
          graphlib.ArrayRefOutput(jnp.ones(1)),
          graphlib.ArrayRefDef(index=0, outer_index=None),
      ):
        self.assertNotEmpty(treescope.render_to_text(obj))
      self.assertIn(
          'TraceState', treescope.render_to_text(tracers.TraceState())
      )

  def test_display(self):
    import treescope  # pylint: disable=g-import-not-at-top

    model = _Model(nnx.Rngs(0))
    with (
        mock.patch.object(visualization, 'in_ipython', False),
        mock.patch('builtins.print') as mock_print,
    ):
      nnx.display(model)
    mock_print.assert_called_once_with(model)

    with (
        mock.patch.object(visualization, 'in_ipython', True),
        mock.patch.object(treescope, 'display') as mock_display,
    ):
      nnx.display(model)
    mock_display.assert_called_once_with(
        model, ignore_exceptions=True, autovisualize=True
    )

  def test_supports_color_checks_sys_modules(self):
    fake_ipython = types.SimpleNamespace(get_ipython=object)
    with mock.patch.dict(sys.modules, {'IPython': fake_ipython}):
      self.assertTrue(reprlib.supports_color())
      self.assertTrue(summary._is_in_ipython())
      self.assertTrue(visualization._is_in_ipython())

  def test_tabulate(self):
    model = _Model(nnx.Rngs(0))
    table = nnx.tabulate(model, jnp.ones((1, 2)))
    self.assertIn('Total Parameters', table)
    self.assertIn('Linear', table)
    self.assertEqual(summary._as_yaml_str({'a': None}), 'a: None')

  def test_optimizer_update(self):
    import optax  # pylint: disable=g-import-not-at-top

    model = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.sgd(0.1), wrt=nnx.Param)
    kernel = model.kernel[...]
    grads = nnx.grad(lambda m: m(jnp.ones((1, 2))).sum())(model)
    optimizer.update(model, grads)
    self.assertEqual(optimizer.step[...], 1)
    self.assertTrue(jnp.allclose(model.kernel[...], kernel - 0.1))

  def test_train_state_apply_gradients(self):
    import optax  # pylint: disable=g-import-not-at-top

    model = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
    graphdef, params = nnx.split(model, nnx.Param)
    state = nnx.TrainState.create(graphdef, params=params, tx=optax.sgd(1.0))
    grads = jax.tree.map(jnp.ones_like, params)
    new_state = state.apply_gradients(grads=grads)
    self.assertEqual(new_state.step, 1)
    self.assertTrue(
        jnp.allclose(new_state.params['kernel'][...], params['kernel'][...] - 1)
    )


if __name__ == '__main__':
  absltest.main()
