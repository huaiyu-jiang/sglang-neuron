# SPDX-License-Identifier: Apache-2.0
"""Wan2.2 T2V step skipping (``enable_spectrum``) on CPU, with stand-in experts and the real UniPC scheduler.

From the repository root, with SGLang's diffusion packages installed:
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 SGLANG_NEURON_CPU_MODE=1 python -m unittest discover -s tests -p test_wan_spectrum.py -v
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import itertools
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import torch

if importlib.util.find_spec("sglang") is None or importlib.util.find_spec("diffusers") is None:
    raise unittest.SkipTest("needs SGLang and diffusers")

from sglang.multimodal_gen.configs.sample.spectrum import SpectrumParams
from sglang.multimodal_gen.runtime.cache.spectrum import SpectrumMixin

from sglang_neuron.diffusion.models.wan2_2 import neuron_wan, wan_pipeline
from sglang_neuron.diffusion.models.wan2_2.neuron_wan import NeuronWanModel, dit_step_mask

BOUNDARY = 875.0
DEFAULT_STEPS = [*range(17), 17, 19, 21, 24, 28, 33, 38]
WARMUP_12_STEPS = [*range(12), 13, 15, 17, 19, 21, 24, 28, 33, 38]


def steps_of(mask):
    return [i for i, run in enumerate(mask) if run]


def sglang_steps(n, params):
    """The steps SGLang's own mixin runs in one stage of ``n`` steps."""
    state = SpectrumMixin.__new__(SpectrumMixin)
    state.prefix = "flux"
    state._init_spectrum_state()
    state.reset_spectrum_state(params)
    state._emit_spectrum_summary = lambda ctx: None
    runs = []
    for i in range(n):
        ctx = SimpleNamespace(
            current_step=i, is_cfg_negative=False, spectrum_params=params, debug=False, total_forward_steps=n
        )
        state._get_spectrum_context = lambda ctx=ctx: ctx
        if state.begin_spectrum_step():
            runs.append(i)
    return runs


class Expert(torch.nn.Module):
    """A stand-in DiT: its noise depends on the latents, the timestep, the prompt and the expert."""

    dtype = torch.bfloat16
    cross_attention_kv_cache_size = 1

    def __init__(self, scale, calls, fail_at=None):
        super().__init__()
        self.scale, self.calls, self.fail_at = scale, calls, fail_at

    def forward(self, hidden_states, timestep, encoder_hidden_states, **kwargs):
        t = int(timestep[0])
        self.calls.append((self.scale, t, float(encoder_hidden_states[0])))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise RuntimeError("stand-in failure")
        mixed = hidden_states * self.scale + encoder_hidden_states.to(hidden_states.dtype)
        return (torch.sin(mixed + t / 1000),)

    def forward_and_cache_cross_attention_kv(self, **kwargs):
        return (*self.forward(**kwargs), torch.zeros(1))


def make_model(fail_at=None):
    model = NeuronWanModel.__new__(NeuronWanModel)
    torch.nn.Module.__init__(model)
    model.calls = []
    model.transformer = Expert(0.7, model.calls, fail_at)
    model.transformer_2 = Expert(0.4, model.calls, fail_at)
    model.is_i2v = False
    model.cfg_size, model.cfg_rank = 1, 0
    model.device = torch.device("cpu")
    model.is_output_rank = model.is_vae_rank = True
    model.boundary_ratio = 0.875
    model.vae_scale_factor_spatial, model.vae_scale_factor_temporal = 8, 4
    model.transformer_config = SimpleNamespace(patch_size=(1, 2, 2))
    model._helpers, model._tensor_cache = {}, {}
    model._schedulers, model._schedules = {}, {}
    model._compile_kwargs = None
    model._cross_attention_kv_cache, model._cross_attention_kv_cache_expert_id = {}, None
    model._compiled_cross_attention_kv_generators = {}
    model._warned_unstable_cross_attention_context = False
    model.encode_prompt = lambda *a, **k: (torch.tensor([0.3]), torch.tensor([-0.2]))
    model.prepare_latents = lambda h, w, f, gens: [torch.randn(1, 4, 2, 4, 4, generator=g) for g in gens]
    model.decode = lambda latents: latents.clone()
    return model


def generate(model, n=1, num_steps=40, **kwargs):
    generator = torch.Generator().manual_seed(7)
    kwargs = {"guidance_scale": 5.0, "guidance_scale_2": 4.0, **kwargs}
    return model.generate("p", num_steps=num_steps, generators=[generator] * n, **kwargs)


def reference(steps, num_steps=40, n=1, high=5.0, low=4.0, shift=5.0, boundary=BOUNDARY):
    """An independent loop: diffusion steps in ``steps`` call the experts, the others keep the last noise."""
    generator = torch.Generator().manual_seed(7)
    noise = [torch.randn(1, 4, 2, 4, 4, generator=generator) for _ in range(n)]
    out = []
    for latents in noise:
        scheduler = neuron_wan.NeuronFlowUniPCMultistepScheduler(
            num_train_timesteps=1000, shift=shift, prediction_type="flow_prediction", solver_order=2
        )
        scheduler.set_timesteps(num_steps, device="cpu", shift=shift)
        scheduler.set_begin_index(0)
        velocity = None
        for i, t in enumerate(int(t) for t in scheduler.timesteps.tolist()):
            if i in steps:
                scale, guidance = (0.7, high) if t >= boundary else (0.4, low)
                x = latents.to(torch.bfloat16)
                pos, neg = (torch.sin(x * scale + torch.tensor([c], dtype=x.dtype) + t / 1000) for c in (0.3, -0.2))
                velocity = neg + torch.tensor([guidance])[0] * (pos - neg) if guidance > 1.0 else pos
                velocity = velocity.to(latents.dtype)
            latents = scheduler.step(velocity, t, latents, return_dict=False)[0]
        out.append(latents)
    return torch.cat(out)


def spectrum(**kwargs):
    return wan_pipeline.NeuronWanSpectrumParams(**kwargs)


class ScheduleTest(unittest.TestCase):
    def test_wan_schedules(self):
        low = [False] * 17 + [True] * 23
        self.assertEqual(steps_of(dit_step_mask(low, None, 2.0, 0.75)), DEFAULT_STEPS)
        self.assertEqual(steps_of(dit_step_mask(low, 12, 2.0, 0.75)), WARMUP_12_STEPS)
        self.assertEqual(steps_of(dit_step_mask(low, 0, 1.0, 0.0)), list(range(40)))
        self.assertEqual(steps_of(dit_step_mask(low, 40, 9.0, 3.0)), list(range(40)))
        # The experts' first steps run whatever the window.
        self.assertEqual(steps_of(dit_step_mask(low, 0, 99.0, 0.0)), [0, 17])
        # A warm-up past the switch goes on in the low-noise stage.
        self.assertEqual(steps_of(dit_step_mask(low, 20, 2.0, 0.75))[:22], [*range(20), 21, 23])

    def test_one_stage(self):
        self.assertEqual(steps_of(dit_step_mask([False] * 5, None, 2.0, 0.75)), [0, 1, 2, 3, 4])
        self.assertEqual(dit_step_mask([], None, 2.0, 0.75), [])
        # No high-noise stage: the default still warms up, for SGLang's 5 steps.
        self.assertEqual(steps_of(dit_step_mask([True] * 12, None, 2.0, 0.75)), [0, 1, 2, 3, 4, 6, 8, 11])
        # Nor is a short one enough.
        mask = dit_step_mask([False] * 2 + [True] * 10, None, 2.0, 0.75)
        self.assertEqual(steps_of(mask), [0, 1, 2, 3, 4, 6, 8, 11])

    def test_matches_sglang(self):
        grid = itertools.product((1, 5, 12), (0.5, 1.0, 2.0, 2.9, 4.0), (0.0, 0.1, 0.75, 1 / 3, 3.0), (1, 7, 50))
        for warmup, window, flex, n in grid:
            params = SpectrumParams(warmup_steps=warmup, window_size=window, flex_window=flex)
            with self.subTest(warmup=warmup, window=window, flex=flex, n=n):
                self.assertEqual(steps_of(dit_step_mask([False] * n, warmup, window, flex)), sglang_steps(n, params))

    def test_matches_sglang_without_warmup(self):
        # Below a window of 2, SGLang's rule runs step 0 itself, and that run widens the window.
        for window, flex, n in itertools.product((0.5, 1.0, 1.9), (0.0, 0.75, 1.0, 3.0), (1, 8, 50)):
            params = SpectrumParams(warmup_steps=0, window_size=window, flex_window=flex)
            with self.subTest(window=window, flex=flex, n=n):
                self.assertEqual(steps_of(dit_step_mask([False] * n, 0, window, flex)), sglang_steps(n, params))


class DenoiseTest(unittest.TestCase):
    def setUp(self):  # host clocks: the output rank's marks are Neuron device events
        host_marks = neuron_wan.StageMarks(device_events=False)
        patcher = patch.object(neuron_wan, "StageMarks", lambda **kwargs: host_marks)
        patcher.start()
        self.addCleanup(patcher.stop)

    def check(self, params, steps, n=1):
        model = make_model()
        videos, metrics = generate(model, n=n, spectrum=params)
        self.assertTrue(torch.equal(videos, reference(steps, n=n)))
        self.assertEqual(len(model.calls), 2 * len(steps) * n)
        return model, metrics

    def test_off_runs_every_step(self):
        _, metrics = self.check(None, list(range(40)))
        self.assertNotIn("dit_steps", neuron_wan.describe(metrics))

    def test_skips(self):
        _, metrics = self.check(spectrum(), DEFAULT_STEPS)
        self.assertEqual(metrics["num_dit_steps"], 24)
        self.assertEqual(len(metrics["denoise_step_seconds"]), 40)
        self.assertIn("dit_steps=24", neuron_wan.describe(metrics))
        self.check(spectrum(warmup_steps=12), WARMUP_12_STEPS)

    def test_guidance_boundary_and_shift(self):
        for high, low, shift, ratio in itertools.product((1.0, 5.0), (1.0, 4.0), (3.0, 12.0), (0.8, 0.9)):
            model = make_model()
            schedule = model.prepare_timesteps(30, shift)[1].timesteps
            switch = sum(t >= ratio * 1000 for t in schedule)
            steps = [*range(switch), *(switch + i for i in (0, 2, 4, 7, 11, 16, 21) if switch + i < 30)]
            with self.subTest(high=high, low=low, shift=shift, ratio=ratio, switch=switch):
                videos, _ = generate(
                    model, num_steps=30, guidance_scale=high, guidance_scale_2=low, flow_shift=shift,
                    boundary_ratio=ratio, spectrum=spectrum(),
                )  # fmt: skip
                expected = reference(steps, 30, high=high, low=low, shift=shift, boundary=ratio * 1000)
                self.assertTrue(torch.equal(videos, expected))

    def test_on_without_a_skipped_step(self):
        _, metrics = self.check(spectrum(warmup_steps=40), list(range(40)))
        self.assertIn("dit_steps=40", neuron_wan.describe(metrics))

    def test_a_timestep_on_the_boundary_is_high_noise(self):
        timesteps = make_model().prepare_timesteps(40, 5.0)[1].timesteps
        ratio = timesteps[20] / 1000
        self.assertEqual(neuron_wan.boundary_timestep(ratio, 1000), timesteps[20])
        steps = [*range(21), *(21 + i for i in (0, 2, 4, 7, 11, 16))]
        videos, _ = generate(make_model(), boundary_ratio=ratio, spectrum=spectrum())
        self.assertTrue(torch.equal(videos, reference(steps, boundary=timesteps[20])))

    def test_compiled_scheduler(self):
        """The compiled UniPC graphs that Neuron runs, on a backend that only counts the compiles."""
        graphs, compiled, calls = [], [], collections.Counter()

        def backend(graph, inputs, **options):
            graphs.append(graph)
            return graph

        def counted(fn, name, *args, **kwargs):
            run = compile_helper(fn, name, *args, **kwargs)
            return lambda *inputs: calls.update([name]) or run(*inputs)

        def set_timesteps(self, steps, device, shift):  # base takes the eager schedule for a CPU device
            self._set_timesteps_compiled(steps, torch.device("cpu"), None, None, shift)

        compile_helper = neuron_wan.compile_helper
        scheduler = neuron_wan.NeuronFlowUniPCMultistepScheduler
        expected = [reference(steps) for steps in (DEFAULT_STEPS, WARMUP_12_STEPS, range(40))]
        model = make_model()
        with (
            patch.object(neuron_wan, "compile_helper", counted),
            patch.object(scheduler, "set_timesteps", set_timesteps),
        ):
            model.compile_helpers(backend=backend)
            for params, want in zip((spectrum(), spectrum(warmup_steps=12), None), expected, strict=True):
                calls.clear()
                videos, _ = generate(model, spectrum=params)
                self.assertLess((videos - want).abs().max().item(), 1e-4)
                # The scheduler runs on every step, skipped or not.
                self.assertEqual(calls["wan_unipc_convert"], 40)
                self.assertEqual(calls["wan_unipc_predictor"], 40)
                self.assertEqual(calls["wan_unipc_corrector"], 39)
                compiled.append(len(graphs))
        self.assertEqual(len(set(compiled)), 1, "another schedule compiled a new graph")

    def test_differs_from_full(self):
        self.assertFalse(torch.equal(reference(DEFAULT_STEPS), reference(range(40))))

    def test_several_videos_and_requests(self):
        model, metrics = self.check(spectrum(warmup_steps=12), WARMUP_12_STEPS, n=2)
        self.assertEqual((metrics["num_videos"], metrics["num_dit_steps"]), (2, 21))  # of each video
        again, _ = generate(model, spectrum=spectrum())
        self.assertTrue(torch.equal(again, reference(DEFAULT_STEPS)))
        off, _ = generate(model)
        self.assertTrue(torch.equal(off, reference(range(40))))

    def test_after_a_failed_request(self):
        model = make_model(fail_at=30)
        with self.assertRaisesRegex(RuntimeError, "stand-in failure"):
            generate(model, spectrum=spectrum())
        videos, _ = generate(model, spectrum=spectrum())
        self.assertTrue(torch.equal(videos, reference(DEFAULT_STEPS)))

    def test_skipped_steps_do_no_model_work(self):
        model = make_model()
        combines, casts, seen = [], [], []
        combine, cast = model.combine_cfg_noise, model.cast
        model.combine_cfg_noise = lambda *a: combines.append(1) or combine(*a)
        model.cast = lambda *a: casts.append(1) or cast(*a)
        scheduler = model.scheduler_for(5.0)
        step = scheduler.step
        scheduler.step = lambda noise, *a, **k: seen.append(noise) or step(noise, *a, **k)
        generate(model, spectrum=spectrum())
        self.assertEqual((len(combines), len(casts)), (24, 24 * 3))
        for i in range(1, 40):
            self.assertEqual(seen[i] is seen[i - 1], i not in DEFAULT_STEPS, i)

    def test_cfg_parallel(self):
        """Two CFG ranks in two threads: 24 gathers, and both end on the sequential run's latents."""
        barrier, branches = threading.Barrier(2, timeout=60), [None, None]

        def run(rank):
            model, gathers = make_model(), []
            model.cfg_size, model.cfg_rank = 2, rank

            def gather_combine(noise, scale):
                gathers.append(1)
                branches[rank] = noise
                barrier.wait()
                combined = NeuronWanModel._cfg_combine(*branches, scale)
                barrier.wait()
                return combined

            model._helpers["cfg_gather_combine"] = gather_combine
            videos, _ = generate(model, spectrum=spectrum())
            return videos, len(gathers), len(model.calls)

        with ThreadPoolExecutor(2) as pool:
            for videos, gathers, calls in pool.map(run, range(2)):
                self.assertEqual((gathers, calls), (24, 24))
                self.assertTrue(torch.equal(videos, reference(DEFAULT_STEPS)))

    def test_i2v_model_refuses(self):
        model = make_model()
        model.is_i2v = True
        with self.assertRaisesRegex(ValueError, "enable_spectrum"):
            generate(model, spectrum=spectrum())

    def test_step_p50_is_of_dit_steps(self):
        class Marks:
            def __init__(self, *a, **k):
                self.time = 0.0

            def mark(self):
                self.time += 1.0
                return self.time

            def seconds(self, a, b):
                return b - a

        clock = Marks()
        model = make_model()
        forward = model.predict_noise
        model.predict_noise = lambda **k: setattr(clock, "time", clock.time + 5.0) or forward(**k)
        with patch.object(neuron_wan, "StageMarks", lambda **kwargs: clock):
            _, metrics = generate(model, spectrum=spectrum(warmup_steps=0, window_size=9.0))
        self.assertLess(metrics["num_dit_steps"], 20)
        self.assertEqual(metrics["denoise_step_p50_seconds"], 11.0)


class RequestTest(unittest.TestCase):
    def merged(self, cls=wan_pipeline.NeuronWan22T2VA14BSamplingParam, **user):
        """SGLang's merge of a request into the model's defaults (``from_user_sampling_params_args``)."""
        params = cls()
        params._merge_with_user_params(cls(**user), explicit_fields=set(user))
        return params

    def test_off_by_default(self):
        self.assertFalse(self.merged().enable_spectrum)
        self.assertIsNone(self.request(self.merged())["spectrum"])
        only_params = self.merged(spectrum_params={"warmup_steps": 12})  # as in SGLang
        self.assertIsNone(self.request(only_params)["spectrum"])

    def request(self, params, i2v=False):
        batch = SimpleNamespace(
            prompt="p", negative_prompt="", flow_shift=None, boundary_ratio=None, num_outputs_per_prompt=1,
            height=480, width=832, num_frames=81, num_inference_steps=40, guidance_scale=5.0, guidance_scale_2=5.0,
            generator=None, seed=1, max_sequence_length=512, condition_image=None, image_path=None,
            enable_spectrum=params.enable_spectrum, spectrum_params=params.spectrum_params,
        )  # fmt: skip
        server = SimpleNamespace(pipeline_config=SimpleNamespace(flow_shift=5.0, boundary_ratio=None))
        return wan_pipeline.request_parameters(batch, server, i2v=i2v)

    def test_reaches_generate(self):
        for given, expected in (
            ({}, (None, 2.0, 0.75)),
            ({"spectrum_params": {}}, (None, 2.0, 0.75)),
            ({"spectrum_params": {"flex_window": 1.5}}, (None, 2.0, 1.5)),
            ({"spectrum_params": {"warmup_steps": 5}}, (5, 2.0, 0.75)),
            ({"spectrum_params": SpectrumParams(warmup_steps=12)}, (12, 2.0, 0.75)),
            ({"spectrum_params": spectrum(flex_window=1.5)}, (None, 2.0, 1.5)),
        ):
            with self.subTest(given=given):
                got = self.request(self.merged(enable_spectrum=True, **given))["spectrum"]
                self.assertEqual((got.warmup_steps, got.window_size, got.flex_window), expected)

    def test_command_line(self):
        cls = wan_pipeline.NeuronWan22T2VA14BSamplingParam
        parser = cls.add_cli_args(argparse.ArgumentParser())
        args = parser.parse_args(["--enable-spectrum", "--spectrum-warmup-steps", "12"])
        given = {k: v for k, v in cls.get_cli_args(args).items() if "spectrum" in k}
        got = self.request(self.merged(**given))["spectrum"]
        self.assertEqual(got.warmup_steps, 12)
        args = parser.parse_args(["--spectrum-flex-window", "1.5"])  # SGLang turns the feature on
        given = {k: v for k, v in cls.get_cli_args(args).items() if "spectrum" in k}
        got = self.request(self.merged(**given))["spectrum"]
        self.assertEqual((got.warmup_steps, got.flex_window), (None, 1.5))

    def test_params_changed_after_the_merge(self):
        params = self.merged(enable_spectrum=True)
        params.spectrum_params.warmup_steps = -1
        with self.assertRaisesRegex(ValueError, "warmup_steps"):
            self.request(params)

    def test_video_api_fields(self):
        fields = wan_pipeline.NeuronWan22T2VA14BSamplingParam.video_request_extra_fields()
        self.assertLessEqual({"enable_spectrum", "spectrum_params"}, fields)
        # Declared for I2V too, so that the request is refused and not served without skipping.
        self.assertIn("enable_spectrum", wan_pipeline.NeuronWan22I2VA14BSamplingParam.video_request_extra_fields())

    def test_refused(self):
        for given, name in (
            ({"w": 0.5}, "w"),
            ({"lam": 0.2}, "lam"),
            ({"m": 3}, "m"),
            ({"history_size": 7}, "history_size"),
            ({"tau_num_steps": 40}, "tau_num_steps"),
            ({"taylor_order": 2}, "taylor_order"),
            ({"warmup_steps": -1}, "warmup_steps"),
            ({"warmup_steps": 1.5}, "warmup_steps"),
            ({"window_size": 0}, "window_size"),
            ({"flex_window": float("nan")}, "flex_window"),
        ):
            with self.subTest(given=given), self.assertRaisesRegex(ValueError, rf"\b{name}\b"):
                self.merged(enable_spectrum=True, spectrum_params=given)
        with self.assertRaisesRegex(ValueError, "w"):
            self.merged(enable_spectrum=True, spectrum_params=SpectrumParams(w=0.5))
        changed = spectrum()
        changed.warmup_steps = -1
        with self.assertRaisesRegex(ValueError, "warmup_steps"):
            self.merged(enable_spectrum=True, spectrum_params=changed)
        with self.assertRaisesRegex(ValueError, "enable_spectrum"):
            self.merged(enable_spectrum="false")
        for given in (False, 0, [], "", "{}"):
            with self.subTest(given=given), self.assertRaisesRegex(ValueError, "spectrum_params"):
                self.merged(enable_spectrum=True, spectrum_params=given)

    def test_i2v_refuses(self):
        with self.assertRaisesRegex(ValueError, "enable_spectrum"):
            self.merged(wan_pipeline.NeuronWan22I2VA14BSamplingParam, enable_spectrum=True)
        self.assertFalse(self.merged(wan_pipeline.NeuronWan22I2VA14BSamplingParam).enable_spectrum)


if __name__ == "__main__":
    unittest.main()
