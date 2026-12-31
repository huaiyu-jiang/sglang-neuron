# SPDX-License-Identifier: Apache-2.0
"""Wan2.2 step skipping (``enable_noise_reuse``, ``enable_spectrum``) on CPU, with stand-in experts and the real UniPC scheduler.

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
from torch.overrides import TorchFunctionMode

if importlib.util.find_spec("sglang") is None or importlib.util.find_spec("diffusers") is None:
    raise unittest.SkipTest("needs SGLang and diffusers")

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.spectrum import SpectrumParams
from sglang.multimodal_gen.configs.sample.wan import Wan2_2_I2V_A14B_SamplingParam, Wan2_2_T2V_A14B_SamplingParam
from sglang.multimodal_gen.runtime.cache.spectrum import ChebyshevForecaster, SpectrumForecaster, SpectrumMixin
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

from sglang_neuron.diffusion.models.wan2_2 import neuron_wan, wan_pipeline
from sglang_neuron.env_registry import refuse_unknown
from sglang_neuron.diffusion.models.wan2_2.neuron_wan import NeuronWanModel, dit_step_mask, spectrum_weights

BOUNDARY = 875.0
DEFAULT_STEPS = [*range(17), 17, 19, 21, 24, 28, 33, 38]
WARMUP_12_STEPS = [*range(12), 13, 15, 17, 19, 21, 24, 28, 33, 38]
SPECTRUM_STEPS = [0, 1, 2, 3, 4, 6, 8, 11, 15, 17, 18, 19, 20, 21, 23, 25, 28, 32, 37]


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
    model._schedulers, model._schedules, model._forecast_rows = {}, {}, None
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


def generate_on_host(**kwargs):
    """``generate`` on a new model, timed with host clocks."""
    host_marks = neuron_wan.StageMarks(device_events=False)
    with patch.object(neuron_wan, "StageMarks", lambda **_: host_marks):
        return generate(make_model(), **kwargs)


def reuse(**kwargs):
    return neuron_wan.NoiseReuseParams(**kwargs)


def sglang_forecast(steps, noises, step, params):
    """SGLang's forecaster, fitted to the noise predictions of ``steps``."""
    cheb = ChebyshevForecaster(
        M=params.m, K=params.history_size, lam=params.lam, num_steps=params.tau_num_steps, device=torch.device("cpu")
    )
    forecaster = SpectrumForecaster(cheb, taylor_order=params.taylor_order, w=params.w)
    for i, noise in zip(steps, noises, strict=True):
        forecaster.update(float(i), noise)
    return forecaster.predict(float(step))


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
        videos, metrics = generate(model, n=n, noise_reuse=params)
        self.assertTrue(torch.equal(videos, reference(steps, n=n)))
        self.assertEqual(len(model.calls), 2 * len(steps) * n)
        return model, metrics

    def test_off_runs_every_step(self):
        _, metrics = self.check(None, list(range(40)))
        self.assertNotIn("dit_steps", neuron_wan.describe(metrics))

    def test_skips(self):
        _, metrics = self.check(reuse(), DEFAULT_STEPS)
        self.assertEqual(metrics["num_dit_steps"], 24)
        self.assertEqual(len(metrics["denoise_step_seconds"]), 40)
        self.assertIn("dit_steps=24", neuron_wan.describe(metrics))
        self.check(reuse(warmup_steps=12), WARMUP_12_STEPS)

    def test_guidance_boundary_and_shift(self):
        for high, low, shift, ratio in itertools.product((1.0, 5.0), (1.0, 4.0), (3.0, 12.0), (0.8, 0.9)):
            model = make_model()
            schedule = model.prepare_timesteps(30, shift)[1].timesteps
            switch = sum(t >= ratio * 1000 for t in schedule)
            steps = [*range(switch), *(switch + i for i in (0, 2, 4, 7, 11, 16, 21) if switch + i < 30)]
            with self.subTest(high=high, low=low, shift=shift, ratio=ratio, switch=switch):
                videos, _ = generate(
                    model, num_steps=30, guidance_scale=high, guidance_scale_2=low, flow_shift=shift,
                    boundary_ratio=ratio, noise_reuse=reuse(),
                )  # fmt: skip
                expected = reference(steps, 30, high=high, low=low, shift=shift, boundary=ratio * 1000)
                self.assertTrue(torch.equal(videos, expected))

    def test_on_without_a_skipped_step(self):
        _, metrics = self.check(reuse(warmup_steps=40), list(range(40)))
        self.assertIn("dit_steps=40", neuron_wan.describe(metrics))

    def test_a_timestep_on_the_boundary_is_high_noise(self):
        timesteps = make_model().prepare_timesteps(40, 5.0)[1].timesteps
        ratio = timesteps[20] / 1000
        self.assertEqual(neuron_wan.boundary_timestep(ratio, 1000), timesteps[20])
        steps = [*range(21), *(21 + i for i in (0, 2, 4, 7, 11, 16))]
        videos, _ = generate(make_model(), boundary_ratio=ratio, noise_reuse=reuse())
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
        expected.append(generate(make_model(), spectrum=SpectrumParams())[0])
        model = make_model()
        with (
            patch.object(neuron_wan, "compile_helper", counted),
            patch.object(scheduler, "set_timesteps", set_timesteps),
        ):
            model.compile_helpers(backend=backend)
            modes = (
                {"noise_reuse": reuse()}, {"noise_reuse": reuse(warmup_steps=12)}, {}, {"spectrum": SpectrumParams()}
            )  # fmt: skip
            for mode, want in zip(modes, expected, strict=True):
                calls.clear()
                videos, _ = generate(model, **mode)
                self.assertLess((videos - want).abs().max().item(), 1e-4)
                # The scheduler runs on every step, skipped or not.
                self.assertEqual(calls["wan_unipc_convert"], 40)
                self.assertEqual(calls["wan_unipc_predictor"], 40)
                self.assertEqual(calls["wan_unipc_corrector"], 39)
                compiled.append(len(graphs))
        self.assertEqual(len(set(compiled[:3])), 1, "another schedule compiled a new graph")
        self.assertEqual(compiled[3], compiled[0] + 1)  # Spectrum's weighted add

    def test_differs_from_full(self):
        self.assertFalse(torch.equal(reference(DEFAULT_STEPS), reference(range(40))))

    def test_several_videos_and_requests(self):
        model, metrics = self.check(reuse(warmup_steps=12), WARMUP_12_STEPS, n=2)
        self.assertEqual((metrics["num_videos"], metrics["num_dit_steps"]), (2, 21))  # of each video
        again, _ = generate(model, noise_reuse=reuse())
        self.assertTrue(torch.equal(again, reference(DEFAULT_STEPS)))
        off, _ = generate(model)
        self.assertTrue(torch.equal(off, reference(range(40))))

    def test_after_a_failed_request(self):
        model = make_model(fail_at=30)
        with self.assertRaisesRegex(RuntimeError, "stand-in failure"):
            generate(model, noise_reuse=reuse())
        videos, _ = generate(model, noise_reuse=reuse())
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
        generate(model, noise_reuse=reuse())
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
            videos, _ = generate(model, noise_reuse=reuse())
            return videos, len(gathers), len(model.calls)

        with ThreadPoolExecutor(2) as pool:
            for videos, gathers, calls in pool.map(run, range(2)):
                self.assertEqual((gathers, calls), (24, 24))
                self.assertTrue(torch.equal(videos, reference(DEFAULT_STEPS)))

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
            _, metrics = generate(model, noise_reuse=reuse(warmup_steps=0, window_size=9.0))
        self.assertLess(metrics["num_dit_steps"], 20)
        self.assertEqual(metrics["denoise_step_p50_seconds"], 11.0)


class SpectrumTest(unittest.TestCase):
    setUp = DenoiseTest.setUp

    def expected(self, params, steps, n=1, boundary=BOUNDARY):
        """An independent loop with SGLang's forecaster on the CFG-combined noise, one history per expert."""
        generator = torch.Generator().manual_seed(7)
        out = []
        for latents in [torch.randn(1, 4, 2, 4, 4, generator=generator) for _ in range(n)]:
            scheduler = neuron_wan.NeuronFlowUniPCMultistepScheduler(
                num_train_timesteps=1000, shift=5.0, prediction_type="flow_prediction", solver_order=2
            )
            scheduler.set_timesteps(40, device="cpu", shift=5.0)
            scheduler.set_begin_index(0)
            history = {True: ([], []), False: ([], [])}
            for i, t in enumerate(int(t) for t in scheduler.timesteps.tolist()):
                at, noises = history[t >= boundary]
                if i in steps:
                    scale, guidance = (0.7, 5.0) if t >= boundary else (0.4, 4.0)
                    x = latents.to(torch.bfloat16)
                    pos, neg = (torch.sin(x * scale + torch.tensor([c], dtype=x.dtype) + t / 1000) for c in (0.3, -0.2))
                    noise = (neg + torch.tensor([guidance])[0] * (pos - neg)).to(latents.dtype)
                    at.append(i)
                    noises.append(noise)
                else:
                    noise = sglang_forecast(at, noises, i, params)
                latents = scheduler.step(noise, t, latents, return_dict=False)[0]
            out.append(latents)
        return torch.cat(out)

    def check(self, params, steps, n=1):
        model = make_model()
        videos, metrics = generate(model, n=n, spectrum=params)
        self.assertLess((videos - self.expected(params, steps, n)).abs().max().item(), 2e-3)
        self.assertEqual(len(model.calls), 2 * len(steps) * n)
        self.assertEqual(metrics["num_dit_steps"], len(steps))
        return model, videos

    def test_weights_match_sglang(self):
        torch.manual_seed(0)
        steps = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26]
        noises = [torch.randn(1, 4, 2, 4, 4) for _ in steps]
        grid = itertools.product((0.0, 0.5, 1.0), (1, 2, 3), (1, 2, 4), (1e-3, 0.1, 1.0), (1, 2, 5, 100), (40, 50), (1, 2, 4, 11))
        for w, order, m, lam, history, horizon, n in grid:
            params = SpectrumParams(
                w=w, taylor_order=order, m=m, lam=lam, history_size=history, tau_num_steps=horizon
            )  # fmt: skip
            with self.subTest(params=params, n=n):
                weights = spectrum_weights(steps[:n], steps[n - 1] + 2, params)
                got = sum(a * noise for a, noise in zip(weights, noises[:n][-history:], strict=True))
                want = sglang_forecast(steps[:n], noises[:n], steps[n - 1] + 2, params)
                self.assertLess((got - want).abs().max().item(), 2e-3 * max(1.0, want.abs().max().item()))

    def test_schedule(self):
        low = [False] * 17 + [True] * 23
        self.assertEqual(steps_of(dit_step_mask(low, 5, 2.0, 0.75, per_stage=True)), SPECTRUM_STEPS)
        for warmup, window, flex in itertools.product((1, 5, 12, 30), (1.0, 2.0, 4.0), (0.0, 0.75, 3.0)):
            params = SpectrumParams(warmup_steps=warmup, window_size=window, flex_window=flex)
            want = sglang_steps(17, params) + [17 + i for i in sglang_steps(23, params)]
            with self.subTest(params=params):
                self.assertEqual(steps_of(dit_step_mask(low, warmup, window, flex, per_stage=True)), want)

    def test_matches_a_loop_with_sglang(self):
        _, one = self.check(SpectrumParams(), SPECTRUM_STEPS)
        self.assertFalse(torch.equal(one, reference(SPECTRUM_STEPS)))  # a forecast, not the last noise
        self.check(SpectrumParams(w=0.5, taylor_order=2, m=3, lam=0.2), SPECTRUM_STEPS)

    def test_several_videos_requests_and_a_failure(self):
        params = SpectrumParams(w=0.5)
        model, videos = self.check(params, SPECTRUM_STEPS, n=2)
        again, _ = generate(model, spectrum=params)
        self.assertTrue(torch.equal(again, videos[:1]))
        other, _ = generate(model, spectrum=SpectrumParams(w=1.0))
        self.assertFalse(torch.equal(other, again))
        self.assertTrue(torch.equal(generate(model, noise_reuse=reuse())[0], reference(DEFAULT_STEPS)))
        self.assertTrue(torch.equal(generate(model)[0], reference(range(40))))
        # The kept weights are only for the same schedule and the same fit.
        for other in ({"m": 2}, {"lam": 1.0}, {"tau_num_steps": 40}, {"history_size": 2}, {"taylor_order": 3}):
            changed = SpectrumParams(**{"w": 0.5, **other})
            with self.subTest(other=other):
                generate(model, spectrum=params)
                got, _ = generate(model, spectrum=changed)
                self.assertTrue(torch.equal(got, generate(make_model(), spectrum=changed)[0]))
                self.assertFalse(torch.equal(got, again))
        # The same DiT steps, but the switch at step 16, then at step 18.
        even = SpectrumParams(warmup_steps=0, flex_window=0.0)
        for boundary in (0.89, 0.865):
            got, _ = generate(model, spectrum=even, boundary_ratio=boundary)
            want, _ = generate(make_model(), spectrum=even, boundary_ratio=boundary)
            self.assertTrue(torch.equal(got, want))
        failing = make_model(fail_at=25)
        with self.assertRaisesRegex(RuntimeError, "stand-in failure"):
            generate(failing, spectrum=params)
        self.assertTrue(torch.equal(generate(failing, spectrum=params)[0], again))

    def test_nothing_is_made_in_the_loop(self):
        """The weights and zeros go to the device before the request's first graph."""
        made = []

        class Factories(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func in (torch.tensor, torch.zeros, torch.zeros_like, torch.ones, torch.full, torch.eye):
                    made.append(func)
                return func(*args, **(kwargs or {}))

        counts = []
        for mode in ({"noise_reuse": reuse()}, {"spectrum": SpectrumParams()}):
            model = make_model()
            denoise = model.denoise

            def watched(*args, denoise=denoise, **kwargs):
                with Factories():
                    return denoise(*args, **kwargs)

            model.denoise = watched
            made.clear()
            generate(model, **mode)
            counts.append(collections.Counter(made))
        self.assertEqual(counts[0], counts[1])

    def test_one_graph(self):
        graphs = []

        def backend(graph, inputs, **options):
            graphs.append(graph)
            return graph

        model = make_model()
        want = generate(make_model(), spectrum=SpectrumParams())[0]
        model.compile_helpers(backend=backend)
        generate(model, noise_reuse=reuse())
        before = len(graphs)
        self.assertLess((generate(model, spectrum=SpectrumParams())[0] - want).abs().max().item(), 1e-4)
        self.assertEqual(len(graphs), before + 1)
        for params in (SpectrumParams(warmup_steps=9), SpectrumParams(w=0.3, history_size=3), SpectrumParams(m=2)):
            generate(model, spectrum=params)
        generate(model, num_steps=30, spectrum=SpectrumParams())
        self.assertEqual(len(graphs), before + 1)

    def test_skipped_steps_run_no_dit_and_no_collective(self):
        model = make_model()
        gathers = []
        model.cfg_size = 2
        model._helpers["cfg_gather_combine"] = lambda noise, scale: gathers.append(1) or noise
        generate(model, spectrum=SpectrumParams())
        self.assertEqual((len(gathers), len(model.calls)), (19, 19))

    def test_singular_fit(self):
        """Little or no ridge: SGLang adds a jitter only where its factorization fails."""
        torch.manual_seed(0)
        noises = [torch.randn(1, 4, 2, 4, 4) for _ in range(12)]
        # Three points and a parabola through them: -3 without a ridge, close to it with SGLang.
        parabola = spectrum_weights([0, 1, 2], 3, SpectrumParams(m=2, lam=0.0))
        self.assertAlmostEqual(parabola[1], -3.0, delta=0.3)
        for n, m, lam in itertools.product((1, 2, 3, 5, 9, 12), (1, 2, 4, 6), (0.0, 1e-6, 1e-5)):
            params = SpectrumParams(lam=lam, m=m)
            with self.subTest(n=n, m=m, lam=lam):
                weights = spectrum_weights(list(range(n)), n, params)
                got = sum(a * noise for a, noise in zip(weights, noises[:n], strict=True))
                want = sglang_forecast(range(n), noises[:n], n, params)
                error = (got - want).abs().max().item() / want.abs().max().item()
                self.assertLess(error, 0.06)  # float32 rounding of a (nearly) singular fit
        # After its ring buffer has wrapped, the order in it decides whether that happens.
        steps = [0, 1, 2, 3, 4, 6, 8, 11, 15]
        for n, m, history in itertools.product((5, 6, 7, 8, 9), (2, 4), (2, 3, 4, 5)):
            params = SpectrumParams(lam=0.0, m=m, history_size=history)
            with self.subTest(n=n, m=m, history=history):
                weights = spectrum_weights(steps[:n], steps[n - 1] + 1, params)
                self.assertEqual(len(weights), history)
                got = sum(a * noise for a, noise in zip(weights, noises[:n][-history:], strict=True))
                want = sglang_forecast(steps[:n], noises[:n], steps[n - 1] + 1, params)
                self.assertLess((got - want).abs().max().item(), 0.06 * want.abs().max().item())
        # A huge history_size allocates no more than the steps need.
        self.assertEqual(
            spectrum_weights(steps, 17, SpectrumParams(history_size=10**15)), spectrum_weights(steps, 17, SpectrumParams())
        )
        for warmup in (1, 5):
            params = SpectrumParams(lam=0.0, warmup_steps=warmup)
            self.assertTrue(generate(make_model(), spectrum=params)[0].isfinite().all())

    def test_history_is_bounded(self):
        model, terms = make_model(), []
        add = NeuronWanModel._add_weighted
        model._helpers["add_weighted"] = lambda total, x, w: terms.append(id(x)) or add(total, x, w)
        forecast, longest = model.forecast_noise, []
        model.forecast_noise = lambda history, *a: longest.append(len(history)) or forecast(history, *a)
        params = SpectrumParams(history_size=3, flex_window=0.0)
        videos, _ = generate(model, spectrum=params)
        self.assertEqual(max(longest), 3)
        steps = steps_of(dit_step_mask([False] * 17 + [True] * 23, 5, 2.0, 0.0, per_stage=True))
        self.assertLess((videos - self.expected(params, steps)).abs().max().item(), 2e-3)
        # Nothing to forecast: no history at all.
        rows = []
        model.forecast_rows = lambda *a: rows.append(a)
        generate(model, spectrum=SpectrumParams(warmup_steps=40))
        self.assertEqual(rows, [])

    def test_one_expert_for_both_stages(self):
        """Only one expert loaded: the stages, and with them the histories, still switch."""
        for mode in ({"spectrum": SpectrumParams()}, {"noise_reuse": reuse()}):
            model = make_model()
            model.transformer_2 = None
            with self.subTest(mode=mode):
                videos, metrics = generate(model, **mode)
                self.assertEqual(metrics["num_dit_steps"], 19 if "spectrum" in mode else 24)
                self.assertTrue(videos.isfinite().all())

    def test_both_modes_refused(self):
        with self.assertRaisesRegex(ValueError, "enable_noise_reuse"):
            generate(make_model(), spectrum=SpectrumParams(), noise_reuse=reuse())


class ImageToVideoTest(unittest.TestCase):
    setUp = DenoiseTest.setUp

    def test_steps_and_condition(self):
        """I2V: boundary 0.9, bf16 latents, the condition given to every DiT step."""
        for mode, steps in (
            ({"noise_reuse": reuse()}, [*range(15), 15, 17, 19, 22, 26, 31, 36]),
            ({"noise_reuse": reuse(warmup_steps=12)}, [*range(12), 13, 15, 17, 19, 22, 26, 31, 36]),
            ({"spectrum": SpectrumParams()}, [0, 1, 2, 3, 4, 6, 8, 11, 15, 16, 17, 18, 19, 21, 23, 26, 30, 35]),
            ({}, list(range(40))),
        ):
            with self.subTest(mode=mode):
                model, seen, stepped = make_model(), [], []
                model.is_i2v, model.boundary_ratio = True, 0.9
                condition = torch.full((1, 4, 2, 4, 4), 0.25, dtype=torch.bfloat16)
                prepare = model.prepare_latents
                model.prepare_latents = lambda *a, prepare=prepare: [x.to(torch.bfloat16) for x in prepare(*a)]
                model.prepare_i2v_condition = lambda *a, condition=condition: condition
                model._helpers["i2v_model_input"] = lambda x, c, seen=seen: seen.append(c) or x + c
                scheduler = model.scheduler_for(5.0)
                step = scheduler.step
                scheduler.step = lambda noise, t, *a, stepped=stepped, step=step, **k: (
                    stepped.append(noise.dtype) or step(noise, t, *a, **k)
                )
                timesteps = model.prepare_timesteps(40, 5.0)[1].timesteps
                videos, metrics = generate(model, image=torch.zeros(3, 480, 832), **mode)
                self.assertEqual([timesteps.index(t) for _, t, _ in model.calls[::2]], steps)
                self.assertTrue(len(seen) == len(steps) and all(c is condition for c in seen))
                self.assertEqual(set(stepped), {torch.bfloat16})
                self.assertEqual(len(stepped), 40)
                self.assertTrue(torch.equal(videos, self.expected(steps, mode.get("spectrum"))))
                self.assertEqual(metrics["task"], "i2v")

    def test_spectrum_graphs(self):
        """bf16 latents: the weighted add in float32, and a cast back."""
        model, compiled = make_model(), []
        model.is_i2v, model.boundary_ratio = True, 0.9
        prepare = model.prepare_latents
        model.prepare_latents = lambda *a: [x.to(torch.bfloat16) for x in prepare(*a)]
        model.prepare_i2v_condition = lambda *a: torch.zeros(1, 4, 2, 4, 4, dtype=torch.bfloat16)
        model.compile_helpers(backend=lambda graph, inputs, **options: compiled.append(graph) or graph)
        model._helpers["i2v_model_input"] = torch.add
        counts = []
        for mode in ({}, {"noise_reuse": reuse()}, {"spectrum": SpectrumParams()}, {"spectrum": SpectrumParams(m=2)}):
            generate(model, image=torch.zeros(3, 480, 832), **mode)
            counts.append(len(compiled))
        self.assertEqual([count - counts[0] for count in counts], [0, 0, 2, 2])

    def expected(self, steps, params):
        """An independent I2V loop on bf16 latents; the weights have their own test against SGLang."""
        latents = torch.randn(1, 4, 2, 4, 4, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
        scheduler = neuron_wan.NeuronFlowUniPCMultistepScheduler(
            num_train_timesteps=1000, shift=5.0, prediction_type="flow_prediction", solver_order=2
        )
        scheduler.set_timesteps(40, device="cpu", shift=5.0)
        scheduler.set_begin_index(0)
        history = {True: ([], []), False: ([], [])}
        for i, t in enumerate(int(t) for t in scheduler.timesteps.tolist()):
            at, noises = history[t >= 900]
            if i in steps:
                scale, guidance = (0.7, 5.0) if t >= 900 else (0.4, 4.0)
                x = latents + 0.25
                pos, neg = (torch.sin(x * scale + torch.tensor([c], dtype=x.dtype) + t / 1000) for c in (0.3, -0.2))
                noise = (neg + torch.tensor([guidance])[0] * (pos - neg)).to(torch.bfloat16)
                at.append(i)
                noises.append(noise)
            elif params is not None:
                weights = spectrum_weights(at, i, params)
                noise = sum(w * x.float() for w, x in zip(weights, noises, strict=True)).to(torch.bfloat16)
            latents = scheduler.step(noise, t, latents, return_dict=False)[0]
        return latents


class RequestTest(unittest.TestCase):
    classes = (wan_pipeline.NeuronWan22T2VA14BSamplingParam, wan_pipeline.NeuronWan22I2VA14BSamplingParam)

    def merged(self, cls=wan_pipeline.NeuronWan22T2VA14BSamplingParam, **user):
        """SGLang's merge of a request into the model's defaults (``from_user_sampling_params_args``)."""
        params = cls()
        params._merge_with_user_params(cls(**user), explicit_fields=set(user))
        return params

    def request(self, params, i2v=False):
        """The arguments of ``generate`` for a real SGLang request."""
        batch = Req(sampling_params=params)
        batch.generator = None
        batch.condition_image = torch.zeros(3, 480, 832) if i2v else None
        server = SimpleNamespace(pipeline_config=SimpleNamespace(flow_shift=5.0, boundary_ratio=None))
        got = wan_pipeline.request_parameters(batch, server, i2v=i2v)
        return got["noise_reuse"], got["spectrum"]

    def test_sglang_sampling_params(self):
        """A request made from SGLang's own classes, which have no noise reuse fields."""
        for cls in (SamplingParams, Wan2_2_T2V_A14B_SamplingParam, Wan2_2_I2V_A14B_SamplingParam):
            with self.subTest(cls=cls.__name__):
                self.assertEqual(self.request(cls(prompt="x")), (None, None))
                spectrum = cls(prompt="x", enable_spectrum=True, spectrum_params=SpectrumParams(w=0.5))
                self.assertEqual(self.request(spectrum), (None, SpectrumParams(w=0.5)))
                with patch.dict("os.environ", {"SGLANG_NEURON_WAN_NOISE_REUSE": "1"}):
                    self.assertEqual(self.request(cls(prompt="x")), (reuse(), None))

    def test_off_by_default(self):
        for cls in self.classes:
            self.assertFalse(self.merged(cls).adjust_frames)  # 81 frames whatever --num-gpus
            self.assertEqual(self.request(self.merged(cls)), (None, None))
            self.assertEqual(self.request(self.merged(cls, enable_noise_reuse=False)), (None, None))
            off = self.merged(cls, enable_noise_reuse=False, noise_reuse_params={"warmup_steps": 12})
            self.assertEqual(self.request(off), (None, None))
            only_params = self.merged(cls, spectrum_params={"warmup_steps": 12})  # as in SGLang
            self.assertEqual(self.request(only_params), (None, None))

    def test_noise_reuse(self):
        for cls, (given, expected) in itertools.product(
            self.classes,
            (
                ({"enable_noise_reuse": True}, reuse()),
                ({"enable_noise_reuse": True, "noise_reuse_params": {}}, reuse()),
                ({"noise_reuse_params": {"warmup_steps": 12}}, reuse(warmup_steps=12)),
                ({"noise_reuse_params": {"window_size": 3}}, reuse(window_size=3)),
                ({"enable_noise_reuse": True, "noise_reuse_params": reuse(flex_window=1.5)}, reuse(flex_window=1.5)),
            ),
        ):
            with self.subTest(cls=cls.__name__, given=given):
                self.assertEqual(self.request(self.merged(cls, **given)), (expected, None))

    def test_spectrum(self):
        for cls, (given, expected) in itertools.product(
            self.classes,
            (
                (None, SpectrumParams()),
                ({}, SpectrumParams()),
                ({"w": 0.5, "warmup_steps": 7}, SpectrumParams(w=0.5, warmup_steps=7)),
                (SpectrumParams(m=3), SpectrumParams(m=3)),
            ),
        ):
            with self.subTest(cls=cls.__name__, given=given):
                params = self.merged(cls, enable_spectrum=True, spectrum_params=given)
                self.assertEqual(self.request(params), (None, expected))

    def test_generate_command_line(self):
        """Spectrum has SGLang's own flags; noise reuse has the environment variable."""
        cls = wan_pipeline.NeuronWan22T2VA14BSamplingParam
        parser = cls.add_cli_args(argparse.ArgumentParser())
        for flags, expected in (
            (["--enable-spectrum"], SpectrumParams()),
            (["--spectrum-warmup-steps", "12"], SpectrumParams(warmup_steps=12)),  # SGLang turns it on
        ):
            given = {k: v for k, v in cls.get_cli_args(parser.parse_args(flags)).items() if "spectrum" in k}
            with self.subTest(flags=flags):
                self.assertEqual(self.request(self.merged(cls, **given)), (None, expected))

    def test_environment_variable_is_registered(self):
        refuse_unknown({"SGLANG_NEURON_WAN_NOISE_REUSE": "1"})

    def test_environment_default(self):
        name = "SGLANG_NEURON_WAN_NOISE_REUSE"
        tuned = '{"warmup_steps": 12}'
        for cls, (value, given, expected) in itertools.product(
            self.classes,
            (
                ("", {}, (None, None)),
                ("0", {}, (None, None)),
                ("0", {"enable_noise_reuse": True}, (reuse(), None)),
                ("1", {}, (reuse(), None)),
                ("{}", {}, (reuse(), None)),
                (tuned, {}, (reuse(warmup_steps=12), None)),
                (tuned, {"enable_noise_reuse": True}, (reuse(warmup_steps=12), None)),
                (tuned, {"noise_reuse_params": {"window_size": 3.0}}, (reuse(window_size=3.0), None)),
                (tuned, {"enable_noise_reuse": False}, (None, None)),
                (tuned, {"enable_spectrum": True}, (None, SpectrumParams())),
            ),
        ):
            with self.subTest(cls=cls.__name__, value=value, given=given), patch.dict("os.environ", {name: value}):
                self.assertEqual(self.request(self.merged(cls, **given)), expected)
        for value in ("true", "2", "[]", "12", '{"w": 0.5}', '{"warmup_steps": -1}', "{"):
            with self.subTest(value=value), patch.dict("os.environ", {name: value}):
                with self.assertRaisesRegex(ValueError, name):
                    self.request(self.merged())
                server = SimpleNamespace(pipeline_config=None)
                with (
                    patch.object(wan_pipeline.NeuronWanPipeline, "dit_quantization"),
                    self.assertRaisesRegex(ValueError, name),
                ):
                    wan_pipeline.NeuronWanPipeline("unused", server)  # at load

    def test_synthetic_warmup_requests(self):
        """SGLang sets their fields without running the sampling parameters' checks."""
        for given, expected in (
            ({"noise_reuse_params": {"warmup_steps": 12}}, (reuse(warmup_steps=12), None)),
            ({"enable_spectrum": True, "spectrum_params": {"w": 0.5}}, (None, SpectrumParams(w=0.5))),
        ):
            with self.subTest(given=given):
                self.assertEqual(self.request(self.raw(**given)), expected)
        for name in ("enable_spectrum", "enable_noise_reuse"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.request(self.raw(**{name: "false"}))

    def raw(self, **fields):
        params = self.merged()
        for name, value in fields.items():
            object.__setattr__(params, name, value)
        return params

    def test_integral_taylor_order(self):
        spectrum = SpectrumParams(w=0.5, taylor_order=2.0)
        params = self.merged(enable_spectrum=True, spectrum_params={"w": 0.5, "taylor_order": 2.0})
        self.assertEqual(self.request(params), (None, spectrum))
        want, _ = generate_on_host(spectrum=SpectrumParams(w=0.5, taylor_order=2))
        self.assertTrue(torch.equal(generate_on_host(spectrum=spectrum)[0], want))

    def test_params_changed_after_the_merge(self):
        for given, name in (
            ({"enable_spectrum": True}, "spectrum_params"),
            ({"noise_reuse_params": {}}, "noise_reuse_params"),
        ):
            params = self.merged(**given)
            getattr(params, name).warmup_steps = -1
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "warmup_steps"):
                self.request(params)

    def test_video_api_fields(self):
        for cls in self.classes:
            self.assertLessEqual(
                {"enable_spectrum", "spectrum_params", "enable_noise_reuse", "noise_reuse_params"},
                cls.video_request_extra_fields(),
            )

    def test_refused(self):
        for cls, (given, name) in itertools.product(
            self.classes,
            (
                ({"enable_noise_reuse": "false"}, "enable_noise_reuse"),
                ({"enable_spectrum": "false"}, "enable_spectrum"),
                ({"enable_noise_reuse": True, "enable_spectrum": True}, "enable_spectrum"),
                ({"noise_reuse_params": {"warmup_steps": 12}, "enable_spectrum": True}, "enable_spectrum"),
                ({"noise_reuse_params": {"w": 0.5}}, "noise_reuse_params"),
                ({"noise_reuse_params": {"warmup_steps": -1}}, "warmup_steps"),
                ({"noise_reuse_params": {"warmup_steps": 1.5}}, "warmup_steps"),
                ({"noise_reuse_params": {"window_size": 0}}, "noise_reuse_params window_size"),
                ({"noise_reuse_params": {"flex_window": float("nan")}}, "flex_window"),
                ({"enable_spectrum": True, "spectrum_params": {"warmup_steps": -1}}, "warmup_steps"),
                ({"enable_spectrum": True, "spectrum_params": {"w": 2.0}}, "w"),
                ({"enable_spectrum": True, "spectrum_params": {"nope": 1}}, "spectrum_params"),
                ({"enable_spectrum": True, "spectrum_params": {"m": 101}}, "m"),
            ),
        ):
            with self.subTest(cls=cls.__name__, given=given), self.assertRaisesRegex(ValueError, rf"\b{name}\b"):
                self.merged(cls, **given)
        self.merged(enable_spectrum=True, spectrum_params={"m": 100})
        for bad, (flag, name) in itertools.product(
            (False, 0, [], "", "{}"),
            (("enable_spectrum", "spectrum_params"), ("enable_noise_reuse", "noise_reuse_params")),
        ):
            with self.subTest(name=name, bad=bad), self.assertRaisesRegex(ValueError, name):
                self.merged(**{flag: True, name: bad})


if __name__ == "__main__":
    unittest.main()
