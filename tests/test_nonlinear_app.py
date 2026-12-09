# -*- coding: utf-8 -*-
"""The merged nonlinear-optics window: three modes, one canvas, one panel stack."""
import importlib.util
import os
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication  # noqa: E402


def load_app():
    path = os.path.join(ROOT, "apps", "Physics", "Nonlinear.py")
    spec = importlib.util.spec_from_file_location("nonlinear_app", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestNonlinearWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.module = load_app()

    def setUp(self):
        self.window = self.module.MainWindow()
        self.window.timer.stop()

    def tearDown(self):
        self.window.close()

    def switch(self, name):
        self.window.mode_combo.setCurrentText(name)
        self.app.processEvents()

    def test_starts_in_space_mode(self):
        self.assertEqual(self.window.mode, "空间孤子")
        self.assertEqual(self.window.stack.currentIndex(), 0)
        self.assertIsNotNone(self.window.canvas.image())

    def test_mode_switch_moves_the_stack_and_the_canvas(self):
        self.switch("时间孤子")
        self.assertEqual(self.window.stack.currentIndex(), 1)
        self.assertEqual(self.window.canvas.mode, "时间孤子")
        self.switch("调频")
        self.assertEqual(self.window.stack.currentIndex(), 2)
        self.assertFalse(self.window.pause_button.isEnabled())

    def test_space_mode_ticks_and_pauses(self):
        steps = self.window.steps_slider.value()
        self.window.tick()
        self.assertEqual(self.window.canvas.space.steps, steps)
        self.window.toggle_pause()
        self.window.tick()
        self.assertEqual(self.window.canvas.space.steps, steps)

    def test_space_preset_and_amplitude_reset_the_field(self):
        self.window.tick()
        self.window.preset_combo.setCurrentText("双束")
        self.assertEqual(self.window.canvas.space.steps, 0)
        self.window.amp_slider.setValue(100)
        self.assertAlmostEqual(self.window.amplitude(), 1.0, places=6)
        self.assertEqual(self.window.canvas.space.steps, 0)

    def test_canvas_uses_640_on_torch(self):
        if not self.window.canvas.torch_ok:
            self.skipTest("torch/CUDA unavailable")
        self.assertEqual(self.window.canvas.space.n, 640)
        self.window.space_process_combo.setCurrentText("三场和频")
        self.assertEqual(self.window.canvas.sfg_coupled.fields[0].psi.shape,
                         (640, 640))

    def test_cpu_fallback_uses_384_and_keeps_lattice(self):
        with patch.object(self.module.OpticsCanvas, "_prepare_torch",
                          return_value=False):
            window = self.module.MainWindow()
            window.timer.stop()
            try:
                self.assertFalse(window.canvas.torch_ok)
                self.assertEqual(window.canvas.space.n, 384)
                self.assertEqual(window.backend_label.text(), "CPU 384²")
                window.lattice_check.setChecked(True)
                self.assertEqual(window.canvas.space.potential.shape, (384, 384))
                window.space_process_combo.setCurrentText("三场和频")
                self.assertEqual(
                    window.canvas.sfg_coupled.fields[0].psi.shape, (384, 384))
            finally:
                window.close()

    def test_header_controls_align_at_top(self):
        self.window.show()
        self.app.processEvents()
        left = self.window.space_process_combo.mapTo(self.window, QPoint(0, 0))
        right = self.window.mode_combo.mapTo(self.window, QPoint(0, 0))
        self.assertEqual(left.y(), right.y())

    def test_space_view_and_model_switches(self):
        self.window.tick()
        field_image = self.window.canvas.image()
        self.window.view_combo.setCurrentText("动量谱")
        self.assertIsNot(self.window.canvas.image(), field_image)
        self.window.view_combo.setCurrentText("场")
        self.assertTrue(self.window.model_kappa_slider.isHidden())
        self.window.model_combo.setCurrentText("立方-五次")
        self.assertEqual(self.window.canvas.space.model, "立方-五次")
        self.assertFalse(self.window.model_kappa_slider.isHidden())

    def test_model_list_has_pure_kerr_and_cubic_quintic(self):
        models = [self.window.model_combo.itemText(i)
                  for i in range(self.window.model_combo.count())]
        self.assertIn("纯 Kerr", models)
        self.assertIn("立方-五次", models)

    def test_lattice_toggle_installs_a_potential(self):
        self.assertIsNone(self.window.canvas.space.potential)
        self.window.lattice_check.setChecked(True)
        self.assertIsNotNone(self.window.canvas.space.potential)
        self.assertEqual(self.window.canvas.space.potential.shape,
                         (self.window.canvas.space.n,
                          self.window.canvas.space.n))
        self.assertFalse(self.window.lattice_depth_slider.isHidden())
        self.window.lattice_check.setChecked(False)
        self.assertIsNone(self.window.canvas.space.potential)

    def test_lattice_hidden_in_coupled_mode(self):
        self.window.space_process_combo.setCurrentText("双场倍频")
        self.assertTrue(self.window.lattice_box.isHidden())
        self.window.space_process_combo.setCurrentText("单场")
        self.assertFalse(self.window.lattice_box.isHidden())

    def test_self_steepening_reaches_the_temporal_solver(self):
        self.switch("时间孤子")
        self.assertEqual(self.window.canvas.time.self_steepening, 0.0)
        self.window.self_steepening_slider.setValue(20)
        self.assertAlmostEqual(self.window.canvas.time.self_steepening, 0.02,
                               places=9)

    def test_time_mode_steps_and_updates_the_spectrum(self):
        self.switch("时间孤子")
        steps = self.window.time_steps_slider.value()
        self.window.tick()
        self.assertEqual(self.window.canvas.time.steps, steps)
        self.assertIn("谱宽", self.window.readout_label.text())

    def test_fundamental_soliton_keeps_its_width(self):
        self.switch("时间孤子")
        self.window.order_slider.setValue(100)
        before = self.window.canvas.time.width()
        for _ in range(40):
            self.window.tick()
        self.assertAlmostEqual(self.window.canvas.time.width(), before,
                               delta=0.05 * before)

    def test_doubling_mode_is_static(self):
        self.switch("调频")
        self.window.tick()
        self.assertEqual(self.window.canvas.doubling.length, 2.0)
        self.assertIn("峰值效率", self.window.readout_label.text())

    def test_symmetry_switch_zeroes_the_conversion(self):
        self.switch("调频")
        self.assertGreater(self.window.canvas.doubling.peak_efficiency(), 0.0)
        self.window.symmetric_check.setChecked(True)
        self.assertEqual(self.window.canvas.doubling.peak_efficiency(), 0.0)

    def test_qpm_toggle_enables_the_period_and_changes_the_map(self):
        self.switch("调频")
        before = self.window.canvas.doubling.efficiency().copy()
        self.assertFalse(self.window.poling_slider.isEnabled())
        self.window.qpm_check.setChecked(True)
        self.assertTrue(self.window.poling_slider.isEnabled())
        self.assertFalse((self.window.canvas.doubling.efficiency() == before).all())

    def test_response_tabs_hold_both_microscopic_views(self):
        self.assertEqual(self.window.response_tabs.count(), 2)
        self.window.tick()
        field = self.window.oscillator_plot.field
        self.assertGreater(field, 0.0)
        self.assertAlmostEqual(field,
                               float(np.sqrt(self.window.canvas.space.peak())),
                               places=6)

    def test_momentum_sketch_tracks_the_qpm_switch(self):
        self.switch("调频")
        self.assertFalse(self.window.momentum_sketch.show_qpm)
        self.window.qpm_check.setChecked(True)
        self.assertTrue(self.window.momentum_sketch.show_qpm)
        self.assertGreater(self.window.momentum_sketch.period, 0.0)

    def test_raman_slider_reaches_the_temporal_solver(self):
        self.switch("时间孤子")
        self.assertEqual(self.window.canvas.time.raman, 0.0)
        self.window.raman_slider.setValue(30)
        self.assertAlmostEqual(self.window.canvas.time.raman, 0.03, places=9)

    def test_process_switch_changes_the_model_and_the_readout(self):
        self.switch("调频")
        self.assertEqual(self.window.process_combo.currentText(), "倍频")
        self.window.process_combo.setCurrentText("和频")
        self.assertEqual(self.window.canvas.process, "和频")
        self.assertFalse(self.window.qpm_check.isEnabled())
        self.assertIn("n₃", self.window.readout_label.text())
        self.window.process_combo.setCurrentText("倍频")
        self.assertTrue(self.window.qpm_check.isEnabled())

    def test_each_mode_states_its_equation(self):
        self.assertIn("∇²ψ", self.window.space_label.text())
        self.assertIn("β₂", self.window.time_label.text())
        self.assertIn("Δk", self.window.double_label.text())
        for label in (self.window.space_label, self.window.time_label,
                      self.window.double_label):
            self.assertTrue(label.toolTip())

    def test_beam_strip_only_shows_for_doubling(self):
        self.switch("调频")
        self.assertFalse(self.window.beam_box.isHidden())
        self.window.process_combo.setCurrentText("和频")
        self.assertTrue(self.window.beam_box.isHidden())

    def test_fringe_plot_hidden_for_sampled_processes(self):
        self.switch("调频")
        for name in ("孪生光束", "脉冲倍频", "级联 χ²"):
            self.window.process_combo.setCurrentText(name)
            self.assertTrue(self.window.fringe_box.isHidden())
        self.window.process_combo.setCurrentText("倍频")
        self.assertFalse(self.window.fringe_box.isHidden())

    def test_four_wave_readout_is_a_conversion(self):
        self.switch("调频")
        self.window.process_combo.setCurrentText("四波混频")
        text = self.window.readout_label.text()
        self.assertIn("共轭", text)
        self.assertIn("%", text)
        self.assertLessEqual(self.window.canvas.sfg.peak(), 1.0)

    def test_pulse_efficiency_never_exceeds_one(self):
        self.switch("调频")
        self.window.process_combo.setCurrentText("脉冲倍频")
        self.window.length_slider.setValue(300)
        self.window.walk_slider.setValue(0)
        self.assertLessEqual(self.window.canvas.pulse.efficiency(), 1.0)
        self.assertNotIn("265", self.window.readout_label.text())

    def test_qpm_note_counts_periods(self):
        self.switch("调频")
        self.window.qpm_check.setChecked(True)
        self.assertIn("周期", self.window.poling_note.text())

    def test_space_subprocess_switches_to_coupled(self):
        self.window.space_process_combo.setCurrentText("双场倍频")
        self.app.processEvents()
        self.assertIsNotNone(self.window.canvas.coupled)
        self.assertTrue(self.window.model_combo.isHidden())
        self.assertFalse(self.window.delta_k_slider.isHidden())
        self.assertFalse(self.window.coupling_kappa_slider.isHidden())
        views = [self.window.view_combo.itemText(i)
                 for i in range(self.window.view_combo.count())]
        self.assertIn("基频", views)
        self.assertIn("η", self.window.readout_label.text())

    def test_coupled_subprocess_steps_and_reports_manley_rowe(self):
        self.window.space_process_combo.setCurrentText("双场倍频")
        steps = self.window.steps_slider.value()
        self.window.tick()
        self.assertEqual(self.window.canvas.coupled.steps, steps)
        self.assertIn("MR 漂移", self.window.readout_label.text())

    def test_coupled_phase_view_renders(self):
        self.window.preset_combo.setCurrentText("单束")
        self.window.space_process_combo.setCurrentText("双场倍频")
        self.window.view_combo.setCurrentText("相位 A₁")
        self.assertIsNotNone(self.window.canvas.image())
        self.window.canvas._render_coupled()
        colour = self.window.canvas.image().pixelColor(320, 320)
        self.assertGreater(colour.red() + colour.green() + colour.blue(), 60)

    def test_eta_plot_records_the_conversion_history(self):
        self.window.space_process_combo.setCurrentText("双场倍频")
        self.window.canvas.coupled.step(10)
        self.window.canvas.render_frame()
        self.window.update_readout()
        self.assertGreater(len(self.window.eta_plot.zs), 1)
        self.assertGreater(self.window.eta_plot.etas[-1], 0.0)
        self.assertLessEqual(self.window.eta_plot.etas[-1], 1.0)
        self.window.reset_space()
        self.assertEqual(len(self.window.eta_plot.zs), 1)
        self.assertEqual(self.window.eta_plot.etas[0], 0.0)

    def test_sfg_process_has_three_fields_and_views(self):
        self.window.space_process_combo.setCurrentText("三场和频")
        self.assertIsNotNone(self.window.canvas.sfg_coupled)
        self.assertEqual(len(self.window.canvas.sfg_coupled.fields), 3)
        self.assertEqual(float(np.max(np.abs(self.window.canvas.sfg_coupled.to_numpy(2)))), 0.0)
        views = [self.window.view_combo.itemText(i)
                 for i in range(self.window.view_combo.count())]
        self.assertIn("A₃ 强度", views)
        self.assertIn("相位 A₃", views)
        self.assertFalse(self.window.sfg_amp2_slider.isHidden())
        self.assertTrue(self.window.preset_combo.isHidden())
        self.assertTrue(self.window.lattice_box.isHidden())

    def test_sfg_eta_uses_p3_over_initial_p1(self):
        self.window.space_process_combo.setCurrentText("三场和频")
        self.window.canvas.sfg_coupled.step(5)
        self.window.canvas.render_frame()
        self.window.update_readout()
        a1 = self.window.canvas.sfg_coupled.to_numpy(0)
        a3 = self.window.canvas.sfg_coupled.to_numpy(2)
        p3 = float(np.sum(np.abs(a3) ** 2))
        eta = p3 / self.window.canvas.sfg_p1_0
        self.assertAlmostEqual(self.window.canvas.sfg_metrics()[0], eta, places=12)
        self.assertIn("三场和频", self.window.readout_label.text())

    def test_sfg_zero_coupling_keeps_a3_empty(self):
        self.window.space_process_combo.setCurrentText("三场和频")
        self.window.canvas.sfg_coupled.couplings[0].kappa = 0.0
        self.window.canvas.sfg_coupled.step(20)
        self.assertEqual(float(np.max(np.abs(
            self.window.canvas.sfg_coupled.to_numpy(2)))), 0.0)

    def test_sfg_a3_phase_is_masked_when_empty(self):
        self.window.space_process_combo.setCurrentText("三场和频")
        self.window.view_combo.setCurrentText("相位 A₃")
        self.window.canvas.render_frame()
        colour = self.window.canvas.image().pixelColor(320, 320)
        self.assertLess(colour.red() + colour.green() + colour.blue(), 10)
        self.assertFalse(hasattr(self.window, "shared_scale_check"))

    def test_sfg_switch_back_does_not_leak_view(self):
        self.window.space_process_combo.setCurrentText("三场和频")
        self.window.canvas.sfg_coupled.step(3)
        self.window.space_process_combo.setCurrentText("单场")
        self.assertEqual(self.window.canvas.space_process, "单场")
        self.assertEqual(self.window.view_combo.currentText(), "场")
        self.assertTrue(self.window.coupled_box.isHidden())

    def test_weak_harmonic_uses_total_intensity_scale(self):
        self.window.space_process_combo.setCurrentText("三场和频")
        sim = self.window.canvas.sfg_coupled
        shape = sim.fields[0].psi.shape
        sim.fields[0].psi = sim.ops.from_numpy(
            np.full(shape, 0.01 + 0.0j, dtype=np.complex128))
        sim.fields[1].psi = sim.ops.from_numpy(
            np.full(shape, 0.8 + 0.0j, dtype=np.complex128))
        sim.fields[2].psi = sim.ops.from_numpy(
            np.full(shape, 0.3 + 0.0j, dtype=np.complex128))
        self.window.view_combo.setCurrentText("A₃ 强度")
        self.window.canvas.render_frame()
        colour = self.window.canvas.image().pixelColor(320, 320)
        self.assertGreater(colour.red() + colour.green() + colour.blue(), 200)

    def test_space_subprocess_back_to_single(self):
        self.window.space_process_combo.setCurrentText("双场倍频")
        self.window.space_process_combo.setCurrentText("单场")
        self.app.processEvents()
        self.assertFalse(self.window.model_combo.isHidden())
        self.assertTrue(self.window.coupled_box.isHidden())
        self.assertEqual(self.window.view_combo.currentText(), "场")
        self.assertIn("功率", self.window.readout_label.text())

    def test_dfg_process_has_pump_signal_idler(self):
        self.window.space_process_combo.setCurrentText("三场差频")
        self.assertIsNotNone(self.window.canvas.dfg_coupled)
        self.assertEqual(len(self.window.canvas.dfg_coupled.fields), 3)
        self.assertEqual(float(np.max(np.abs(
            self.window.canvas.dfg_coupled.to_numpy(2)))), 0.0)
        views = [self.window.view_combo.itemText(i)
                 for i in range(self.window.view_combo.count())]
        self.assertIn("泵浦", views)
        self.assertIn("闲频", views)
        self.assertFalse(self.window.dfg_signal_slider.isHidden())
        self.assertTrue(self.window.sfg_amp2_slider.isHidden())

    def test_dfg_eta_is_idler_over_initial_pump(self):
        self.window.space_process_combo.setCurrentText("三场差频")
        self.window.canvas.dfg_coupled.step(5)
        self.window.canvas.render_frame()
        self.window.update_readout()
        idler = self.window.canvas.dfg_coupled.to_numpy(2)
        eta = float(np.sum(np.abs(idler) ** 2)) / self.window.canvas.dfg_p0
        self.assertAlmostEqual(self.window.canvas.dfg_metrics()[0], eta,
                               places=12)
        self.assertIn("三场差频", self.window.readout_label.text())

    def test_dfg_zero_coupling_keeps_idler_empty(self):
        self.window.space_process_combo.setCurrentText("三场差频")
        self.window.canvas.dfg_coupled.couplings[0].kappa = 0.0
        self.window.canvas.dfg_coupled.step(20)
        self.assertEqual(float(np.max(np.abs(
            self.window.canvas.dfg_coupled.to_numpy(2)))), 0.0)

    def test_sfg_to_dfg_does_not_leak_controls(self):
        self.window.space_process_combo.setCurrentText("三场和频")
        self.window.space_process_combo.setCurrentText("三场差频")
        self.assertTrue(self.window.sfg_amp2_slider.isHidden())
        self.assertFalse(self.window.dfg_signal_slider.isHidden())
        self.assertEqual(self.window.coupled_box.title(), "三场差频")
        self.assertEqual(self.window.canvas.space_view, "泵浦")

    def test_fwm_process_has_pump_signal_idler(self):
        self.window.space_process_combo.setCurrentText("四波混频")
        self.assertIsNotNone(self.window.canvas.fwm_coupled)
        self.assertEqual(len(self.window.canvas.fwm_coupled.fields), 3)
        self.assertEqual(float(np.max(np.abs(
            self.window.canvas.fwm_coupled.to_numpy(2)))), 0.0)
        views = [self.window.view_combo.itemText(i)
                 for i in range(self.window.view_combo.count())]
        self.assertIn("闲频", views)
        self.assertEqual(self.window.coupled_box.title(), "四波混频")
        self.assertFalse(self.window.dfg_signal_slider.isHidden())

    def test_fwm_eta_is_idler_over_initial_pump(self):
        self.window.space_process_combo.setCurrentText("四波混频")
        self.window.canvas.fwm_coupled.step(5)
        self.window.canvas.render_frame()
        self.window.update_readout()
        idler = self.window.canvas.fwm_coupled.to_numpy(2)
        eta = float(np.sum(np.abs(idler) ** 2)) / self.window.canvas.fwm_p0
        self.assertAlmostEqual(self.window.canvas.fwm_metrics()[0], eta,
                               places=12)
        self.assertIn("四波混频", self.window.readout_label.text())

    def test_dfg_to_fwm_does_not_leak_views(self):
        self.window.space_process_combo.setCurrentText("三场差频")
        self.window.space_process_combo.setCurrentText("四波混频")
        self.assertEqual(self.window.canvas.space_view, "泵浦")
        self.assertEqual(self.window.coupled_box.title(), "四波混频")
        self.assertTrue(self.window.sfg_amp2_slider.isHidden())

    def test_fwm_gamma_sliders_reach_the_coupling(self):
        self.window.space_process_combo.setCurrentText("四波混频")
        coupling = self.window.canvas.fwm_coupled.couplings[0]
        self.assertAlmostEqual(coupling.gamma_p, 1.0, places=9)
        self.window.fwm_gamma_p_slider.setValue(150)
        self.assertAlmostEqual(coupling.gamma_p, 1.5, places=9)
        self.window.fwm_gamma_i_slider.setValue(50)
        self.assertAlmostEqual(coupling.gamma_i, 0.5, places=9)

    def test_pulse_gamma_reaches_the_solver(self):
        self.switch("调频")
        self.window.process_combo.setCurrentText("脉冲倍频")
        self.window.pulse_gamma_slider.setValue(40)
        self.assertAlmostEqual(self.window.canvas.pulse.gamma, 0.40,
                               places=9)

    def test_fwm_has_one_steps_slider_and_three_decimal_signal(self):
        self.window.space_process_combo.setCurrentText("四波混频")
        self.window.dfg_signal_slider.setValue(123)
        self.assertEqual(self.window.dfg_signal_slider.value_label.text(),
                         "0.123")
        self.assertFalse(self.window.steps_slider.isHidden())
        self.assertFalse(hasattr(self.window, "fwm_steps_slider"))
        self.assertEqual(self.window.steps_slider.value(), 1)
        self.window.space_process_combo.setCurrentText("三场差频")
        self.assertFalse(self.window.steps_slider.isHidden())
        self.assertEqual(self.window.steps_slider.value(), 3)

    def test_fwm_tick_advances_full_steps(self):
        self.window.space_process_combo.setCurrentText("四波混频")
        z0 = self.window.canvas.fwm_coupled.z
        self.window.tick()
        self.assertAlmostEqual(
            self.window.canvas.fwm_coupled.z - z0,
            self.window.steps_slider.value()
            * self.window.canvas.fwm_coupled.dz,
            places=12)

    def test_fwm_runaway_pauses_instead_of_freezing(self):
        self.window.space_process_combo.setCurrentText("四波混频")
        self.window.canvas.fwm_coupled.max_abs = 0.5
        self.window.canvas.fwm_coupled.dz = 0.00025
        z = self.window.canvas.fwm_coupled.z
        self.window.tick()
        self.assertTrue(self.window.paused)
        self.assertIn("数值发散", self.window.readout_label.text())
        self.assertGreaterEqual(self.window.canvas.fwm_coupled.z, z)
        # Continuing halves dz and clears the divergence latch.
        self.window.canvas.fwm_coupled.max_abs = 20.0
        self.window.toggle_pause()
        self.assertFalse(self.window.paused)
        self.assertFalse(self.window.canvas.fwm_coupled.diverged)

    def test_fwm_saturation_slider_reaches_the_coupling(self):
        self.window.space_process_combo.setCurrentText("四波混频")
        self.assertIsNone(self.window.canvas.fwm_coupled.couplings[0].saturation)
        self.window.fwm_saturation_slider.setValue(30)
        self.assertAlmostEqual(
            self.window.canvas.fwm_coupled.couplings[0].saturation, 3.0,
            places=9)

    def test_phase_view_shows_the_colour_legend(self):
        self.window.space_process_combo.setCurrentText("双场倍频")
        self.assertTrue(self.window.phase_strip.isHidden())
        self.window.view_combo.setCurrentText("相位 A₁")
        self.assertFalse(self.window.phase_strip.isHidden())
        self.window.view_combo.setCurrentText("基频")
        self.assertTrue(self.window.phase_strip.isHidden())

    def test_coupled_slider_applies_live(self):
        self.window.space_process_combo.setCurrentText("双场倍频")
        self.window.canvas.coupled.step(5)
        z = self.window.canvas.coupled.z
        self.window.delta_k_slider.setValue(50)
        self.assertAlmostEqual(
            self.window.canvas.coupled.couplings[0].detune, 5.0, places=9)
        self.assertEqual(self.window.canvas.coupled.z, z)

    def test_coupled_drag_pauses_evolution_until_release(self):
        self.window.space_process_combo.setCurrentText("双场倍频")
        z = self.window.canvas.coupled.z
        self.window.begin_coupled_drag()
        self.window.tick()
        self.assertEqual(self.window.canvas.coupled.z, z)
        self.window.end_coupled_drag()
        self.window.tick()
        self.assertGreater(self.window.canvas.coupled.z, z)

    def test_any_slider_press_pauses_any_mode(self):
        """The event filter must catch groove clicks too, not just handle drags."""
        slider = self.window.steps_slider.slider
        press = QMouseEvent(QEvent.MouseButtonPress, QPointF(5, 5),
                            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        QApplication.sendEvent(slider, press)
        self.assertTrue(self.window._slider_drag)
        steps = self.window.canvas.space.steps
        self.window.tick()
        self.assertEqual(self.window.canvas.space.steps, steps)
        release = QMouseEvent(QEvent.MouseButtonRelease, QPointF(5, 5),
                              Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        QApplication.sendEvent(slider, release)
        self.assertFalse(self.window._slider_drag)
        self.window.tick()
        self.assertGreater(self.window.canvas.space.steps, steps)

    def test_amplitude_drag_resets_once_on_release(self):
        self.window.tick()
        steps = self.window.canvas.space.steps
        slider = self.window.amp_slider.slider
        slider.setSliderDown(True)
        self.window.amp_slider.setValue(100)
        self.assertEqual(self.window.canvas.space.steps, steps)
        self.assertEqual(self.window._pending_reset, "space")
        release = QMouseEvent(QEvent.MouseButtonRelease, QPointF(5, 5),
                              Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        QApplication.sendEvent(slider, release)
        slider.setSliderDown(False)
        self.assertEqual(self.window.canvas.space.steps, 0)

    def test_model_kappa_is_applied_without_resetting(self):
        self.window.model_combo.setCurrentText("立方-五次")
        self.window.tick()
        steps = self.window.canvas.space.steps
        self.window.model_kappa_slider.setValue(50)
        self.assertAlmostEqual(self.window.canvas.space.kappa, 0.05, places=9)
        self.assertEqual(self.window.canvas.space.steps, steps)


if __name__ == "__main__":
    unittest.main()