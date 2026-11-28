import unittest
import numpy as np
from .transition_sweep import transition_matrix,expected_dwell,build_bank,run_imm,subsets
from .motion_compare import run_model
from .pipeline import Config
from types import SimpleNamespace
class TransitionSweepTests(unittest.TestCase):
 def test_symmetry_stochastic_and_dwell(self):
  for p in (.85,.9,.95,.98,.99,.995):
   A=transition_matrix(p);np.testing.assert_allclose(A.sum(1),1);np.testing.assert_array_equal(A,A.T);np.testing.assert_array_equal(np.diag(A),np.full(4,p));np.testing.assert_allclose(np.ones(4)/4@A,np.ones(4)/4)
  self.assertAlmostEqual(expected_dwell(.99),5);self.assertAlmostEqual(expected_dwell(.995),10)
  for p in (-.1,1,float('nan')):
   with self.assertRaises(ValueError):transition_matrix(p)
 def test_bank_uses_requested_matrix_and_uniform_prior(self):
  x=np.array([20.,1.,1.,.2,0.,0.]);P=np.diag([1,1,.2,.2,.1,.1]);bank,_=build_bank('ekf',x,P,Config(),.9);np.testing.assert_allclose(bank.transition_matrix,transition_matrix(.9));np.testing.assert_allclose(bank.mode_probabilities,.25)
 def test_exact_baseline_replay_on_synthetic_observations(self):
  frames=[SimpleNamespace(frame=i,timestamp=i*.05) for i in range(30)];x=np.array([20.,0.,1.,0.,0.,0.]);P=np.diag([1,1,.2,.2,.1,.1]);obs={i:np.array([20+i*.05,0.,1.]) for i in range(30)};seed=(0,x,P);cfg=Config();a=run_imm(frames,obs,seed,'ekf',cfg,.99);b=run_model(frames,obs,seed,'IMM','ekf',cfg)
  for k in ('x_m','y_left_m','vx_mps','vy_left_mps','prefit_nis','mode_CTRA'):np.testing.assert_allclose([r[k] for r in a],[r[k] for r in b],atol=1e-12,equal_nan=True)
 def test_transition_and_trimmed_steady_windows(self):
  t=np.arange(100)*.05;sc=[dict(phase='transition_to_CA' if 1<=tt<2 else 'CA') for tt in t];d,definitions=subsets(t,sc,[dict(phase='CA',evaluation_window_s=[3.,4.])]);self.assertTrue(np.all((t[d['steady_CA']]>=3)&(t[d['steady_CA']]<4)));self.assertEqual(len(d['transition_to_CA']),20);self.assertGreater(len(d['transition_plus_settling_combined']),20)
if __name__=='__main__':unittest.main()
