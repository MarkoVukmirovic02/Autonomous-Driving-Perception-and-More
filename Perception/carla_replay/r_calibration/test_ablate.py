import unittest
import numpy as np
from .ablate import variants,metric
class AblationTests(unittest.TestCase):
 def test_variants_isolate_each_diagonal_and_correlations(self):
  A=np.diag([.64,.00068,.09]);B=np.array([[.3,.0001,.0002],[.0001,.00002,.000001],[.0002,.000001,.00001]])
  oldA=A.copy();oldB=B.copy();v=variants(A,B)
  self.assertEqual(len(v),6)
  for j,key in enumerate(('range_only','bearing_only','doppler_only')):
   want=A.copy();want[j,j]=B[j,j];np.testing.assert_array_equal(v[key],want)
  np.testing.assert_array_equal(v['all_diagonal'],np.diag(np.diag(B)));np.testing.assert_array_equal(v['full_candidate'],B)
  np.testing.assert_array_equal(A,oldA);np.testing.assert_array_equal(B,oldB)
  for R in v.values():np.linalg.cholesky(R)
 def test_reject_non_diagonal_baseline(self):
  A=np.eye(3);A[0,1]=A[1,0]=.1
  with self.assertRaises(ValueError):variants(A,np.eye(3))
 def test_subsets_and_lost_frames(self):
  rows=[dict(status='updated',prefit_nis=2,prefit_range_residual_m=3,prefit_bearing_residual_rad=0,prefit_rate_residual_mps=4,**{'mode_'+m:float('nan') for m in ('CV','CA','CTRV','CTRA')}),dict(status='lost',prefit_nis=float('nan'),**{'mode_'+m:float('nan') for m in ('CV','CA','CTRV','CTRA')})]
  ev=[dict(x_error_to_actor_m=3,y_error_to_actor_m=4,vx_error_to_actor_fd_mps=0,vy_error_to_actor_fd_mps=2),{}]
  r=metric(rows,ev,[0,1]);self.assertEqual(r['prefit_frames'],1);self.assertEqual(r['evaluated_not_lost_frames'],1);self.assertEqual(r['actor_origin_position_discrepancy_rmse_m'],5)
if __name__=='__main__':unittest.main()
