import unittest
import numpy as np
from .assess import fit,centered,align,reference_measurement
from .replay import CovarianceConfig

class CalibrationTests(unittest.TestCase):
 def test_known_correlated_errors_and_bias(self):
  rng=np.random.default_rng(42);std=np.array([.4,.01,.15]);C=np.array([[1,.4,.2],[.4,1,-.1],[.2,-.1,1]])*np.outer(std,std);bias=np.array([-2.,.005,.03]);e=rng.multivariate_normal(bias,C,100000)
  mean,raw,R=fit(e,0);np.testing.assert_allclose(mean,bias,atol=.003);np.testing.assert_allclose(raw/C,1,atol=.06);np.testing.assert_allclose(R,raw,atol=1e-12)
 def test_wrap_across_branch(self):
  e=np.array([[0,np.pi-.01,0],[1,-np.pi+.01,1]],float);mean,d=centered(e);self.assertAlmostEqual(abs(mean[1]),np.pi);self.assertLess(abs(d[:,1]).max(),.011)
 def test_strict_alignment(self):
  a=[dict(frame=1,timestamp_s=1),dict(frame=2,timestamp_s=2)]
  self.assertEqual(len(align(a,a[::-1])),2)
  for b in ([a[0],a[0]],[a[0]], [a[0],dict(frame=2,timestamp_s=2.1)]):
   with self.assertRaises(ValueError):align(a,b)
 def test_covariance_validation_and_copy(self):
  R=np.diag([1,.01,.1]);cfg=CovarianceConfig().set_covariance(R);R[0,0]=99;self.assertEqual(cfg.R()[0,0],1)
  for bad in (np.zeros((3,3)),np.eye(4),np.array([[1,2,0],[0,1,0],[0,0,1]])):
   with self.assertRaises((ValueError,np.linalg.LinAlgError)):cfg.set_covariance(bad)
 def test_reference_planar_and_native_sign(self):
  r={}
  for p in ('target','radar'):
   for a in ('roll','pitch','yaw'):r[p+'_'+a+'_deg']=0
   for a in ('x','y','z'):r[p+'_'+a+'_m']=0
  r.update(target_x_m=3,target_y_m=4,target_z_m=0,target_rx_m=3,target_ry_m=4,target_rz_m=0,target_vx_mps=3,target_vy_mps=4,target_vz_mps=0,radar_vx_fd_mps=0,radar_vy_fd_mps=0,radar_vz_fd_mps=0)
  h,_=reference_measurement(r);np.testing.assert_allclose(h,[5,np.arctan2(-4,3),5])
if __name__=='__main__':unittest.main()
