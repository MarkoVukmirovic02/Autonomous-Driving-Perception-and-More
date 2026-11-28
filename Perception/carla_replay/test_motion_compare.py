"""python -m unittest Perception.carla_replay.test_motion_compare"""
import unittest
from unittest.mock import patch
import numpy as np
from .pipeline import Config,RadarFrame
from .motion_compare import NativeRadarModel,sensor_seed,run_model,MODELS

class ComparisonChecks(unittest.TestCase):
    def test_native_jacobians(self):
        for model,x in [('CV',[25,4,1,.3]),('CA',[25,4,1,.3,.1,-.2]),
                        ('CTRV',[25,4,1,.3,.1]),('CTRA',[25,4,1,.1,.3,.1])]:
            x=np.array(x,dtype=float);m=NativeRadarModel(model,Config().R());eps=1e-5
            numeric=np.column_stack([(m.predict_measurement(x+np.eye(len(x))[i]*eps)-m.predict_measurement(x-np.eye(len(x))[i]*eps))/(2*eps) for i in range(len(x))])
            np.testing.assert_allclose(m.jacobian(x),numeric,atol=1e-7,rtol=1e-6)

    def test_all_models_turn_stop_and_missing_observations(self):
        cfg=Config();frames=[];observations={}
        xy=np.array([20.,2.]);heading=.2
        for k in range(140):
            speed=1. if k<100 else 0.
            heading+=.07*.05 if k<100 else 0
            v=speed*np.array([np.cos(heading),np.sin(heading)])
            xy=xy+v*.05
            f=RadarFrame(k,100+k*.05,np.empty((0,4)));frames.append(f)
            if k not in (60,61,62,63):
                r=np.linalg.norm(xy)
                observations[k]=np.array([r,np.arctan2(xy[1],xy[0]),xy@v/r])
        seed=sensor_seed(frames,observations)
        for kind in ('ekf','ukf'):
            for model in MODELS:
                with self.subTest(filter=kind,model=model):
                    with patch('builtins.open',side_effect=AssertionError('Tracking read a file')):
                        rows=run_model(frames,observations,seed,model,kind,cfg)
                    self.assertEqual(len(rows),len(frames))
                    self.assertEqual(rows[seed[0]]['status'],'initialized')
                    self.assertEqual(rows[60]['status'],'coasting')
                    self.assertEqual(rows[-1]['status'],'updated')
                    self.assertTrue(np.isfinite(rows[-1]['x_m']))
                    if model=='IMM':
                        probabilities=np.array([[r['mode_'+m] for m in MODELS[:-1]] for r in rows[seed[0]:]])
                        np.testing.assert_allclose(probabilities.sum(axis=1),1,atol=1e-10)
                        self.assertGreaterEqual(probabilities.min(),0)

if __name__=='__main__':unittest.main()
