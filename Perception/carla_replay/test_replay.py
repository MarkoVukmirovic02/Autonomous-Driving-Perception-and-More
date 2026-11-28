"""Meaningful integration checks: python -m unittest Perception.carla_replay.test_replay"""
import unittest
from unittest.mock import patch
import numpy as np
from .pipeline import Config,PlanarRadarModel,RadarFrame,preprocess,cluster,replay

class ReplayChecks(unittest.TestCase):
    def test_jacobian(self):
        model=PlanarRadarModel(Config().R())
        x=np.array([22.,-4.,2.,.8]);eps=1e-5
        numeric=np.column_stack([(model.predict_measurement(x+np.eye(4)[i]*eps)-
                                  model.predict_measurement(x-np.eye(4)[i]*eps))/(2*eps) for i in range(4)])
        np.testing.assert_allclose(model.jacobian(x),numeric,rtol=1e-6,atol=1e-7)

    def test_native_conversion(self):
        cfg=Config();cfg.min_height=-2;cfg.max_height=2
        e=.05;a=.1;r=20.;v=2*np.cos(e)
        out=preprocess(np.array([[r,a,e,v]]),cfg)[0]
        np.testing.assert_allclose(out,[r*np.cos(e)*np.cos(a),-r*np.cos(e)*np.sin(a),2])

    def test_stopped_points_and_doppler_separation(self):
        cfg=Config()
        points=np.array([[20,0,0],[20.2,.1,0],[20,0,2],[20.2,.1,2]])
        cs=cluster(points,cfg)
        self.assertEqual(len(cs),2)
        self.assertEqual(sorted(c.z[2] for c in cs),[0,2])

    def test_filters_missing_frame_stop_and_no_truth_access(self):
        cfg=Config(birth_confirm_frames=3,min_points=2)
        frames=[]
        for k in range(180):
            t=100+k*.05
            x=20+min(k*.05,4)*2
            v=2 if k<80 else 0
            if k==40: p=np.empty((0,4))
            else:
                # Stationary distractor remains separate from moving target.
                p=np.array([[x-.1,-.002,0,v],[x+.1,.002,0,v],
                            [45,.1,0,0],[45.1,.102,0,0]])
            frames.append(RadarFrame(k,t,p))
        for kind in ('ekf','ukf'):
            # Replay must work with ALL file access prohibited.
            with patch('builtins.open',side_effect=AssertionError('Replay accessed a file')):
                rows,_=replay(frames,kind,cfg)
            self.assertEqual(len(rows),len(frames))
            self.assertEqual(rows[2]['status'],'initialized')
            self.assertEqual(rows[40]['status'],'coasting')
            self.assertIn(rows[-1]['status'],('updated','updated_ambiguous'))
            self.assertLess(abs(rows[-1]['x_m']-28),.5)
            self.assertLess(abs(rows[-1]['vx_mps']),.3)
            for row in rows[2:]:
                P=np.array([[row[f'P{a}{b}'] for b in range(4)] for a in range(4)])
                self.assertGreaterEqual(np.linalg.eigvalsh(P).min(),-1e-9)

if __name__=='__main__': unittest.main()
