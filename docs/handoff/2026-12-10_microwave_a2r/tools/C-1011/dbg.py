import sys, math
sys.path.insert(0, sys.argv[3])
from feas import *
print('qmin', planner.q_min.round(2), '\nqmax', planner.q_max.round(2))
from a2r.benchmark.bimanual_rl.workstation import RIGHT_HOME_Q
T = planner.kin.fk_frame(RIGHT_HOME_Q, 'tcp'); w = planner._world_sphere_centers_array(np.array(RIGHT_HOME_Q))
cam = np.mean([w[i] for i, l in enumerate(planner._sphere_labels) if str(l).startswith('camera')], axis=0)
print('camera centre in TCP frame', (T[:3, :3].T @ (cam - T[:3, 3])).round(3))
for roll in (1, -1):
    for side in (1, -1):
        for x, y, z in ((0.25, -0.3, 0.15), (0.35, -0.2, 0.15)):
            R, h, lat = rot_side(math.radians(25), 0.0, roll)
            r = planner.kin.solve_ik(np.array([x, y, z]), R, num_restarts=40)
            print('roll', roll, (x, y, z), r['success'], round(r['pos_err_m'], 3), round(r['rot_err_rad'], 2), np.round(r['q'], 2))
