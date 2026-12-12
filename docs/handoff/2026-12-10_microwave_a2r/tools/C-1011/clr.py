from a2r.benchmark.bimanual_rl.factory import workspace_viz as V, schema
L = V.bimanual_workspace_footprints(schema.load_spec('carry/place_bowl_in_microwave'))
for r in L['objects']:
    print(r['name'], 'mesh', r['has_mesh'], 'swept (min_dist, min_x)', V._poly_dual_base_clearance(r.get('swept_hull_xy') or r.get('nominal_hull_xy')))
print('worst', L['worst_clearance_object'], L['min_clearance_m'], 'min_x', L['min_x_m'])
for r in L['objects']:
    if r['name'] == 'bowl':
        print('hull', r.get('swept_hull_xy')[:40] if r.get('swept_hull_xy') else None)
        print('nominal', r['nominal_xy'], 'box', r.get('box_x'), r.get('box_y'))
