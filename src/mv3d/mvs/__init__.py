"""mvs: multi-view stereo (Phase 4).

``plane_sweep`` - plane-sweep depth maps with fronto-parallel and scene-aligned plane
                  families, best-k aggregation, optional semi-global aggregation;
``planes``      - dominant planes of sparse points (sweep directions);
``views``       - source-view selection by triangulation angle;
``fusion``      - multi-view geometric-consistency fusion of depth maps, voxel grid.
"""
