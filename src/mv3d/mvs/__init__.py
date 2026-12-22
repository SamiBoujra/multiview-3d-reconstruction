"""mvs: multi-view stereo (Phases 4 and 5).

``plane_sweep`` - plane-sweep depth maps with fronto-parallel and scene-aligned plane
                  families, best-k aggregation, optional semi-global aggregation;
``patchmatch``  - PatchMatch depth and normal maps with per-pixel slanted planes
                  (Phase 5);
``planes``      - dominant planes of sparse points (sweep directions);
``views``       - source-view selection by triangulation angle;
``fusion``      - multi-view geometric-consistency fusion of depth maps, voxel grid.
"""
