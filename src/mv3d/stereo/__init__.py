"""stereo: rectified two-view dense stereo (Phase 4).

``rectify`` - rectification of a calibrated pair (Fusiello et al.), with per-image
              principal points and Middlebury-style disparity offset;
``matching`` - ZNCC / census cost volumes, semi-global matching, disparity selection
               with subpixel refinement and left-right check; OpenCV SGBM reference.
"""
