# Coordinate conventions

These conventions are binding for all code in `mv3d`. They are also written into
every dataset (`metadata.json`, `cameras.json`) so a stored file is self-describing.
The machine-readable source is `mv3d.datasets.schema.CONVENTIONS`.

## 1. Mathematics

* Column vectors. A 3D point is $\mathbf X \in \mathbb R^{3}$, a rotation acts as $R\mathbf X$.
* Arrays of points are stored row-wise with shape `(N, 3)` and transformed as
  `(R @ X.T).T + t`, equivalently `X @ R.T + t`.
* Units: world coordinates in **metres**, intrinsics and image coordinates in **pixels**.

## 2. Camera frame

| Axis | Direction |
|---|---|
| $X_c$ | image right (+u) |
| $Y_c$ | image down (+v) |
| $Z_c$ | forward, along the optical axis |

This is a right-handed frame. It matches the OpenCV and COLMAP camera frames.
A point is a visibility candidate only if $Z_c > z_{\min}$, with $z_{\min} \ge 0$
(config `visibility.min_depth_m`, default 0).

## 3. Extrinsics: world-to-camera only

$$
\mathbf X_c = R_{cw}\,\mathbf X_w + \mathbf t_{cw}
$$

$$
\mathbf C_w = -R_{cw}^{\top}\mathbf t_{cw}
\qquad\Longleftrightarrow\qquad
\mathbf t_{cw} = -R_{cw}\,\mathbf C_w
$$

* Variable names carry the direction: `R_cw` and `t_cw` map world to camera.
  A camera-to-world pose, if ever needed, must be named `R_wc` and `t_wc`
  ($R_{wc} = R_{cw}^{\top}$, $\mathbf t_{wc} = \mathbf C_w$) and must never be stored
  in the `R_cw` and `t_cw` fields.
* The rows of $R_{cw}$ are the camera axes $\mathbf x_c, \mathbf y_c, \mathbf z_c$
  expressed in world coordinates. The third row is the optical axis direction.
* `cameras.json` stores `C_w` redundantly. On load it is checked against
  $-R_{cw}^\top \mathbf t_{cw}$ (tolerance $10^{-9}$ m) and a mismatch is an error.

## 4. Intrinsics and projection (pinhole, schema v1)

$$
K = \begin{pmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{pmatrix},
\qquad
u = f_x \frac{X_c}{Z_c} + c_x,\quad v = f_y \frac{Y_c}{Z_c} + c_y
$$

Schema v1 datasets have no skew and no lens distortion. The Phase 1 camera model
(`mv3d.camera`) adds optional Brown–Conrady distortion on normalised coordinates
$\mathbf x_n = (X_c/Z_c,\ Y_c/Z_c)$, with $r^2 = x^2 + y^2$:

$$
\begin{aligned}
x_d &= x\,(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2p_1xy + p_2(r^2 + 2x^2)\\
y_d &= y\,(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + p_1(r^2 + 2y^2) + 2p_2xy
\end{aligned}
\qquad u = f_x x_d + c_x,\quad v = f_y y_d + c_y
$$

* **Coefficient order: $(k_1, k_2, p_1, p_2, k_3)$.** This is OpenCV's 5-element `distCoeffs`.
  A 4-element array means $k_3 = 0$, which is COLMAP's `OPENCV` model. The order is verified
  against OpenCV's implementation: `tests/unit/test_distortion.py` sets each coefficient alone
  and compares with `cv2.projectPoints`.
* Undistortion uses Newton's method with the analytic 2×2 Jacobian and returns a
  convergence mask. Strong barrel distortion is not monotonic at large $r$.

## 5. Image coordinates

* Zero-based. The integer coordinate $(u, v)$ is the **centre** of the pixel in
  column $u$ and row $v$. $u$ grows to the right and $v$ grows downwards.
* The pixel grid therefore covers $[-0.5,\, W-0.5] \times [-0.5,\, H-0.5]$.
* An observation is kept iff its noise-free projection satisfies
  $0 \le u \le W-1$ and $0 \le v \le H-1$. This conservative choice keeps every
  observation inside the hull of pixel centres.
* Image size is always stored explicitly as `width` (columns, $W$) and `height`
  (rows, $H$). It is never inferred from array shapes. Arrays are indexed `img[v, u]`.
* **External datasets differ.** ETH3D states that its pixel origin is the
  top-left *corner* of the image, so the centre of the first pixel is at (0.5, 0.5).
  Convert with $u_{\text{mv3d}} = u_{\text{ETH3D}} - 0.5$ (same for $v$), or the
  equivalent $c_x - 0.5$, $c_y - 0.5$ on the principal point. COLMAP's convention
  is believed to be the same, but this is not yet verified from its documentation
  (see `datasets.md`).

## 6. Look-at convention (synthetic generator)

For a camera at $\mathbf C$ looking at a target $\mathbf T$ with world up vector $\mathbf u$:

$$
\mathbf z_c = \frac{\mathbf T - \mathbf C}{\lVert \mathbf T - \mathbf C \rVert},\qquad
\mathbf x_c = \frac{\mathbf z_c \times \mathbf u}{\lVert \mathbf z_c \times \mathbf u \rVert},\qquad
\mathbf y_c = \mathbf z_c \times \mathbf x_c,\qquad
R_{cw} = \begin{pmatrix} \mathbf x_c^\top \\ \mathbf y_c^\top \\ \mathbf z_c^\top \end{pmatrix}
$$

* $\det R_{cw} = +1$ because $\mathbf x_c \times \mathbf y_c = \mathbf z_c$.
* $\mathbf x_c \perp \mathbf u$ (no roll), and world-up projects towards smaller $v$,
  so the image is upright.
* Undefined when $\mathbf z_c \parallel \mathbf u$; the generator raises `ValueError`.
* Worked example (tested exactly): $\mathbf C=(4,0,0)$, $\mathbf T=\mathbf 0$, $\mathbf u=+Z$ gives
  $R_{cw} = \begin{pmatrix}0&1&0\\0&0&-1\\-1&0&0\end{pmatrix}$ and $\mathbf t_{cw} = (0,0,4)$.
  The point $(0, 0.5, -0.25)$ maps to $\mathbf X_c=(0.5, 0.25, 4)$ and then to $(u,v)=(420, 290)$
  with $f=800$, $(c_x,c_y)=(320,240)$.

## 7. Orbit convention

Camera $i$ of $n$ sits at
$\mathbf C_i = \mathbf T + r(\cos a_i\,\mathbf e_1 + \sin a_i\,\mathbf e_2) + h\,\hat{\mathbf u}$
with $a_i = a_0 + 2\pi i/n$. For $\mathbf u = +Z$ the basis is $(\mathbf e_1, \mathbf e_2) = (+X, +Y)$:
camera 0 lies on $+X$ and the indices increase counter-clockwise seen from above.
$r$ is the *horizontal* radius, so the camera-to-target distance is $\sqrt{r^2+h^2}$.

## 8. Rotations and quaternions

Datasets (schema v1) store rotation matrices only. `mv3d.geometry.rotations` provides:

* rotation vectors (axis-angle) $\boldsymbol\omega$: $R = \operatorname{Exp}(\boldsymbol\omega)$
  by Rodrigues' formula, identical to OpenCV's `Rodrigues`; $\operatorname{Log}$ returns an angle
  in $[0, \pi]$ and stays accurate near 0 and near $\pi$;
* **quaternions: Hamilton, scalar-first $(w, x, y, z)$**, as in COLMAP's `images.txt` and Eigen's
  constructor. The canonical sign has $w \ge 0$. SciPy uses scalar-last $(x, y, z, w)$, so convert
  explicitly;
* rotation error $\angle(R_1, R_2) = \lVert \operatorname{Log}(R_1^\top R_2) \rVert$, in degrees in
  reports. This is computed from the logarithm rather than `arccos`, which loses about half its
  digits near 0.

## 8b. Pose perturbation (Jacobians and optimisers)

A 6-vector $\boldsymbol\delta = (\delta\boldsymbol\theta, \delta\mathbf t)$, **rotation first**,
updates a world-to-camera pose on the left, in the camera frame:

$$
R' = \operatorname{Exp}(\delta\boldsymbol\theta)\,R,\qquad
\mathbf t' = \operatorname{Exp}(\delta\boldsymbol\theta)\,\mathbf t + \delta\mathbf t
\quad\Rightarrow\quad
\frac{\partial \mathbf X_c}{\partial \delta\boldsymbol\theta} = -[\mathbf X_c]_\times,\
\frac{\partial \mathbf X_c}{\partial \delta\mathbf t} = I
$$

The implementation is `mv3d.geometry.transforms.pose_retract`. Projection Jacobians have shape
`(N, 2, k)`: point `k=3`, pose `k=6`, intrinsics $(f_x,f_y,c_x,c_y)$ `k=4`, distortion `k=5`.

## 8c. Two-view geometry

* Relative pose of camera 1 in camera 2: $\mathbf X_{c2} = R_{21}\mathbf X_{c1} + \mathbf t_{21}$,
  with $R_{21} = R_{2w}R_{1w}^\top$ and $\mathbf t_{21} = \mathbf t_{2w} - R_{21}\mathbf t_{1w}$.
* Epipolar constraint: $\tilde{\mathbf x}_2^\top E\,\tilde{\mathbf x}_1 = 0$ (normalised),
  $\tilde{\mathbf u}_2^\top F\,\tilde{\mathbf u}_1 = 0$ (pixels), with $E = [\mathbf t_{21}]_\times R_{21}$
  and $F = K_2^{-\top} E K_1^{-1}$.
* Translation recovered from $E$ has unit norm, because scale is unobservable from two views.
  Errors are reported as the angle between translation directions.

## 9. Visibility is geometric, not physical

The synthetic generator keeps a point if it is in front of the camera and inside the
image. Points are infinitesimal and the scene is transparent, so there is **no
occlusion**. Real images of the same scene would hide some of these points.
