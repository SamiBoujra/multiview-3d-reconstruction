# Demo bundle

`demo/bundle/` holds everything the application's **demo mode** needs: copies of the saved Phase 1–6
result summaries and records, a few stereo pairs with the saved predictions, two rendered scenes with
their SfM reconstructions, display subsamples of the fused point clouds, one matching pair, and the
training histories with their MLflow parameters. Demo mode needs no GPU, no checkpoint and no dataset.

Everything in it is an output of this project, computed on synthetic scenes generated from recorded
seeds. It contains **no** Middlebury images, no third-party weights and no MLflow database.

Download the lite bundle from the [`demo-bundle-v1` release](https://github.com/SamiBoujra/multiview-3d-reconstruction/releases/download/demo-bundle-v1/mv3d-demo-bundle-lite.zip) and unzip it into `demo/` (this creates `demo/bundle/`), or build it. Building needs the experiment outputs under `outputs/` and the synthetic stereo dataset:

```bash
python scripts/build_demo_bundle.py --profile lite --gpu    # ~24 MiB, ~2 min (the --gpu part recomputes
                                                            # the LightGlue matches and two failure-case pairs)
python scripts/build_demo_bundle.py --profile full --gpu --out outputs/demo_bundle_full   # ~75 MiB
```

`manifest.json` records, for every item, the source file with its SHA-256, what was recomputed and the
checks made while building (for example, recomputed failure-case EPEs equal the saved ones). Lite
clouds store coordinates as uint16 on the cloud's bounding box (step below 0.05 mm) and distances
as float16; the loader converts them back. The application looks for the bundle in this order:
`--bundle PATH`, `$MV3D_DEMO_BUNDLE`, `demo/bundle`.
