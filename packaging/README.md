# Building a release

Run **Package PolyStudio** manually in GitHub Actions for a test build. Branch builds default to `0.0.0` unless you enter a version. Tag builds use the tag. Download the `downloads` artifact from the run. Manual runs never create releases.

Pushing a tag like `v1.2.3` runs the tests, packages the tagged source and checks that the Windows and Apple silicon builds launch. The workflow verifies the checksums and creates a draft GitHub release. Check the release notes and test the downloads before publishing. The packages are unsigned. The Mac app is not notarized.

To build locally on Linux, install uv, NSIS and zip, then run from the project root:

```sh
uv run --python 3.12 --with PyQt6 --with psutil --with PyYAML python -m unittest test_studio
uv run --python 3.12 --with PyQt6 python packaging/build.py
(cd dist && sha256sum --check SHA256SUMS)
```

Local builds use version `0.0.0` unless you pass a version tag to the script. Keep the downloads in `dist/` out of Git.
