# Releases

A release is a tag `vX.Y.Z` on `main` with a section in the [changelog](../CHANGELOG.md) and these files on its [page](https://github.com/NishikawaButterfly/quant-risk-engine/releases):

| File | What it is |
| --- | --- |
| `quant_risk_engine-X.Y.Z-py3-none-any.whl` | The package |
| `quant_risk_engine-X.Y.Z.tar.gz` | The source archive of the package, with its tests, sample data and documents |
| `quant-risk-engine-X.Y.Z.cdx.json` | The packages that it needs, with versions and licenses: a software bill of materials in the CycloneDX format |
| `SHA256SUMS` | The SHA-256 of the other three |

Version 0.2.1 and earlier have none of them. A [workflow](../.github/workflows/release.yml) builds the files from the tagged commit, so they do not depend on anybody's computer.

## Install a release

With the number of the release in place of `X.Y.Z`:

```bash
python -m pip install "https://github.com/NishikawaButterfly/quant-risk-engine/releases/download/vX.Y.Z/quant_risk_engine-X.Y.Z-py3-none-any.whl"
```

The package is not on PyPI, so do not install it from there by its name.

`pip` chooses the newest versions of NumPy and SciPy that the package accepts. The bill of materials has those that the release was built and run with, and `requirements.txt` pins them.

## Check a release

The checksums show that a download is complete:

```bash
sha256sum --check SHA256SUMS
```

They come from the same page as the files, so they do not show who made them. The signed provenance does. With the [GitHub CLI](https://cli.github.com/):

```bash
gh attestation verify quant_risk_engine-X.Y.Z-py3-none-any.whl --repo NishikawaButterfly/quant-risk-engine
```

It passes only if a workflow of this repository built that very file, and it names the workflow and the tag.

## Make a release

1. In a pull request, raise the version in `pyproject.toml` and in `src/quantrisk/__init__.py`, and give the changelog section its version, date and link. `tests/test_package.py` fails while the three disagree.
2. Merge it, and wait for CI on `main`.
3. Push an annotated tag `vX.Y.Z` on the merge commit. The workflow refuses a tag that is not the version of the package. It installs the package in an empty environment, runs the sample with it, and leaves the files in a draft release.
4. Write the notes of the draft, with what a user of the earlier version has to know, and publish it.

A tag and its files do not change after that. A mistake gets a new version.
