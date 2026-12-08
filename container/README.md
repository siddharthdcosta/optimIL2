# Linux container

From the repository root, build the image on a Linux host with Apptainer configured for local builds, network access, and space for the image and temporary build files.

```bash
./container/build.sh
```

The script writes `optimil2.sif` in the checkout and checks that the current code can read a salt and an ion. Set `OPTIMIL2_IMAGE` to choose a different output path or `TMPDIR` to choose a build volume. On Sherlock, submit `sbatch container/build.sh` from the checkout root. The build uses node-local scratch when available.

## Use the image

Run these commands from the repository root. The checkout supplies the live source and a writable location for the data and OPSIN jar.

```bash
run=(apptainer exec --bind "$PWD:/workspace" --pwd /workspace --env PYTHONPATH=/workspace/src ./optimil2.sif)
"${run[@]}" python scripts/run/setup.py --skip-install
"${run[@]}" python scripts/run/build_data.py
```

For model testing with an existing preview, copy its `build/IL/` directory into `data/build/IL/` and run `"${run[@]}" python scripts/model/smoke_test.py --device cpu`. If the data lives outside the checkout, add `--bind /absolute/path/to/data:/workspace/data` before the image argument.

The recipe installs the dependencies declared in `pyproject.toml`. Each build records the resolved Python package versions in `/opt/versions.txt`. Build on the target architecture. Reuse the same image when identical library versions matter for canonical SMILES.
