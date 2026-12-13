Minimal example of Eliashberg spectral function calculations for Al (`GSTORE_small.nc`).

`indata/GSTORE_small.nc` contains full-BZ electron-phonon matrix elements, electronic eigenvalues, phonon frequencies, and lattice/grid metadata produced by ABINIT.

Run serially or under MPI:

```bash
uv run python example/epc.py
mpiexec -n 4 uv run python example/epc.py
```
