# Environment specification and observed versions

Read-only distribution metadata in the existing environments was inspected;
no dependency installation or MPI initialization was performed during packaging.

| Component | Main environment | Official SRM environment |
|---|---|---|
| Python observed | 3.13.2 | 3.10.7 |
| NumPy | 2.5.4 | 1.26.4 |
| SciPy | 1.18.1 | 1.13.1 |
| pandas | 3.1.0 | 2.2.3 |
| scikit-learn | 1.9.1 | 1.5.2 |
| threadpoolctl | 3.7.0 | 3.7.0 |
| nibabel | 5.4.2 | not required by worker |
| matplotlib | 3.11.2 | not required by worker |
| reportlab | 5.1.0 | not required by worker |
| BrainIAK | not imported | 0.12 |
| mpi4py | not imported | 4.1.2 |

Main pip observed 26.2.2; SRM pip 22.2.2, setuptools 63.2.0. These packaging tool
versions are observations, not runtime scientific constraints. Editable installs
use the standard pyproject build requirement `setuptools>=68` in build isolation.
The original main environment did not have setuptools distribution metadata;
no setuptools version is falsely claimed as verified there.

`requirements-main.txt` and `requirements-srm.txt` pin only the verified
scientific distributions. Stage 01 records/checks both environments via metadata
without importing BrainIAK/MPI. Later stages reject a changed environment receipt.
Native linear algebra fits are restricted to one thread by the orchestration;
commands also set OpenBLAS/OMP thread counts. Official SRM uses MPI.COMM_SELF.
The MPI shared library, BLAS implementation, OS and transitive dependency build
artifacts are not fully pinned or fresh-installed in this package. A compatible
MPI shared library and permissions to initialize its local interface are
required for the user-launched SRM worker. No vendored surrogate SRM is used.

Pinned upstream references, independent ROI review, copied resources and license
records are listed in `ATTRIBUTION.md`. No existing virtual environment is
modified by package creation. All installation commands target new environments
inside the standalone folder and remain for the user to run.
