# Changelog

<a name="2.4.1"></a>
## [2.4.1] – 2026-12-22

### Fixed
- Added support for tuple inputs as lattice basis vectors.

<a name="2.4.0"></a>
## [2.4.0] – 2026-12-18

### Added
- New `x`, `y`, `z` coordinates in canonical dimensions.
- Added `include_transmission_region=True` to get_roi_image.

### Changed
- Introduced the `Ewald.substrate_n_fold` property to generate rotationally equivalent substrate domains in the Ewald construction.
- Renamed Ewald matching progress controls to `show_progress`. The legacy `tqdm_disable` argument is deprecated but remains compatible.

### Fixed
- Fix accessor repr for array-valued angles and abbreviate long angle lists.
- Fix: handle per-frame incident angles in stack conversion


<a name="2.3.0"></a>
## [2.3.0] – 2026-07-29

### Changed
- Adopted normalized `float32` as the canonical internal representation for RHEED images.
  - Loaded images are now converted to floating point values in the `[0, 1]` range.
  - Preserves high-bit-depth detector information and avoids repeated dtype conversions during image processing.
  - Updated image processing, alignment, filtering, plotting, tests, and examples to support the new representation.

### Fixed
- Resolved RUF012 warnings by annotating plugin metadata with ClassVar.
- Updated plugin classes to avoid mutable class-attribute defaults.
- Replaced root-logger usage with module-level logger to satisfy LOG015.
- Ensured consistent typing for plugin metadata (`dict[str, Any]`).
- Removed `screen_center_sx_px` and `screen_center_sy_px` from required RI attributes.


<a name="2.2.0"></a>
## [2.2.0] – 2026-06-11

### Added
- **k-space filters (Issue #44)**: Added `filter_kspace_peaks` analysis tool for processing RHEED images, enabling suppression of RHEED streaks/Kikuchi lines and precise detection of discrete diffraction spots.
- Added `plot_detected_peaks()` function to visualize raw spot positions for verification of filter parameters.
- Added a **minimal reference plugin** (example BMP plugin) illustrating the recommended, best-practice structure for specific RHEED systems.
- Added a comprehensive suite of tests for the `Ewald` class.

### Changed & Refactored
- **Loading & Geometry System Refactoring**: Consolidated architectural improvements across plugins, loaders, and accessors to enforce a consistent, canonical RHEED data model while preserving backward compatibility.
- **Angle Handling Semantics**: 
  - Moved `alpha` and `beta` angles fully to coordinates (no longer stored as `attrs` with `None` values if missing).
  - Centralized acquisition angle promotion to coordinates to ensure correct semantics for stacking, slicing, and downstream analysis.
- **Ewald Class Enhancements**:
  - Refactored constructor structure for better readability and added validation/assertions for required RHEED image metadata parameters.
  - Renamed constructor argument from `image` to `rheed_data` to better reflect support for stack-type data.
  - Moved matching functions to a separate file to improve code separation.
- Exposed the interpolation method (`interp_method`) in $k_x, k_y$ transformation and fixed negative intensity artifacts by clipping.

### Fixed
- Fixed **azimuthal angle handling** for stack images, ensuring required parameters (like azimuthal angle) are attached to images before creating the `Ewald` object.
- Fixed a plotting crash occurring when the `beta` angle is `None`.
- Fixed data loading bugs: enforced strict assertion that all required `kwargs` are provided during manual loading.
- Improved **geometry handling** by making default and instrument-specific assumptions (such as explicit vertical center) safe and explicit.
- Updated and aligned all data-loading documentation to reflect the removal of implicit angle defaults and new plugin responsibilities.

### Removed
- **Removed implicit/hardcoded angle defaults**: Physical defaults are no longer implicitly injected during loading, and missing acquisition parameters are now represented as `None`.
- Removed default azimuthal and incident angles that were previously added where data was missing.

<a name="2.1.0"></a>
## [2.1.0] – 2026-04-24

### Added
- `show_vectors` option in `plot_real()` to toggle display of basis vector arrows (default: `True`).
- `real_lattice_size` and `reciprocal_lattice_size` properties in `lattice`, with validated setters and on-demand lattice regeneration.
- `tqdm_disable` argument in matching functions of the `ewald` class to control progress bar visibility (`False` enables `tqdm`).
- AI generated test for `preparation.filters` module.
- New `transform_stack_to_kxky()` function for explicit and efficient transformation of image stacks into kx–ky space.

### Changed
- Legend is now hidden by default in `plot_real()`.
- Progress bars (`tqdm`) in `match_alpha` and `match_scale` are disabled by default.
- Updated default space size parameters.
- Updated `mirror_symmetry` behavior in `ewald`: when enabled, lattice points are generated using both positive and negative Ewald azimuthal rotations (± rotation angle relative to the image azimuth).
- Introduced clearer and more descriptive azimuth-related properties in `ewald`:
  - `image_azimuthal_angle`
  - `ewald_azimuthal_angle`
  - `ewald_azimuthal_rotation`  
  These distinguish the RHEED image azimuthal orientation (typically defined with respect to high-symmetry directions such as `[11-2]`) from the Ewald construction rotation used for rotated lattices (e.g. √7×√7 reconstructions).
- Improved line rendering and spot markers in `plot_image()`.
- Refactored kx–ky image transformations to use a shared frame-level helper function.
- Allow to pass `k_vect` in transformations.
- Rotation of images in kx–ky space is now applied only when the required azimuth/alpha information is available.
- Removed unsafe dtype casting during rotation and improved NaN preservation.
- Resolved type issues via explicit `float32` casting.
- Deprecated multi-image transformation via `transform_image_to_kxky()` in favor of explicit stack handling.
- Updated example notebooks.
- Renamed `test_preparation.py` to `test_preparation_alignment.py`.

### Deprecated
- Setting `image_azimuthal_angle` directly.  
  The image azimuth is now treated as an immutable experimental reference.  
  A deprecated setter is retained for backward compatibility when the image azimuth
  is scalar; assignments emit a `DeprecationWarning` and are interpreted as setting
  `ewald_azimuthal_rotation`.
- Passing multi-image stacks to `transform_image_to_kxky()`; users should migrate to `transform_stack_to_kxky()`.

### Fixed
- Corrected FCC primitive vector generation in the `lattice` module.
- Fixed `azimuthal_angle` property handling for single images in image stacks.
- Resolved type issues via explicit `float32` casting.
- Fixed orientation arrows in geometry figures in the documentation to use single-headed arrows for indicating the positive angular direction.
- Fixed xarray `FutureWarning` related to concatenation and coordinate handling.
- Various minor bug fixes and internal refactors.

### Improved
- Improved documentation of the geometry convention to clarify angular definitions and rotation directions.
- Refactored high-pass filter to use vectorized xarray operations and float-based computations in image filtering.

<a name="2.0.0"></a>
## [2.0.0] – 2025-11-25

### Added
- Added `file_name` and `file_creation_time` attributes to loaded images.  
- Added new example images for the 3D stacking notebook.  
- Added support for image stacks with `alpha` coordinates in `conversion.image.transform_image_to_kxky`.  
- Added full support for stack images in `kinematics.Ewald`.  

### Changed
- Refactored and simplified data loading logic for maintainability.  
- Refactored RI accessors to support both 2D and 3D (stacked) images.  
- Improved profile plotting and representation to allow reduction along `sx`, `sy`, and other dimensions (including 3D stacks).  
- Updated ARHEED `kx–ky` transformation visuals with new example images.  
- Updated documentation for advanced `kx–ky` transformations using multiple (stack) images.  
- Standardized logging across core modules (module-level loggers, lazy-style messages).  
- Added documentation on logging usage and configuration (`docs/source/logging.rst`).  
- Updated `preparation` module functions for centering RHEED images and refining incident angle detection.  

### Removed
- **Breaking:** Removed `load_data_manual()`. The unified `load_data()` now handles both automatic and manual loading (manual mode applies when no plugin is provided).  
- **Breaking:** Removed `apply_image_center()` from RI accessors.  

### Renamed
- **Breaking:** Renamed `ewald_sphere_radius` → `ewald_radius` in RI accessors for naming consistency.  
- **Breaking:** Replaced symbolic angle names `beta` and `alpha` with descriptive `incident_angle` and `azimuthal_angle` in the xrheed API (aliases preserved).  

### Split
- **Breaking:** Replaced `apply_image_center()` with two clearer functions: `set_center_manual()` and `set_center_auto()`.  


<a name="1.3.4"></a>
## [1.3.4] – 2025-09-30

- Expose `load_data` and `load_data_manual` at the package root (`xrheed.load_data`) for simpler imports
- Update documentation and examples to reflect the new recommended loading approach
- Adopt setuptools_scm for dynamic versioning from git tags
- Expose `__version__` in package root

<a name="1.1.2"></a>
## [1.1.2] – 2025-09-19

- Fix quick usage in README (use xrheed.loaders)
- Minor fixes in example notebooks
- Update citation

<a name="1.1.1"></a>
## [1.1.1] – 2025-09-15

- **Add** `load_data_manual()` to load RHEED images when no plugin is available.
- **Refactor** `io.py` → `loaders.py`  
  - Breaking change: code using `from xrheed.io import ...` must now use `from xrheed.loaders import ...`  
  - Resolves the naming conflict with Python's standard library `io` and clarifies the module’s purpose (data loading only).

- **Documentation fixes and updates:**  
  - Updated example notebook sections.  
  - Updated badges.
  - Updated plugin and xarray_accessors references in the API documentation.


<a name="1.0.0"></a>
## [1.0.0] – 2025-09-11

**First stable release of xRHEED.**
- Project is now officially public and stable.
- Automatically uploaded to PyPI.
- Documentation hosted on Read the Docs.
- Zenodo DOI assigned: [10.5281/zenodo.17099752](https://doi.org/10.5281/zenodo.17099752)
- No significant changes to core code since v0.5.x.

<a name="0.5.0"></a>
## [0.5.0] – 2025-09-11

- PyPI-ready release with automatic publishing via GitHub Actions.
- Full Sphinx documentation with myst-nb and API reference.
- Added `.readthedocs.yaml` for Read the Docs builds.
- Updated `docs/source/conf.py` for autodoc, autosummary, and notebook support.
- Updated CI workflow (`ci.yml`) to build docs, run tests, lint code, and publish releases.
- Added `CITATION.cff` for formal citation and Zenodo DOI integration.


<a name="0.4.0"></a>
## [0.4.0] – 2025-09-11
- Refactored LoadRheedBase to use an abstract base class with __init_subclass__ validation.
- Enforced presence of required ATTRS keys in all plugins.
- Added dsnp_arpes_bmp plugin to support BMP image loading via Pillow.
- Implemented automatic plugin discovery in xrheed/__init__.py.
- Refactored test suite to dynamically validate all supported plugins and file types.
- Updated CONTRIBUTING.md


<a name="0.3.0"></a>
## [0.3.0] – 2025-09-09
- New argument: show_specular_spot available in plot_image
- New example notebook showing how to search for lattice constant and azimuthal orientation for a given RHEED data.
- A major update in the Ewald class including:
    - Ewald matching functions rewritten
    - Added decorator that saves the matching results to cache dill files
    - New constants
    - Type hints
    - Better docstring


<a name="0.2.0"></a>
## [0.2.0] – 2025-09-04
- A major update in the documentation
- New example images 
- Polished and improved markdowns in jupyter notebooks
- Docstring added, and API ready
- Profile methods used for transformation now use a proper geometry sx -> ky


<a name="0.1.0"></a>
## [0.1.0] – 2025-08-29
- First working release with core functionality
- Load and preprocess RHEED images
- Generate and analyze intensity profiles
- Overlay predicted diffraction spot positions (kinematic theory & Ewald construction)
- Documentation with few example notebooks