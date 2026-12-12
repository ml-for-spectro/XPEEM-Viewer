# XPEEM Viewer

**XPEEM Viewer** is a Python-based graphical application for visualisation, processing, alignment, and analysis of X-ray PhotoEmission Electron Microscopy (XPEEM) image stacks.

This software was developed for practical analysis of XPEEM datasets, with particular emphasis on spectromicroscopy, image drift correction, and X-ray magnetic circular dichroism (XMCD) workflows.

The code was developed with substantial assistance from AI-based coding tools. Its functionality and scientific reliability have been checked to the best of my ability; however, comprehensive validation has not been performed.

The software is provided "as is," without warranty of any kind. Users are encouraged to independently verify results before using them for scientific interpretation or publication.

In case you find this tool useful, share the tool with colleague and acknowledge in publications. Any feedback is welcome.


---

## Main features

- Load and visualise HDF5/NXS image stacks
- Load and save TIFF images and stacks
- Navigate energy-dependent and time-dependent image stacks
- Extract spectra from user-defined regions of interest (ROI)
- Normalise image stacks using I0 spectra
- Sum selected images or complete stacks
- Save processed stacks back to HDF5
- Align image stacks using drift correction
- Compare two drift-correction approaches:
  - Phase cross-correlation
  - Igor/SPELEEM-style FFT correlation
- Align circular-left (CL) and circular-right (CR) polarisation images
- Calculate and visualise XMCD contrast
- Built-in processing and workflow help
- About dialog identifying scientific development, AI-assisted implementation and open-source licensing


## What's new in v0.1.6

Version 0.1.6 improves the interface and makes scientific-development attribution visible to beamline users. It retains the scientific and data-processing functionality of v0.1.5.

- **About XPEEM Viewer:** a dialog in the Application panel and Help menu identifies **Sufal Swaraj** (HERMES, Synchrotron SOLEIL) for the *concept, scientific development and project coordination* of XPEEM Viewer. The dialog transparently describes scientist-directed, AI-assisted coding and experimental testing.
- **More legible navigation:** bold section headings with clearer borders for File & Export, XMCD, Image Processing & Registration, ROI & Spectroscopy, and Application.
- **Improved acquisition information:** bold file name, scan-axis status and top-left processing/status information.
- **Visible attribution:** a discreet credit at the bottom of the controls panel.
- **Citable software:** `CITATION.cff` provides author, affiliation, project URL and license metadata for GitHub's **Cite this repository** control.

The changes are limited to GUI initialization, the new About dialog and documentation. No existing scientific or numerical processing methods were modified. The macOS development build was tested by the project lead; scientific results should continue to be independently verified.

---

## What's new in v0.1.5

This release adds display orientation controls and spatial line profiling for XPEEM image stacks, as well as a revised 0–1 normalization mode for comparing ROI spectra.

### Image rotation (display only)

- User-editable image rotation angle (degrees), with ±90° controls and reset.
- The same view angle is used for all frames and the summed line-profile image.
- The original stack data and HDF5 pixel values are **not rotated or interpolated**.
- Polygon ROI display, ROI duplication and profile-point selection map back to native image pixels, so analysis uses original coordinates.
- Cropping and drift-ROI selection are restricted to the unrotated view to prevent accidental coordinate mismatches.

### Summed-intensity line profiles

- **Summed-Intensity Line Profile** opens a separate dialog containing both the summed XPEEM image (left) and its spatial intensity profile (right).
- Choose an inclusive frame interval, view the frame-summed image, then select points A and B on the image in the **same dialog**.
- Extract a one-pixel-wide native-pixel line using a Bresenham path. Intensities are summed **over frames**, without averaging spatially along or across the line.
- Compare several colored line profiles and export two-column text with source filename, native endpoints, frame range, rotation and valid-frame coverage metadata.
- NaN/nonfinite image values are excluded from the sum and valid-frame coverage is tracked per pixel. All-invalid locations remain NaN.

### Spectrum min–max normalization

- The spectrum checkbox now displays each visible curve using `(I - I_min) / (I_max - I_min)`, giving a range **0 to 1** for nonconstant finite spectra.
- Normalization is reversible, applies independently to each plotted ROI spectrum and remains compatible with nominal binding-energy display.
- Constant-intensity curves display at zero; missing values retain their missing-data state.
- Spectrum exports continue to preserve raw measured intensities, with optional metadata indicating the display normalization.

### Validation and limitations

The development build passed Python compilation and non-GUI numerical checks for coordinate transforms, summed profiles, popup selection, and spectrum normalization. The final development GUI was checked by the user on macOS before this release preparation. Scientific validation remains the responsibility of users.

Display rotation does **not** create a physically rotated data cube; native pixel arrays are unchanged. The nominal BE display introduced in v0.1.3 remains uncalibrated (`BE_nominal = hν − STV`).

---

## What's new in v0.1.4

This release focuses on comparing XPEEM spectra and reusing reproducible spatial regions of interest (ROIs).

- **Per-spectrum maximum normalization:** toggle independent maximum normalization of displayed curves to compare spectral shapes. The original measured intensities remain unchanged and two-column exports use raw intensities by default.
- **Color-matched interactive crosshair:** inspect the scan coordinate and measured values of all currently visible spectra at the cursor. Values use the same colors as their curves and work with the nominal binding-energy axis from v0.1.3.
- **Source filenames in legends:** ROI and mean-spectrum legends include the source file basename (for example, `ROI 1 (xpeem_101.hdf5)`), including when traces are retained while opening another dataset.
- **ROI Manager:** replot a previously completed polygon at the same location, or duplicate it and translate the polygon without changing its shape. Integer-pixel translations and pixel-count checks support meaningful spatial comparisons.
- **Single-click new ROI selection:** completing a polygon resets selection state so the next ROI does not require an extra click.
- **Cancel/undo behavior:** cancel an unfinished copy or undo the latest completed ROI together with its associated spectrum, including after releasing the mouse.
- **Clear ROI Manager:** remove saved polygon templates and image overlays while keeping already plotted spectra.
- **Reset Plots + ROIs:** clear the analysis plots, ROI overlays/templates and trace records to start fresh with the same loaded and processed image stack.

### Scientific and data-integrity notes

- Maximum normalization is a **display transformation**; exported intensity values are not automatically normalized.
- The nominal BE display remains `BE_nominal = hν − STV`. It is not an absolute binding-energy calibration.
- Reusing a polygon preserves its selected spatial pixels only when the translated polygon remains within the image bounds and passes pixel-count checks.
- **Reset Plots + ROIs is not Reset to Original Data:** it does not reverse drift correction, cropping, normalization or other processing applied to the image stack.

### Validation

The v0.1.4 development build passed Python syntax compilation and non-GUI regression tests for plotting, crosshair readouts, ROI move/undo/reset behavior, nominal BE switching and export behavior. The updated ROI controls were also checked interactively on macOS before release preparation. Broader scientific and cross-platform validation remains ongoing.

---

## What's new in v0.1.3

This update adds an optional **nominal binding-energy axis** for explicitly verified XPEEM start-voltage (STV) scans.

- **New controls below the spectrum plot:** choose **Original scan axis** or **Nominal BE = hν − STV**, and enter the photon energy in eV.
- **Reversible display conversion:** all plotted ROI, mean and I₀ spectra switch together while original intensity data and recorded STV scan values remain unchanged.
- **Conventional BE display:** the nominal binding-energy axis runs from high to low binding energy left-to-right.
- **Traceable text export:** two-column spectrum exports follow the selected horizontal coordinate and, when metadata is enabled, include the original scan-axis type and range, entered photon energy, and conversion formula.
- **Safeguards:** conversion requires an operator-verified STV axis, rejects invalid photon energies, and resets when a new dataset is loaded. Photon-energy scans and frame-only datasets cannot use the STV formula.

**Scientific warning:** The conversion `BE_nominal = hν − STV` uses the numerical convention 1 V ↔ 1 eV solely for plotting. Start voltage is **not** generally a calibrated electron kinetic energy. No spectrometer offset, work-function, specimen-bias or electrostatic correction has been applied. Do not interpret these nominal values as calibrated XPS binding energies without independent calibration.

**Compatibility:** v0.1.3 retains the scan-axis confirmation, multiple ROI plotting, color-matched polygon ROIs, HDF5 save/reload and processing tools in v0.1.2.

---

## What's new in v0.1.2

This beamtime-readiness update builds on v0.1.1 without changing the existing drift-correction or XMCD algorithms.

- **Explicit scan-axis identification:** operator confirmation of start voltage (STV, V), electron kinetic energy (eV), photon energy (eV), frame number, or unknown. The source HDF5 axis path and recorded axis values are retained; confirmed semantics are preserved in processed HDF5 exports.
- **Traceable spectrum export:** choose an individual plotted spectrum and save two whitespace-separated numeric columns, with optional metadata for the axis, source dataset, polygon ROI/pixel count, processing history and user-supplied experimental conditions.
- **Wider image/spectrum layout:** scrollable controls on the left; a larger image area above the spectral plot on the right, with Add Plot directly above the spectrum.
- **Persistent color-matched polygon ROIs:** when Add Plot is enabled, multiple polygon outlines remain visible and use the same colors as their corresponding spectra, including when navigating image frames.
- **Correct drift-axis labeling:** drift versus frame number is identified correctly, without modifying alignment algorithms.
- **XPS safeguard:** a warning is displayed before applying transmission-style I₀ normalization to an operator-verified STV or kinetic-energy scan.

**Scientific note:** Identifying an STV axis does not calibrate binding energy. No automatic STV-to-binding-energy conversion is performed. This remains research software; quantitative results must be independently validated.

---

## What's new in v0.1.1

### Brightness and contrast controls

- Adjustable image brightness and contrast
- Robust automatic scaling using intensity percentiles
- Option to lock the display intensity range across frames
- Reset function for display settings
- Display adjustments do not modify the underlying scientific data
- Controls remain available after image-stack normalization

### Improved HDF5 saving and loading

- Improved compatibility between HDF5 export and import
- Reliable reloading of HDF5 files saved by XPEEM Viewer
- Preservation of numerical precision during export
- Improved handling of energy and frame axes
- Support for normalized stacks containing NaN values
- Verification of saved HDF5 data and associated axes

These improvements were tested with representative datasets and synthetic test cases.
---

## Intended use

XPEEM Viewer is intended as a practical analysis tool for XPEEM users who need to inspect and process microscopy and spectromicroscopy datasets without constructing an analysis workflow from individual Python scripts.

The graphical interface is designed to make common processing operations accessible while retaining the possibility of reproducible data processing and export.

---

## Screenshot

![XPEEM Viewer interface](docs/images/xpeem_viewer_main.png)

---

## Drift correction

XPEEM Viewer currently provides two complementary approaches for translational drift correction.

### Phase cross-correlation

The current drift-correction implementation uses phase cross-correlation and provides:

- subpixel registration
- fixed-reference alignment
- sequential alignment
- rolling-reference alignment
- full-image or ROI-based registration
- optional image preprocessing

This approach is suitable as the standard drift-correction method for most datasets.

### Igor/SPELEEM-style FFT correlation

A second drift-correction procedure is based on the historical Igor Pro/SPELEEM processing workflow.

It uses FFT-based image cross-correlation together with options for:

- ROI-based registration
- image interpolation
- intensity, edge, or sharpened preprocessing
- sine-window weighting
- progressive reference updating
- iterative refinement
- second-pass correction

Both procedures are retained so that their behaviour can be compared on XPEEM datasets.

---

## Installation

The recommended installation uses a dedicated Conda environment.

### 1. Create the environment

    conda create -n xpeem-viewer python=3.12 -y

### 2. Activate the environment

    conda activate xpeem-viewer

### 3. Install the dependencies

From inside the XPEEM-Viewer directory:

    pip install -r requirements.txt

### 4. Start XPEEM Viewer

    python xpeem_viewer.py

For detailed installation instructions, including Windows setup and troubleshooting, see:

**[INSTALLATION.md](INSTALLATION.md)**

---

## Dependencies

The main dependencies are:

- Python 3.12
- NumPy
- SciPy
- h5py
- PySide6
- Matplotlib
- scikit-image
- Pillow

The required packages are listed in `requirements.txt`.

---

## Quick start

Activate the environment:

    conda activate xpeem-viewer

Navigate to the XPEEM Viewer directory:

    cd <PATH-TO-XPEEM-VIEWER>

Start the viewer:

    python xpeem_viewer.py

Then use **Load HDF5 / NXS** or the TIFF loading functions to open an XPEEM dataset.

---

## Typical processing workflows

### Spectromicroscopy

A typical spectroscopy workflow is:

1. Load an HDF5/NXS image stack.
2. Inspect the stack using the image navigation controls.
3. Define a region of interest.
4. Extract the mean spectrum from the ROI.
5. If required, define an I0 region and normalise the stack.
6. Save processed data or spectra for further analysis.

### Drift correction

A typical drift-correction workflow is:

1. Load an image stack.
2. Open the drift-correction interface.
3. Select either phase cross-correlation or Igor/SPELEEM-style FFT correlation.
4. Select the registration parameters.
5. Define a registration ROI if required.
6. Calculate and inspect the drift.
7. Apply the correction.
8. Save the aligned stack.

### XMCD

A typical XMCD workflow is:

1. Load the CL and CR datasets.
2. Normalise the datasets as required.
3. Align the corresponding CL and CR images.
4. Calculate the XMCD contrast.
5. Inspect and export the resulting images.

Detailed workflow documentation is also available through **Processing Help** inside the application.

---

## Supported data

The viewer is primarily designed for:

- HDF5
- NeXus/NXS
- TIFF images
- TIFF image stacks

The exact internal organisation of HDF5/NXS files can vary between instruments and acquisition systems. The current reader includes support for the data structures used during development and testing of XPEEM Viewer.

---

## Windows use

A Windows launcher is included:

    launch_xpeem_viewer.bat

After installation, the launcher can be used to start XPEEM Viewer without manually entering the Python command each time.

See `INSTALLATION.md` for details.

---

## Updating

If the repository was cloned using Git:

    git pull

Then activate the environment:

    conda activate xpeem-viewer

and update the dependencies if necessary:

    pip install -r requirements.txt

---

## Development status

XPEEM Viewer is under active development.

The software has been developed around practical XPEEM data-processing requirements. New functionality and changes should therefore be validated against representative experimental datasets before being incorporated into stable releases.

---

## Repository structure

    XPEEM-Viewer/
    |
    |-- README.md
    |-- CITATION.cff
    |-- INSTALLATION.md
    |-- requirements.txt
    |-- xpeem_viewer.py
    |-- launch_xpeem_viewer.bat
    |
    |-- docs/
    |   |-- images/
    |
    |-- examples/

Additional documentation and example datasets may be added as the project develops.

---

## Contributing

Suggestions, bug reports, and contributions are welcome.

When reporting a problem, please provide:

- operating system
- Python version
- XPEEM Viewer version
- description of the dataset type
- steps needed to reproduce the problem
- complete error message or traceback, if available

Please avoid uploading unpublished or confidential experimental datasets to public GitHub issues.

---

## Citation

The repository includes [`CITATION.cff`](CITATION.cff), which powers GitHub's **Cite this repository** menu and provides citation formats for publications and reports.

The listed author represents the **scientific concept, development and project coordination**; implementation used scientist-directed, AI-assisted coding. Cite the software version you used, and acknowledge the relevant synchrotron facility and beamline according to facility guidelines. A DOI may be added when a permanent software archive is established.

---

## License
XPEEM Viewer is distributed under the BSD 3-Clause License.

See [LICENSE](LICENSE) for the complete license terms.
---

## Scientific concept and development

**Sufal Swaraj**  
HERMES Beamline, Synchrotron SOLEIL, France

**Role:** Concept, scientific development and project coordination.

**Implementation:** Scientist-directed, AI-assisted coding, iteratively tested against experimental XPEEM requirements and datasets.
