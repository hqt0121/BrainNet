# IXI MRI Slice Annotator

A local desktop application for reviewing `.nii` / `.nii.gz` T1 MRI volumes and tracing the cavum septum pellucidum, cerebellum, and thalami on axial slices. It uses Python's built-in Tkinter UI and saves annotations as JSON so work can be resumed later.

## Requirements

- Python 3.9 or newer
- Tkinter (included with most macOS and Windows Python installers)
- Nibabel and NumPy (installed below)

## Install and run

Open Terminal and go to the folder containing these files, then run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ixi_annotator.py "/path/to/IXI-T1"
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. You can also start the program without a folder argument and choose the IXI-T1 folder in the picker. To put the annotation JSON somewhere else, add `--annotations "/path/to/annotations.json"`.

## Use

- Images are opened in alphabetical filename order. Use **Next file** / **Previous file** to navigate between subjects.
- Choose one of the three structure labels, then click around the region boundary on an axial slice. Double-click or right-click to close and save the polygon. **Finish polygon** also saves it.
- Use the slice buttons, slider, mouse wheel, or left/right arrow keys to move through slices. Click **Undo last point** or **Cancel outline** while drawing.
- Select an annotation in the side list and choose **Delete selected** to remove it.
- The app autosaves to `ixi_annotations.json` in the image folder after each annotation or deletion. Relaunching with that folder reloads the saved annotations.

Each saved record contains the source filename (`file_id`), zero-based slice index, numeric label and label name, geometry type, polygon points in voxel `(x, y)` coordinates, and creation time. The JSON is human-readable and can be processed with standard Python tools.

## Notes

This first version displays axial slices (NIfTI array axis 2) and stores hand-traced polygon outlines; it does not make diagnostic decisions or alter the MRI data. Large images are read one slice at a time.
