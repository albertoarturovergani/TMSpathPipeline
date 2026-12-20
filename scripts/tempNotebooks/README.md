# Experimental notebooks

These notebooks were shared by Giulio Peroni and are kept here for review. The REST and TEP pipelines in the parent directory run independently. Launch a local Jupyter kernel in `scripts/tempNotebooks/` and use the project's Python environment. Open only pickle files produced by a trusted source.

| Notebook | Input | Purpose and checks |
| --- | --- | --- |
| [GUIs_spanrej_ICA.ipynb](GUIs_spanrej_ICA.ipynb) | Paired resting-state ASCII and EDF files | Review rejected intervals and ICA components with PyQt5. Verify the montage and ICLabel messages. Decisions are written under `output/` next to the files. |
| [TEP_Group_Analysisv4.ipynb](TEP_Group_Analysisv4.ipynb) | One directory per group with parameter JSON files and matching final TEP epochs | Compare groups and plot results. The first group is the reference for cross-correlation. Peak and immediate response slope sections remain experimental. |
| [butterflygifs.ipynb](butterflygifs.ipynb) | Trusted TEP epoch PKLs for one recording or a batch | Generate butterfly plots and scalp-map GIFs. Check the filename convention and amplitude units before using the figures. |

The examples use relative paths. Adjust the input directories before running any cells. The review notebook reads the montage from `../outputFile.csv`. Outputs and local identifiers have been removed from the distributed examples. Notebook structure and Python syntax have been checked. Interactive use and numerical agreement with the pipelines still need testing.

## Before running the GIF examples

The batch examples read every PKL in the example directory and use the first three underscore-separated fields of each filename as group, number and side. Select only final TEP epoch files and adapt this parsing to your naming convention. For the single-recording example, verify the topomap limits before use. The example computes limits in volts while MNE displays EEG topomaps in microvolts.
