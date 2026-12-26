# Dataset

The project uses the public **IMaTS-McGill on-road vehicle CO2 emissions dataset**
(<https://github.com/IMaTS-McGill/Vehicle-CO2-emissions>): 1 Hz OBD and PEMS measurements from
34 on-road experiments (27 distinct vehicles) in three classes (Class I ICEV, Class I HEV, Class II).

```bash
bash scripts/get_public_dataset.sh      # clones the dataset repo and copies "Processed Data" to Dataset/Data/
```

```
Dataset/Data/
├── Class I - HEV/    11 files
├── Class I - ICEV/   21 files
└── Class II/          2 files
```

The folder name is the vehicle class; the file name (`Make_Model_Year_(Month_Year).csv`) identifies the vehicle.
The CSV files are not committed (see `.gitignore`).

**Do not replace these files with generated or edited data.** An earlier run of this project used a folder of
synthetic files; see `archive/synthetic_data_run/README.md` for why those results are not reported.

## Citation
Alakus, C., Miranda-Moreno, L., Labbe, A., Perez Villasenor, A. & Sun, L. (2024),
*Modeling Vehicle CO2 Emissions: Assessing Alternative Methods, Lag Effects, and Internal-External Factors*
(<https://ssrn.com/abstract=4832223>). The dataset repository does not state a licence; check with its authors before
redistributing the data.
