# Conda Environment for Data Labeling Pipeline

- **Environment name:** `cheat-labeling`
- **Python version:** `3.12`
- **Location:** `C:\miniconda3\envs\cheat-labeling`

## Activate

```powershell
conda activate cheat-labeling
```

## Recreate from scratch

```powershell
conda create -y -n cheat-labeling python=3.12
conda activate cheat-labeling
pip install -r tools/labeling/requirements.txt
```
