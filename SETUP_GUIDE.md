# Road prediction — setup guide

This guide covers installing the project on a new machine (e.g. a teammate’s laptop), preparing data and models, and running the Streamlit app.

---

## 1. What to install on the system

| Requirement | Notes |
|-------------|--------|
| **Python 3.10–3.12** (64-bit) | From [python.org](https://www.python.org/downloads/), **Anaconda/Miniconda** (recommended path below for Mac), or Homebrew / Microsoft Store / winget. |
| **Git** (optional) | Only needed if you clone the repository; you can also copy the project folder as a ZIP. |
| **Network** | Required for `pip` and for Digitraffic APIs when collecting live data. |

You do **not** need to install CUDA separately for a first setup. Installing PyTorch via `pip install -r requirements.txt` usually provides CPU wheels (and **MPS** on Apple Silicon Macs). Training is slower on CPU but works.

---

## 2. Project files and Git ignore

The repository `.gitignore` excludes large or local artifacts, including:

- `data/raw/*`, `data/processed/*` (except `.gitkeep`)
- `*.csv`, `*.pkl`, `*.pth`, images, etc.

So a **clone without extra files** may not include **datasets** or **trained models**.

**Recommended:** The project owner shares a ZIP that includes at least:

- All source code
- `data/` (raw + processed, if you want to skip collection)
- `models/` (`sensor_model.pkl`, `visual_model.pth`) if you want to skip training

Do **not** copy `venv/` from another computer; create a new virtual environment (or Conda env) on each machine.

---

## 3. Python virtual environment and dependencies

Open a terminal in the project root (the folder that contains `app.py` and `requirements.txt`).

### macOS with Anaconda (recommended for your teammate)

1. Install [Anaconda](https://www.anaconda.com/download) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) if it is not already installed. Use the **Apple Silicon** installer on M1/M2/M3 Macs, and the **Intel** installer only on older Intel Macs.

2. Open **Terminal** (or the Anaconda Prompt is not required on Mac—plain Terminal works once `conda` is initialized).

3. Create a dedicated environment and install project dependencies:

```bash
cd /path/to/road-prediction

conda create -n road-prediction python=3.11 -y
conda activate road-prediction
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. **Every time** your friend works on the project:

```bash
conda activate road-prediction
cd /path/to/road-prediction
```

Then run the data scripts, training, or `streamlit run app.py` as in the sections below.

**Notes for Conda + PyTorch on Mac:** Installing PyTorch via `pip install -r requirements.txt` inside the Conda environment is fine and matches this repo. On Apple Silicon, PyTorch can use **MPS** for GPU acceleration when the training code selects it. If `pip` ever conflicts with Conda’s own packages, prefer keeping this env **for this project only** and avoid mixing large unrelated `conda install` steps into the same env.

### macOS / Linux (`venv`, no Anaconda)

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `Activate.ps1` is blocked, run PowerShell as Administrator once, or use:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Alternatively use **Command Prompt**:

```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

### Dependencies overview

Main packages include: **PyTorch**, **torchvision**, **Streamlit**, **plotly**, **pandas**, **scikit-learn**, **Pillow**, **matplotlib**, **requests**, etc. (see `requirements.txt` for the full list.)

If a package fails to build on Windows, installing [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) sometimes resolves it; often it is not required for this stack.

---

## 4. One-time data preparation (from scratch)

Skip this section if you already have `data/` and `models/` from someone else.

Activate the environment (`conda activate road-prediction` or `source venv/bin/activate`), then from the **project root**:

### 4.1 Camera / station mapping

```bash
python -m src.data.camera_map
```

### 4.2 Collect live data

This populates sensor history, camera images, and related processed files (depending on your scripts’ behavior):

```bash
python src/data/live_data_collector.py
```

Stop with **Ctrl+C** when you have enough data. If your repo supports a target image count, you can use it instead, for example:

```bash
python src/data/live_data_collector.py --target-images 3000
```

### 4.3 Optional historical backfill

Only if you use these scripts in your workflow:

```bash
# python src/data/backfill_history.py --days 30 --chunk-days 5
# python src/data/backfill_images.py
```

---

## 5. Train models

Run after you have sufficient processed sensor rows and image index entries (or skip if model files were provided).

```bash
python src/models/train_sensor.py
python src/models/train_visual.py
```

- **Sensor model** output: `models/sensor_model.pkl` (uses `data/processed/sensor_data.csv`).
- **Visual model** output: `models/visual_model.pth` (uses `data/processed/image_index.csv` and files under `data/images/raw/`).

---

## 6. Run the Streamlit application

From the project root, with venv activated:

```bash
streamlit run app.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`).

---

## 7. Optional: thesis / figure export scripts

From the project root:

```bash
python src/visualization/export_sensor_confusion_matrix.py
python src/visualization/export_figure11_cnn_training_results.py
python src/visualization/export_figure12_model_comparison.py
```

Outputs are written under `docs/` (e.g. confusion matrices, Figure 11–12 PNGs).

---

## 8. API and configuration

- API base URLs and paths are in **`src/config.py`** (Digitraffic weather and weathercam endpoints).
- A `Digitraffic-User` style header is set in config for API identification.
- A **`.env`** file is not required unless your team added custom environment-based secrets elsewhere.

If requests are rate-limited or blocked, check Digitraffic usage guidelines and keep a stable user-agent / client identifier as in `src/config.py`.

---

## 9. Quick checklist for a new laptop

1. **Mac + Anaconda:** install Anaconda/Miniconda, then `conda create -n road-prediction python=3.11 -y` and `conda activate road-prediction`. Otherwise install **Python 3.10+** and use `venv` as in §3.
2. Copy or clone the project; ideally include **`data/`** and **`models/`** from the owner, or plan to collect and train.
3. From the project root: **`pip install -r requirements.txt`** (inside the active Conda env or venv).
4. If starting empty: run **`python -m src.data.camera_map`**, then **`python src/data/live_data_collector.py`**, then training commands in §5.
5. Run **`streamlit run app.py`**.

---

## 10. Reference: common commands (`commands.txt` style)

```bash
conda activate road-prediction    # Mac with Anaconda (see §3)
# source venv/bin/activate          # Mac/Linux if you used venv instead
# venv\Scripts\activate             # Windows

python -m src.data.camera_map

# Data collection (Ctrl+C to stop, or use --target-images if supported)
python src/data/live_data_collector.py

# Training
python src/models/train_sensor.py
python src/models/train_visual.py

# App
streamlit run app.py
```

---

## 11. Troubleshooting

| Issue | What to try |
|--------|-------------|
| `conda: command not found` | Open a new Terminal after installing Anaconda, or run `source ~/anaconda3/etc/profile.d/conda.sh` (path may be `~/miniconda3/...` on Miniconda). |
| `ModuleNotFoundError` | Ensure the env is active (`conda activate …` or `source venv/bin/activate`) and `pip install -r requirements.txt` completed. |
| Streamlit fails on `plotly` | Run `pip install plotly` (it is listed in `requirements.txt`). |
| Missing `sensor_data.csv` / empty app | Run data collection or restore `data/processed/` from a backup. |
| CNN training says not enough images | Run image ingestion / collector until `image_index.csv` has enough valid paths. |
| PyTorch very slow | Expected on CPU; on Mac with Apple Silicon, MPS is used when available by the training scripts. |

For project structure and goals, see **`README.md`**.
