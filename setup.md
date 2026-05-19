# Setup — ZED 2i pedestrian tracker

End-to-end install for a fresh Windows PC, in the order the pieces depend on each other. Versions below are the rig this repo is currently developed against; if Stereolabs releases a newer SDK, the same shape applies but the `pyzed` wheel must match both the new SDK and your Python ABI.

## Reference rig
- **OS:** Windows 11 x64
- **GPU:** NVIDIA (any CUDA-capable card — dev rig uses RTX 3050 4 GB)
- **NVIDIA driver:** 581.x (`nvidia-smi` should run cleanly)
- **ZED SDK:** 5.2.3 at `C:\Program Files (x86)\ZED SDK`
- **Python:** 3.14.3 (must match the cp314 tag on the `pyzed` wheel)
- **Camera:** ZED 2i on a **USB 3.0** port with the cable that ships with the camera

> nodejs is **not** required. Nothing in the pipeline touches it.

## 1. NVIDIA driver
Install the latest **Game Ready** or **Studio** driver from nvidia.com for your GPU. The ZED SDK installer will refuse to proceed if the driver is older than its minimum. You do **not** need to install the CUDA Toolkit separately — the ZED SDK ships its own CUDA runtime.

Verify:
```
nvidia-smi
```
Should print the GPU, driver version, and a "CUDA Version: X.Y" line (this is the driver's *supported* CUDA, not an installed toolkit — that's fine).

## 2. ZED SDK
Download **ZED SDK 5.2** for Windows from https://www.stereolabs.com/developers/release and run the installer. Accept the defaults; it installs to `C:\Program Files (x86)\ZED SDK` and adds its `bin/` and dependency folders to `PATH`.

Verify by launching **ZED Explorer** (Start Menu → ZED SDK → ZED Explorer) with the camera plugged in. If you see a live stereo feed, the SDK + driver + USB chain are good.

If ZED Explorer can't see the camera:
- Try a different USB 3.0 port (blue connector or USB-C running at 3.x speeds — USB 2.0 will not work).
- Try the OEM cable; long passive extensions often drop the link.

## 3. Python 3.14
Install **Python 3.14** from https://www.python.org/downloads/ (Windows installer, "Add Python to PATH" checked). The version must match the `pyzed` wheel's ABI tag — the bundled wheel is `cp314-cp314-win_amd64`, so 3.14.x only. If you use a different Python version you'll need a matching pyzed wheel from the ZED SDK install dir (`C:\Program Files (x86)\ZED SDK\pyzed`).

Verify:
```
py -3.14 --version
```

## 4. Clone and create a venv
```
git clone https://github.com/Blegarim/pedestrian-tracker.git
cd pedestrian-tracker
py -3.14 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

## 5. Install Python dependencies
```
pip install -r requirements.txt
```
This pulls `numpy`, `opencv-python`, and `pandas` from PyPI.

## 6. Install `pyzed`
`pyzed` is **not** on PyPI — it ships as a wheel inside the ZED SDK install. Use the wheel that matches your SDK + Python:
```
pip install "C:\Program Files (x86)\ZED SDK\pyzed\pyzed-5.2-cp314-cp314-win_amd64.whl"
```
The bundled wheel name follows `pyzed-<sdk>-cp<py>-cp<py>-win_amd64.whl`. If the file isn't there, run `C:\Program Files (x86)\ZED SDK\get_python_api.py` once and it'll generate the right wheel for your active Python.

## 7. Smoke test
```
python -c "import pyzed.sl as sl; print(sl.Camera.get_sdk_version())"
```
Should print `5.2.x` (or whichever SDK you installed). Then with the camera plugged in:
```
python pedestrian_tracker.py --no-log
```
A window should open showing the ZED feed with bounding boxes on people. Ctrl-C or close the window to exit.

## Common pitfalls
- **`ImportError: DLL load failed while importing sl`** — the Python ABI doesn't match the wheel (e.g. you installed Python 3.13 but the wheel is cp314), or the ZED SDK `bin/` isn't on `PATH`. Reinstall the SDK or open a fresh terminal so PATH refreshes.
- **`pyzed` wheel won't install** — `pip` is matching against your active Python's tags. Run `python -c "import sysconfig; print(sysconfig.get_platform(), sysconfig.get_python_version())"` and compare against the wheel filename.
- **Camera not detected** — confirm USB 3.0 (not 2.0), OEM cable, and that ZED Explorer can see it. If Explorer can't, no Python code can either.
- **Low FPS / `CUDA out of memory`** — drop resolution or FPS in the tunables at the top of [pedestrian_tracker.py](pedestrian_tracker.py#L32-L73), or close other GPU-heavy apps. The MULTI_CLASS_BOX_FAST model is light, but 4 GB cards have little headroom.
