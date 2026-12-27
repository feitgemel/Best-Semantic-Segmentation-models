### Step 1: Import libraries and define configuration
import posixpath
import queue
import re
import subprocess
import threading
import time

import cv2
import numpy as np
from ultralytics import SAM

DEVICE_SERIAL = "127.0.0.1:15555"
REMOTE_SCREEN = "/data/local/tmp/taku_screen.png"
LOCAL_SCREEN = "taku_screen_tmp.png"
LOCAL_CUTOUT_TMP = "taku_cutout_tmp.png"
LOCAL_HIGHLIGHT_TMP = "taku_highlight_tmp.png"
SAM_MODEL = "sam2.1_t.pt"

WIN_CUTOUT = "TakuOS Segmented Object"
WIN_HIGHLIGHT = "TakuOS Highlighted Original"

LONG_PRESS_SECONDS = 0.6


### Step 2: Capture screen, read touch bounds, and push both images via ADB
def capture_screen(serial: str) -> np.ndarray:
    """Capture screenshot to /data/local/tmp so it never appears in Gallery."""
    subprocess.run(
        ["adb", "-s", serial, "shell", "screencap", "-p", REMOTE_SCREEN],
        check=True,
    )
    subprocess.run(
        ["adb", "-s", serial, "pull", REMOTE_SCREEN, LOCAL_SCREEN],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["adb", "-s", serial, "shell", "rm", "-f", REMOTE_SCREEN],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    frame = cv2.imread(LOCAL_SCREEN)
    if frame is None:
        raise RuntimeError("Failed to read captured screenshot.")
    return frame


def get_screen_and_touch_max(serial: str):
    """Get actual display resolution and raw touch max bounds for scaling."""
    wm_out = subprocess.check_output(
        ["adb", "-s", serial, "shell", "wm", "size"], text=True
    )
    m = re.search(r"(\d+)x(\d+)", wm_out)
    disp_w, disp_h = (int(m.group(1)), int(m.group(2))) if m else (720, 1348)

    max_x, max_y = disp_w, disp_h
    try:
        ev_out = subprocess.check_output(
            ["adb", "-s", serial, "shell", "getevent", "-p"], text=True
        )
        mx = re.search(r"0035\s*:.*?max\s+(\d+)", ev_out)
        my = re.search(r"0036\s*:.*?max\s+(\d+)", ev_out)
        if mx and my:
            max_x, max_y = int(mx.group(1)), int(my.group(1))
    except Exception:
        pass

    return disp_w, disp_h, max_x, max_y


def get_latest_image_path(serial: str) -> str:
    """Find the most recently modified original image inside standard Android folders."""
    cmd = (
        "ls -t "
        "/sdcard/DCIM/Camera/* "
        "/sdcard/Pictures/* "
        "/sdcard/Download/* "
        "2>/dev/null "
        "| grep -iE '\\.(jpg|jpeg|png|webp)$' "
        "| grep -v '\\-segmented' "
        "| grep -v '\\-highlighted' "
        "| grep -v 'taku_screen' "
        "| head -n 1"
    )
    try:
        out = subprocess.check_output(
            ["adb", "-s", serial, "shell", cmd], text=True
        ).strip()
        if out:
            return out
    except subprocess.CalledProcessError:
        pass

    return "/sdcard/Pictures/image.png"


# def push_and_scan(serial: str, local_path: str, remote_path: str) -> None:
#     """Push a local image to the emulator (overwriting if exists) and trigger Gallery scan."""
#     subprocess.run(
#         ["adb", "-s", serial, "push", local_path, remote_path],
#         check=True,
#         stdout=subprocess.DEVNULL,
#         stderr=subprocess.DEVNULL,
#     )
#     subprocess.run(
#         [
#             "adb",
#             "-s",
#             serial,
#             "shell",
#             "am",
#             "broadcast",
#             "-a",
#             "android.intent.action.MEDIA_SCANNER_SCAN_FILE",
#             "-d",
#             f"file://{remote_path}",
#         ],
#         check=False,
#         stdout=subprocess.DEVNULL,
#         stderr=subprocess.DEVNULL,
#     )

def push_and_scan(serial: str, local_path: str, remote_path: str) -> None:
    """Delete old file to bust gallery cache, push new file, and trigger scan."""
    subprocess.run(
        ["adb", "-s", serial, "shell", "rm", "-f", remote_path],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["adb", "-s", serial, "push", local_path, remote_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "adb",
            "-s",
            serial,
            "shell",
            "am",
            "broadcast",
            "-a",
            "android.intent.action.MEDIA_SCANNER_SCAN_FILE",
            "-d",
            f"file://{remote_path}",
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

def save_both_images(
    serial: str,
    cutout_bgra: np.ndarray,
    highlighted_bgr: np.ndarray,
    original_remote_path: str,
) -> None:
    """
    Save both images in the same folder as the original image:
      1. <stem>-segmented.png   (clean object cutout, original colors, transparent BG)
      2. <stem>-highlighted.png (original image with the selected object tinted green)
    Overwrites existing files with the same names.
    """
    try:
        folder = posixpath.dirname(original_remote_path)
        filename = posixpath.basename(original_remote_path)
        stem, _ = posixpath.splitext(filename)

        remote_cutout = posixpath.join(folder, f"{stem}-segmented.png")
        remote_highlight = posixpath.join(folder, f"{stem}-highlighted.png")

        cv2.imwrite(LOCAL_CUTOUT_TMP, cutout_bgra)
        cv2.imwrite(LOCAL_HIGHLIGHT_TMP, highlighted_bgr)

        push_and_scan(serial, LOCAL_CUTOUT_TMP, remote_cutout)
        push_and_scan(serial, LOCAL_HIGHLIGHT_TMP, remote_highlight)

        print(f"[OK] Saved cutout:      {remote_cutout}")
        print(f"[OK] Saved highlighted: {remote_highlight}")
    except Exception as exc:
        print(f"[ERROR] Failed to save images: {exc}")


### Step 3: Run SAM2 and build both outputs (clean cutout + green highlighted original)
def extract_both_results(model: SAM, frame: np.ndarray, px: int, py: int):
    """Run SAM2 at (px, py) and return (cutout_bgra, highlighted_bgr)."""
    print(f"Running SAM2 at ({px}, {py})...")
    results = model.predict(frame, points=[[px, py]], labels=[1], verbose=False)
    if not results or results[0].masks is None:
        print("No mask returned for this point.")
        return None, None

    mask = results[0].masks.data[0].cpu().numpy()
    mask_binary = (mask > 0.5).astype(np.uint8) * 255
    if mask_binary.shape != frame.shape[:2]:
        mask_binary = cv2.resize(
            mask_binary,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    ys, xs = np.where(mask_binary == 255)
    if len(xs) == 0 or len(ys) == 0:
        return None, None

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    # 1. Clean cutout (original colors, transparent background)
    bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask_binary
    cutout_bgra = bgra[y1 : y2 + 1, x1 : x2 + 1].copy()

    # 2. Original image with the selected object tinted green
    highlighted_bgr = frame.copy()
    green_tint = np.array([0, 255, 0], dtype=np.float32)
    obj_pixels = highlighted_bgr[mask_binary == 255].astype(np.float32)
    highlighted_bgr[mask_binary == 255] = np.clip(
        obj_pixels * 0.7 + green_tint * 0.3, 0, 255
    ).astype(np.uint8)

    return cutout_bgra, highlighted_bgr


def show_both_windows(cutout_bgra: np.ndarray, highlighted_bgr: np.ndarray) -> None:
    """Display both results side-by-side in OpenCV windows."""
    # Preview cutout on a clean dark background
    bgr = cutout_bgra[:, :, :3].astype(np.float32)
    alpha = cutout_bgra[:, :, 3:4].astype(np.float32) / 255.0
    cutout_preview = (bgr * alpha).astype(np.uint8)

    cv2.namedWindow(WIN_CUTOUT, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_CUTOUT, cutout_preview.shape[1], cutout_preview.shape[0])
    cv2.moveWindow(WIN_CUTOUT, 760, 40)
    cv2.setWindowProperty(WIN_CUTOUT, cv2.WND_PROP_TOPMOST, 1)
    cv2.imshow(WIN_CUTOUT, cutout_preview)

    cv2.namedWindow(WIN_HIGHLIGHT, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_HIGHLIGHT, highlighted_bgr.shape[1] // 2, highlighted_bgr.shape[0] // 2)
    cv2.moveWindow(WIN_HIGHLIGHT, 1180, 40)
    cv2.setWindowProperty(WIN_HIGHLIGHT, cv2.WND_PROP_TOPMOST, 1)
    cv2.imshow(WIN_HIGHLIGHT, highlighted_bgr)


### Step 4: Background listener for long-press events only
def touch_listener_worker(
    serial: str,
    disp_w: int,
    disp_h: int,
    max_x: int,
    max_y: int,
    event_queue: queue.Queue,
    stop_event: threading.Event,
):
    """Stream ADB touch events and emit ('SEGMENT', x, y) on long-press."""
    proc = subprocess.Popen(
        ["adb", "-s", serial, "shell", "getevent", "-l"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    state = {"down": False, "triggered": False, "x": None, "y": None, "press_id": 0}
    lock = threading.Lock()

    def hold_timer(current_id: int):
        time.sleep(LONG_PRESS_SECONDS)
        with lock:
            if (
                not stop_event.is_set()
                and state["down"]
                and state["press_id"] == current_id
                and not state["triggered"]
                and state["x"] is not None
                and state["y"] is not None
            ):
                state["triggered"] = True
                event_queue.put(("SEGMENT", state["x"], state["y"]))

    try:
        for line in proc.stdout:
            if stop_event.is_set():
                break
            if "ABS_MT_POSITION_X" in line:
                raw_x = int(line.strip().split()[-1], 16)
                with lock:
                    state["x"] = int(raw_x * disp_w / max_x)
            elif "ABS_MT_POSITION_Y" in line:
                raw_y = int(line.strip().split()[-1], 16)
                with lock:
                    state["y"] = int(raw_y * disp_h / max_y)
            elif "BTN_TOUCH" in line and "DOWN" in line:
                with lock:
                    state["down"] = True
                    state["triggered"] = False
                    state["press_id"] += 1
                    cid = state["press_id"]
                threading.Thread(target=hold_timer, args=(cid,), daemon=True).start()
            elif "BTN_TOUCH" in line and "UP" in line:
                with lock:
                    state["down"] = False
                    state["triggered"] = False
                    state["x"] = None
                    state["y"] = None
    finally:
        proc.terminate()


### Step 5: Main loop - segment, show both windows, and save/overwrite both files
def main():
    print(f"Loading SAM2 model ({SAM_MODEL})...")
    model = SAM(SAM_MODEL)

    disp_w, disp_h, max_x, max_y = get_screen_and_touch_max(DEVICE_SERIAL)
    print(f"Display: {disp_w}x{disp_h} | Touch raw max: {max_x}x{max_y}")
    print(
        f"Long-press on any object (>= {LONG_PRESS_SECONDS}s) inside the emulator.\n"
        "Both '<name>-segmented.png' and '<name>-highlighted.png' will be displayed & saved (overwriting previous).\n"
        "(Press 'q' in an OpenCV window or Ctrl+C in terminal to quit)"
    )

    event_queue = queue.Queue()
    stop_event = threading.Event()
    threading.Thread(
        target=touch_listener_worker,
        args=(DEVICE_SERIAL, disp_w, disp_h, max_x, max_y, event_queue, stop_event),
        daemon=True,
    ).start()

    try:
        while True:
            try:
                ev_type, x, y = event_queue.get_nowait()
            except queue.Empty:
                ev_type = None

            if ev_type == "SEGMENT":
                print(f"\nLong-press at ({x}, {y}) - segmenting object...")
                source_path = get_latest_image_path(DEVICE_SERIAL)
                frame = capture_screen(DEVICE_SERIAL)
                cutout_bgra, highlighted_bgr = extract_both_results(model, frame, x, y)
                if cutout_bgra is not None and highlighted_bgr is not None:
                    show_both_windows(cutout_bgra, highlighted_bgr)
                    threading.Thread(
                        target=save_both_images,
                        args=(
                            DEVICE_SERIAL,
                            cutout_bgra.copy(),
                            highlighted_bgr.copy(),
                            source_path,
                        ),
                        daemon=True,
                    ).start()

            key = cv2.waitKey(16) & 0xFF
            if key == ord("q"):
                break
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        stop_event.set()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()