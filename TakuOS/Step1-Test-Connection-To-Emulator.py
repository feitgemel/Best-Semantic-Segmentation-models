### Step 1: Connect and verify Taku Cloud Phone via ADB
import subprocess
import time

DEVICE_SERIAL = "127.0.0.1:15555"

# Check device state directly (no unnecessary reconnect storm)
state = subprocess.check_output(
    ["adb", "-s", DEVICE_SERIAL, "get-state"],
    text=True,
).strip()
print(f"Connected to: {DEVICE_SERIAL} ({state})")

### Step 2: Check display size
wm_out = subprocess.check_output(
    ["adb", "-s", DEVICE_SERIAL, "shell", "wm", "size"],
    text=True,
).strip()
print("Display size:", wm_out)

time.sleep(1.5)

### Step 3: Open Android Pictures folder
res = subprocess.run(
    [
        "adb", "-s", DEVICE_SERIAL, "shell",
        "am", "start",
        "-a", "android.intent.action.VIEW",
        "-d", "content://com.android.externalstorage.documents/document/primary%3APictures"
    ]
)

if res.returncode == 0:
    print("Opened Pictures folder - Connection test passed!")
else:
    print(f"Action failed with code {res.returncode}")