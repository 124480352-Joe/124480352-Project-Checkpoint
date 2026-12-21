"""List the microphones the computer offers, so you can pick your headset.

    python -m tools.list_microphones

Put the number (or the name) of the one you want in .env:
    CHECKPOINT_MIC_DEVICE=3
Leave it blank to use the computer's default microphone."""
import sys


def main() -> int:
    try:
        import sounddevice
    except ImportError:
        print("This needs the sounddevice library. Run:  pip install sounddevice")
        return 1
    devices = sounddevice.query_devices()
    default = sounddevice.default.device[0]
    found = False
    for number, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            found = True
            print(f"{number:>3}  {device['name']}" + ("   (default)" if number == default else ""))
    if not found:
        print("No microphone was found. Check that it is plugged in and allowed in the computer's privacy settings.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
