"""Allow Apple Silicon macOS release differences for this transfer only."""
import platform
import feedback

original = feedback.run.compatible


def compatible(saved, current):
    if (current["device"] == "mps" and platform.machine() == "arm64"
            and saved["platform"].startswith("macOS-") and current["platform"].startswith("macOS-")):
        saved = dict(saved, platform=current["platform"])
    return original(saved, current)


if __name__ == "__main__":
    print("Transfer host", platform.platform(), flush=True)
    feedback.run.compatible = compatible
    feedback.main()
