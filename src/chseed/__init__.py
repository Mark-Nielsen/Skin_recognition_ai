"""chseed – pattern seed-genkendelse for CS2 AK-47 | Case Hardened."""
import sys

# Windows-konsoller bruger ofte cp1252; undgå at CLI'er crasher på æ/ø/å/→ i udskrifter.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
