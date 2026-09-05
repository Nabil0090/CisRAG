"""Verify the environment before starting Stage 1."""
import shutil
import sys

from cisrag.utils.config import load_all
from cisrag.utils.logging import get_logger
from cisrag.utils.seed import set_seed

log = get_logger("verify")


def main() -> int:
    ok = True

    try:
        cfg = load_all()
        log.info("Config loaded: %s", list(cfg.keys()))
        set_seed(cfg["project"]["seed"])
    except Exception as e:
        log.error("Config failed: %s", e)
        return 1

    try:
        import torch
        log.info("torch %s | CUDA available: %s", torch.__version__, torch.cuda.is_available())
        if not torch.cuda.is_available():
            log.warning("No GPU — use Colab/Kaggle for Stage 1 training")
    except ImportError:
        log.error("torch not installed")
        ok = False

    for pkg in ("transformers", "faiss", "sentence_transformers", "pandas"):
        try:
            __import__(pkg)
            log.info("%s OK", pkg)
        except ImportError:
            log.error("%s missing", pkg)
            ok = False

    if shutil.which("fimo"):
        log.info("FIMO OK")
    else:
        log.warning("FIMO not found — install MEME Suite before Stage 3")

    log.info("Setup %s", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())