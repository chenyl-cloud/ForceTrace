"""Check the frozen 128-record refit in a disposable directory, without the holdout."""

from pathlib import Path
from tempfile import TemporaryDirectory

from forcetrace.assessment.study import STUDY, digest, load, train
from forcetrace.research.data import load_development


def main():
    receipt = load(STUDY / "refit.json")
    if digest(STUDY / "freeze.json") != receipt["freeze"]:
        raise ValueError("The refit receipt does not match freeze.json")
    data = load_development()
    with TemporaryDirectory(prefix="forcetrace-refit-") as tmp:
        out = Path(tmp)
        train(out, data.signals, [row["label"] for row in data.rows])
        actual = {file.name: digest(file) for file in out.iterdir()}
        if actual != receipt["models"] or load(out / "model.json") != receipt["configuration"]:
            raise ValueError(
                f"Refit differs from v0.5. Check the locked environment and platform. {actual}"
            )
        print(f"128 development records, both models verified: {actual['models.joblib']}")


if __name__ == "__main__":
    main()
