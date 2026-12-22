# ForceTrace

[中文](README.md) · [Results](experiments/v05/README.md) · [Data](data/README.md) · [Citation](CITATION.cff)

ForceTrace replays recorded robot manipulation alerts. A Chinese-language request selects an event. The system checks the permitted observation window, retrieves force and torque samples from SQLite, and calls a locally trained random forest. The interface displays the signal, the prediction, and the evidence behind the answer. It operates offline by default. The recordings start after detection. They do not establish physical cause or support live robot control.

![Comparison of two development events](experiments/v04/comparison.png)

## Run the demo

Download and unpack [v1.0.0](https://github.com/chenyl-cloud/ForceTrace/releases/tag/v1.0.0) with an authorized account. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the following in the repository root.

```sh
uv sync --locked
uv run --locked python -m forcetrace.prepare
uv run --locked streamlit run app.py
```

The first installation may download Python 3.13.12 and dependencies. Open [localhost](http://127.0.0.1:8501/), enter “快速初筛 E7K2” and press “开始复盘”. The default rule planner works without an API key. Optional online mode sends authorized question text and evidence summaries to DeepSeek and may incur charges. See the [Chinese guide](README.md) for setup.

## Reproduce and interpret

Run `sh scripts/verify_release.sh` on a fresh checkout. It checks the locked environment, code, tests, historical traces, five-fold training, archived study and model digests. No provider credentials or held-out records are required. The [development data](data/README.md) come from UCI Robot Execution Failures, LP5. After duplicate and conflicting records were removed, 128 records were assigned to development and 33 to a one-time evaluation.

- The v1.0.0 release preserves the v0.4.0 demo and v0.5 study. The demo trains on 102 records to keep six displayed examples out of training. The independent study refitted on all 128 development records.
- The full 15-point window classified 26 of 33 records correctly (macro-F1 0.769). Adaptive acquisition used 285 instead of 495 points, classified 24 correctly (macro-F1 0.634), and missed one abnormal event.
- On 24 tasks repeated three times per planner, automated checks accepted 72/72 rule runs and 71/72 DeepSeek runs. Both planners used the same model, permissions and verifier. Repetitions do not provide additional independent records.
- The 12 sampled answers did not receive the planned human semantic assessment. No human error rate is reported. Windows was not tested. The sanitized archive supports integrity and aggregate checks. Private answers, labels and raw transcripts are excluded.

Use [Issues](https://github.com/chenyl-cloud/ForceTrace/issues) for sanitized reproduction reports. See [rights and attribution](LICENSE), [software citation](CITATION.cff), [data attribution](data/README.md) and [AI assistance](AI_POLICY.md).
