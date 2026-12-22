# ForceTrace

[中文](README.md) · [Results](experiments/v05/README.md) · [Data](data/README.md) · [Citation](CITATION.cff)

ForceTrace replays recorded robot manipulation alerts. A Chinese-language request selects an event. The system checks the permitted observation window, retrieves force and torque samples from SQLite, and calls a locally trained random forest. The interface displays the signal, the prediction, and the evidence behind the answer. It operates offline by default. The recordings start after detection. They do not establish physical cause or support live robot control.

![Full-window review in the workbench](docs/figures/workbench.png)

## Run the workbench

Download and unpack [v1.1.1](https://github.com/chenyl-cloud/ForceTrace/releases/tag/v1.1.1) with an authorized account. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the following in the repository root.

```sh
uv sync --locked
uv run --locked python -m forcetrace.workbench.prepare
uv run --locked streamlit run workbench.py
```

The first installation may download Python 3.13.12 and dependencies. Open [localhost](http://127.0.0.1:8501/), enter “快速初筛 E7K2” and press “开始复盘”. The default rule planner works without an API key. Optional online mode sends authorized question text and evidence summaries to DeepSeek and may incur charges. If the credentials are in a local `.env` file, stop the server and restart it using the command below. Loading the file keeps offline mode selected. Only switching on “使用大模型调度” and submitting a request sends data to the provider.

```sh
uv run --locked --env-file .env streamlit run workbench.py
```

For policy questions, the workbench checks the draft against the current card and allows one correction with the existing evidence and tools disabled. It displays the verified card text. Free-text checks cover a limited set of expressions. See the [Chinese guide](README.md) for setup.

The default model is rebuilt from 128 records and checked against the original refit receipt. The default built-in examples are training data. In the sidebar, choose the six-event demonstration to use the 102-record model or select CSV to review one or two local records using the formal model. Each file must match the [synthetic example](examples/workbench/synthetic.csv) with the same header, 15 rows of signed integers and a 4 KiB limit. CSV mode uses local rules only. Do not infer generalization from replays or assume that another device has compatible measurements.

The two plots share the sample cursor. The task log shows tool execution and verification. An optional JSON export omits text, raw samples and session handles. History is session-local. Read the [workbench guide](docs/WORKBENCH.md) and [research figures](experiments/v11/README.md) for the protocol, additional descriptive comparisons and interpretation.

## Reproduce and interpret

Run `sh scripts/verify_release.sh` on a fresh checkout. It checks the locked environment, code, tests, historical traces, five-fold training, archived study and model digests. No provider credentials or held-out records are required. The [development data](data/README.md) come from UCI Robot Execution Failures, LP5. After duplicate and conflicting records were removed, 128 records were assigned to development and 33 to a one-time evaluation.

- The v1.1.1 release keeps the v0.4.0 application and the v0.5 study intact alongside the new workbench. The demo trains on 102 records to keep six displayed examples out of training. The independent study refitted on all 128 development records.
- The full 15-point window classified 26 of 33 records correctly (macro-F1 0.769). Adaptive acquisition used 285 instead of 495 points, classified 24 correctly (macro-F1 0.634), and missed one abnormal event.
- On 24 tasks repeated three times per planner, automated checks accepted 72/72 rule runs and 71/72 DeepSeek runs. Both planners used the same model, permissions and verifier. Repetitions do not provide additional independent records.
- The 12 sampled answers did not receive the planned human semantic assessment. No human error rate is reported. Windows was not tested. The sanitized archive supports integrity and aggregate checks. Private answers, labels and raw transcripts are excluded.

Use [Issues](https://github.com/chenyl-cloud/ForceTrace/issues) for sanitized reproduction reports. See [rights and attribution](LICENSE), [software citation](CITATION.cff), [data attribution](data/README.md) and [AI assistance](AI_POLICY.md).
