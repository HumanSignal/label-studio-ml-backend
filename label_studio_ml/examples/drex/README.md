<!--
---
title: Text classification with Drex
type: guide
tier: all
order: 38
hide_menu: true
hide_frontmatter_title: true
meta_title: Drex model connection for text classification with calibrated scores
meta_description: Pre-annotate text classification tasks with Drex and sort them by its calibrated probability, so annotators review only the uncertain ones.
categories:
    - Natural Language Processing
    - Text Classification
    - Drex
image: "/guide/ml_tutorials/drex.png"
---
-->

# Drex text classifier for Label Studio

[Drex](https://nace.ai) is a decision model from Nace. It reads a text and a set of labels and returns a probability for each label. This backend uses it to pre-annotate `<Choices>` over `<Text>` without any training, and sets each prediction's `score` to Drex's probability for the predicted label.

Because the score is a probability, you can [order the Data Manager by **Prediction score**](https://labelstud.io/guide/manage_data#Example-Sort-by-prediction-score), accept the confident predictions and send only the uncertain ones to annotators.

- Single-label `<Choices>` asks one `choice` question per task. The score is the probability of the chosen label.
- `choice="multiple"` asks one yes-or-no question per label and predicts every label at or above `DREX_THRESHOLD`. The score is the least confident of those decisions, so a task is only as sure as its least sure label.
- A `hint` on a `<Choice>` is sent to Drex as that label's description. Results use the choice's `alias` when one is set.

## Before you begin

1. Install the [Label Studio ML backend](https://github.com/HumanSignal/label-studio-ml-backend?tab=readme-ov-file#quickstart).
2. Get a Drex API key: sign in at [console.nace.ai](https://console.nace.ai/dashboard) and create one under **API Keys**. Set it as `NACE_API_KEY`.

## Labeling configuration

The backend uses the first `<Choices>` and `<Text>` tags in the labeling configuration:

```xml
<View>
  <Text name="text" value="$text"/>
  <Choices name="topic" toName="text" choice="single">
    <Choice value="Billing" hint="Payments, invoices, refunds or charges"/>
    <Choice value="Technical" hint="Bugs, errors or outages"/>
    <Choice value="Account" hint="Login, profile or permissions"/>
    <Choice value="Other"/>
  </Choices>
</View>
```

Set `choice="multiple"` for multi-label tasks.

## Running with Docker (recommended)

1. Start the backend on `http://localhost:9090`:

```bash
NACE_API_KEY=<your key> DREX_INSTRUCTIONS="What is this support ticket about?" docker-compose up
```

2. Check that it is running:

```bash
$ curl http://localhost:9090/
{"status":"UP"}
```

3. In your Label Studio project, open **Settings > Model** and [connect the model](https://labelstud.io/guide/ml#Connect-the-model-to-Label-Studio) at `http://localhost:9090`. If Label Studio runs on the same machine and refuses the URL as a reserved network address, start it with `ML_BLOCK_LOCAL_IP=false SSRF_PROTECTION_ENABLED=false` for a local test, or give the backend an address Label Studio is allowed to reach.

4. In the Data Manager, select tasks and choose **Actions > Retrieve predictions**, or turn on **Annotation > Use predictions to prelabel tasks** in the project settings.

5. In **Settings > Annotation**, under **Select which predictions or which model you want to use**, choose `DrexClassifier-v0.1.0`, so the **Prediction score** column shows this backend's scores. Then set **Order** to **Prediction score** in the Data Manager and choose **Label Tasks As Displayed** to review the least certain tasks first.

## Running without Docker

```bash
python -m venv ml-backend
source ml-backend/bin/activate
pip install -r requirements.txt
NACE_API_KEY=<your key> label-studio-ml start ./drex
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `NACE_API_KEY` | | Your Drex API key. Required. |
| `DREX_INSTRUCTIONS` | `Which label fits this text?` | The question asked about each task's text. A specific question, such as `What is this support ticket about?`, works better. |
| `DREX_MODEL` | `drex-latest` | The Drex model to use. |
| `DREX_THRESHOLD` | `0.5` | For `choice="multiple"` only: the probability at which a label is predicted. |
| `DREX_CONCURRENCY` | `8` | How many tasks are sent to Drex at once. Keep it at or below your account's in-flight limit ([Drex limits](https://console.nace.ai/docs/drex/reference/limits)). Rate-limited requests are retried after the wait Drex asks for. |

A task whose request fails gets no prediction, and the error is logged.

## Tests

The tests mock Drex, so they need no API key:

```bash
pip install -r requirements-test.txt
pytest
```

## Customization

To change the prompt per project, the labels sent to Drex or how the score is computed, edit `_questions()` and `_predict_one()` in `model.py`.
