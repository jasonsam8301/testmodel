# Testmodel 1.0

Development happens on `main-mian`. This branch contains engineering tools and synthetic fixtures for a private coding model. Model weights, training corpora, API credentials and internal reports are managed separately.

## Local administration

Run the dashboard from the repository root with Python 3.12:

```sh
python3 -m admin.server --database /path/to/private/ledger.sqlite
```

Open `http://127.0.0.1:8765/` on the same machine. The default ledger stops dispatch and sets both budgets to zero. The interface can compare rate cards, reserve costs, reconcile usage and probe configured providers. Executing a real completion requires the OpenAI Python SDK, a compatible deployment, verified rates and a budget.

The Tinker catalog can use the Tinker SDK (verified with `tinker==0.41.0`) if the provider's Cloudflare edge rejects the generic HTTP client. The catalog shows training and sampling availability without starting a job.

## Development checks

```sh
bash ci/offline-checks.sh
python3 training/train_lora.py --check-data
python3 eval/tinker_smoke.py
python3 learning/update.py --help
python3 release/verify.py --help
```

The CI workflow runs offline tests on push and pull request to `main-mian`. Mock service responses and known reference solutions test the tooling. Actual model releases require independent inference, adapter and agent evidence.

The Tinker smoke command defaults to an offline plan. For real base-model sampling, use its `--help` to configure an explicit dispatch, token limits, current rates, a per-batch USD ceiling and a new private evidence file. Reconcile estimated usage against provider billing.
