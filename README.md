# Testmodel 1.0

Engineering tools for a private coding model. The development branch is `main-mian`.

Run the offline checks with `bash ci/offline-checks.sh`. They use synthetic inputs.
Launch the local dashboard with `python3 -m admin.server --database /path/to/private/admin.sqlite`.
New ledgers start with a zero budget and dispatch stopped.
