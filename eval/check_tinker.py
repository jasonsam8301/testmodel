"""Check the served model catalog without submitting a training or sampling job."""
import json
import os
import sys
from datetime import datetime, timezone

MODEL = "zai-org/GLM-5.3:peft:262144"


def main():
    record = {"utc": datetime.now(timezone.utc).isoformat(),
              "operation": "catalog", "model": MODEL}
    if not os.getenv("TINKER_API_KEY"):
        record.update(status="blocked", reason="TINKER_API_KEY missing")
    else:
        try:
            import tinker
            result = tinker.ServiceClient().get_server_capabilities()
            entry = next((m for m in result.supported_models if m.model_name == MODEL), None)
            record.update(status="passed" if entry and entry.trainable else "blocked",
                          model_listed=entry is not None,
                          trainable=entry.trainable if entry else None,
                          sampleable=entry.sampleable if entry else None)
            if entry is None:
                record["reason"] = "model_not_listed"
            elif entry.trainable is not True:
                record["reason"] = "training_capability_unconfirmed"
        except Exception as error:
            record.update(status="error", error_type=type(error).__name__)
    print(json.dumps(record))
    return 0 if record["status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
