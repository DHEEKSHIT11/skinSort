# Monitoring input contract

The production event export should be JSONL or CSV with at least:

```text
p_urgent,urgent,tau
```

After labels become available, add `label_urgent`. Do not export images,
names, email addresses, or free-text medical notes to this monitoring job.

Create a baseline from a representative development window with:

```bash
python -m scripts.create_monitoring_baseline \
  monitoring/reference_predictions.jsonl configs/monitoring_baseline.json
```

The checked-in baseline is only a bootstrap schema so the automation has a
valid configuration. Replace it with a real, de-identified development window
before clinical operation.
