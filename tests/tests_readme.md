Metric, time-cutoff and data-contract checks

Run the synthetic suite from the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

The Week 5 content tests cover modality isolation, missing-content
fallbacks, feature-to-ID alignment, historical cutoffs, history weighting,
deterministic ranking and the C-only evaluation reports. They use tiny
synthetic inputs and temporary output directories, without running the
project dataset's content comparison or changing the downloaded cache.
