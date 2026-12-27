# Deployment

The production target is https://punjabinews-ai.netlify.app/. Netlify serves the static `website/` directory, as configured in `netlify.toml`. The website runs entirely in the browser without sending input text to a backend.

The video page lives at `/watch.html` and includes the actual-screen website walkthrough and the supplied use-case reel. Both MP4 files support native browser playback.

## Local preview

```bash
python -m http.server 8000 --directory website
```

There is no model API or API token. Raw data and training artifacts are not part of the published directory. Random forest and KNN parameters are larger than the linear models; assets are loaded on demand.

## GitHub artifact restoration

The two files above GitHub's browser upload limit are compressed losslessly inside the repository: `dataset/expanded.csv.gz` and `models/random-forest.joblib.gz`. Run `python upgrade/restore_artifacts.py` before training and testing. The website exports do not require restoration.

Source corpora are licensed CC BY-NC-SA 4.0; the project is academic and non-commercial. See `dataset/DATA_SOURCES.md`.
