# UC repeat-booking discovery engine + AI evidence log (Streamlit)

Main file: `uc_graduation/evidence_log/app.py` · requirements: `uc_graduation/evidence_log/requirements.txt`

Works with no secrets (stored Claude labels + live lexicon classifier). For live LLM classification add to the app's Secrets:

```
MODEL_PROVIDER = "groq"
MODEL_NAME = "llama-3.3-70b-versatile"
MODEL_TEMPERATURE = 0.2
MAX_TOKENS = 2000
MODEL_TIMEOUT_SECONDS = 60
GROQ_API_KEY = "<your key>"
```
(`MODEL_PROVIDER = "anthropic"` with `ANTHROPIC_API_KEY` also works.)
