# Sample Agent Running with Studio LM

## Install LM Studio

Download the application from [lmstudio download](https://lmstudio.ai/download)

### MAC Install
- Locate the downloaded `.dmg` file in the `Downloads` directory.
- Double Click the `.dmg` file to open and drag the `.app` file to you Applications directory.

## LM Studio
- When LM Studio opens you'll choose a model and download it.
- I chose `google/gemma-4-12b-qat` (July 2026)
- Go to the Developer Section of the LM Studio and turn on the server that connects to the model.



## Create a Virutal Environment using `uv`
```bash
uv init random_quote_agent.py
uv add openai
uv add requests
uv run main
```

## Create Virtual Environment using `venv`

```bash
python -m venv .venv
source .venv/bin/activate
pip install openai
pip install requests
python random-quote-agent.py
```
