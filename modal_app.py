import modal

app = modal.App("stock-risk-agent")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        index_url="https://download.pytorch.org/whl/cpu"
    )
    .pip_install(
        "numpy",
        "pandas",
        "requests",
        "yfinance",
        "arch",
        "scipy",
        "transformers",
        "sentence-transformers",
        "scikit-learn",
        "fastapi",
        "uvicorn",
        "pandas-market-calendars==5.7.0"
    )
    .add_local_file("main.py", "/root/main.py")
    .add_local_file(
        "financial_risk_config.json",
        "/root/financial_risk_config.json"
    )
)

volume = modal.Volume.from_name(
    "stock-risk-reports",
    create_if_missing=True
)

@app.function(
    image=image,
    cpu=2,
    memory=4096,
    min_containers=0,
    max_containers=1,
    scaledown_window=30,
    timeout=300,
    volumes={"/data": volume},
    secrets=[
        modal.Secret.from_name("stock-risk-secret")
    ]
)
@modal.asgi_app()
def web():
    import os
    import sys

    os.environ["REPORT_DIR"] = "/data/risk_reports"
    sys.path.insert(0, "/root")

    from main import app as risk_api

    return risk_api