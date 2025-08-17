import argparse
import json
from pathlib import Path

import pandas as pd
import requests

PRJ_ROOT = Path(__file__).resolve().parents[1]
DATA = PRJ_ROOT / "ep1" / "smartphone_returns.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5001/invocations")
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    df = pd.read_csv(DATA).drop(columns=["returned"]).head(args.n)
    payload = {
        "inputs": df.to_dict(orient="records"),
    }

    resp = requests.post(args.url, headers={"Content-Type": "application/json"}, data=json.dumps(payload))
    print("Status:", resp.status_code)
    print("Response:", resp.text)


if __name__ == "__main__":
    main()