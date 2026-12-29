from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONTRACTS = ROOT / "contracts"
DATA = ROOT / "data"
BRONZE = DATA / "bronze"
ARTIFACTS = ROOT / "artifacts"
SPLITS = ROOT / "config" / "splits.json"
