# The plans, the lists and the training code were translated into English after the runs. The runs store the hashes of the original files.
# 1_data/original_hashes.json links the hash of every translated file to the hash of the file that was used in the runs.
# A file that has been changed since is not in the table and keeps its own hash, so the checks in the analysis scripts fail for it as before.
import hashlib, json
from pathlib import Path

TABLE = {x["translated"]: x["original"] for x in json.loads((Path(__file__).resolve().parents[2] / "1_data" / "original_hashes.json").read_text(encoding="utf-8")).values()}


def original_hash(p):
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
    return TABLE.get(h, h)
