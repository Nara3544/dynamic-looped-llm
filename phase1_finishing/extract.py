import base64, hashlib, json, re, zlib
from pathlib import Path

p = Path(__file__).resolve().parent
raw = (p / "capture.txt").read_text()
n, sha = re.search(r"ENDCHECK (\d+) ([a-f0-9]{64})", raw).groups()
blocks = {int(i): b for i, b in re.findall(r"X300_(\d{4})_([A-Za-z0-9+/=]+)", raw)}
n = int(n)
missing = [i for i in range((n + 79) // 80) if i not in blocks]
assert not missing, missing
encoded = "".join(blocks[i] for i in range((n + 79) // 80))
assert len(encoded) == n
payload = zlib.decompress(base64.b64decode(encoded, validate=True))
assert hashlib.sha256(payload).hexdigest() == sha
obj = json.loads(payload)
assert obj["A"]["final"]["tokens"] == obj["B"]["final"]["tokens"] == 100_000_000
assert obj["A"]["iso"]["flops"] == obj["B"]["iso"]["flops"]
(p / "results.json").write_bytes(payload)
print("OK", sha)
