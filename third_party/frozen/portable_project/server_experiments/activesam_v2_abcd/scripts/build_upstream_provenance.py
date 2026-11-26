from __future__ import annotations
import json
from _bootstrap import BUNDLE_ROOT
from abcd.constants import DATASETS,OFFICIAL_SIGNATURES,UPSTREAM_COMMIT,UPSTREAM_URL
from abcd.manifest import sha256_file

vendor=BUNDLE_ROOT/"vendor/activesam_v2"
critical=["README.md","calibrate.py","activesam/segmentor.py","activesam/ecd.py",
          "activesam/signatures.py","activesam/prompts.py","activesam/sam3_utils.py"]
payload={"repo_url":UPSTREAM_URL,"commit":UPSTREAM_COMMIT,
         "snapshot_note":"git clone --depth 1; .git metadata excluded from portable bundle",
         "critical_source_sha256":{p:sha256_file(vendor/p) for p in critical},
         "official_signature_sha256":{d:sha256_file(vendor/"signatures"/OFFICIAL_SIGNATURES[d]) for d in DATASETS}}
target=BUNDLE_ROOT/"manifests/upstream_provenance.json"
target.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
print(target)
