from __future__ import annotations
import json
from _bootstrap import BUNDLE_ROOT
from abcd.constants import DATASETS,OFFICIAL_SIGNATURES
from abcd.manifest import sha256_file
from abcd.official import verify_vendor_identity

provenance=verify_vendor_identity(BUNDLE_ROOT); expected=provenance["official_signature_sha256"]
for dataset in DATASETS:
 path=BUNDLE_ROOT/"vendor/activesam_v2/signatures"/OFFICIAL_SIGNATURES[dataset]
 actual=sha256_file(path)
 if actual!=expected[dataset]: raise RuntimeError(f"official signature hash mismatch: {dataset}")
 print(f"PASS {dataset} {actual}")
