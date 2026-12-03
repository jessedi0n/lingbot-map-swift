# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools==9.0", "numpy==1.26.4"]
# ///

"""Combine streaming (224 px MLState) and detail (392 px 3-view) exports into one pack with shared weights.

Also supports legacy `--preview` + `--detail` merges for stateless 224/392 px exports.
"""

import argparse
import json
import shutil
from pathlib import Path

from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction

parser = argparse.ArgumentParser(description=__doc__)
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--stream", type=Path, help="11-stage MLState streaming export directory (StreamingStages.json)")
source.add_argument("--preview", type=Path, help="Legacy stateless 224 px export directory (ReconstructionStages.json)")
parser.add_argument("--detail", type=Path, required=True, help="392 px detail export directory (ReconstructionStages.json)")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

primary = args.stream or args.preview
primary_fn = "stream" if args.stream else "main"

args.output.mkdir(parents=True)
names = sorted(path.name for path in primary.glob("*.mlpackage"))
if not names or names != sorted(path.name for path in args.detail.glob("*.mlpackage")):
    parser.error("Both directories must contain the same stage .mlpackage files")

for name in names:
    print(f"Merging {name} ({primary_fn} + detail)...", flush=True)
    descriptor = MultiFunctionDescriptor()
    descriptor.add_function(str(primary / name), "main", primary_fn)
    descriptor.add_function(str(args.detail / name), "main", "detail")
    descriptor.default_function_name = primary_fn
    save_multifunction(descriptor, str(args.output / name))

shutil.copy(args.detail / "ReconstructionStages.json", args.output / "ReconstructionStages.json")
if args.stream:
    manifest = json.loads((args.stream / "StreamingStages.json").read_text())
    manifest["functionName"] = primary_fn
    (args.output / "StreamingStages.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"Merged {len(names)} stages into {args.output}", flush=True)
