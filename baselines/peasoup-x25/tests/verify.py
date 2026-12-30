"""Compare all ordered candidates, the segment and the search configuration."""
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

def normalized(path):
    tree = ET.parse(path)
    params = tree.find("search_parameters")
    for key in ("infilename", "dmfilename", "template_bank_file"):
        elem = params.find(key)
        elem.text = Path(elem.text).name
    params.remove(params.find("outdir"))
    return tree

a, b = [normalized(s) for s in sys.argv[1:3]]
def exact_candidate_bytes(name):
    text = Path(name).read_bytes()
    return text[text.index(b"<candidates>"):text.index(b"</candidates>")+len(b"</candidates>")]
if exact_candidate_bytes(sys.argv[1]) != exact_candidate_bytes(sys.argv[2]):
    raise SystemExit("Different raw candidate bytes")
for section in ("header_parameters", "segment_parameters", "search_parameters",
                "dedispersion_trials", "acceleration_trials", "candidates"):
    x, y = a.find(section), b.find(section)
    if x is None or y is None or ET.tostring(x) != ET.tostring(y):
        raise SystemExit(f"Different or missing {section}")
rows = b.findall("candidates/candidate")
if len(rows) != 1000 or sum(len(r.attrib)+len(r) for r in rows)!=20000:
    raise SystemExit("Expected 1000 retained candidates with 20000 total fields")
print("Verified header, configuration, trials and all 1000 retained candidates in order.")
