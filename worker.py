"""Bounded inference process. Read one request on standard input."""
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
sys.path.insert(0, str(folder))
import study

if __name__ == '__main__':
    body = json.load(sys.stdin)
    fn = study.review if sys.argv[3]=="review" else study.execute
    result = fn(Path(sys.argv[2]), body)
    print(result['id'])
