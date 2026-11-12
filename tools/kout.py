"""Fast selective download of Kaggle kernel output.

python3 tools/kout.py SLUG DEST [REGEX]   list all output files (paged, 200/page), download those matching REGEX
                                          (default: everything except extracted sandbox images image_*/py*/shims/)
"""
import collections
import os
import re
import sys
import time

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest


def main() -> None:
    slug, dest = sys.argv[1], sys.argv[2]
    pat = re.compile(sys.argv[3] if len(sys.argv) > 3 else r"^(?!(image_|py3|shims/))")
    api = KaggleApi()
    api.authenticate()
    files, token, log = [], None, None
    with api.build_kaggle_client() as kaggle:
        while True:
            req = ApiListKernelSessionOutputRequest()
            req.user_name = "adityachauhanx"
            req.kernel_slug = slug
            req.page_size = 200
            if token:
                req.page_token = token
            for attempt in range(8):
                try:
                    resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
                    break
                except requests.exceptions.HTTPError as e:
                    if e.response is None or e.response.status_code != 429 or attempt == 7:
                        raise
                    wait = 15 * (attempt + 1)
                    print(f"429, waiting {wait}s", flush=True)
                    time.sleep(wait)
            time.sleep(1.0)
            files += list(resp.files or [])
            if log is None:
                log = resp.log
            token = resp.next_page_token
            if not token:
                break
    tops = collections.Counter(f.file_name.split("/")[0] for f in files)
    print(f"{len(files)} files; top-level: {dict(tops.most_common(12))}")
    os.makedirs(dest, exist_ok=True)
    n = 0
    root = os.path.realpath(dest)
    for f in files:
        if not pat.search(f.file_name):
            continue
        out = os.path.realpath(os.path.join(dest, f.file_name))
        if not out.startswith(root + os.sep):
            raise SystemExit(f"refusing path {f.file_name}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        r = requests.get(f.url, timeout=300)
        r.raise_for_status()
        open(out, "wb").write(r.content)
        n += 1
    if log:
        open(os.path.join(dest, slug + ".log"), "w").write(log)
    print(f"downloaded {n} files to {dest}")


if __name__ == "__main__":
    main()
