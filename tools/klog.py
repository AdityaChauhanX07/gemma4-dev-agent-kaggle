"""Fetch only the kernel log (first page of the output listing): python3 tools/klog.py SLUG OUTFILE"""
import sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as kaggle:
    req = ApiListKernelSessionOutputRequest()
    req.user_name = "adityachauhanx"
    req.kernel_slug = sys.argv[1]
    req.page_size = 1
    resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
    open(sys.argv[2], "w").write(resp.log or "")
    print("log chars:", len(resp.log or ""), "first file:", [f.file_name for f in (resp.files or [])])
