"""Print Kaggle GPU/TPU weekly quota usage (run from a dir without kaggle.json shadowing)."""
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
r = api.quota_view()
for n, q in (("GPU", r.gpu_quota), ("TPU", r.tpu_quota)):
    u = q.time_used.total_seconds() / 3600
    t = q.total_time_allowed.total_seconds() / 3600
    print(f"{n}: used {u:.2f}h of {t:.0f}h, remaining {t - u:.2f}h")
print("refresh", r.quota_refresh_time)
