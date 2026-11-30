"""Independent re-computation of the report numbers with pandas/pyarrow (no Spark)."""
import gc
import numpy as np, pandas as pd, pyarrow.dataset as ds
from pyarrow import fs

s3 = fs.S3FileSystem(region="us-east-1")
data = ds.dataset("dsan6000-data/acled-events", filesystem=s3, format="parquet", partitioning="hive")
cols = ["event_id_cnty", "event_date", "event_type", "fatalities", "country", "admin1", "admin2",
        "actor2", "time_precision", "civilian_targeting"]
e = data.to_table(columns=cols).to_pandas()
print("rows", len(e), "unique ids", e.event_id_cnty.nunique(), "countries", e.country.nunique())
print("dates", e.event_date.min(), e.event_date.max())
violent = ["Battles", "Explosions/Remote violence", "Violence against civilians"]
e["violent"] = e.event_type.isin(violent).astype("int8")
print("violent", e.violent.sum(), "fatalities", e.fatalities.sum(), "max fat", e.fatalities.max())
print("zero-fatality share", (e.fatalities == 0).mean(), "p99", e.fatalities.quantile(.99))
print("exact day", (e.time_precision == 1).mean())
print("missing", e[["event_date", "country", "event_type", "fatalities", "admin1", "admin2", "actor2"]].isna().mean().to_dict())
print("empty admin1", (e.admin1 == "").sum())
notes = data.to_table(columns=["notes"]).column("notes").to_pandas()
print("notes null", notes.isna().sum(), "empty", (notes.fillna("").str.strip() == "").sum(),
      "avg len", notes.str.len().mean())
del notes; gc.collect()
e["admin1"] = e.admin1.fillna("(national)")
print("admin1 regions", e.groupby(["country", "admin1"]).ngroups)
e["month"] = pd.to_datetime(e.event_date.str[:7] + "-01")
y = e.groupby(e.month.dt.year).country.nunique()
print("countries by year", y.to_dict())
m = e.groupby("month").size()
print("monthly events 2024-01 on:\n", m["2024-01-01":].to_string())
rm = e.groupby(["country", "admin1", "month"]).violent.sum()
print("region-months", len(rm), rm.quantile([.5, .9, .99]).to_dict())

# panel, rebuilt from scratch
last = pd.Timestamp("2025-08-01")
e = e[e.month <= last]
monthly = e.groupby(["country", "admin1", "month"]).violent.sum()
start = e.groupby("country").month.min()
out = []
for (c, a), g in monthly.groupby(level=[0, 1]):
    idx = pd.date_range(start[c], last, freq="MS")
    v = g.droplevel([0, 1]).reindex(idx, fill_value=0).astype(float)
    r = v.rolling(12, min_periods=1)
    thr = r.mean() + r.std(ddof=0)
    d = pd.DataFrame({"v": v, "next": v.shift(-1), "thr": thr, "active": r.sum(),
                      "hist": np.arange(1, len(v) + 1)})
    d["now"] = (d.v > d.thr.shift(1)) & (d.v >= 5)
    d["target"] = idx + pd.offsets.MonthBegin(1)
    out.append(d[(d["hist"] >= 13) & (d.active > 0) & d["next"].notna()])
p = pd.concat(out)
p["label"] = (p["next"] > p.thr + 1e-9) & (p["next"] >= 5)
p["split"] = np.where(p.target <= "2021-12-01", "train", np.where(p.target <= "2022-12-01", "val", "test"))
print("panel rows", len(p))
print(p.groupby("split").label.agg(["size", "mean"]))
t = p[p.split == "test"]
tp = (t.now & t.label).sum(); P = tp / t.now.sum(); R = tp / t.label.sum()
prev = t.label.mean()
print("persist baseline P R F1", P, R, 2 * P * R / (P + R))
print("persist average precision (step)", P * R + prev * (1 - R))
