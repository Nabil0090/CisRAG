import shutil

import pandas as pd

from cisrag.utils.config import load_all

cfg = load_all()
path = f"{cfg['paths']['results']}/b7_datta_knn/qwen_results.csv"
shutil.copy(path, path.replace(".csv", "_pre_enforce.csv"))
res = pd.read_csv(path)

caps = res["capabilities_used"].fillna("")
no_seqcls = ~caps.str.contains("SeqCls")
no_ann = ~caps.str.contains("AnnLookup")
no_motif = ~caps.str.contains("MotifScan")

print("seqcls check:", (no_seqcls == res["seqcls_raw_label"].isna()).all())
print("annlookup check:", (no_ann == res["annlookup_raw_similarity"].isna()).all())

print("blanked classification:", (no_seqcls & res["classification"].notna()).sum())
print("blanked gene:", (no_ann & res["gene"].notna()).sum())
print("blanked motif:", (no_motif & res["motif"].notna()).sum())

res.loc[no_seqcls, ["classification", "confidence"]] = None
res.loc[no_ann, ["gene", "function"]] = None
res.loc[no_motif, "motif"] = None

res.to_csv(path, index=False)
print(f"patched {path}")