# fix_model.py  — run once from C:\crop-disease-app\
# Patches best_model.keras so it loads on Keras 2.x

import zipfile, json, shutil, re, os

SRC  = "model/best_model.keras"
DST  = "model/best_model_fixed.keras"

def patch_config(obj):
    """Recursively rename batch_shape → batch_input_shape everywhere."""
    if isinstance(obj, dict):
        new = {}
        for k, v in obj.items():
            new_k = "batch_input_shape" if k == "batch_shape" else k
            new[new_k] = patch_config(v)
        return new
    elif isinstance(obj, list):
        return [patch_config(i) for i in obj]
    return obj

shutil.copy(SRC, DST)          # work on a copy — never touch the original

with zipfile.ZipFile(SRC, "r") as zin, \
     zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zout:

    for item in zin.infolist():
        data = zin.read(item.filename)

        if item.filename.endswith(".json"):
            try:
                obj     = json.loads(data.decode("utf-8"))
                patched = patch_config(obj)
                data    = json.dumps(patched).encode("utf-8")
                print(f"  ✅ Patched {item.filename}")
            except Exception as e:
                print(f"  ⚠️  Skipped {item.filename}: {e}")

        zout.writestr(item, data)

print("\nDone! Fixed model saved to:", DST)