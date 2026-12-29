from pathlib import Path
import time, json, os, sys, statistics, sqlite3, hashlib
import httpx

port, name, db = sys.argv[1:]
root = "http://127.0.0.1:" + port
client = httpx.Client(
    base_url=root, headers={"Origin": root}, timeout=30, trust_env=False
)
imgs = sorted(Path("photos").glob("*.jpg"))
assert len(imgs) == 12
session = client.post(
    "/v3/session", json={"key": os.environ["SEREIN_REVIEW_OWNER_KEY"]}
)
if session.status_code != 200:
    print("session", session.status_code, session.text[:80])
    sys.exit(1)
client.headers["X-Serein-CSRF"] = session.json()["csrf"]
out = {}


def call(path, img, extras={}):
    files = {"file": (img.name, img.read_bytes(), "image/jpeg")}
    st = time.perf_counter()
    r = client.post("/" + path, files=files, data=extras)
    t = round((time.perf_counter() - st) * 1000, 2)
    if r.status_code != 200:
        print("ERROR", img, path, r.status_code, r.text[:170], flush=True)
        return None, t
    return r, t


for i in range(2):
    call("car-damage", imgs[0])
for img in imgs:
    row = out[img.name] = {}
    for mode in ["car-part", "car-damage"]:
        r, t = call(mode, img)
        row[mode + "-ms"] = t
        if r is not None:
            record = r.json()
            row[mode] = {
                k: record[k]
                for k in [
                    "shape",
                    "rotation",
                    "view",
                    "parts" if mode == "car-part" else "inspection",
                ]
            }
            row[mode + "-timing"] = record["timings"]
            row[mode + "-mem"] = record["gpu"]["peak_process_bytes"]
    r, t = call("v3/inspections", img, {"review_mode": "local"})
    if r is not None:
        doc = r.json()
        assert not doc["reused"], "Run in an empty test directory"
        iid = doc["inspection_id"]
        row["comparison-ms"] = t
        row["local"] = doc["local"]
        saved = client.get("/v3/inspections/" + iid)
        assert saved.status_code == 200 and doc["local"] == saved.json()["local"]
        con = sqlite3.connect("file:" + db + "?mode=ro", uri=True)
        snap = json.loads(
            con.execute(
                "select snapshot_json from review_v3_inspection where inspection_id=?",
                (iid,),
            ).fetchone()[0]
        )
        con.close()
        row["masks"] = [
            (
                x["source_role"],
                x["native_class"],
                hashlib.sha256(
                    json.dumps(x["binary_mask"], sort_keys=True).encode()
                ).hexdigest(),
            )
            for x in snap["evidence"]
        ]
        print(
            img.name,
            len(row["masks"]),
            len(row["local"]["findings"]),
            t,
            "cached",
            doc["reused"],
            flush=True,
        )
    Path(name + ".json").write_text(json.dumps(out))
for path in ["car-part", "car-damage", "comparison"]:
    vals = [r[path + "-ms"] for r in out.values() if path + "-ms" in r]
    if vals:
        print(path, len(vals), statistics.median(vals), max(vals))
